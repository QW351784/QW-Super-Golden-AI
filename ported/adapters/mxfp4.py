"""gpt-oss 风格 MXFP4 权重压缩参考实现（CPU，无 CUDA 依赖）。

gpt-oss-120b/20b 的 MoE 权重以 MXFP4 保存：每 32 个元素共享一个 E8M0（2 的幂）
缩放因子，元素为 E2M1（1 符号 + 2 指数 + 1 尾数，可表示 0/0.5/1/1.5/2/3/4/6）。
账面 4bit + 1/32 byte scale = 4.25 bit/权重，120b 的 MoE 权重因此可放入单张 80GB GPU。

本模块只提供量化/反量化/打包参考与门禁，不改变默认训练/推理权重。
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# 相邻可表示值的中点；用于把归一化后的幅值最近邻映射到 0..7
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_MAX = 6.0
_DEFAULT_BLOCK = 32


def mxfp4_storage_bytes(shape: Tuple[int, ...] | int, block_size: int = _DEFAULT_BLOCK) -> Dict[str, float]:
    """估算 MXFP4 打包后的字节数（4bit codes + 每 block 1 byte E8M0 scale）。"""
    if isinstance(shape, int):
        numel = int(shape)
    else:
        numel = 1
        for dim in shape:
            numel *= int(dim)
    n = max(1, int(numel))
    blocks = (n + int(block_size) - 1) // int(block_size)
    code_bytes = (n + 1) // 2
    scale_bytes = blocks
    total = code_bytes + scale_bytes
    return {
        "numel": float(n),
        "blocks": float(blocks),
        "code_bytes": float(code_bytes),
        "scale_bytes": float(scale_bytes),
        "total_bytes": float(total),
        "bits_per_param": 8.0 * total / n,
    }


def _quantize_block_scales(max_abs: torch.Tensor, block_size: int = _DEFAULT_BLOCK) -> torch.Tensor:
    """E8M0 幂缩放：scale = 2^ceil(log2(max_abs / 6))，编码为 exponent+127。"""
    # max_abs: [..., blocks]
    ratio = (max_abs.float() / _E2M1_MAX).clamp_min(1e-38)
    # ceil(log2(ratio))；浮点误差用 tiny epsilon 向上修正
    exp = torch.ceil(torch.log2(ratio) - 1e-7)
    exp = exp.clamp(-127, 127)
    return (exp + 127).to(torch.uint8)


def _decode_block_scales(scales_u8: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, scales_u8.float() - 127.0)


def mxfp4_quantize(
    x: torch.Tensor,
    block_size: int = _DEFAULT_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """把最后一维按 ``block_size`` 分块量化成 MXFP4 打包码与 E8M0 scale。

    返回 ``(packed_codes_uint8, scales_uint8, original_last_dim)``。
    packed 每字节存两个 4bit E2M1 code（低 nibble 在前），最后奇数个补 0。
    """
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    orig_shape = tuple(x.shape)
    orig_last = int(orig_shape[-1]) if orig_shape else 1
    flat = x.reshape(-1, orig_last).float()
    n_rows = flat.shape[0]
    if orig_last == 0:
        return (torch.empty((n_rows, 0), dtype=torch.uint8, device=x.device),
                torch.empty((n_rows, 0), dtype=torch.uint8, device=x.device), 0)
    blocks = (orig_last + block_size - 1) // block_size
    pad = blocks * block_size - orig_last
    if pad:
        flat = torch.cat([flat, flat.new_zeros(n_rows, pad)], dim=-1)
    flat = flat.reshape(n_rows, blocks, block_size)
    max_abs = flat.abs().amax(dim=-1)
    scales = _quantize_block_scales(max_abs, block_size)
    scale_f = _decode_block_scales(scales).unsqueeze(-1)
    normalized = (flat / scale_f).clamp(-_E2M1_MAX, _E2M1_MAX)
    mag = normalized.abs()
    mid = torch.tensor(_E2M1_MIDPOINTS, dtype=mag.dtype, device=mag.device)
    mag_code = torch.bucketize(mag, mid, right=False).to(torch.uint8)  # 0..7
    sign = (normalized < 0).to(torch.uint8)
    codes = (mag_code | (sign << 3)).reshape(n_rows, blocks * block_size)[:, :orig_last]
    # pack two 4-bit codes per byte (low nibble first)
    if orig_last % 2:
        pad_code = codes.new_zeros(n_rows, 1)
        codes_even = torch.cat([codes, pad_code], dim=-1)
    else:
        codes_even = codes
    packed = (codes_even[:, 0::2] & 0x0F) | ((codes_even[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scales.contiguous(), orig_last


def mxfp4_dequantize(
    packed_codes: torch.Tensor,
    scales_u8: torch.Tensor,
    last_dim: int,
    block_size: int = _DEFAULT_BLOCK,
    out_shape: Tuple[int, ...] | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """反量化 MXFP4；``out_shape`` 省略时返回 ``[rows, last_dim]``。"""
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    n_rows = int(packed_codes.shape[0]) if packed_codes.dim() >= 2 else 1
    codes_even = torch.empty((n_rows, packed_codes.shape[-1] * 2), dtype=torch.uint8,
                             device=packed_codes.device)
    codes_even[:, 0::2] = packed_codes & 0x0F
    codes_even[:, 1::2] = (packed_codes >> 4) & 0x0F
    codes = codes_even[:, :int(last_dim)]
    scales = scales_u8.reshape(n_rows, -1)
    blocks = (int(last_dim) + block_size - 1) // block_size
    if scales.shape[1] < blocks:
        raise ValueError("scales do not cover all blocks")
    scale_f = _decode_block_scales(scales[:, :blocks]).repeat_interleave(block_size, dim=1)[:, :int(last_dim)]
    table = torch.tensor(E2M1_MAGNITUDES, dtype=scale_f.dtype, device=packed_codes.device)
    mag = table[(codes & 0x07).long()]
    sign = torch.where((codes & 0x08) != 0, -1.0, 1.0).to(scale_f.dtype)
    out = mag * sign * scale_f
    if out_dtype is not None:
        out = out.to(out_dtype)
    if out_shape is not None:
        out = out.reshape(out_shape)
    return out


def mxfp4_roundtrip(x: torch.Tensor, block_size: int = _DEFAULT_BLOCK) -> Tuple[torch.Tensor, Dict[str, float]]:
    """返回反量化后的张量与门禁指标（cosine / 相对 L2 / 最大绝对误差）。"""
    packed, scales, last = mxfp4_quantize(x, block_size)
    out = mxfp4_dequantize(packed, scales, last, block_size, out_shape=tuple(x.shape),
                           out_dtype=x.dtype)
    a = x.float().flatten()
    b = out.float().flatten()
    denom = a.norm() * b.norm()
    cosine = float((a @ b) / denom) if float(denom) > 0 else 1.0
    rel_l2 = float((a - b).norm() / a.norm().clamp_min(1e-12))
    max_abs = float((a - b).abs().max()) if a.numel() else 0.0
    stats = {"cosine": cosine, "rel_l2": rel_l2, "max_abs": max_abs,
             "bits_per_param": mxfp4_storage_bytes(tuple(x.shape), block_size)["bits_per_param"]}
    return out, stats

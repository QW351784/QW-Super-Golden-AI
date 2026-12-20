"""同能力工程优化 CPU 单测：分块 scan / MoE 分组 / SDPA / KV cache / 投机验证 / FP8。"""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import (
    DSIndexer,
    Engram,
    FusionConfig,
    FusionModel,
    Mamba2Block,
    MoE,
)
from ported.adapters.speculative import (
    draft_with_mtp,
    speculative_decode_step,
    speculative_generate,
)
from ported.adapters.fp8_validation import evaluate_fp8_validation


def tiny_cfg():
    return FusionConfig.from_json(str(ROOT / "config_tiny.json"))


class TestFastPaths(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_mamba2_chunked_scan_matches_loop(self):
        cfg = tiny_cfg()
        blk = Mamba2Block(cfg).eval()
        x = torch.randn(2, 24, cfg.hidden_size)
        with torch.no_grad():
            y = blk(x)
            proj = blk.in_proj(x)
            xs, z, Bc, Cc, dt = torch.split(
                proj, [blk.d_inner, blk.d_inner, blk.h, blk.h, blk.h], dim=-1
            )
            xc = F.silu(blk.conv(xs.transpose(1, 2))[:, :, :24]).transpose(1, 2)
            xc = xc.view(2, 24, blk.h, blk.p)
            dt = F.softplus(dt + blk.dt_bias)
            A = -torch.exp(blk.A_log)
            yl, _ = blk._scan_loop(xc, dt, A, Cc, torch.zeros(2, blk.h, blk.p))
            y_ref = blk.out_proj(blk.norm(yl.reshape(2, 24, blk.d_inner)) * F.silu(z))
        self.assertLess((y - y_ref).abs().max().item(), 1e-5)

    def test_moe_grouped_dispatch_matches_reference(self):
        cfg = tiny_cfg()
        moe = MoE(cfg).eval()
        x = torch.randn(2, 15, cfg.hidden_size)
        with torch.no_grad():
            y_new = moe(x)
            logits = torch.sigmoid(moe.router(x)) + moe.router_bias
            w, idx = logits.topk(moe.k, dim=-1)
            w = w / w.sum(-1, keepdim=True)
            z = moe.down(x).reshape(-1, moe.down.out_features)
            out = torch.zeros_like(z)
            for e in range(moe.n):
                pos = idx == e
                if not pos.any():
                    continue
                tm = pos.any(-1).reshape(-1)
                wt = (w * pos).sum(-1).reshape(-1)[tm]
                out[tm] += moe.experts[e](z[tm]) * wt.unsqueeze(-1)
            y_ref = moe.up(out).reshape(2, 15, -1) + moe.shared(x)
        self.assertLess((y_new - y_ref).abs().max().item(), 1e-6)

    def test_mla_sdpa_matches_manual(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 12))
        with torch.no_grad():
            y_sdpa = model(input_ids=ids)["logits"]
            for layer in model.layers:
                if layer.attn_type == "mla":
                    layer.attn.use_sdpa = False
            y_manual = model(input_ids=ids)["logits"]
        self.assertLess((y_sdpa - y_manual).abs().max().item(), 1e-4)

    def test_causal_engram_has_no_future_leak_and_cache_matches(self):
        cfg = tiny_cfg()
        eng = Engram(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        ids2 = ids.clone()
        ids2[:, -1] = (ids2[:, -1] + 1) % cfg.vocab_size
        with torch.no_grad():
            o1, o2 = eng(ids), eng(ids2)
        self.assertTrue(torch.allclose(o1[:, :-1], o2[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(o1[:, -1], o2[:, -1], atol=1e-6))
        # 缓存增量：先喂前 5 个再喂最后 1 个，应与整段输出一致
        with torch.no_grad():
            full = eng(ids)
            pre = eng(ids[:, :5])
            tail = eng(ids[:, -1:], past_ids=ids[:, -3:-1])
        self.assertLess((full[:, :5] - pre).abs().max().item(), 1e-6)
        self.assertLess((full[:, -1:] - tail).abs().max().item(), 1e-6)

    def test_kv_cache_matches_full_forward(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 12))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            out = model(input_ids=ids[:, :7], use_cache=True)
            cache = out["past_key_values"]
            chunks = [out["logits"]]
            for i in range(7, 12):
                out = model(input_ids=ids[:, i:i + 1], past_key_values=cache, use_cache=True)
                chunks.append(out["logits"])
            cached = torch.cat(chunks, dim=1)
        self.assertLess((full - cached).abs().max().item(), 1e-4)
        self.assertTrue(torch.equal(full.argmax(-1), cached.argmax(-1)))
        with torch.no_grad():
            g_cache = model.generate(ids[:, :7], 5, use_cache=True)
            g_full = model.generate(ids[:, :7], 5, use_cache=False)
        self.assertTrue(torch.equal(g_cache, g_full))

    def test_speculative_matches_greedy(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            draft = draft_with_mtp(model, ids)
            acc, acc_len = speculative_decode_step(model, ids, draft)
            greedy = model.generate(ids, len(acc[0]), use_cache=False)
            spec = speculative_generate(model, ids, 6)
            greedy6 = model.generate(ids, 6, use_cache=False)
        self.assertEqual(acc[0], greedy[0, ids.shape[1]:].tolist())
        self.assertEqual(len(acc[0]), acc_len[0] + 1)
        self.assertTrue(torch.equal(spec, greedy6))

    def test_fp8_validation_metrics(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 12))
        res = evaluate_fp8_validation(model, ids)
        self.assertIn("cosine", res)
        self.assertGreater(res["cosine"], 0.99)
        self.assertGreaterEqual(res["top1_agreement"], 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
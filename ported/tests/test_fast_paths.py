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
    KVCache,
    chunked_gated_delta_rule,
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

    def test_chunked_gated_delta_rule_matches_loop_and_split(self):
        torch.manual_seed(0)
        b, h, t, dk, dv = 2, 3, 37, 8, 8
        q = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        k = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        v = torch.randn(b, h, t, dv)
        beta = torch.sigmoid(torch.randn(b, h, t))
        alpha = torch.sigmoid(torch.randn(b, h, t))

        def loop(q_, k_, v_, beta_, alpha_, state=None):
            state = torch.zeros(b, h, dk, dv) if state is None else state
            outs = []
            for i in range(q_.shape[2]):
                kt, vt = k_[:, :, i], v_[:, :, i]
                a = alpha_[:, :, i, None, None]
                be = beta_[:, :, i, None, None]
                kv = kt.unsqueeze(-1) * vt.unsqueeze(-2)
                kS = torch.einsum("bhd,bhde->bhe", kt, state)
                state = a * state + be * (kv - kt.unsqueeze(-1) * kS.unsqueeze(-2))
                outs.append(torch.einsum("bhd,bhde->bhe", q_[:, :, i], state))
            return torch.stack(outs, dim=2), state

        with torch.no_grad():
            y_ref, s_ref = loop(q, k, v, beta, alpha)
            for chunk in (4, 16):
                y, state = chunked_gated_delta_rule(q, k, v, beta, alpha, chunk_size=chunk)
                self.assertLess((y - y_ref).abs().max().item(), 1e-5)
                self.assertLess((state - s_ref).abs().max().item(), 1e-5)
            # 分块续跑（带块间 state）与整段一致，对应 KV cache 增量续算
            y1, s1 = chunked_gated_delta_rule(
                q[:, :, :17], k[:, :, :17], v[:, :, :17], beta[:, :, :17], alpha[:, :, :17], chunk_size=4
            )
            y2, s2 = chunked_gated_delta_rule(
                q[:, :, 17:], k[:, :, 17:], v[:, :, 17:], beta[:, :, 17:], alpha[:, :, 17:],
                state=s1, chunk_size=4
            )
            self.assertLess((torch.cat([y1, y2], dim=2) - y_ref).abs().max().item(), 1e-5)
            self.assertLess((s2 - s_ref).abs().max().item(), 1e-5)

    def test_kv_cache_uses_preallocated_buffer_on_decode(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            cache = KVCache(len(cfg.execution_schedule()))
            out = model(input_ids=ids[:, :4], past_key_values=cache)
            layer_cache = cache.layers[3]
            self.assertIn("k", layer_cache)
            self.assertIn("idx_k", layer_cache)
            logits = [out["logits"]]
            out = model(input_ids=ids[:, 4:5], past_key_values=cache)
            logits.append(out["logits"])
            self.assertIn("_k_buf", layer_cache)
            self.assertIn("_idx_k_buf", layer_cache)
            k_ptr = layer_cache["k"].data_ptr()
            idx_ptr = layer_cache["idx_k"].data_ptr()
            out = model(input_ids=ids[:, 5:6], past_key_values=cache)
            logits.append(out["logits"])
            # 容量内追加不重新分配/拷贝整段历史
            self.assertEqual(layer_cache["k"].data_ptr(), k_ptr)
            self.assertEqual(layer_cache["idx_k"].data_ptr(), idx_ptr)
            cached = torch.cat(logits, dim=1)
        self.assertLess((full[:, :6] - cached).abs().max().item(), 1e-4)
        self.assertTrue(torch.isfinite(cached).all())
        self.assertEqual(layer_cache["k"].shape[2], 6)
        self.assertEqual(layer_cache["idx_k"].shape[1], 6)

    def test_windowed_kv_cache_bounded_matches_full_path(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.sliding_window = 16
        cfg.swa_window = 16
        cfg.index_topk = 64
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 300))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]

            # 直接长 prefill 后解码：缓存应被裁剪到有界窗口，且结果与全量一致
            cache = KVCache(len(cfg.execution_schedule()))
            chunks = [model(input_ids=ids[:, :280], past_key_values=cache)["logits"]]
            layer_cache = cache.layers[3]
            self.assertEqual(layer_cache["k"].shape[2], 16)
            self.assertEqual(layer_cache["idx_k"].shape[1], 16)
            self.assertEqual(
                layer_cache["k"].untyped_storage().data_ptr(),
                layer_cache["_k_buf"].untyped_storage().data_ptr(),
            )
            # 缓冲区容量也保持有界（window + slack + sink 槽），而非历史全量
            self.assertLessEqual(layer_cache["_k_buf"].shape[2], 16 + 256 + 1)
            for i in range(280, 300):
                chunks.append(model(input_ids=ids[:, i:i + 1], past_key_values=cache)["logits"])
            cached = torch.cat(chunks, dim=1)
            self.assertLess((full - cached).abs().max().item(), 1e-4)

            # 分块 prefill 再解码：第二次 append 会先扩容再裁剪，结果同样一致
            cache2 = KVCache(len(cfg.execution_schedule()))
            parts = [
                model(input_ids=ids[:, :150], past_key_values=cache2)["logits"],
                model(input_ids=ids[:, 150:280], past_key_values=cache2)["logits"],
            ]
            self.assertEqual(cache2.layers[3]["k"].shape[2], 16)
            for i in range(280, 300):
                parts.append(model(input_ids=ids[:, i:i + 1], past_key_values=cache2)["logits"])
            cached2 = torch.cat(parts, dim=1)
            self.assertLess((full - cached2).abs().max().item(), 1e-4)

            # 单步解码跨越裁剪阈值（window16 + slack256）：缓存到达上限后裁剪并继续解码
            cache3 = KVCache(len(cfg.execution_schedule()))
            parts3 = [model(input_ids=ids[:, :20], past_key_values=cache3)["logits"]]
            for i in range(20, 300):
                parts3.append(model(input_ids=ids[:, i:i + 1], past_key_values=cache3)["logits"])
            cached3 = torch.cat(parts3, dim=1)
            self.assertLess((full - cached3).abs().max().item(), 1e-4)
            self.assertLessEqual(cache3.layers[3]["k"].shape[2], 16 + 256)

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

    def test_windowed_attention_and_saturated_indexer_match_full_path(self):
        for sink in (True, False):
            torch.manual_seed(0)
            cfg = tiny_cfg()
            cfg.num_hidden_layers = 2
            cfg.attn_types = ["mla", "swa"]
            cfg.moe_layers = [True, True]
            cfg.sliding_window = 16
            cfg.swa_window = 16
            cfg.index_topk = 64          # >= window+1：索引器选择恒等于因果+窗口掩码
            cfg.attention_sink = sink
            model = FusionModel(cfg).eval()
            ids = torch.randint(0, cfg.vocab_size, (2, 80))
            with torch.no_grad():
                fast = model(input_ids=ids)["logits"]
                self.assertTrue(model.layers[0].attn.indexer_fast_ok)
                # 切到手写全量 mask 路径作为参考；此时窗口内全部可见位置被选中
                for layer in model.layers:
                    layer.attn.use_sdpa = False
                ref = model(input_ids=ids)["logits"]
                for layer in model.layers:
                    layer.attn.use_sdpa = True
                cache = KVCache(len(cfg.execution_schedule()))
                out = model(input_ids=ids[:, :20], past_key_values=cache)
                chunks = [out["logits"]]
                for i in range(20, 80):
                    out = model(input_ids=ids[:, i:i + 1], past_key_values=cache)
                    chunks.append(out["logits"])
                cached = torch.cat(chunks, dim=1)
            self.assertLess((fast - ref).abs().max().item(), 1e-4)
            self.assertLess((fast - cached).abs().max().item(), 1e-4)
            self.assertTrue(torch.isfinite(cached).all())

    def test_windowed_attention_padding_mask_matches_full_path(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.num_hidden_layers = 2
        cfg.attn_types = ["mla", "swa"]
        cfg.moe_layers = [True, True]
        cfg.sliding_window = 16
        cfg.swa_window = 16
        cfg.index_topk = 64
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 80))
        # 左侧部分 padding（False），且 padding 落在滑窗之外/之内两种位置都覆盖
        mask = torch.ones(2, 80, dtype=torch.bool)
        mask[0, :9] = False
        mask[1, 3:7] = False
        mask[1, 30] = False
        with torch.no_grad():
            fast = model(input_ids=ids, attention_mask=mask)["logits"]
            for layer in model.layers:
                layer.attn.use_sdpa = False
            ref = model(input_ids=ids, attention_mask=mask)["logits"]
            for layer in model.layers:
                layer.attn.use_sdpa = True
            self.assertLess((fast - ref).abs().max().item(), 1e-4)

            # 增量解码逐 token 累积 mask 也必须与全量手写 mask 路径一致
            cache = KVCache(len(cfg.execution_schedule()))
            out = model(input_ids=ids[:, :20], attention_mask=mask[:, :20], past_key_values=cache)
            chunks = [out["logits"]]
            for i in range(20, 80):
                out = model(input_ids=ids[:, i:i + 1], attention_mask=mask[:, :i + 1],
                            past_key_values=cache)
                chunks.append(out["logits"])
            cached = torch.cat(chunks, dim=1)
            for layer in model.layers:
                layer.attn.use_sdpa = False
            cache_ref = KVCache(len(cfg.execution_schedule()))
            out = model(input_ids=ids[:, :20], attention_mask=mask[:, :20],
                        past_key_values=cache_ref)
            ref_chunks = [out["logits"]]
            for i in range(20, 80):
                out = model(input_ids=ids[:, i:i + 1], attention_mask=mask[:, :i + 1],
                            past_key_values=cache_ref)
                ref_chunks.append(out["logits"])
            ref_cached = torch.cat(ref_chunks, dim=1)
        self.assertLess((cached - ref_cached).abs().max().item(), 1e-4)
        self.assertTrue(torch.isfinite(cached).all())

        # 全 True 的 4D mask 等价无 mask，也应走窗口快路径且结果一致
        torch.manual_seed(0)
        model4 = FusionModel(cfg).eval()
        ids4 = torch.randint(0, cfg.vocab_size, (1, 80))
        full4 = torch.ones(1, 1, 80, 80, dtype=torch.bool)
        with torch.no_grad():
            out_none = model4(input_ids=ids4)["logits"]
            out_true = model4(input_ids=ids4, attention_mask=full4)["logits"]
        self.assertLess((out_none - out_true).abs().max().item(), 1e-5)

    def test_shared_indexer_window_fast_path_guard(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.num_hidden_layers = 5
        cfg.attn_types = ["delta", "mla", "mla", "mla", "mla"]
        cfg.moe_layers = [True] * 5
        cfg.sliding_window = 16
        cfg.index_topk = 64
        cfg.index_reuse_enabled = True
        cfg.index_shared_every = 4
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 40))
        with torch.no_grad():
            fast = model(input_ids=ids)["logits"]
            self.assertTrue(all(layer.attn.indexer_fast_ok
                                for layer in model.layers if layer.attn_type == "mla"))
            for layer in model.layers:
                layer.attn.use_sdpa = False
            ref = model(input_ids=ids)["logits"]
        self.assertLess((fast - ref).abs().max().item(), 1e-4)

        cfg2 = tiny_cfg()
        cfg2.num_hidden_layers = 2
        cfg2.attn_types = ["mla", "mla"]
        cfg2.layer_windows = [16, 0]
        cfg2.index_topk = 64
        cfg2.index_reuse_enabled = True
        cfg2.index_shared_every = 2
        cfg2.moe_layers = [True, True]
        m2 = FusionModel(cfg2).eval()
        self.assertFalse(m2.layers[0].attn.indexer_fast_ok)
        self.assertFalse(m2.layers[1].attn.indexer_fast_ok)

    def test_gdp_cache_matches_full_forward(self):
        cfg = tiny_cfg()
        cfg.num_hidden_layers = 2
        cfg.attn_types = ["gdp", "mla"]
        cfg.moe_layers = [True, True]
        cfg.gdp_steps = 3
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 10))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            cache = KVCache(len(cfg.execution_schedule()))
            out = model(input_ids=ids[:, :6], past_key_values=cache)
            chunks = [out["logits"]]
            for i in range(6, 10):
                out = model(input_ids=ids[:, i:i + 1], past_key_values=cache)
                chunks.append(out["logits"])
            cached = torch.cat(chunks, dim=1)
        self.assertLess((full - cached).abs().max().item(), 1e-4)
        self.assertTrue(torch.isfinite(cached).all())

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
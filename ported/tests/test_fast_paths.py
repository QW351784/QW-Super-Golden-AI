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
    Expert,
    FusionBlock,
    FusionConfig,
    FusionModel,
    GatedDeltaNet,
    Mamba2Block,
    MLAttention,
    MoE,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary,
    apply_rotary_inplace,
    _depthwise_causal_conv,
    chunked_gated_delta_rule,
    chunked_mamba2_scan,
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

    def test_inference_inplace_matches_grad_enabled_reference(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 24))
        with torch.no_grad():
            fast = model(input_ids=ids)["logits"]
        with torch.enable_grad():
            ref = model(input_ids=ids)["logits"]
        self.assertTrue(torch.isfinite(fast).all())
        self.assertLess((fast - ref).abs().max().item(), 1e-5)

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

    def test_r10_windowed_bt_layout_and_keep_mask_equivalence(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.sliding_window = 16
        cfg.attention_sink = True
        attn = MLAttention(cfg, 0, None, use_indexer=False, window=16, use_rope=True).eval()
        q = torch.randn(2, 4, 40, cfg.head_dim)
        k = torch.randn(2, 4, 40, cfg.head_dim)
        v = torch.randn(2, 4, 40, cfg.v_head_dim)
        with torch.no_grad():
            ref = attn._attend_windowed(q, k, v, 0)
            bt = torch.empty(2, 40, 4, cfg.v_head_dim)
            out = attn._attend_windowed(q, k, v, 0, out_bt=bt)
        self.assertIs(out, bt)
        self.assertLess((bt.transpose(1, 2) - ref).abs().max().item(), 1e-6)

    def test_r10_chunked_output_layouts_and_finite_flag(self):
        torch.manual_seed(0)
        b, h, t, dk = 2, 3, 37, 8
        q = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        k = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        v = torch.randn(b, h, t, dk)
        beta = torch.rand(b, h, t) * 0.2 + 0.01
        alpha = torch.rand(b, h, t) * 0.2 + 0.8
        y_ref, s_ref = chunked_gated_delta_rule(q, k, v, beta, alpha)
        y_bt, s_bt = chunked_gated_delta_rule(q, k, v, beta, alpha, out_layout="bthd")
        self.assertEqual(tuple(y_bt.shape), (b, t, h, dk))
        self.assertTrue(torch.equal(y_bt.transpose(1, 2), y_ref))
        self.assertTrue(torch.equal(s_bt, s_ref))

        xc = torch.randn(2, 19, 4, 8)
        dt = torch.rand(2, 19, 4) * 0.1 + 0.01
        A = -torch.rand(4)
        Cc = torch.randn(2, 19, 4)
        D = torch.ones(4)
        y2, st2 = chunked_mamba2_scan(xc, dt, A, Cc, D)
        y3, st3, finite = chunked_mamba2_scan(xc, dt, A, Cc, D, return_finite=True)
        self.assertTrue(finite)
        self.assertTrue(torch.equal(y2, y3))
        self.assertTrue(torch.equal(st2, st3))
        xc_bad = xc.clone()
        xc_bad[0, 0, 0, 0] = float("nan")
        _, _, finite_bad = chunked_mamba2_scan(xc_bad, dt, A, Cc, D, return_finite=True)
        self.assertFalse(finite_bad)

    def test_r10_inputs_embeds_not_mutated_and_fp16_mla_rotary(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        emb = torch.randn(2, 12, cfg.hidden_size)
        emb_ref = emb.clone()
        with torch.no_grad():
            out = model(inputs_embeds=emb)["logits"]
            ref = model(inputs_embeds=emb_ref)["logits"]
        self.assertTrue(torch.equal(emb, emb_ref))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, ref))

        attn = MLAttention(cfg, 0, None, use_indexer=False, window=8, use_rope=True).eval().half()
        x = torch.randn(1, 5, cfg.hidden_size, dtype=torch.float16)
        rot = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings,
                              cfg.rope_theta, cfg.yarn_factor)
        cos, sin = rot(torch.arange(5).unsqueeze(0))
        with torch.no_grad():
            y = attn(x, cos, sin, past={})
        self.assertEqual(y.dtype, torch.float16)
        self.assertTrue(torch.isfinite(y).all())

    def test_fp8_validation_metrics(self):
        cfg = tiny_cfg()
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 12))
        res = evaluate_fp8_validation(model, ids)
        self.assertIn("cosine", res)
        self.assertGreater(res["cosine"], 0.99)
        self.assertGreaterEqual(res["top1_agreement"], 0.9)

    def test_r11_conv_tail_cache_is_small_owned_tensor(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        delta = GatedDeltaNet(cfg).eval()
        mamba = Mamba2Block(cfg).eval()
        x = torch.randn(1, 64, cfg.hidden_size)
        with torch.no_grad():
            p_delta, p_mamba = {}, {}
            delta(x, past=p_delta)
            mamba(x, past=p_mamba)
        for p in (p_delta, p_mamba):
            tail = p["conv_tail"]
            self.assertTrue(tail.is_contiguous())
            self.assertLessEqual(
                tail.untyped_storage().nbytes(), tail.numel() * tail.element_size()
            )

    def test_r11_chunked_mamba_and_delta_match_full_prefill_and_decode(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        x = torch.randn(1, 513, cfg.hidden_size)
        x_next = torch.randn(1, 1, cfg.hidden_size)
        for cls in (GatedDeltaNet, Mamba2Block):
            blk = cls(cfg).eval()
            with torch.no_grad():
                blk._INFER_CHUNK_TOKENS = 10 ** 9
                p0 = {}
                y0 = blk(x, past=p0)
                blk._INFER_CHUNK_TOKENS = 128
                p1 = {}
                y1 = blk(x, past=p1)
                self.assertLess((y0 - y1).abs().max().item(), 1e-5)
                self.assertLess((p0["state"] - p1["state"]).abs().max().item(), 1e-5)
                self.assertLess((p0["conv_tail"] - p1["conv_tail"]).abs().max().item(), 1e-5)
                a = blk(x_next, past=p0)
                b = blk(x_next, past=p1)
            self.assertLess((a - b).abs().max().item(), 1e-5)
            self.assertLess((p0["state"] - p1["state"]).abs().max().item(), 1e-5)

    def test_r11_chunked_mamba_scan_accepts_initial_state(self):
        torch.manual_seed(0)
        b, t, h, p = 2, 19, 4, 8
        xc = torch.randn(b, t, h, p)
        dt = torch.rand(b, t, h) * 0.1 + 0.01
        A = -torch.rand(h)
        Cc = torch.randn(b, t, h)
        D = torch.ones(h)
        y_all, st_all = chunked_mamba2_scan(xc, dt, A, Cc, D)
        y1, st1 = chunked_mamba2_scan(xc[:, :7], dt[:, :7], A, Cc[:, :7], D)
        y2, st2 = chunked_mamba2_scan(
            xc[:, 7:], dt[:, 7:], A, Cc[:, 7:], D, state=st1
        )
        self.assertLess((torch.cat([y1, y2], dim=1) - y_all).abs().max().item(), 1e-5)
        self.assertLess((st2 - st_all).abs().max().item(), 1e-5)

    def test_r11_chunked_expert_and_engram_match_full(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        exp = Expert(cfg.hidden_size, cfg.intermediate_size).eval()
        exp2 = Expert(cfg.hidden_size, cfg.intermediate_size, non_gated_relu2=True).eval()
        x = torch.randn(2, 70, cfg.hidden_size)
        for mod in (exp, exp2):
            with torch.no_grad():
                mod._INFER_CHUNK_TOKENS = 10 ** 9
                y0 = mod(x)
                mod._INFER_CHUNK_TOKENS = 32
                y1 = mod(x)
            self.assertLess((y0 - y1).abs().max().item(), 1e-5)
        eng = Engram(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 70))
        with torch.no_grad():
            eng._INFER_CHUNK_TOKENS = 10 ** 9
            e0 = eng(ids)
            eng._INFER_CHUNK_TOKENS = 32
            e1 = eng(ids)
        self.assertLess((e0 - e1).abs().max().item(), 1e-5)

    def test_r11_cached_prefill_does_not_retain_projection_buffers(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        mamba = Mamba2Block(cfg).eval()
        delta = GatedDeltaNet(cfg).eval()
        x = torch.randn(1, 64, cfg.hidden_size)
        with torch.no_grad():
            pm, pd = {}, {}
            mamba(x, past=pm)
            delta(x, past=pd)
        # cache 里只保留 k-1 个尾 token，不能把整段 proj/x 缓冲拖进缓存。
        self.assertEqual(pm["conv_tail"].shape[-1], mamba.conv.kernel_size[0] - 1)
        self.assertEqual(pd["conv_tail"].shape[-1], delta.conv.kernel_size[0] - 1)
        self.assertLess(pm["conv_tail"].untyped_storage().nbytes(), x.numel() * x.element_size())
        self.assertLess(pd["conv_tail"].untyped_storage().nbytes(), x.numel() * x.element_size())

    def test_r11_windowed_attention_multiblock_grad_matches_manual(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.sliding_window = 8
        cfg.attention_sink = True
        attn = MLAttention(cfg, 0, None, use_indexer=False, window=8, use_rope=False).eval()
        q = torch.randn(1, 4, 20, cfg.head_dim, requires_grad=True)
        k = torch.randn(1, 4, 20, cfg.head_dim, requires_grad=True)
        v = torch.randn(1, 4, 20, cfg.v_head_dim, requires_grad=True)
        out = attn._attend_windowed(q, k, v, 0)
        out.sum().backward()
        gq, gk, gv = q.grad.clone(), k.grad.clone(), v.grad.clone()
        q.grad = k.grad = v.grad = None
        qp = torch.arange(20)
        keep = (qp[None, :] <= qp[:, None]) & (qp[None, :] >= qp[:, None] - 8)
        ref = attn._attend_manual(q, k, v, keep[None, None])
        ref.sum().backward()
        self.assertLess((gq - q.grad).abs().max().item(), 1e-5)
        self.assertLess((gk - k.grad).abs().max().item(), 1e-5)
        self.assertLess((gv - v.grad).abs().max().item(), 1e-5)

    def test_r12_moe_and_dense_residual_inplace_matches_reference(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        norm = RMSNorm(cfg.hidden_size).eval()
        moe = MoE(cfg).eval()
        exp = Expert(cfg.hidden_size, cfg.intermediate_size).eval()
        x = torch.randn(2, 29, cfg.hidden_size)
        old_chunk = Expert._INFER_CHUNK_TOKENS
        try:
            Expert._INFER_CHUNK_TOKENS = 7
            with torch.no_grad():
                ref_moe = x + moe(norm(x))
                got_moe = x.clone()
                ptr = got_moe.data_ptr()
                ret_moe = moe.add_into_residual(got_moe, norm)
                ref_exp = x + exp(norm(x))
                got_exp = x.clone()
                ret_exp = exp.add_into_residual(got_exp, norm)
        finally:
            Expert._INFER_CHUNK_TOKENS = old_chunk
        self.assertIs(ret_moe, got_moe)
        self.assertIs(ret_exp, got_exp)
        self.assertEqual(got_moe.data_ptr(), ptr)
        self.assertLess((ref_moe - got_moe).abs().max().item(), 1e-5)
        self.assertLess((ref_exp - got_exp).abs().max().item(), 1e-5)

        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 24))
        try:
            Expert._INFER_CHUNK_TOKENS = 5
            with torch.no_grad():
                fast = model(input_ids=ids)["logits"]
        finally:
            Expert._INFER_CHUNK_TOKENS = old_chunk
        with torch.enable_grad():
            ref = model(input_ids=ids)["logits"]
        # fp32 不同归约/原地累加顺序在 CPU 上可能产生 ~1.5e-5 的末位差异，保留 2e-5 容差
        self.assertLess((fast - ref).abs().max().item(), 2e-5)

    def test_r12_mla_chunked_window_matches_full(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.sliding_window = 12
        cfg.index_topk = 16
        cfg.attention_sink = True
        cfg.qk_norm_per_head = True
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 77))
        old_chunk = MLAttention._INFER_CHUNK_TOKENS
        try:
            with torch.no_grad():
                MLAttention._INFER_CHUNK_TOKENS = 13
                y_chunk = model(input_ids=ids)["logits"]
                MLAttention._INFER_CHUNK_TOKENS = 10 ** 9
                y_full = model(input_ids=ids)["logits"]
            # 空 cache 首次 prefill 也必须保持完整历史缓存语义（k/v/idx_k 形状与数值）。
            c_chunk = KVCache(len(cfg.execution_schedule()))
            c_full = KVCache(len(cfg.execution_schedule()))
            with torch.no_grad():
                MLAttention._INFER_CHUNK_TOKENS = 13
                yc = model(input_ids=ids, past_key_values=c_chunk)["logits"]
                MLAttention._INFER_CHUNK_TOKENS = 10 ** 9
                yf = model(input_ids=ids, past_key_values=c_full)["logits"]
        finally:
            MLAttention._INFER_CHUNK_TOKENS = old_chunk
        self.assertLess((y_chunk - y_full).abs().max().item(), 1e-5)
        self.assertLess((yc - yf).abs().max().item(), 1e-4)
        mla_cache_chunk = c_chunk.layers[3]
        mla_cache_full = c_full.layers[3]
        for key in ("k", "v", "idx_k"):
            self.assertEqual(mla_cache_chunk[key].shape, mla_cache_full[key].shape)
            self.assertLess(
                (mla_cache_chunk[key] - mla_cache_full[key]).abs().max().item(), 1e-5
            )

        # 直接测 attention：无 sink、NoPE、batch=2，确保分块滚动尾窗本身等价。
        cfg2 = tiny_cfg()
        cfg2.sliding_window = 8
        cfg2.attention_sink = False
        attn = MLAttention(cfg2, 0, None, use_indexer=False, window=8, use_rope=False).eval()
        x = torch.randn(2, 37, cfg2.hidden_size)
        rot = RotaryEmbedding(cfg2.qk_rope_head_dim, cfg2.max_position_embeddings,
                              cfg2.rope_theta, cfg2.yarn_factor)
        cos, sin = rot(torch.arange(37).unsqueeze(0).expand(2, -1))
        with torch.no_grad():
            attn._INFER_CHUNK_TOKENS = 10 ** 9
            a_full = attn(x, cos, sin)
            attn._INFER_CHUNK_TOKENS = 10
            a_chunk = attn(x, cos, sin)
        self.assertLess((a_full - a_chunk).abs().max().item(), 1e-5)

    def test_r12_rotary_inplace_and_mamba_state_owned(self):
        torch.manual_seed(0)
        x = torch.randn(2, 4, 17, 16)
        cos = torch.randn(2, 17, 8)
        sin = torch.randn(2, 17, 8)
        y_ref = apply_rotary(x, cos, sin)
        y = x.clone()
        ret = apply_rotary_inplace(y, cos, sin)
        self.assertIs(ret, y)
        self.assertLess((y - y_ref).abs().max().item(), 1e-5)

        xc = torch.randn(2, 70, 4, 8)
        dt = torch.rand(2, 70, 4) * 0.1 + 0.01
        A = -torch.rand(4)
        Cc = torch.randn(2, 70, 4)
        D = torch.ones(4)
        _, st = chunked_mamba2_scan(xc, dt, A, Cc, D, chunk_size=16)
        self.assertTrue(st.is_contiguous())
        self.assertLessEqual(
            st.untyped_storage().nbytes(), st.numel() * st.element_size()
        )

    def test_r13_mamba_scan_inplace_matches_grad_path(self):
        torch.manual_seed(0)
        b, t, h, p = 2, 70, 4, 8
        xc = torch.randn(b, t, h, p)
        dt = torch.rand(b, t, h) * 0.1 + 0.01
        A = -torch.rand(h)
        Cc = torch.randn(b, t, h)
        D = torch.ones(h)
        state0 = torch.randn(b, h, p) * 0.1
        xc0, dt0, cc0, st0 = xc.clone(), dt.clone(), Cc.clone(), state0.clone()
        with torch.no_grad():
            y_fast, st_fast = chunked_mamba2_scan(
                xc, dt, A, Cc, D, chunk_size=16, state=state0
            )
            y_fast2, st_fast2 = chunked_mamba2_scan(
                xc, dt, A, Cc, D, chunk_size=16
            )
        with torch.enable_grad():
            y_ref, st_ref = chunked_mamba2_scan(
                xc.clone(), dt.clone(), A, Cc.clone(), D, chunk_size=16, state=state0.clone()
            )
        self.assertLess((y_fast - y_ref).abs().max().item(), 1e-5)
        self.assertLess((st_fast - st_ref).abs().max().item(), 1e-5)
        self.assertEqual(y_fast.shape, y_ref.shape)
        self.assertEqual(y_fast2.shape, (b, t, h, p))
        # 推理原地分支不能改动调用方输入和初始状态。
        for got, ref in ((xc, xc0), (dt, dt0), (Cc, cc0), (state0, st0)):
            self.assertTrue(torch.equal(got, ref))
        self.assertTrue(st_fast.is_contiguous())
        self.assertLessEqual(
            st_fast.untyped_storage().nbytes(), st_fast.numel() * st_fast.element_size()
        )

    def test_r13_depthwise_conv_tail_chunked_matches_full(self):
        torch.manual_seed(0)
        b, t, d = 2, 23, 6
        x_full = torch.randn(b, t, d)
        for ksz, bias in ((4, True), (3, False), (1, True)):
            conv = torch.nn.Conv1d(d, d, ksz, groups=d, padding=ksz - 1, bias=bias)
            # 整段因果卷积参考：左侧补 k-1 个零，再取前 t 个位置。
            ref = F.silu(F.conv1d(
                x_full.transpose(1, 2), conv.weight, conv.bias,
                padding=ksz - 1, groups=d,
            )[:, :, :t]).transpose(1, 2)
            # 分成多种长度（含 t=1 与 tail 不足 k-1 的块），连续推进 tail 状态。
            parts, pos = [], 0
            for length in (2, 1, 5, 3, 7, 5):
                if pos >= t:
                    break
                end = min(t, pos + length)
                parts.append((pos, end))
                pos = end
            if pos < t:
                parts.append((pos, t))
            past = {}
            outs = []
            with torch.no_grad():
                for start, end in parts:
                    outs.append(_depthwise_causal_conv(conv, x_full[:, start:end], past))
            got = torch.cat(outs, dim=1)
            self.assertLess((got - ref).abs().max().item(), 1e-5)
            ktail = min(ksz - 1, t)
            if ktail > 0:
                self.assertTrue(
                    torch.allclose(past["conv_tail"], x_full[:, -ktail:].transpose(1, 2))
                )
            else:
                self.assertEqual(past["conv_tail"].shape[-1], 0)

    def test_r13_mla_input_norm_chunked_matches_full(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.sliding_window = 8
        cfg.index_topk = 16
        cfg.attention_sink = True
        cfg.qk_norm_per_head = True
        attn = MLAttention(cfg, 0, None, use_indexer=False, window=8, use_rope=False).eval()
        norm = RMSNorm(cfg.hidden_size).eval()
        x = torch.randn(2, 37, cfg.hidden_size)
        x0 = x.clone()
        old_chunk = attn._INFER_CHUNK_TOKENS
        try:
            with torch.no_grad():
                attn._INFER_CHUNK_TOKENS = 10
                y_chunk = attn(x, None, None, input_norm=norm)
                attn._INFER_CHUNK_TOKENS = 10 ** 9
                y_full = attn(norm(x), None, None)
        finally:
            attn._INFER_CHUNK_TOKENS = old_chunk
        self.assertTrue(torch.equal(x, x0))
        self.assertLess((y_chunk - y_full).abs().max().item(), 1e-5)

    def test_r13_fusion_block_chunked_norm_and_attn_output_reuse(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        cfg.num_hidden_layers = 1
        cfg.attn_types = ["mla"]
        cfg.moe_layers = [False]
        cfg.first_k_dense_replace = 1
        cfg.sliding_window = 8
        cfg.index_topk = 16
        cfg.attention_sink = True
        cfg.qk_norm_per_head = True
        cfg.index_reuse_enabled = False
        cfg.qsa_block_topk = 0
        cfg.engram_layer_ids = []
        cfg.mtp_num_layers = 0
        block = FusionBlock(cfg, 0, None).eval()
        x = torch.randn(2, 37, cfg.hidden_size)
        x0 = x.clone()
        rot = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings,
                              cfg.rope_theta, cfg.yarn_factor)
        cos, sin = rot(torch.arange(37).unsqueeze(0).expand(2, -1))
        seen_norm1_tokens = []
        hook = block.norm1.register_forward_pre_hook(
            lambda _m, inp: seen_norm1_tokens.append(int(inp[0].shape[1]))
        )
        old_chunk = MLAttention._INFER_CHUNK_TOKENS
        try:
            with torch.no_grad():
                MLAttention._INFER_CHUNK_TOKENS = 10
                fast = block(x, cos=cos, sin=sin)
        finally:
            hook.remove()
            MLAttention._INFER_CHUNK_TOKENS = old_chunk
        self.assertTrue(torch.equal(x, x0))
        # 分块推理时 norm1 不得先对整段 [B,T,H] 求值。
        self.assertTrue(seen_norm1_tokens)
        self.assertLess(max(seen_norm1_tokens), 37)
        with torch.no_grad():
            ref_attn = block.attn(block.norm1(x), cos=cos, sin=sin)
            ref_x = x + ref_attn
            ref = block.moe.add_into_residual(ref_x, block.norm2)
        self.assertLess((fast - ref).abs().max().item(), 1e-5)

        # 直接验证 FusionBlock 复用注意力输出张量作为第一段残差缓冲。
        dummy = torch.randn_like(x)
        expected_res = dummy + x
        expected = expected_res + block.moe(block.norm2(expected_res))
        class _DummyAttn(torch.nn.Module):
            def forward(self, *a, **kw):
                return dummy

        block.attn = _DummyAttn()
        with torch.no_grad():
            ret = block(x.clone())
        self.assertIs(ret, dummy)
        self.assertLess((ret - expected).abs().max().item(), 1e-5)



    def test_r14_moe_chunked_add_into_residual_matches_reference(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        moe = MoE(cfg).eval()
        norm = RMSNorm(cfg.hidden_size).eval()
        x = torch.randn(2, 29, cfg.hidden_size)
        x0 = x.clone()
        old_chunk = MoE._INFER_CHUNK_TOKENS
        try:
            with torch.no_grad():
                MoE._INFER_CHUNK_TOKENS = 7
                got = x.clone()
                ptr = got.data_ptr()
                ret = moe.add_into_residual(got, norm)
                MoE._INFER_CHUNK_TOKENS = 10 ** 9
                got_full = x.clone()
                moe.add_into_residual(got_full, norm)
        finally:
            MoE._INFER_CHUNK_TOKENS = old_chunk
        self.assertIs(ret, got)
        self.assertEqual(got.data_ptr(), ptr)
        self.assertLess((got - got_full).abs().max().item(), 1e-5)
        self.assertTrue(torch.equal(x, x0))
        with torch.enable_grad():
            ref = x0 + moe(norm(x0))
        self.assertLess((got - ref).abs().max().item(), 1e-5)

    def test_r14_delta_chunk_inplace_inference_matches_grad_and_inputs(self):
        torch.manual_seed(0)
        b, h, t, dk, dv = 2, 3, 37, 8, 8
        q = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        k = F.normalize(torch.randn(b, h, t, dk), dim=-1)
        v = torch.randn(b, h, t, dv)
        beta = torch.sigmoid(torch.randn(b, h, t))
        alpha = torch.sigmoid(torch.randn(b, h, t))
        state0 = torch.randn(b, h, dk, dv) * 0.1
        clones = [q.clone(), k.clone(), v.clone(), beta.clone(), alpha.clone(), state0.clone()]
        with torch.no_grad():
            y_fast, st_fast = chunked_gated_delta_rule(
                q, k, v, beta, alpha, state=state0, chunk_size=7, out_layout="bthd"
            )
        with torch.enable_grad():
            y_ref, st_ref = chunked_gated_delta_rule(
                q.clone(), k.clone(), v.clone(), beta.clone(), alpha.clone(),
                state=state0.clone(), chunk_size=7, out_layout="bthd",
            )
        self.assertLess((y_fast - y_ref).abs().max().item(), 1e-5)
        self.assertLess((st_fast - st_ref).abs().max().item(), 1e-5)
        for got, ref in zip((q, k, v, beta, alpha, state0), clones):
            self.assertTrue(torch.equal(got, ref))




if __name__ == "__main__":
    unittest.main(verbosity=2)

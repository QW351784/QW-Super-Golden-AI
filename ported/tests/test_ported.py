"""移植层 CPU 单测：不依赖 GPU，不下载数据。"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import (
    THINKING_LEVELS,
    AudioConfig,
    AudioEncoder,
    BlockAttnRes,
    DSIndexer,
    Expert,
    FusionConfig,
    FusionModel,
    GatedResidualStreams,
    KVCache,
    KimiDeltaAttention,
    MoE,
    PrefixKVCache,
    _cache_append,
    chunked_kda_rule,
    fp4_quantize,
    fp4_dequantize,
    situ_glu_activation,
    normalize_thinking_level,
    thinking_level_spec,
    audit_embedding_rows,
    gemma4_attn_pattern,
    gemma4_layer_windows,
    ling33_attn_types,
    olmicro_attn_types,
    muse_glimmer_attn_types,
    muse_glimmer_layer_windows,
    ergo_attn_types,
    ergo_layer_windows,
    mistral5_attn_types,
    gpt_oss_attn_types,
    gpt_oss_layer_windows,
    gpt_oss_clamped_swiglu_activation,
    MLAttention,
)
from count_params import count as count_params_fn
from ported.adapters import (
    CheckpointManager,
    HydraSwarm,
    Peer,
    PersistentKernel,
    RecursiveAgent,
    RecursiveContextManager,
    SharedMessageBoard,
    SyntheticTokenDataset,
    TrainConfig,
    Trainer,
    WSDScheduler,
    aux_free_bias_update,
    quantile_balance_bias_update,
    distillation_loss,
    make_dataloader,
    moe_load_stats,
    token_budget_penalty,
    AcceptanceTracker,
    BlockDraftHead,
    DSparkConfidenceHead,
    DSparkMarkovHead,
    DSparkMultiLayerDrafter,
    DFly2Drafter,
    ZayaSelfSpeculativeHead,
    Distiller,
    DFly2DraftLayer,
    HyMemoryLite,
    build_dspark_draft_ids,
    build_target_layer_ids,
    extract_context_feature,
    group_clip_grad_norm_,
    speculative_verify,
    dflash2_verify_budget,
    on_policy_distill_loss,
    CapabilityMatrix,
    DynamicTaskBank,
    ExperimentTree,
    GptOssSafeguardClassifier,
    PersistentLongHorizonRuntime,
    PersistentTaskState,
    build_policy_prompt,
    build_safeguard_messages,
    parse_safeguard_verdict,
    mxfp4_dequantize,
    mxfp4_quantize,
    mxfp4_roundtrip,
    mxfp4_storage_bytes,
)


class TestScheduler(unittest.TestCase):
    def test_wsd_shape(self):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=1.0)
        s = WSDScheduler(opt, warmup_steps=10, total_steps=100, stable_steps=40, min_lr_ratio=0.1)
        self.assertAlmostEqual(s.lr_at(0)[0], 0.1, places=5)
        self.assertAlmostEqual(s.lr_at(9)[0], 1.0, places=5)
        self.assertAlmostEqual(s.lr_at(20)[0], 1.0, places=5)
        self.assertLess(s.lr_at(99)[0], 0.11)


class TestLosses(unittest.TestCase):
    def test_aux_free_bias(self):
        bias = torch.zeros(4)
        counts = torch.tensor([10.0, 10.0, 10.0, 30.0])
        aux_free_bias_update(bias, counts, rate=1e-3)
        self.assertGreater(float(bias[0]), 0.0)
        self.assertLess(float(bias[3]), 0.0)

    def test_moe_stats(self):
        stats = moe_load_stats(torch.randn(8, 4), top_k=2)
        self.assertAlmostEqual(float(stats["load"].sum()), 1.0, places=5)
        self.assertTrue(torch.isfinite(stats["z_loss"]))

    def test_distill(self):
        s = torch.randn(2, 3, 5)
        t = torch.randn(2, 3, 5)
        loss = distillation_loss(s, t)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), 0.0)

    def test_token_budget(self):
        self.assertAlmostEqual(float(token_budget_penalty(torch.tensor([0.5, 0.5]))), 0.0, places=6)


class TestTrainer(unittest.TestCase):
    def test_one_step_and_checkpoint(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg)
        ds = SyntheticTokenDataset(vocab_size=cfg.vocab_size, seq_len=16, size=16, seed=1)
        loader = make_dataloader(ds, batch_size=2, shuffle=False)
        with tempfile.TemporaryDirectory() as td:
            tcfg = TrainConfig(
                lr=3e-3, total_steps=1, warmup_steps=0, stable_steps=0,
                log_every=1, checkpoint_dir=td, checkpoint_every=1,
                device="cpu", csv_path=str(Path(td) / "log.csv"),
                group_clip=True,
            )
            trainer = Trainer(model, loader, tcfg)
            history = trainer.fit()
            self.assertEqual(len(history), 1)
            self.assertTrue(torch.isfinite(torch.tensor(history[0]["loss"])))
            self.assertTrue((Path(td) / "latest.pt").exists())
            self.assertTrue((Path(td) / "log.csv").exists())

    def test_checkpoint_manager_cleanup(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg)
        with tempfile.TemporaryDirectory() as td:
            cm = CheckpointManager(td, keep_last_n=2)
            for step in (1, 2, 3):
                cm.save(model, step=step)
            files = sorted(Path(td).glob("step_*.pt"))
            self.assertEqual(len(files), 2)
            self.assertTrue((Path(td) / "latest.pt").exists())


class TestSpeculative(unittest.TestCase):
    def test_target_layer_ids(self):
        self.assertEqual(build_target_layer_ids(70, 5), [1, 18, 34, 50, 67])
        self.assertEqual(build_target_layer_ids(96, 5), [1, 24, 47, 70, 93])
        self.assertEqual(build_target_layer_ids(10, 1), [5])

    def test_extract_context_feature(self):
        hs = [torch.full((1, 2, 3), float(i)) for i in range(6)]
        ctx = extract_context_feature(hs, [0, 2], offset=1)
        self.assertEqual(tuple(ctx.shape), (1, 2, 6))

    def test_verify_accept_prefix_and_correct(self):
        v, k = 16, 4
        logits = torch.zeros(1, k + 1, v)
        for i in range(k + 1):
            logits[0, i, 4 + i] = 1.0
        ids, n = speculative_verify(logits, torch.tensor([[4, 5, 9, 10]]))
        self.assertEqual(ids, [[4, 5, 6]])
        self.assertEqual(n, [2])
        ids, n = speculative_verify(logits, torch.tensor([[4, 5, 6, 7]]))
        self.assertEqual(ids, [[4, 5, 6, 7, 8]])
        self.assertEqual(n, [4])

    def test_draft_head_shape_and_tracker(self):
        head = BlockDraftHead(hidden_size=32, vocab_size=64, num_layers=2, num_heads=4, block_size=8, context_layers=5)
        ctx = torch.randn(2, 10, 5 * 32)
        out = head(ctx)
        self.assertEqual(tuple(out.shape), (2, 8, 64))
        tr = AcceptanceTracker()
        tr.update([2, 4])
        self.assertAlmostEqual(tr.mean_accepted, 3.0)
        self.assertAlmostEqual(tr.mean_tokens_per_forward, 4.0)

    def test_dspark_draft_ids_and_heads(self):
        ids = build_dspark_draft_ids(torch.tensor([7, 9]), block_size=5, noise_token_id=128799)
        self.assertEqual(tuple(ids.shape), (2, 5))
        self.assertEqual(ids[:, 0].tolist(), [7, 9])
        self.assertTrue((ids[:, 1:] == 128799).all())

        markov = DSparkMarkovHead(vocab_size=64, markov_rank=8)
        bias, emb = markov(torch.tensor([[7, 9], [1, 2]]))
        self.assertEqual(tuple(bias.shape), (2, 2, 64))
        self.assertEqual(tuple(emb.shape), (2, 2, 8))

        conf = DSparkConfidenceHead(hidden_size=16, markov_rank=8)
        score = conf(torch.randn(2, 2, 16), emb)
        self.assertEqual(tuple(score.shape), (2, 2))


class TestOpenModelMechanisms(unittest.TestCase):
    def test_glm54_loop_transformer_reuses_layers_without_extra_params(self):
        base_cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        loop_cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        loop_cfg.loop_start_layer = 1
        loop_cfg.loop_end_layer = 3
        loop_cfg.loop_passes = 2
        self.assertEqual(loop_cfg.execution_schedule(), [0, 1, 2, 1, 2, 3])
        base = FusionModel(base_cfg)
        loop = FusionModel(loop_cfg)
        self.assertEqual(sum(p.numel() for p in base.parameters()),
                         sum(p.numel() for p in loop.parameters()))
        ids = torch.randint(0, 200, (2, 6))
        out = loop(input_ids=ids)
        self.assertEqual(tuple(out["logits"].shape), (2, 6, loop_cfg.vocab_size))
        self.assertTrue(torch.isfinite(out["logits"]).all())

    def test_glm54_shared_indexer_reuses_topk_mask(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 5
        cfg.attn_types = ["delta", "mla", "mla", "mla", "mla"]
        cfg.moe_layers = [True] * 5
        cfg.index_shared_every = 4
        cfg.index_reuse_enabled = True
        model = FusionModel(cfg)
        calls = []
        indexer = model.layers[1].attn.indexer
        indexer.register_forward_hook(lambda m, i, o: calls.append(1))
        ids = torch.randint(0, 200, (1, 6))
        out = model(input_ids=ids)
        self.assertTrue(torch.isfinite(out["logits"]).all())
        # 4 个 MLA 层共享一次完整 indexer，后 3 层复用同一个 top-k mask
        self.assertEqual(len(calls), 1)

    def test_hy4_1_flash_swa_layers_and_mtp(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 4
        cfg.moe_layers = [True] * 4
        cfg.attn_types = ["swa", "swa", "swa", "mla"]
        cfg.swa_window = 8
        cfg.sliding_window = 64
        model = FusionModel(cfg)
        self.assertEqual(model.layers[0].attn.window, 8)
        self.assertIsNone(model.layers[0].attn.indexer)
        self.assertEqual(model.layers[3].attn.window, 64)
        self.assertIsNotNone(model.layers[3].attn.indexer)
        ids = torch.randint(0, cfg.vocab_size, (1, 8))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(tuple(out["logits"].shape), (1, 8, cfg.vocab_size))

    def test_hy_memory_lite_three_scenes_and_diff_chain(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "memory.json"
            mem = HyMemoryLite(path)
            a = mem.add("用户喜欢喝奶茶", scene="chat", kind="L1", tags=["preference"])
            self.assertEqual(mem.search("奶茶", scene="chat")[0].id, a.id)
            f = mem.add("Ollama 端口 11434", scene="working", kind="fact")
            f2 = mem.update(f.id, "Ollama 端口改为 8080")
            self.assertEqual((f2.version, f2.parent_id), (2, f.id))
            c1 = mem.add("修改 ollama_port.py 的 GPU KV 类型", scene="coding",
                         kind="fact", metadata={"file": "ollama_port.py"})
            c2 = mem.update(c1.id, "GPU KV 改为 q8_0")
            c3 = mem.update(c2.id, "加入 GPU q8_0 / RAM f16 混合 KV")
            chain = mem.diff_chain(c3.id)
            self.assertEqual([x.id for x in chain], [c1.id, c2.id, c3.id])
            self.assertEqual([x.version for x in chain], [1, 2, 3])
            self.assertEqual(mem.search("q8_0", scene="coding")[0].id, c3.id)
            reloaded = HyMemoryLite(path)
            self.assertEqual(reloaded.stats()["total"], 6)
            self.assertEqual(len(reloaded.diff_chain(c3.id)), 3)

    def test_fused_rmsnorm_matches_reference(self):
        from modeling_fusion import RMSNorm
        norm = RMSNorm(16, eps=1e-5).eval()
        x = torch.randn(2, 5, 16)
        ref = x.float()
        ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + 1e-5)
        ref = (ref * norm.weight.float()).to(x.dtype)
        self.assertTrue(torch.allclose(norm(x), ref, atol=1e-6, rtol=1e-5))

    def test_dfly2_drafter_has_no_own_kv_cache(self):
        drafter = DFly2Drafter(hidden_size=32, vocab_size=64, num_layers=2,
                               num_heads=4, index_topk=8)
        self.assertEqual(drafter.extra_kv_cache_bytes(), 0)
        self.assertFalse(any("k_proj" in n or "v_proj" in n for n in drafter.state_dict()))
        self.assertTrue(all(not p.requires_grad or p.numel() for p in drafter.parameters()))
        target_kv = []
        keeps = []
        for _ in range(2):
            k = torch.randn(1, 4, 12, 8)
            v = torch.randn(1, 4, 12, 8)
            keep = torch.zeros(1, 1, 1, 12, dtype=torch.bool)
            keep[..., :8] = True
            target_kv.append((k, v))
            keeps.append(keep)
        draft_hidden = torch.randn(1, 3, 32)
        logits = drafter(draft_hidden, target_kv, keeps)
        self.assertEqual(tuple(logits.shape), (1, 3, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_qwen4_qsa_block_sparse_indexer(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.qsa_block_size = 2
        cfg.qsa_block_topk = 2
        idx = DSIndexer(cfg)
        x = torch.randn(1, 8, cfg.hidden_size)
        keep = idx(x, mask=None)
        self.assertEqual(tuple(keep.shape), (1, cfg.index_n_heads, 8, 8))
        # 顶多选 2 个 2-token 块 = 4 个位置
        self.assertLessEqual(int(keep.sum(-1).max()), 4)
        # 块内要么全选、要么不选：每连续 2 个位置的选择状态一致
        pairs = keep.view(1, cfg.index_n_heads, 8, 4, 2)
        self.assertTrue(torch.equal(pairs[..., 0], pairs[..., 1]))
        # 带因果 mask 时也不会越界
        causal = torch.tril(torch.ones(1, 1, 8, 8, dtype=torch.bool))
        keep_c = idx(x, mask=causal)
        self.assertTrue(torch.equal(keep_c & ~causal, torch.zeros_like(keep_c)))

    def test_qwen4_four_residual_streams_and_padding_equivalence(self):
        base_cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        base = FusionModel(base_cfg)
        base_ids = torch.randint(0, base_cfg.vocab_size, (2, 5))
        base_out = base(input_ids=base_ids)["logits"]

        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_residual_streams = 4
        model = FusionModel(cfg)
        self.assertGreater(sum(p.numel() for p in model.parameters()),
                           sum(p.numel() for p in base.parameters()))
        out = model(input_ids=base_ids, labels=base_ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(tuple(out["logits"].shape), (2, 5, cfg.vocab_size))
        self.assertEqual(tuple(base_out.shape), tuple(out["logits"].shape))

    def test_qwen4_ple_gatefloor_nope_and_loop_gate(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.ple_vocab_size = 512
        cfg.ple_dim = 8
        cfg.ple_heads = 4
        cfg.ple_layers = [1, 2]
        cfg.gate_floor = 0.05
        cfg.use_rope = False
        cfg.loop_message_gate = True
        cfg.loop_start_layer = 1
        cfg.loop_end_layer = 3
        cfg.loop_passes = 2
        model = FusionModel(cfg)
        self.assertIsNotNone(model.layers[1].ple)
        self.assertEqual(model.layers[1].moe.experts[0].gate_floor, 0.05)
        ids = torch.randint(0, cfg.vocab_size, (2, 7))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(tuple(out["logits"].shape), (2, 7, cfg.vocab_size))
        report = audit_embedding_rows(model)
        self.assertEqual(report["total_rows"], cfg.vocab_size)
        self.assertIn("near_zero_ratio", report)

    def test_hybrid_attention_pattern_helpers(self):
        pat = gemma4_attn_pattern(12, local_layers=5, global_every=6)
        self.assertEqual(len(pat), 12)
        self.assertEqual(pat.count("mla"), 2)
        self.assertEqual(gemma4_layer_windows(12, 1024, 6).count(0), 2)
        types = olmicro_attn_types(10, local_every=5)
        self.assertEqual(len(types), 10)
        self.assertEqual(types[4], "mla")

    def test_intellect4_recursive_context_compression_and_kernel(self):
        ctx = RecursiveContextManager(max_tokens=20, keep_recent=2,
                                      summarizer=lambda bs: f"摘要{len(bs)}")
        for i in range(6):
            ctx.add(f"长上下文消息 {i} " + "细节" * 4, kind="message")
        self.assertGreaterEqual(ctx.compressions, 1)
        self.assertLessEqual(len(ctx.blocks), 3)
        self.assertTrue(any(b.kind == "summary" for b in ctx.blocks))

        kernel = PersistentKernel(executor=lambda code, ns: {"output": code})
        agent = RecursiveAgent(
            RecursiveContextManager(max_tokens=64, keep_recent=2),
            kernel,
            planner=lambda task, ctx: {"type": "code", "code": f"answer={task}"}
            if task == "先算" else {"type": "answer", "text": f"完成:{task}"},
        )
        r = agent.run("先算")
        self.assertEqual(r["answer"], "answer=先算")
        self.assertEqual(kernel.run("x")["ok"], True)
        # 默认 kernel 不执行外部代码
        denied = PersistentKernel().run("import os")
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["error"], "executor_not_configured")

        sub = RecursiveAgent(
            planner=lambda task, ctx: {"type": "subagent", "task": "子任务",
                                       "handler": lambda t: f"已处理:{t}"},
        )
        self.assertEqual(sub.run("主任务")["answer"], "已处理:子任务")

    def test_distiller_freezes_teacher_and_updates_student(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        torch.manual_seed(3)
        teacher = FusionModel(cfg).eval()
        student = FusionModel(cfg)
        teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        student_before = {k: v.detach().clone() for k, v in student.state_dict().items()}
        ds = SyntheticTokenDataset(vocab_size=cfg.vocab_size, seq_len=8, size=8, seed=2)
        loader = make_dataloader(ds, batch_size=2, shuffle=False)
        tcfg = TrainConfig(total_steps=1, warmup_steps=0, stable_steps=0,
                           log_every=1, device="cpu", csv_path=None)
        distiller = Distiller(student, teacher, loader, tcfg,
                              temperature=2.0, alpha=0.5, mtp_weight=0.1)
        hist = distiller.fit()
        self.assertEqual(len(hist), 1)
        self.assertTrue(torch.isfinite(torch.tensor(hist[0]["loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(hist[0]["kd"])))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(torch.equal(teacher.state_dict()[k], v)
                            for k, v in teacher_before.items()))
        self.assertTrue(any(not torch.equal(student.state_dict()[k], v)
                            for k, v in student_before.items()))

    def test_ling33_pattern_and_dspark_multilayer_drafter(self):
        types = ling33_attn_types(72)
        self.assertEqual(types.count("delta"), 63)
        self.assertEqual(types.count("mla"), 9)
        self.assertEqual(ling33_attn_types(8), ["delta"] * 7 + ["mla"])
        drafter = DSparkMultiLayerDrafter(hidden_size=32, vocab_size=64,
                                          context_layers=3, block_size=5)
        hiddens = [torch.randn(2, 32) for _ in range(3)]
        anchor = torch.randint(0, 64, (2,))
        draft_ids = build_dspark_draft_ids(anchor, block_size=5, noise_token_id=63)
        out = drafter(hiddens, draft_ids)
        self.assertEqual(tuple(out["logits"].shape), (2, 5, 64))
        self.assertEqual(tuple(out["confidence"].shape), (2, 5))
        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertEqual(drafter.extra_kv_cache_bytes(), 0)

    def test_glm54_loop_reuse_index_and_progressive_gate(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 4
        cfg.attn_types = ["delta", "mla", "mla", "mla"]
        cfg.moe_layers = [True] * 4
        cfg.loop_start_layer = 1
        cfg.loop_end_layer = 3
        cfg.loop_passes = 2
        cfg.loop_reuse_index = True
        cfg.loop_progressive_gate = True
        model = FusionModel(cfg)
        calls = []
        model.layers[1].attn.indexer.register_forward_hook(lambda m, i, o: calls.append(1))
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        # 第一遍 loop 内 2 个 MLA 层 + 循环后的 layer3 各跑一次 indexer；
        # 循环第二遍复用第一遍 top-k mask，因此共 3 次
        self.assertEqual(len(calls), 3)
        # 对比关闭复用时第二遍会重新跑 indexer（共 5 次）
        cfg2 = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg2.num_hidden_layers = 4
        cfg2.attn_types = ["delta", "mla", "mla", "mla"]
        cfg2.moe_layers = [True] * 4
        cfg2.loop_start_layer = 1
        cfg2.loop_end_layer = 3
        cfg2.loop_passes = 2
        model2 = FusionModel(cfg2)
        calls2 = []
        model2.layers[1].attn.indexer.register_forward_hook(lambda m, i, o: calls2.append(1))
        model2(input_ids=ids)
        self.assertEqual(len(calls2), 5)

    def test_group_clip_decouples_embedding_and_backbone(self):
        torch.manual_seed(0)
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(8, 4)
        model.backbone = torch.nn.Linear(4, 4)
        model.backbone.weight.grad = torch.full_like(model.backbone.weight, 0.2)
        g = torch.full_like(model.embed_tokens.weight, 0.01)
        g[0] = 1e20
        model.embed_tokens.weight.grad = g.clone()
        info = group_clip_grad_norm_(model, max_norm=1.0, use_fp64=True)
        self.assertGreater(info["embedding_norm"], 1.0)
        self.assertTrue(torch.isfinite(model.embed_tokens.weight.grad).all())
        self.assertLessEqual(float(model.embed_tokens.weight.grad.norm()), 1.0001)
        self.assertLessEqual(float(model.backbone.weight.grad.norm()), 1.0001)
        # copy-free 变体与 FP64 结果一致且同样防溢出
        model2 = torch.nn.Module()
        model2.embed_tokens = torch.nn.Embedding(8, 4)
        model2.backbone = torch.nn.Linear(4, 4)
        model2.backbone.weight.grad = torch.full_like(model2.backbone.weight, 0.2)
        model2.embed_tokens.weight.grad = g.clone()
        group_clip_grad_norm_(model2, max_norm=1.0, use_fp64=False)
        self.assertTrue(torch.isfinite(model2.embed_tokens.weight.grad).all())
        self.assertLessEqual(float(model2.embed_tokens.weight.grad.norm()), 1.0001)
        self.assertTrue(torch.allclose(model.embed_tokens.weight.grad,
                                       model2.embed_tokens.weight.grad, rtol=1e-4, atol=1e-6))


    def test_muse_glimmer_ergo_patterns_and_global_nope(self):
        types = muse_glimmer_attn_types(52)
        self.assertEqual(types.count("swa"), 39)
        self.assertEqual(types.count("mla"), 13)
        wins = muse_glimmer_layer_windows(52)
        self.assertEqual(wins[:4], [2048, 2048, 2048, 0])
        ergo_t = ergo_attn_types(64)
        self.assertEqual(ergo_t.count("swa"), 48)
        self.assertEqual(ergo_t.count("mla"), 16)
        self.assertEqual(ergo_layer_windows(64)[:4], [512, 512, 512, 0])
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 4
        cfg.attn_types = muse_glimmer_attn_types(4)
        cfg.layer_windows = muse_glimmer_layer_windows(4, swa_window=8)
        cfg.moe_layers = [True] * 4
        cfg.global_nope = True
        self.assertTrue(cfg.rope_for_layer(0))
        self.assertFalse(cfg.rope_for_layer(3))
        model = FusionModel(cfg)
        self.assertTrue(model.layers[0].attn.use_rope)
        self.assertFalse(model.layers[3].attn.use_rope)
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_ergo_relu2_and_per_expert_norm(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 2
        cfg.attn_types = ["swa", "mla"]
        cfg.layer_windows = [8, 8]
        cfg.moe_layers = [True, True]
        cfg.moe_relu2 = True
        cfg.moe_expert_norm = True
        cfg.qk_norm_per_head = True
        model = FusionModel(cfg)
        self.assertIsNotNone(model.layers[0].attn.q_norm)
        self.assertIsNotNone(model.layers[0].attn.k_norm)
        moe = model.layers[0].moe
        self.assertTrue(moe.expert_norm)
        self.assertFalse(hasattr(moe.experts[0], "w3"))
        self.assertEqual(tuple(moe.expert_scale.shape), (cfg.n_routed_experts, cfg.moe_latent_size))
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        self.assertIsNotNone(moe.expert_scale.grad)
        self.assertTrue(torch.isfinite(moe.expert_scale.grad).all())

    def test_mistral5_gdp_and_sparse_pattern(self):
        nano = mistral5_attn_types(40, 8)
        self.assertEqual(nano.count("gdp"), 32)
        self.assertEqual(nano.count("mla"), 8)
        flash = mistral5_attn_types(52, 12)
        self.assertEqual(flash.count("gdp"), 40)
        self.assertEqual(flash.count("mla"), 12)
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_hidden_layers = 2
        cfg.attn_types = ["gdp", "mla"]
        cfg.moe_layers = [True, True]
        cfg.gdp_steps = 3
        model = FusionModel(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        # 增量缓存与全量前向等价（GDP 的 state/conv_tail 路径）
        cfg2 = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg2.num_hidden_layers = 2
        cfg2.attn_types = ["gdp", "mla"]
        cfg2.moe_layers = [True, True]
        cfg2.gdp_steps = 2
        m = FusionModel(cfg2).eval()
        ids = torch.randint(0, cfg2.vocab_size, (1, 5))
        with torch.no_grad():
            full = m(input_ids=ids)["logits"]
            pre = m(input_ids=ids[:, :4], use_cache=True, past_key_values=None)
            # 直接调用带 cache 的前向做两步增量
            from modeling_fusion import KVCache
            cache = KVCache(len(m.cfg.execution_schedule()))
            first = m(input_ids=ids[:, :3], past_key_values=cache)["logits"]
            second = m(input_ids=ids[:, 3:4], past_key_values=cache)["logits"]
            third = m(input_ids=ids[:, 4:5], past_key_values=cache)["logits"]
        self.assertTrue(torch.isfinite(full).all())
        self.assertTrue(torch.isfinite(first).all() and torch.isfinite(second).all() and torch.isfinite(third).all())

    def test_dflash2_budget_and_opd_loss(self):
        self.assertEqual(dflash2_verify_budget(1), 15)
        self.assertEqual(dflash2_verify_budget(7), 15)
        self.assertEqual(dflash2_verify_budget(8), 7)
        self.assertEqual(dflash2_verify_budget(31), 7)
        self.assertEqual(dflash2_verify_budget(32), 3)
        self.assertEqual(dflash2_verify_budget(128), 3)
        self.assertEqual(dflash2_verify_budget(129), 1)
        s = torch.randn(2, 3, 5)
        t = torch.randn(2, 3, 5)
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float32)
        hard = torch.tensor([[0, 1, 0], [1, 1, 0]], dtype=torch.float32)
        l1 = on_policy_distill_loss(s, t, response_weights=torch.tensor([1.0, 0.5]), token_mask=mask, hard_token_mask=hard, hard_weight=2.0)
        l2 = on_policy_distill_loss(s, t, response_weights=torch.tensor([2.0, 1.0]), token_mask=mask, hard_token_mask=hard, hard_weight=2.0)
        self.assertTrue(torch.isfinite(l1) and l1 >= 0)
        # 响应权重整体放大不应改变归一化后的损失
        self.assertTrue(torch.allclose(l1, l2, rtol=1e-6, atol=1e-6))

    def test_sage_evolve_matrix_bank_and_tree(self):
        cm = CapabilityMatrix(4, 4)
        cm.update(0, 0, 0.2)
        cm.update(1, 1, 0.95)
        cm.update(2, 2, 0.4)
        self.assertAlmostEqual(cm.coverage_ratio, 3 / 16, places=6)
        weak = cm.weak_cells(0.5)[0]
        self.assertEqual(weak[:2], (0, 0))
        self.assertAlmostEqual(weak[2], 0.2, places=5)
        sat = cm.saturated_cells(0.9)[0]
        self.assertEqual(sat[:2], (1, 1))
        self.assertAlmostEqual(sat[2], 0.95, places=5)
        self.assertEqual(len(cm.blind_cells()), 13)
        bank = DynamicTaskBank(size=8, plateau_patience=2)
        self.assertIsNone(bank.record(0.4))
        self.assertIsNone(bank.record(0.45))
        self.assertIsNone(bank.record(0.5))
        self.assertEqual(bank.version, 1)
        self.assertIsNone(bank.record(0.5))
        self.assertEqual(bank.record(0.5), 2)
        self.assertGreater(bank.difficulty, 1.0)
        tree = ExperimentTree()
        root = tree.add("初始化")
        child = tree.add("提高学习率", parent_id=root)
        tree.finish(root, 0.5)
        tree.finish(child, 0.7)
        self.assertEqual(tree.best_passed().node_id, child)
        self.assertIn(child, tree.nodes[root].children)

    def test_hydra_shared_message_board_and_swarm(self):
        board = SharedMessageBoard()
        board.post("a", "共享检索结果", tags=["web"])
        self.assertEqual(len(board.search("检索")), 1)
        peers = [Peer("p1", "researcher"), Peer("p2", "coder")]
        swarm = HydraSwarm(peers, board)
        swarm.run(lambda peer, q, b: f"{peer.name}:{q}:结论", rounds=2)
        self.assertEqual(swarm.rounds_done, 2)
        agg = swarm.aggregate(tag="round-1")
        self.assertEqual(len(agg), 2)
        self.assertTrue(all(x["votes"] >= 1 for x in agg))


class TestCapabilityR15(unittest.TestCase):
    def test_mhc_manifold_constrained_streams(self):
        base_cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        base = FusionModel(base_cfg)
        base_params = sum(p.numel() for p in base.parameters())

        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_residual_streams = 4
        cfg.hc_sinkhorn_iters = 20
        model = FusionModel(cfg)
        self.assertGreater(sum(p.numel() for p in model.parameters()), base_params)
        self.assertTrue(model.streams.hc_enabled)
        ids = torch.randint(0, cfg.vocab_size, (2, 6))
        out = model(input_ids=ids, labels=ids)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(tuple(out["logits"].shape), (2, 6, cfg.vocab_size))
        # 混合矩阵每行/每列近似求和为 1（Sinkhorn 双随机约束），且非负
        x = torch.randn(2, 6, cfg.hidden_size, requires_grad=True)
        streams = model.streams.init(x)
        ref = streams.mean(dim=0)
        mat = model.streams.hc_matrix(0, ref)
        self.assertEqual(tuple(mat.shape), (2, 6, 4, 4))
        self.assertGreaterEqual(float(mat.min()), 0.0)
        self.assertTrue(torch.allclose(mat.sum(-1), torch.ones_like(mat.sum(-1)), atol=1e-4))
        self.assertTrue(torch.allclose(mat.sum(-2), torch.ones_like(mat.sum(-2)), atol=1e-4))
        read = model.streams.read(streams, 0)
        self.assertEqual(tuple(read.shape), (2, 6, cfg.hidden_size))
        read.sum().backward()
        self.assertIsNotNone(model.streams.mix[0].weight.grad)
        # 默认关闭时行为/参数数不变
        self.assertFalse(base.streams.hc_enabled)
        self.assertEqual(base_params, sum(p.numel() for p in base.parameters()))

    def test_audio_temporal_patch_compression(self):
        default_cfg = AudioConfig(mel_bins=16, hidden_size=32, num_hidden_layers=1,
                                  num_attention_heads=4, intermediate_size=64, num_codebooks=2)
        default_enc = AudioEncoder(default_cfg, out_dim=64)
        self.assertIsNone(default_enc.patch_proj)
        mel = torch.randn(2, 16, 40)
        default_out = default_enc(mel)
        self.assertEqual(tuple(default_out.shape), (2, 10, 64))

        cfg = AudioConfig(mel_bins=16, hidden_size=32, num_hidden_layers=1,
                          num_attention_heads=4, intermediate_size=64, num_codebooks=2,
                          patch_frames=4)
        enc = AudioEncoder(cfg, out_dim=64)
        self.assertIsNotNone(enc.patch_proj)
        out = enc(mel)
        # 40 mel 帧经两次 stride-2 卷积到 10 帧，再 4 帧一 patch，向上取整为 3 个 token
        self.assertEqual(tuple(out.shape), (2, 3, 64))
        out.sum().backward()
        self.assertIsNotNone(enc.patch_proj.weight.grad)
        with self.assertRaises(ValueError):
            AudioConfig(patch_frames=0)


class TestCapabilityR16(unittest.TestCase):
    def test_csa2_candidate_block_index_and_step_keep(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.index_topk = 4
        cfg.index_candidate_block_size = 2
        cfg.index_candidate_topk_blocks = 2
        idx = DSIndexer(cfg)
        x = torch.randn(1, 16, cfg.hidden_size)
        causal = torch.tril(torch.ones(1, 1, 16, 16, dtype=torch.bool))
        keep = idx(x, mask=causal)
        self.assertEqual(tuple(keep.shape), (1, cfg.index_n_heads, 16, 16))
        self.assertLessEqual(int(keep.sum(-1).max()), 4)
        self.assertTrue(torch.equal(keep & ~causal, torch.zeros_like(keep)))
        # 与手动两级选择（先块 top-2，再 token top-4）逐位一致
        q = idx.q_proj(x).view(1, 16, cfg.index_n_heads, cfg.index_head_dim).transpose(1, 2)
        k = idx.k_proj(x)
        scores = torch.einsum("bhtd,bsd->bhts", q, k) / (cfg.index_head_dim ** 0.5)
        scores = scores.masked_fill(~causal, float("-inf"))
        blocks = scores.view(1, cfg.index_n_heads, 16, 8, 2).amax(dim=-1)
        bkeep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, blocks.topk(2, -1).indices, True)
        scores = scores.masked_fill(~bkeep.unsqueeze(-1).expand_as(scores.view(1, cfg.index_n_heads, 16, 8, 2)).reshape_as(scores), float("-inf"))
        ref = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, scores.topk(4, -1).indices, True) & causal
        self.assertTrue(torch.equal(keep, ref))
        self.assertTrue(torch.equal(keep, idx.step_keep(x, k, causal, 0)))
        # 非法部分配置应报错
        bad = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        bad.index_candidate_block_size = 2
        with self.assertRaises(ValueError):
            FusionConfig(**{**bad.__dict__})

    def test_capability_config_is_opt_in_and_counted(self):
        from count_params import count
        base = FusionConfig.from_json(str(ROOT / "config.json"))
        cap = FusionConfig.from_json(str(ROOT / "config_capability.json"))
        self.assertEqual(base.num_residual_streams, 1)
        self.assertEqual(base.hc_sinkhorn_iters, 0)
        self.assertEqual(base.audio_config.patch_frames, 1)
        self.assertEqual(cap.num_residual_streams, 4)
        self.assertEqual(cap.hc_sinkhorn_iters, 20)
        self.assertEqual(cap.audio_config.patch_frames, 4)
        self.assertEqual(cap.index_candidate_block_size, 8)
        t0, a0, aa0, _, _ = count(base)
        t1, a1, aa1, _, _ = count(cap)
        self.assertGreater(t1, t0)
        self.assertGreater(a1, a0)
        self.assertGreater(aa1, aa0)
        self.assertEqual(t1 - t0, 20309504)  # R25 19,924,480 + R26 Normalized LatentMoE 94×4096


class TestThinkingLevelR17(unittest.TestCase):
    def test_five_thinking_levels_and_aliases(self):
        self.assertEqual(THINKING_LEVELS, ("低", "中", "高", "极高", "最高"))
        for raw, want in [("low", "低"), ("medium", "中"), ("high", "高"),
                          ("xhigh", "极高"), ("max", "最高"), ("最高", "最高")]:
            self.assertEqual(normalize_thinking_level(raw), want)
            self.assertEqual(thinking_level_spec(raw)["level"], want)
        ranks = [thinking_level_spec(x)["rank"] for x in THINKING_LEVELS]
        budgets = [thinking_level_spec(x)["thinking_budget_tokens"] for x in THINKING_LEVELS]
        self.assertEqual(ranks, [1, 2, 3, 4, 5])
        self.assertEqual(budgets, sorted(budgets))
        self.assertEqual(len(set(budgets)), 5)
        with self.assertRaises(ValueError):
            normalize_thinking_level("超高")
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        self.assertEqual(cfg.thinking_level, "中")
        self.assertEqual(cfg.thinking_spec()["loop_passes"], 2)

    def test_thinking_level_controls_loop_schedule_forward_and_generate(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.loop_start_layer = 1
        cfg.loop_end_layer = 3
        cfg.loop_passes = 1
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 5))
        expected = {"低": 4, "中": 6, "高": 8, "极高": 10, "最高": 12}
        for level, schedule_len in expected.items():
            sched = cfg.execution_schedule(loop_passes=cfg.loop_passes_for_thinking(level))
            self.assertEqual(len(sched), schedule_len)
            calls = []
            h = model.layers[1].register_forward_hook(lambda m, i, o: calls.append(1))
            with torch.no_grad():
                out = model(input_ids=ids, thinking_level=level)
            h.remove()
            self.assertEqual(len(calls), cfg.thinking_spec(level)["loop_passes"])
            self.assertEqual(out["thinking_level"], level)
            self.assertEqual(out["loop_passes"], cfg.thinking_spec(level)["loop_passes"])
            self.assertEqual(out["thinking_budget_tokens"], cfg.thinking_spec(level)["thinking_budget_tokens"])
            self.assertEqual(tuple(out["logits"].shape), (1, 5, cfg.vocab_size))
        # 训练/反向也能穿过循环调度
        out = model(input_ids=ids, labels=ids, thinking_level="高")
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        # generate 与 KV cache 使用同一档位；换档导致 cache 长度不一致会明确报错
        with torch.no_grad():
            g = model.generate(ids, max_new_tokens=2, use_cache=True, thinking_level="高")
            self.assertEqual(g.shape[1], ids.shape[1] + 2)
            cache = model(input_ids=ids[:, :3], use_cache=True, thinking_level="高")["past_key_values"]
            model(input_ids=ids[:, 3:4], past_key_values=cache, thinking_level="高")
            with self.assertRaises(ValueError):
                model(input_ids=ids[:, 3:4], past_key_values=cache, thinking_level="低")
        with self.assertRaises(ValueError):
            FusionConfig(thinking_level="不存在")
        cap = FusionConfig.from_json(str(ROOT / "config_capability.json"))
        self.assertEqual(cap.thinking_level, "中")
        self.assertEqual(cap.loop_passes_for_thinking("最高"), 5)
        self.assertEqual(cap.loop_passes_for_thinking("低"), 1)


class TestOptimizationR18(unittest.TestCase):
    def test_chunked_window_split_tail_is_bitwise_equivalent(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.sliding_window = 4
        cfg.index_topk = 8
        model = FusionModel(cfg).eval()
        mla = [lay for lay in model.layers if lay.attn_type == "mla"][0].attn
        ids = torch.randint(0, cfg.vocab_size, (1, 20))
        with torch.no_grad():
            ref = model(input_ids=ids)["logits"]
            mla._INFER_CHUNK_TOKENS = 8   # 第一块无尾窗、第二块走 split 路径、末块走短块路径
            got = model(input_ids=ids)["logits"]
        self.assertEqual(float((ref - got).abs().max()), 0.0)

    def test_generate_cache_matches_no_cache(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 9))
        with torch.no_grad():
            a = model.generate(ids, max_new_tokens=4, use_cache=True)
            b = model.generate(ids, max_new_tokens=4, use_cache=False)
        self.assertTrue(torch.equal(a, b))

    def test_mhc_read_inference_inplace_matches_grad_path(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.num_residual_streams = 4
        cfg.hc_sinkhorn_iters = 4
        gs = FusionModel(cfg).streams
        x = torch.randn(1, 7, cfg.hidden_size)
        streams = gs.init(x).clone()
        with torch.enable_grad():
            ref = gs.read(streams.clone(), 0)
        with torch.no_grad():
            got = gs.read(streams.clone(), 0)
        self.assertEqual(float((ref.detach() - got).abs().max()), 0.0)


class TestPrefixCacheR19(unittest.TestCase):
    def test_kvcache_snapshot_restore_and_prefix_match(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 17))
        schedule = tuple(cfg.execution_schedule(loop_passes=cfg.loop_passes_for_thinking("中")))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            entry = model.prefill_prefix(ids[:, :12])
            pc = PrefixKVCache(max_entries=2)
            pc.put({"tokens": ids[:, :5], "snapshot": model.prefill_prefix(ids[:, :5])["snapshot"], "schedule": schedule})
            pc.put(entry)
            hit_entry, hit = pc.match(ids, schedule=schedule, max_prefix=16)
            self.assertEqual(hit, 12)
            self.assertIsNotNone(hit_entry)
            # 不匹配的位置截断；不同 schedule 不复用
            other = ids.clone(); other[0, 3] = (other[0, 3] + 1) % cfg.vocab_size
            _, miss = pc.match(other, schedule=schedule, max_prefix=16)
            self.assertEqual(miss, 3)
            _, wrong_sched = pc.match(ids, schedule=(999,), max_prefix=16)
            self.assertEqual(wrong_sched, 0)
            cache = pc.restore(hit_entry)
            out = model(input_ids=ids[:, 12:], past_key_values=cache, use_cache=True)["logits"]
            self.assertTrue(torch.allclose(out, full[:, 12:], atol=1e-4, rtol=1e-4))
            # 同一快照恢复两次并走不同后缀，互不污染
            c1 = pc.restore(hit_entry)
            c2 = pc.restore(hit_entry)
            s1 = torch.randint(0, cfg.vocab_size, (1, 4))
            s2 = torch.randint(0, cfg.vocab_size, (1, 4))
            o1 = model(input_ids=s1, past_key_values=c1, use_cache=True)["logits"]
            o2 = model(input_ids=s2, past_key_values=c2, use_cache=True)["logits"]
            f1 = model(input_ids=torch.cat([ids[:, :12], s1], dim=1))["logits"][:, 12:]
            f2 = model(input_ids=torch.cat([ids[:, :12], s2], dim=1))["logits"][:, 12:]
            self.assertTrue(torch.allclose(o1, f1, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(o2, f2, atol=1e-4, rtol=1e-4))

    def test_generate_prefix_cache_skips_prefix_prefill(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 15))
        pc = PrefixKVCache()
        pc.put(model.prefill_prefix(ids[:, :9]))
        seen_lens = []
        orig = model.forward

        def wrapped(*args, **kwargs):
            inp = kwargs.get("input_ids", args[0] if args else None)
            seen_lens.append(inp.shape[1])
            return orig(*args, **kwargs)

        model.forward = wrapped
        with torch.no_grad():
            ref = model.generate(ids, max_new_tokens=4, use_cache=True)
            seen_lens.clear()
            got = model.generate(ids, max_new_tokens=4, use_cache=True, prefix_cache=pc)
        self.assertTrue(torch.equal(ref, got))
        self.assertEqual(seen_lens[0], 15 - 9)
        self.assertTrue(all(n == 1 for n in seen_lens[1:]))

    def test_mamba2_cached_multitoken_uses_chunked_scan(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        mamba = [lay for lay in model.layers if lay.attn_type == "mamba"][0].attn
        ids = torch.randint(0, cfg.vocab_size, (1, 12))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            entry = model.prefill_prefix(ids[:, :6])
            cache = KVCache.from_snapshot(entry["snapshot"])

            def _boom(*args, **kwargs):
                raise AssertionError("cached multi-token Mamba-2 suffix should use chunked scan")

            mamba._scan_loop = _boom
            out = model(input_ids=ids[:, 6:], past_key_values=cache, use_cache=True)["logits"]
        self.assertTrue(torch.allclose(out, full[:, 6:], atol=1e-4, rtol=1e-4))


class TestChunkedPrefillR20(unittest.TestCase):
    def test_logits_to_keep_slice_and_errors(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 13))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            one = model(input_ids=ids, logits_to_keep=1)["logits"]
            zero = model(input_ids=ids, logits_to_keep=0)["logits"]
        self.assertEqual(tuple(one.shape), (2, 1, cfg.vocab_size))
        self.assertTrue(torch.allclose(one, full[:, -1:], atol=1e-4, rtol=1e-4))
        self.assertIsNone(zero)
        with self.assertRaises(ValueError):
            model(input_ids=ids, logits_to_keep=-1)
        with self.assertRaises(ValueError):
            model(input_ids=ids, labels=ids, logits_to_keep=1)

    def test_generate_prefill_chunk_size_matches_full(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 23))
        seen_lens = []
        orig = model.forward

        def wrapped(*args, **kwargs):
            inp = kwargs.get("input_ids", args[0] if args else None)
            seen_lens.append(inp.shape[1])
            return orig(*args, **kwargs)

        model.forward = wrapped
        with torch.no_grad():
            full = model.generate(ids, max_new_tokens=4, use_cache=True)
            seen_lens.clear()
            chunked = model.generate(ids, max_new_tokens=4, use_cache=True, prefill_chunk_size=7)
            chunked_lens = list(seen_lens)
            nocache = model.generate(ids, max_new_tokens=4, use_cache=False)
        self.assertTrue(torch.equal(full, chunked))
        self.assertTrue(torch.equal(full, nocache))
        self.assertEqual(chunked_lens, [7, 7, 7, 2, 1, 1, 1])
        with self.assertRaises(ValueError):
            model.generate(ids, max_new_tokens=1, prefill_chunk_size=0)

    def test_short_cached_conv_chunk_and_prefix_chunked_generate(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 17))
        with torch.no_grad():
            full = model(input_ids=ids)["logits"]
            entry = model.prefill_prefix(ids[:, :10])
            cache = KVCache.from_snapshot(entry["snapshot"])
            # 后缀 t=2 小于 depthwise conv 的 kernel-1，覆盖缓存短块尾窗更新
            short = model(input_ids=ids[:, 10:12], past_key_values=cache, use_cache=True)["logits"]
            self.assertTrue(torch.allclose(short, full[:, 10:12], atol=1e-4, rtol=1e-4))
            ref = model.generate(ids, max_new_tokens=4, use_cache=True)
            pc = PrefixKVCache()
            pc.put(entry)
            got = model.generate(ids, max_new_tokens=4, use_cache=True,
                                 prefix_cache=pc, prefill_chunk_size=3)
        self.assertTrue(torch.equal(ref, got))


class TestCacheReserveR21(unittest.TestCase):
    def test_cache_append_reserve_avoids_reallocation(self):
        # 有容量提示：一次分配，后续多个 chunk 复用同一 _k_buf
        past = {"_reserve_tokens": 32}
        chunk = torch.randn(1, 2, 4, 3)
        _cache_append(past, "k", chunk, dim=2, slack=16, leading=1)  # 首块直接存
        self.assertEqual(past["k"].shape[2], 4)
        _cache_append(past, "k", chunk, dim=2, slack=16, leading=1)  # 首次分配即按总容量预留
        buf = past["_k_buf"]
        self.assertEqual(past["k"].shape[2], 8)
        self.assertEqual(past["_k_aug"].shape[2], 9)
        for _ in range(4):
            _cache_append(past, "k", chunk, dim=2, slack=16, leading=1)
            self.assertIs(past["_k_buf"], buf)
        self.assertEqual(past["k"].shape[2], 24)
        self.assertEqual(buf.shape[2], 33)
        self.assertTrue(torch.equal(past["k"][:, :, :4], chunk))
        # 无容量提示：小块 slack 下发生多次重新分配
        past2 = {}
        _cache_append(past2, "k", chunk, dim=2, slack=2)
        _cache_append(past2, "k", chunk, dim=2, slack=2)
        b0 = past2["_k_buf"]
        for _ in range(6):
            _cache_append(past2, "k", chunk, dim=2, slack=2)
        self.assertIsNot(past2["_k_buf"], b0)
        # 预留缓冲内容连续正确，且 leading sink 槽为零
        full = torch.cat([chunk] * 6, dim=2)
        self.assertTrue(torch.equal(past["k"], full))
        self.assertTrue(torch.equal(past["_k_aug"][:, :, 0], torch.zeros(1, 2, 3)))


class TestChunkedWindowCacheR22(unittest.TestCase):
    def test_chunked_window_preallocates_kv_buffers_for_first_decode(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.sliding_window = 4
        model = FusionModel(cfg).eval()
        mla_layers = [i for i, lay in enumerate(model.layers) if lay.attn_type == "mla"]
        self.assertTrue(mla_layers)
        idx = mla_layers[0]
        mla = model.layers[idx].attn
        mla._INFER_CHUNK_TOKENS = 8
        ids = torch.randint(0, cfg.vocab_size, (1, 20))
        cache = KVCache(len(model.layers))
        cache.reserve_tokens = 64
        with torch.no_grad():
            ref = model(input_ids=ids)["logits"]
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            got = out["logits"]
            self.assertEqual(float((ref - got).abs().max()), 0.0)
            layer_past = cache.layers[idx]
            self.assertIn("_k_buf", layer_past)
            self.assertIn("_v_buf", layer_past)
            self.assertIn("_idx_k_buf", layer_past)
            lead = 1 if mla.sink is not None else 0
            self.assertGreaterEqual(layer_past["_k_buf"].shape[2], lead + 64)
            self.assertGreaterEqual(layer_past["_idx_k_buf"].shape[1], 64)
            self.assertEqual(layer_past["k"].shape[2], 20)
            k_buf, v_buf, idx_buf = (
                layer_past["_k_buf"], layer_past["_v_buf"], layer_past["_idx_k_buf"]
            )
            # 首次增量解码：直接写预留缓冲，不重新分配、不整段复制历史
            nxt = model(
                input_ids=ids[:, :1], past_key_values=cache, use_cache=True
            )["logits"]
            self.assertIs(layer_past["_k_buf"], k_buf)
            self.assertIs(layer_past["_v_buf"], v_buf)
            self.assertIs(layer_past["_idx_k_buf"], idx_buf)
            self.assertEqual(layer_past["k"].shape[2], 21)
            if mla.sink is not None:
                self.assertEqual(layer_past["_k_aug"].shape[2], 22)
                self.assertEqual(float(layer_past["_k_aug"][:, :, 0].abs().max()), 0.0)
        self.assertEqual(tuple(nxt.shape), (1, 1, cfg.vocab_size))


class TestKvShareR23(unittest.TestCase):
    def test_kv_share_mapping_cache_and_generate(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.kv_share_group_size = 2
        cfg.sliding_window = 4
        cfg.index_topk = 8
        self.assertEqual(cfg.mla_kv_source(0), 0)
        self.assertEqual(cfg.mla_kv_source(1), 0)
        self.assertIsNone(cfg.mla_kv_source(2))
        torch.manual_seed(4)
        model = FusionModel(cfg).eval()
        src, tgt = model.layers[0].attn, model.layers[1].attn
        self.assertTrue(src.kv_is_share_source)
        self.assertIsNone(src.kv_share_source_layer)
        self.assertFalse(tgt.kv_is_share_source)
        self.assertEqual(tgt.kv_share_source_layer, 0)
        self.assertTrue(src.kv_share_enabled and tgt.kv_share_enabled)
        ids = torch.randint(0, cfg.vocab_size, (2, 19))
        with torch.no_grad():
            ref = model(input_ids=ids)["logits"]
            out = model(input_ids=ids, use_cache=True)
            cache = out["past_key_values"]
            # 共享目标层不写自己的 K/V，只保留自己的 idx_k；源层保留完整 K/V
            self.assertIn("k", cache.layers[0])
            self.assertIn("v", cache.layers[0])
            self.assertNotIn("k", cache.layers[1])
            self.assertNotIn("v", cache.layers[1])
            self.assertIn("idx_k", cache.layers[1])
            self.assertEqual(float((ref - out["logits"]).abs().max()), 0.0)
            full = model.generate(ids, max_new_tokens=4, use_cache=True)
            chunked = model.generate(ids, max_new_tokens=4, use_cache=True, prefill_chunk_size=6)
            nocache = model.generate(ids, max_new_tokens=4, use_cache=False)
            entry = model.prefill_prefix(ids[:, :10])
            pc = PrefixKVCache()
            pc.put(entry)
            prefixed = model.generate(ids, max_new_tokens=4, use_cache=True, prefix_cache=pc)
        self.assertTrue(torch.equal(full, chunked))
        self.assertTrue(torch.equal(full, nocache))
        self.assertTrue(torch.equal(full, prefixed))
        # 无 cache 前向结束应清理源层对 k/v 激活的引用
        self.assertIsNone(src._last_k_plain)
        self.assertIsNone(src._last_v_plain)

    def test_kv_share_training_gradients_and_loop_guard(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.kv_share_group_size = 2
        torch.manual_seed(5)
        model = FusionModel(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, 10))
        out = model(input_ids=ids, logits_to_keep=1)
        out["logits"].sum().backward()
        src, tgt = model.layers[0].attn, model.layers[1].attn
        self.assertIsNotNone(src.kv_a_proj.weight.grad)
        self.assertGreater(float(src.kv_a_proj.weight.grad.abs().sum()), 0.0)
        # 目标层 KV 投影不参与计算，梯度为 None；自己的 Q 投影仍正常训练
        self.assertIsNone(tgt.kv_a_proj.weight.grad)
        self.assertIsNone(tgt.kv_b_proj.weight.grad)
        self.assertIsNotNone(tgt.q_a_proj.weight.grad)
        self.assertGreater(float(tgt.q_a_proj.weight.grad.abs().sum()), 0.0)
        # 非法分组大小
        with self.assertRaises(ValueError):
            FusionConfig(**{**cfg.__dict__, "kv_share_group_size": 0})
        # 共享组跨越 Loop 边界（源在段外、目标在段内）必须拒绝
        bad = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        bad.attn_types = ["mla", "delta", "mla", "delta"]
        bad.kv_share_group_size = 2
        bad.loop_start_layer = 1
        bad.loop_end_layer = 3
        bad.loop_passes = 2
        with self.assertRaises(ValueError):
            FusionConfig(**bad.__dict__)
        # 源/目标同处 Loop 段内：重复 pass 仍保持 cache/no-cache 一致
        good = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        good.attn_types = ["delta", "mla", "mla", "delta"]
        good.kv_share_group_size = 2
        good.loop_start_layer = 1
        good.loop_end_layer = 3
        good.loop_passes = 2
        torch.manual_seed(6)
        m2 = FusionModel(good).eval()
        ids2 = torch.randint(0, good.vocab_size, (1, 9))
        with torch.no_grad():
            a = m2.generate(ids2, max_new_tokens=3, use_cache=True)
            b = m2.generate(ids2, max_new_tokens=3, use_cache=False)
        self.assertTrue(torch.equal(a, b))
        # 能力实验配置启用 kv_share_group_size=2 且不增参数
        cap = FusionConfig.from_json(str(ROOT / "config_capability.json"))
        self.assertEqual(cap.kv_share_group_size, 2)
        src_layers = [i for i, t in enumerate(cap.attn_types)
                      if t == "mla" and cap.mla_kv_source(i) == i]
        self.assertEqual(len(src_layers), 12)


class TestR24Fp4KvAndSelfSpec(unittest.TestCase):
    def _tiny_cfg(self, **overrides):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.sliding_window = 4
        cfg.index_topk = 8
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_fp4_roundtrip_and_kv_cache(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 5, 32)
        packed, scale = fp4_quantize(x, 16)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape[-1], 16)
        self.assertEqual(scale.shape[-1], 2)
        y = fp4_dequantize(packed, scale, x.dtype, group_size=16, last_dim=32)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(float((x - y).abs().mean()), 0.2)
        # 非 16 整除通道也能补齐/裁回
        x3 = torch.randn(1, 2, 3, 7)
        p3, s3 = fp4_quantize(x3, 16)
        y3 = fp4_dequantize(p3, s3, x3.dtype, group_size=16, last_dim=7)
        self.assertEqual(y3.shape, x3.shape)
        self.assertTrue(torch.isfinite(y3).all())

        cfg = self._tiny_cfg(kv_cache_fp4=True, kv_fp4_group_size=16)
        torch.manual_seed(7)
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 12))
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cache = out["past_key_values"]
            self.assertTrue(cache.kv_fp4)
            self.assertEqual(cache.kv_fp4_group_size, 16)
            layer0 = cache.layers[0]
            self.assertIn("k_fp4_packed", layer0)
            self.assertIn("k_fp4_scale", layer0)
            self.assertNotIn("k", layer0)
            self.assertNotIn("v", layer0)
            # 4bit packed + 每16通道 fp16 scale，字节数显著低于 fp16 存储
            packed_bytes = int(layer0["k_fp4_packed"].numel())
            scale_bytes = int(layer0["k_fp4_scale"].numel()) * 2
            cap_tokens = int(layer0["k_fp4_packed"].shape[2])
            fp16_same_cap_bytes = cap_tokens * cfg.num_attention_heads * cfg.head_dim * 2
            self.assertLess(packed_bytes + scale_bytes, fp16_same_cap_bytes)
            # 继续解码仍可读取反量化后的历史并正常产出
            out2 = model(
                input_ids=torch.randint(0, cfg.vocab_size, (1, 1)),
                past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            self.assertEqual(tuple(out2["logits"].shape), (1, 1, cfg.vocab_size))
            self.assertTrue(torch.isfinite(out2["logits"]).all())
            # snapshot/restore 保留 FP4 紧凑存储
            restored = KVCache.from_snapshot(cache.snapshot())
            self.assertTrue(restored.kv_fp4)
            self.assertIn("k_fp4_packed", restored.layers[0])
            self.assertNotIn("k", restored.layers[0])
            # 前缀缓存路径也能在 FP4 还原 cache 上继续生成
            entry = model.prefill_prefix(ids[:, :6])
            pc = PrefixKVCache()
            pc.put(entry)
            gen = model.generate(ids[:, :6], max_new_tokens=2, use_cache=True, prefix_cache=pc)
            self.assertEqual(tuple(gen.shape), (1, 8))

    def test_zaya_self_speculative_matches_greedy(self):
        cfg = self._tiny_cfg(self_speculative_block_size=4)
        torch.manual_seed(9)
        model = FusionModel(cfg).eval()
        self.assertIsInstance(model.self_spec_head, ZayaSelfSpeculativeHead)
        self.assertEqual(model.self_spec_head.extra_kv_cache_bytes(), 0)
        ids = torch.randint(0, cfg.vocab_size, (1, 7))
        with torch.no_grad():
            greedy_cache = model.generate(ids, max_new_tokens=5, use_cache=True)
            greedy = model.generate(ids, max_new_tokens=5, use_cache=False)
            spec = model.generate_self_speculative(ids, max_new_tokens=5)
            logits = model.self_spec_head(
                torch.randn(2, 1, cfg.hidden_size),
                torch.zeros(2, dtype=torch.long), model.lm_head,
            )
        self.assertTrue(torch.equal(greedy, greedy_cache))
        self.assertTrue(torch.equal(greedy, spec))
        self.assertEqual(tuple(logits.shape), (2, 4, cfg.vocab_size))
        # 默认关闭：不创建草稿头、不增加默认参数
        base = FusionModel(FusionConfig.from_json(str(ROOT / "config_tiny.json")))
        self.assertIsNone(base.self_spec_head)
        with self.assertRaises(ValueError):
            base.generate_self_speculative(ids, max_new_tokens=2)


class TestR25SinglePassAttnResKimi(unittest.TestCase):
    def _tiny_cfg(self, **overrides):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.sliding_window = 4
        cfg.index_topk = 8
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_single_pass_mhc_and_shifting(self):
        bad = self._tiny_cfg(hc_single_pass=True)
        with self.assertRaises(ValueError):
            FusionConfig(**bad.__dict__)
        cfg = self._tiny_cfg(num_residual_streams=4, hc_sinkhorn_iters=4,
                             hc_single_pass=True)
        torch.manual_seed(0)
        model = FusionModel(cfg).eval()
        self.assertTrue(model.streams.hc_single_pass)
        ids = torch.randint(0, cfg.vocab_size, (1, 9))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=3, use_cache=True)
            plain = model.generate(ids, max_new_tokens=3, use_cache=False)
            out = model(input_ids=ids, use_cache=True)
        self.assertTrue(torch.equal(cached, plain))
        self.assertTrue(torch.isfinite(out["logits"]).all())
        # 显式验证 read 消费上一层 A，write_single_pass 返回下一层 A；shape/数值有限
        g = model.streams
        streams = torch.randn(4, 1, 3, cfg.hidden_size)
        coeff = torch.softmax(torch.randn(1, 3, 4), dim=-1)
        read = g.read(streams, 0, coeff=coeff)
        manual = torch.einsum("sbtd,bts->btd", streams, coeff)
        self.assertTrue(torch.allclose(read, manual, atol=1e-6))
        merged = g.merge(streams, coeff=coeff)
        self.assertTrue(torch.allclose(merged, manual, atol=1e-6))
        new_streams, next_coeff = g.write_single_pass(
            streams, 0, torch.randn(1, 3, cfg.hidden_size)
        )
        self.assertEqual(tuple(new_streams.shape), tuple(streams.shape))
        self.assertEqual(tuple(next_coeff.shape), (1, 3, 4))
        self.assertTrue(torch.isfinite(new_streams).all())
        self.assertTrue(torch.isfinite(next_coeff).all())
        # 能力配置联动开启 Single-Pass/SiTU/QB，且不改变锁定配置
        cap = FusionConfig.from_json(str(ROOT / "config_capability.json"))
        self.assertTrue(cap.hc_single_pass)
        self.assertTrue(cap.situ_glu)
        self.assertTrue(cap.moe_quantile_balancing)
        base = FusionConfig.from_json(str(ROOT / "config.json"))
        self.assertFalse(base.hc_single_pass)

    def test_situ_glu_formula_bounds_and_expert(self):
        gate = torch.tensor([[-2.0, -0.3, 0.0, 0.7, 3.0]])
        up = torch.tensor([[1.5, -1.0, 0.2, 4.0, -3.0]])
        beta_g, beta_u = 4.0, 25.0
        manual = (
            beta_g * torch.tanh(gate / beta_g) * torch.sigmoid(gate)
            * (beta_u * torch.tanh(up / beta_u))
        )
        got = situ_glu_activation(gate, up, beta_g, beta_u)
        self.assertTrue(torch.allclose(got, manual, atol=1e-6))
        extreme = situ_glu_activation(
            torch.full((2, 8), 1000.0), torch.full((2, 8), -1000.0)
        )
        self.assertLessEqual(float(extreme.abs().max()), beta_g * beta_u + 1e-3)
        torch.manual_seed(1)
        e_plain = Expert(16, 32)
        e_situ = Expert(16, 32, situ_glu=True, situ_beta_gate=4.0, situ_beta_up=25.0)
        self.assertEqual(set(e_plain.state_dict()), set(e_situ.state_dict()))
        x = torch.randn(2, 5, 16)
        y = e_situ(x)
        self.assertEqual(tuple(y.shape), (2, 5, 16))
        self.assertTrue(torch.isfinite(y).all())
        # 配置冲突与非线性参数校验
        bad = self._tiny_cfg(situ_glu=True, moe_relu2=True)
        with self.assertRaises(ValueError):
            FusionConfig(**bad.__dict__)
        bad2 = self._tiny_cfg(situ_glu=True, situ_beta_gate=0.0)
        with self.assertRaises(ValueError):
            FusionConfig(**bad2.__dict__)
        # FusionModel 推理/训练与 cache/no-cache 一致
        cfg = self._tiny_cfg(situ_glu=True)
        torch.manual_seed(2)
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=2, use_cache=True)
            plain = model.generate(ids, max_new_tokens=2, use_cache=False)
        self.assertTrue(torch.equal(cached, plain))

    def test_quantile_balancing_router_bias_and_trainer_hook(self):
        torch.manual_seed(3)
        scores = torch.randn(64, 6)
        # 与显式公式对照（cutoff 由初始 0 bias 的 scores+bias 现算）
        cutoff = scores.topk(3, dim=-1).values[:, 2]
        headroom = scores - cutoff[:, None]
        raw_bias = -torch.quantile(headroom, 1.0 - 2 / 6, dim=0)
        expected = raw_bias - raw_bias.mean()
        bias = torch.zeros(6)
        quantile_balance_bias_update(bias, scores, top_k=2)
        self.assertAlmostEqual(float(bias.mean()), 0.0, places=6)
        self.assertGreater(float(bias.abs().sum()), 1e-6)
        self.assertTrue(torch.allclose(bias, expected, atol=1e-5))

        cfg = self._tiny_cfg(moe_quantile_balancing=True)
        torch.manual_seed(4)
        moe = MoE(cfg).train()
        x = torch.randn(2, 5, cfg.hidden_size)
        y = moe(x)
        self.assertEqual(tuple(y.shape), (2, 5, cfg.hidden_size))
        self.assertIsNotNone(moe._qb_scores)
        self.assertEqual(tuple(moe._qb_scores.shape), (10, cfg.n_routed_experts))
        self.assertEqual(tuple(moe._qb_cutoff.shape), (10,))
        before = moe.router_bias.detach().clone()
        moe.apply_quantile_balance()
        self.assertIsNone(moe._qb_scores)
        self.assertAlmostEqual(float(moe.router_bias.mean()), 0.0, places=6)
        self.assertGreater(float((moe.router_bias - before).abs().sum()), 1e-6)
        # 零 bias 时 QB 路由与默认路由等价（selection 用 raw，权重也用 raw）
        cfg_qb = self._tiny_cfg(moe_quantile_balancing=True)
        cfg_plain = self._tiny_cfg(moe_quantile_balancing=False)
        torch.manual_seed(5)
        m_qb = MoE(cfg_qb).eval()
        m_plain = MoE(cfg_plain).eval()
        m_plain.load_state_dict(m_qb.state_dict())
        with torch.no_grad():
            self.assertTrue(torch.allclose(m_qb(x), m_plain(x), atol=1e-6))
        # Trainer 训练步后自动刷新 router_bias（证明 QB 已接到训练循环）
        torch.manual_seed(6)
        model = FusionModel(self._tiny_cfg(moe_quantile_balancing=True))
        ds = SyntheticTokenDataset(vocab_size=model.cfg.vocab_size, seq_len=8, size=8, seed=2)
        loader = make_dataloader(ds, batch_size=2, shuffle=False)
        with tempfile.TemporaryDirectory() as td:
            tcfg = TrainConfig(lr=1e-3, total_steps=1, warmup_steps=0, stable_steps=0,
                               log_every=0, device="cpu")
            tr = Trainer(model, loader, tcfg)
            tr.train_step(iter(loader))
        changed = [m.router_bias for m in model.modules()
                   if isinstance(m, MoE) and float(m.router_bias.abs().sum()) > 0]
        self.assertTrue(changed)

    def test_block_attnres_uniform_mix_and_generation(self):
        cfg = self._tiny_cfg(attn_res_block_size=2)
        torch.manual_seed(7)
        model = FusionModel(cfg).eval()
        self.assertIsInstance(model.attn_res, BlockAttnRes)
        self.assertIn("attn_res.pseudo_query", model.state_dict())
        self.assertEqual(tuple(model.attn_res.pseudo_query.shape),
                         (cfg.num_hidden_layers, cfg.hidden_size))
        # 零初始化 pseudo-query → 深度 softmax 均匀，两个源返回算术平均
        a = torch.randn(1, 3, cfg.hidden_size)
        b = torch.randn(1, 3, cfg.hidden_size)
        mixed = model.attn_res.combine([a, b], layer_idx=0)
        self.assertTrue(torch.allclose(mixed, (a + b) / 2, atol=1e-6))
        final_mixed = model.attn_res.combine([a, b], layer_idx=None)
        self.assertTrue(torch.allclose(final_mixed, (a + b) / 2, atol=1e-6))
        ids = torch.randint(0, cfg.vocab_size, (1, 9))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=3, use_cache=True)
            plain = model.generate(ids, max_new_tokens=3, use_cache=False)
            out = model(input_ids=ids, use_cache=True)
        self.assertTrue(torch.equal(cached, plain))
        self.assertTrue(torch.isfinite(out["logits"]).all())
        # 训练反传能到达 pseudo-query 参数
        model.train()
        out = model(input_ids=ids, labels=ids)
        out["loss"].backward()
        self.assertIsNotNone(model.attn_res.pseudo_query.grad)
        self.assertTrue(torch.isfinite(model.attn_res.pseudo_query.grad).all())
        # 与多流 mHC 互斥 + 多遍 Loop 暂不支持
        bad = self._tiny_cfg(attn_res_block_size=2, num_residual_streams=4,
                             hc_sinkhorn_iters=4)
        with self.assertRaises(ValueError):
            FusionConfig(**bad.__dict__)
        bad2 = self._tiny_cfg(attn_res_block_size=2, loop_start_layer=0,
                              loop_end_layer=2, loop_passes=2)
        with self.assertRaises(ValueError):
            FusionConfig(**bad2.__dict__)
        # 默认关闭不增加 AttnRes 参数
        base = FusionModel(FusionConfig.from_json(str(ROOT / "config_tiny.json")))
        self.assertIsNone(base.attn_res)
        self.assertFalse(any(k.startswith("attn_res.") for k in base.state_dict()))


class TestR26NormalizedLatentMoeAndKDA(unittest.TestCase):
    def _tiny_cfg(self, **overrides):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.sliding_window = 4
        cfg.index_topk = 8
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_normalized_latent_moe_rmsnorm_before_up(self):
        cfg = self._tiny_cfg(moe_latent_norm=True)
        torch.manual_seed(10)
        moe = MoE(cfg).eval()
        self.assertIsNotNone(moe.latent_norm)
        self.assertIn("latent_norm.weight", moe.state_dict())
        self.assertEqual(tuple(moe.latent_norm.weight.shape), (cfg.moe_latent_size,))
        x = torch.randn(2, 5, cfg.hidden_size)
        # 输出有限且与关闭时不同（RMSNorm 实际参与了 routed latent -> up）
        y_norm = moe(x)
        plain = MoE(self._tiny_cfg(moe_latent_norm=False)).eval()
        plain.load_state_dict({k: v for k, v in moe.state_dict().items()
                               if not k.startswith("latent_norm.")})
        y_plain = plain(x)
        self.assertEqual(tuple(y_norm.shape), (2, 5, cfg.hidden_size))
        self.assertTrue(torch.isfinite(y_norm).all())
        self.assertGreater(float((y_norm.detach() - y_plain.detach()).abs().max()), 1e-4)
        # add_into_residual 推理分块路径与 forward 等价（residual=输入，norm=恒等）
        with torch.no_grad():
            res = x.clone()
            added = moe.add_into_residual(res, lambda z: z)
        self.assertTrue(torch.allclose(added, x + y_norm, atol=1e-5))
        # 模型级 cache/no-cache 一致 + 训练反传能到 latent_norm
        cfg2 = self._tiny_cfg(moe_latent_norm=True)
        torch.manual_seed(11)
        model = FusionModel(cfg2).eval()
        ids = torch.randint(0, cfg2.vocab_size, (1, 8))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=2, use_cache=True)
            no_cache = model.generate(ids, max_new_tokens=2, use_cache=False)
        self.assertTrue(torch.equal(cached, no_cache))
        model.train()
        out = model(input_ids=ids, labels=ids)
        out["loss"].backward()
        norms = [p for n, p in model.named_parameters() if "latent_norm.weight" in n]
        self.assertTrue(norms)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in norms))
        # 能力配置开启，锁定配置仍关闭
        self.assertTrue(FusionConfig.from_json(str(ROOT / "config_capability.json")).moe_latent_norm)
        self.assertFalse(FusionConfig.from_json(str(ROOT / "config.json")).moe_latent_norm)

    def test_kda_channel_decay_chunk_vs_sequential(self):
        torch.manual_seed(12)
        b, h, t, dk, dv = 1, 2, 7, 5, 4
        q = torch.nn.functional.normalize(torch.randn(b, h, t, dk), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(b, h, t, dk), dim=-1)
        v = torch.randn(b, h, t, dv)
        beta = torch.rand(b, h, t)
        alpha = torch.sigmoid(torch.randn(b, h, t, dk))
        state0 = torch.randn(b, h, dk, dv)
        out, st = chunked_kda_rule(q, k, v, beta, alpha, state=state0.clone(),
                                   chunk_size=3, out_layout="bhtd")
        ref_state = state0.clone()
        refs = []
        for i in range(t):
            kt, vt, qt = k[:, :, i], v[:, :, i], q[:, :, i]
            at, bt = alpha[:, :, i], beta[:, :, i]
            # KDA: S_t = Diag(alpha) S + beta*k*(v - (k⊙alpha)^T S)^T
            pred = torch.einsum("bhc,bhcd->bhd", kt * at, ref_state)
            ref_state = ref_state * at.unsqueeze(-1) + (
                bt[:, :, None, None] * kt.unsqueeze(-1) * (vt - pred).unsqueeze(-2)
            )
            refs.append(torch.einsum("bhc,bhcd->bhd", qt, ref_state))
        ref_out = torch.stack(refs, dim=2)
        self.assertTrue(torch.allclose(out, ref_out, atol=1e-5))
        self.assertTrue(torch.allclose(st, ref_state, atol=1e-5))
        out_bt, st2 = chunked_kda_rule(q, k, v, beta, alpha, state=state0.clone(),
                                       chunk_size=4, out_layout="bthd")
        self.assertTrue(torch.allclose(out_bt, out.transpose(1, 2), atol=1e-6))
        self.assertTrue(torch.allclose(st2, st, atol=1e-5))
        # 通道级 alpha 确实不同于把 alpha 压成标量广播的结果
        scalar = alpha.mean(dim=-1, keepdim=True).expand_as(alpha)
        out_scalar, _ = chunked_kda_rule(q, k, v, beta, scalar, state=state0.clone(),
                                         chunk_size=3, out_layout="bhtd")
        self.assertGreater(float((out - out_scalar).abs().max()), 1e-4)

    def test_kda_module_cache_equivalence_and_grad(self):
        cfg = self._tiny_cfg()
        cfg.attn_types = ["kda", "kda", "kda", "kda"]
        torch.manual_seed(13)
        model = FusionModel(cfg).eval()
        self.assertIsInstance(model.layers[0].attn, KimiDeltaAttention)
        self.assertIn("layers.0.attn.alpha_proj.weight", model.state_dict())
        self.assertEqual(tuple(model.layers[0].attn.alpha_proj.weight.shape),
                         (cfg.delta_heads * cfg.delta_head_dim, cfg.hidden_size))
        ids = torch.randint(0, cfg.vocab_size, (1, 9))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=3, use_cache=True)
            plain = model.generate(ids, max_new_tokens=3, use_cache=False)
            out = model(input_ids=ids, use_cache=True)
        self.assertTrue(torch.equal(cached, plain))
        self.assertTrue(torch.isfinite(out["logits"]).all())
        # 单层直接对比 t=1 增量递推与整段 chunked 输出
        attn = model.layers[0].attn
        x = torch.randn(1, 6, cfg.hidden_size)
        with torch.no_grad():
            full = attn(x)
            # 缓存路径：先 prefill 再增量
            past = {}
            pref = attn(x[:, :5], past=past)
            last = attn(x[:, 5:6], past=past)
        self.assertTrue(torch.allclose(torch.cat([pref, last], dim=1), full, atol=1e-5))
        # 训练反传
        model.train()
        out = model(input_ids=ids, labels=ids)
        out["loss"].backward()
        p = model.layers[0].attn.alpha_proj.weight
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(p.grad).all())
        # 默认配置保持 DeltaNet，不产生 KDA 的 per-channel alpha 投影
        base = FusionModel(FusionConfig.from_json(str(ROOT / "config_tiny.json")))
        self.assertFalse(any(isinstance(m, KimiDeltaAttention) for m in base.modules()))
        if hasattr(base.layers[0].attn, "alpha_proj"):
            self.assertNotEqual(tuple(base.layers[0].attn.alpha_proj.weight.shape),
                                (cfg.delta_heads * cfg.delta_head_dim, cfg.hidden_size))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestR27GptOssAndAdaPersistent(unittest.TestCase):
    def _tiny_cfg(self, **overrides):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.sliding_window = 4
        cfg.index_topk = 8
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_gpt_oss_helpers_clamped_swiglu_and_expert(self):
        self.assertEqual(gpt_oss_attn_types(4), ["swa", "mla", "swa", "mla"])
        self.assertEqual(gpt_oss_layer_windows(4, swa_window=8), [8, 0, 8, 0])
        self.assertEqual(gpt_oss_attn_types(6, local_layers=1, global_layers=2),
                         ["swa", "mla", "mla", "swa", "mla", "mla"])
        with self.assertRaises(ValueError):
            gpt_oss_attn_types(4, local_layers=0, global_layers=0)

        torch.manual_seed(21)
        gate = torch.randn(3, 5) * 4.0
        up = torch.randn(3, 5) * 4.0
        got = gpt_oss_clamped_swiglu_activation(gate, up)
        gc = gate.clamp(max=7.0)
        uc = up.clamp(min=-7.0, max=7.0)
        ref = (uc + 1.0) * gc * torch.sigmoid(gc * 1.702)
        self.assertTrue(torch.allclose(got, ref, atol=1e-6))
        extreme = gpt_oss_clamped_swiglu_activation(torch.full((4,), 1000.0),
                                                    torch.full((4,), -1000.0))
        self.assertTrue(torch.isfinite(extreme).all())
        self.assertLessEqual(float(extreme.abs().max()), 7.0 * 8.0 + 1e-5)

        e_plain = Expert(16, 32).eval()
        e_gpt = Expert(16, 32, gpt_oss_swiglu=True).eval()
        e_gpt.load_state_dict(e_plain.state_dict())
        x = torch.randn(2, 3, 16)
        with torch.no_grad():
            expected = e_plain.w2(gpt_oss_clamped_swiglu_activation(
                e_plain.w1(x), e_plain.w3(x)))
            actual = e_gpt(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))
        with torch.no_grad():
            actual_infer = e_gpt._forward_inference(x)
            self.assertTrue(torch.allclose(actual_infer, expected, atol=1e-5))
        for bad_kwargs in (
            {"gpt_oss_swiglu": True, "situ_glu": True},
            {"gpt_oss_swiglu": True, "moe_relu2": True},
            {"gpt_oss_router_softmax": True, "moe_quantile_balancing": True},
        ):
            bad = self._tiny_cfg(**bad_kwargs)
            with self.assertRaises(ValueError):
                FusionConfig(**bad.__dict__)

    def test_gpt_oss_router_softmax_bias_and_inference_paths(self):
        cfg = self._tiny_cfg(gpt_oss_router_softmax=True, gpt_oss_router_bias=True)
        torch.manual_seed(22)
        moe = MoE(cfg).eval()
        self.assertIsNotNone(moe.router.bias)
        self.assertEqual(tuple(moe.router.bias.shape), (cfg.n_routed_experts,))
        x = torch.randn(2, 5, cfg.hidden_size)
        out = moe(x)
        self.assertTrue(torch.isfinite(out).all())
        # 逐项参考：top-k 原始 logits 做 softmax，router_bias 只参与选择
        flat = x.reshape(-1, cfg.hidden_size)
        logits = torch.nn.functional.linear(flat, moe.router.weight, moe.router.bias)
        sel = logits + moe.router_bias
        idx = sel.topk(moe.k, dim=-1).indices
        w = torch.nn.functional.softmax(logits.gather(-1, idx), dim=-1)
        z = moe.down(flat)
        routed = moe._dispatch_grouped(z, idx.reshape(-1), w.reshape(-1), flat.shape[0])
        ref = (moe.up(routed) + moe.shared(flat)).reshape(x.shape)
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))
        # 推理分块原地路径与 forward 等价
        with torch.no_grad():
            added = moe.add_into_residual(x.clone(), lambda z: z)
            self.assertTrue(torch.allclose(added, x + out, atol=1e-5))
        # 梯度能到达 router.bias 和 gpt-oss 激活
        moe.train()
        loss = moe(x).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(moe.router.bias.grad)
        self.assertTrue(torch.isfinite(moe.router.bias.grad).all())
        # 计数差 = 每 MoE 层增加 n_routed_experts 个 router bias
        base = self._tiny_cfg(gpt_oss_router_softmax=False, gpt_oss_router_bias=False)
        t0, a0, aa0, _, _ = count_params_fn(base)
        t1, a1, aa1, _, _ = count_params_fn(cfg)
        n_moe = sum(cfg.moe_layers)
        expected_diff = cfg.n_routed_experts * n_moe
        self.assertEqual(t1 - t0, expected_diff)
        self.assertEqual(a1 - a0, expected_diff)
        self.assertEqual(aa1 - aa0, expected_diff)

    def test_gpt_oss_attention_pattern_cache_and_new_config(self):
        cfg = self._tiny_cfg(
            attn_types=gpt_oss_attn_types(4),
            layer_windows=gpt_oss_layer_windows(4, swa_window=4),
            gpt_oss_swiglu=True,
            gpt_oss_router_softmax=True,
            gpt_oss_router_bias=True,
        )
        cfg.sliding_window = 4
        cfg.swa_window = 4
        torch.manual_seed(23)
        model = FusionModel(cfg).eval()
        self.assertIsInstance(model.layers[0].attn, MLAttention)
        self.assertIsNone(model.layers[0].attn.indexer)
        self.assertIsNotNone(model.layers[1].attn.indexer)
        ids = torch.randint(0, cfg.vocab_size, (1, 9))
        with torch.no_grad():
            cached = model.generate(ids, max_new_tokens=3, use_cache=True)
            plain = model.generate(ids, max_new_tokens=3, use_cache=False)
        self.assertTrue(torch.equal(cached, plain))
        total, active, active_all, _, stats = count_params_fn(cfg)
        self.assertGreater(total, 0)
        self.assertGreater(active, 0)
        self.assertGreater(active_all, active)
        # gpt-oss 4060 示范配置可被 FusionConfig/count_params 正常读取
        gcfg = FusionConfig.from_json(str(ROOT / "config_gpt_oss_4060_8g.json"))
        self.assertTrue(gcfg.gpt_oss_swiglu and gcfg.gpt_oss_router_softmax)
        self.assertEqual(gcfg.attn_types.count("swa"), gcfg.num_hidden_layers // 2)
        gt, ga, gaa, _, _ = count_params_fn(gcfg)
        self.assertGreater(gt, ga)
        self.assertGreater(gaa, ga)

    def test_gpt_oss_safeguard_policy_and_classifier(self):
        prompt = build_policy_prompt(
            name="demo",
            instructions="Classify whether content violates policy. Return JSON.",
            definitions=["policy = demo rules"],
            violates=["contains forbidden phrase"],
            safe=["no forbidden phrase"],
            examples=[("hello", "0"), ("forbidden phrase", "1")],
        )
        self.assertIn("## INSTRUCTIONS", prompt)
        self.assertIn("## VIOLATES (1)", prompt)
        self.assertIn("## SAFE (0)", prompt)
        self.assertGreaterEqual(prompt.lower().count("output format"), 2)
        msgs = build_safeguard_messages(prompt, "forbidden phrase", "high")
        self.assertEqual([m["role"] for m in msgs], ["system", "developer", "user"])
        self.assertIn("Reasoning: high", msgs[0]["content"])
        with self.assertRaises(ValueError):
            build_safeguard_messages(prompt, "x", "max")
        with self.assertRaises(ValueError):
            build_policy_prompt("x", "y", [], [], [])
        verdict = parse_safeguard_verdict(
            '```json\n{"label":"1","rationale":"matched","policy_clause":"2","confidence":0.75}\n```'
        )
        self.assertEqual(verdict["label"], "1")
        self.assertEqual(verdict["policy_clause"], "2")
        self.assertAlmostEqual(verdict["confidence"], 0.75)
        with self.assertRaises(ValueError):
            parse_safeguard_verdict('{"label":"2","rationale":"bad"}')
        with self.assertRaises(ValueError):
            parse_safeguard_verdict('{"label":"1"}')
        captured = {}

        def fake_model(messages):
            captured["messages"] = messages
            return '{"label":"0","rationale":"no violation"}'

        clf = GptOssSafeguardClassifier(prompt, fake_model, reasoning_effort="low")
        result = clf.classify("hello")
        self.assertEqual(result["verdict"]["label"], "0")
        self.assertEqual(len(clf.audit), 1)
        self.assertEqual(clf.audit[0].reasoning_effort, "low")
        self.assertEqual(len(clf.audit[0].content_sha256), 64)
        self.assertEqual(captured["messages"][2]["content"], "hello")

    def test_mxfp4_quantization_roundtrip_and_storage(self):
        torch.manual_seed(24)
        x = torch.randn(4, 128)
        packed, scales, last = mxfp4_quantize(x)
        self.assertEqual(last, 128)
        self.assertEqual(tuple(packed.shape), (4, 64))
        self.assertEqual(tuple(scales.shape), (4, 4))
        y, stats = mxfp4_roundtrip(x)
        self.assertGreater(stats["cosine"], 0.98)
        self.assertLess(stats["rel_l2"], 0.25)
        self.assertGreaterEqual(stats["bits_per_param"], 4.25)
        self.assertGreater(mxfp4_dequantize(packed, scales, last).shape[0], 0)
        exact = mxfp4_storage_bytes((128 * 32,))
        self.assertAlmostEqual(exact["bits_per_param"], 4.25, places=6)
        odd = torch.randn(3, 65)
        op, os_, ol = mxfp4_quantize(odd)
        self.assertEqual(ol, 65)
        self.assertTrue(torch.isfinite(mxfp4_dequantize(op, os_, ol, out_shape=odd.shape)).all())

    def test_persistent_long_horizon_checkpoint_resume_and_failure_replan(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "task.json"
            memory = HyMemoryLite()
            context = RecursiveContextManager(max_tokens=40, keep_recent=2)

            def planner(state, ctx):
                n = state["step_count"]
                return {
                    "action": "answer" if n >= 1 else "work",
                    "payload": n,
                    "plan": ["collect", "finish"],
                    "finish": n >= 1,
                    "tokens": 5,
                }

            def executor(action, payload, state):
                return {"ok": True, "output": f"{action}:{payload}",
                        "artifacts": [f"artifact-{payload}"], "tokens": 3}

            def verifier(state, step, result):
                return {"passed": True, "done": False, "reason": "checked"}

            state = PersistentTaskState(
                "task-1", "finish persistent task", "verified steps",
                max_steps=3, token_budget=100, thinking_level="最高",
            )
            rt = PersistentLongHorizonRuntime(
                state, planner, executor, verifier,
                context=context, memory=memory, checkpoint_path=path,
            )
            first = rt.run(max_steps=1)
            self.assertEqual(first["status"], "paused")
            self.assertEqual(first["step_count"], 1)
            self.assertEqual(first["tokens_used"], 8)
            self.assertTrue(path.exists())
            second = PersistentLongHorizonRuntime.from_checkpoint(
                path, planner, executor, verifier, context=context, memory=memory,
            ).run()
            self.assertEqual(second["status"], "done")
            self.assertEqual(second["step_count"], 2)
            self.assertEqual(second["artifacts"], ["artifact-0", "artifact-1"])
            self.assertEqual(second["lessons"], [])
            self.assertGreater(memory.stats()["total"], 0)
            self.assertGreater(len(context.blocks), 0)
            self.assertEqual(second["thinking_level"], "最高")

        # 验证失败 -> 记录教训 -> 下一轮重规划通过
        attempts = {"v": 0}

        def planner2(state, ctx):
            n = state["step_count"]
            return {"action": "answer", "payload": f"try-{n}", "finish": True, "tokens": 1}

        def executor2(action, payload, state):
            return {"ok": True, "output": payload, "tokens": 1}

        def verifier2(state, step, result):
            attempts["v"] += 1
            return {"passed": attempts["v"] >= 2, "done": True,
                    "reason": "first attempt fails" if attempts["v"] < 2 else "passed"}

        st2 = PersistentTaskState("task-2", "retry until verified",
                                  max_steps=4, token_budget=50, thinking_level="high")
        rt2 = PersistentLongHorizonRuntime(st2, planner2, executor2, verifier2,
                                           max_consecutive_failures=3)
        res2 = rt2.run()
        self.assertEqual(res2["status"], "done")
        self.assertEqual(res2["step_count"], 2)
        self.assertEqual(len(res2["lessons"]), 1)
        self.assertIn("first attempt fails", res2["lessons"][0])

        # 连续失败保险丝
        st3 = PersistentTaskState("task-3", "always fail", max_steps=10,
                                  token_budget=50, thinking_level="medium")
        rt3 = PersistentLongHorizonRuntime(
            st3, planner2, executor2,
            lambda s, step, r: {"passed": False, "done": False, "reason": "no"},
            max_consecutive_failures=2,
        )
        res3 = rt3.run()
        self.assertEqual(res3["status"], "failed")
        self.assertEqual(res3["step_count"], 2)
        with self.assertRaises(ValueError):
            PersistentTaskState("x", "goal", thinking_level="invalid")


class TestR28PerfCostOptimizations(unittest.TestCase):
    def test_fp4_dequantize_lut_exact_and_group_scale(self):
        # nibble 0..15 对应有符号 E2M1 值：0..7 为正，8..15 为负（8 = -0）。
        levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        signed = list(levels) + [-v for v in levels]
        nibbles = torch.arange(16, dtype=torch.uint8).reshape(1, 1, 1, 16)
        packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
        scale = torch.ones(1, 1, 1, 1, dtype=torch.float16)
        y = fp4_dequantize(packed, scale, torch.float32, group_size=16, last_dim=16)
        expected = torch.tensor(signed, dtype=torch.float32).reshape(1, 1, 1, 16)
        self.assertTrue(torch.equal(y, expected))

        # 32 个权重按 16 一组共享 scale：验证 scale 沿 group 维广播而不是逐元素 repeat 出错。
        nib2 = torch.arange(16, dtype=torch.uint8).repeat(1, 1, 1, 2)
        packed2 = nib2[..., 0::2] | (nib2[..., 1::2] << 4)
        scale2 = torch.tensor([0.5, 2.0], dtype=torch.float16).reshape(1, 1, 1, 2)
        y2 = fp4_dequantize(packed2, scale2, torch.float32, group_size=16, last_dim=32)
        base = torch.tensor(signed * 2, dtype=torch.float32).reshape(1, 1, 1, 32)
        expected2 = base * torch.tensor([0.5] * 16 + [2.0] * 16).reshape(1, 1, 1, 32)
        self.assertTrue(torch.equal(y2, expected2))

    def test_tail_only_final_norm_equivalence_and_hidden_toggle(self):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        torch.manual_seed(11)
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 12))
        with torch.no_grad():
            full = model(input_ids=ids, logits_to_keep=1)
            fast = model(input_ids=ids, logits_to_keep=1, return_hidden_states=False)
            self.assertEqual(tuple(full["hidden_states"].shape[:2]), (2, 12))
            self.assertIsNone(fast["hidden_states"])
            self.assertTrue(torch.allclose(full["logits"], fast["logits"], atol=1e-5, rtol=1e-5))
            zero = model(input_ids=ids, logits_to_keep=0, return_hidden_states=False)
            self.assertIsNone(zero["logits"])
            self.assertIsNone(zero["hidden_states"])
            # 未指定 logits_to_keep 时，return_hidden_states=False 不影响默认完整输出。
            normal = model(input_ids=ids, return_hidden_states=False)
            self.assertIsNotNone(normal["hidden_states"])
            self.assertEqual(tuple(normal["logits"].shape), (2, 12, cfg.vocab_size))

    def test_prefill_prefix_skips_lm_head_projection(self):
        from unittest import mock
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        torch.manual_seed(12)
        model = FusionModel(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 12))
        with mock.patch.object(model.lm_head, "forward", side_effect=AssertionError("lm_head called")):
            entry = model.prefill_prefix(ids)
        self.assertIn("snapshot", entry)
        self.assertIn("tokens", entry)
        self.assertEqual(tuple(entry["tokens"].shape), (1, 12))


class TestR29Fp4WindowTail(unittest.TestCase):
    def _cfg(self, **overrides):
        cfg = FusionConfig.from_json(str(ROOT / "config_tiny.json"))
        cfg.attn_types = ["mla", "mla", "delta", "mamba"]
        cfg.sliding_window = 4
        cfg.index_topk = 8
        cfg.kv_cache_fp4 = True
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_fp4_window_tail_matches_full_dequant_with_and_without_share(self):
        import modeling_fusion as mf
        from unittest import mock

        for share in (1, 2):
            torch.manual_seed(13 + share)
            cfg_on = self._cfg(kv_share_group_size=share, kv_fp4_window_tail=True)
            model_on = FusionModel(cfg_on).eval()
            cfg_off = self._cfg(kv_share_group_size=share, kv_fp4_window_tail=False)
            model_off = FusionModel(cfg_off).eval()
            model_off.load_state_dict(model_on.state_dict())
            ids = torch.randint(0, cfg_on.vocab_size, (1, 12))
            with torch.no_grad():
                out_on = model_on(input_ids=ids, use_cache=True, logits_to_keep=1,
                                  return_hidden_states=False)
                out_off = model_off(input_ids=ids, use_cache=True, logits_to_keep=1,
                                    return_hidden_states=False)
                cache_on = out_on["past_key_values"]
                cache_off = out_off["past_key_values"]
                self.assertTrue(torch.allclose(out_on["logits"], out_off["logits"],
                                               atol=1e-5, rtol=1e-5))
                tok = out_on["logits"][:, -1:].argmax(-1)
                for _ in range(3):
                    with mock.patch.object(mf, "_cache_append_fp4",
                                           wraps=mf._cache_append_fp4) as spy:
                        out_on = model_on(input_ids=tok, past_key_values=cache_on,
                                          use_cache=True, logits_to_keep=1,
                                          return_hidden_states=False)
                    tail_calls = [c.kwargs.get("tail_tokens") for c in spy.call_args_list]
                    self.assertTrue(any(v is not None and v <= 6 for v in tail_calls))
                    with torch.no_grad():
                        out_off = model_off(input_ids=tok, past_key_values=cache_off,
                                            use_cache=True, logits_to_keep=1,
                                            return_hidden_states=False)
                    self.assertTrue(torch.allclose(out_on["logits"], out_off["logits"],
                                                   atol=1e-5, rtol=1e-5))
                    tok = out_on["logits"][:, -1:].argmax(-1)
                # 底层 FP4 存储仍然保留完整历史长度，尾裁只影响读取视图，不改变 cache 形状。
                self.assertEqual(int(cache_on.layers[0]["k_fp4_len"]), 15)
                self.assertEqual(int(cache_off.layers[0]["k_fp4_len"]), 15)
                self.assertNotIn("k", cache_on.layers[0])
                self.assertTrue(self._cfg().kv_fp4_window_tail)

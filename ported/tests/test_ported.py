"""移植层 CPU 单测：不依赖 GPU，不下载数据。"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import FusionConfig, FusionModel
from ported.adapters import (
    CheckpointManager,
    SyntheticTokenDataset,
    TrainConfig,
    Trainer,
    WSDScheduler,
    aux_free_bias_update,
    distillation_loss,
    make_dataloader,
    moe_load_stats,
    token_budget_penalty,
    AcceptanceTracker,
    BlockDraftHead,
    DSparkConfidenceHead,
    DSparkMarkovHead,
    DFly2Drafter,
    DFly2DraftLayer,
    build_dspark_draft_ids,
    build_target_layer_ids,
    extract_context_feature,
    speculative_verify,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)

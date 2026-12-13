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


if __name__ == "__main__":
    unittest.main(verbosity=2)

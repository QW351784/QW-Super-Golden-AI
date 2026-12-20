"""验证 RTX 4060 8GB 纯显存定制配置：参数量、显存预算与模型结构可构建。"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import FusionConfig, FusionModel  # noqa: E402
from count_params import count  # noqa: E402
from vram_budget import compute_budget  # noqa: E402


class Test4060Budget(unittest.TestCase):
    def setUp(self):
        self.cfg = FusionConfig.from_json(str(ROOT / "config_4060_8g.json"))

    def test_params_and_layers(self):
        total, active, active_all, parts, stats = count(self.cfg)
        self.assertGreater(total, 7.5e9)
        self.assertLess(total, 8.0e9)
        self.assertLess(active, 1.0e9)
        self.assertEqual(stats, (6, 12, 6, 22, 2))
        self.assertEqual(self.cfg.n_routed_experts, 120)
        self.assertEqual(self.cfg.num_experts_per_tok, 4)
        self.assertEqual(self.cfg.vocab_size, 256000)

    def test_8gb_pure_vram_budget(self):
        b = compute_budget(self.cfg, vram_gb=8.0, reserve_gb=1.5)
        self.assertTrue(b["fits_pure_vram_weights"])
        self.assertLessEqual(b["weight_4bit_with_scales_GB"], 4.5)
        self.assertGreaterEqual(b["headroom_after_weights_GB"], 2.0)
        self.assertGreaterEqual(b["max_context_expanded_kv"], 32000)
        self.assertGreaterEqual(b["max_context_compressed_kv"], 500000)

    def test_model_builds_on_meta(self):
        total, _, _, _, _ = count(self.cfg)
        with torch.device("meta"):
            model = FusionModel(self.cfg)
        n = sum(p.numel() for p in model.parameters())
        self.assertLess(abs(n - total) / total, 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
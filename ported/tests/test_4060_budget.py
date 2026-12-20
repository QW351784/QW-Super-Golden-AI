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
from vram_budget import compute_budget, compute_hybrid_budget, plan_hybrid_context  # noqa: E402


class Test4060Budget(unittest.TestCase):
    def setUp(self):
        self.cfg = FusionConfig.from_json(str(ROOT / "config_4060_8g.json"))
        self.hybrid_cfg = FusionConfig.from_json(str(ROOT / "config_hybrid_4060_16g.json"))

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

    def test_vram_floor_678gb(self):
        """显存占用目标：不低于 6.789GB，且不超过 8GB（核显负责显示）。"""
        bp = compute_budget(self.cfg, vram_gb=8.0, reserve_gb=0.8)
        pure_36k = bp["weight_4bit_with_scales_GB"] + 0.8 + 36864 * bp["kv_expanded_bytes_per_token"] / 1e9
        self.assertGreaterEqual(pure_36k, 6.789)
        self.assertLessEqual(pure_36k, 8.0)

        bh = compute_hybrid_budget(self.hybrid_cfg, vram_gb=8.0, ram_gb=16.0,
                                   reserve_vram_gb=0.8, reserve_ram_gb=6.0, gpu_weight_gb=4.8)
        self.assertTrue(bh["fits_hybrid"])
        kv = bh["kv_expanded_bytes_per_token"] / 1e9
        hybrid_24k = 4.8 + 0.8 + 24576 * kv
        hybrid_32k = 4.8 + 0.8 + 32768 * kv
        self.assertGreaterEqual(hybrid_24k, 6.789)
        self.assertLessEqual(hybrid_24k, 8.0)
        self.assertLessEqual(hybrid_32k, 8.0)

    def test_hybrid_ram_ai_floor_10_234gb(self):
        """混合版：152,152 tokens 上下文分层 KV，显存≥6.789GB 且 AI 自身内存≥10.234GB。"""
        s = plan_hybrid_context(self.hybrid_cfg, 152152, vram_gb=8.0, reserve_vram_gb=0.8,
                                gpu_weight_gb=4.8, gpu_kv_gb=2.0, min_gpu_gb=6.789,
                                min_ram_ai_gb=10.234)
        self.assertTrue(s["fits_vram"])
        self.assertTrue(s["meets_gpu_floor"])
        self.assertTrue(s["meets_ram_ai_floor"])
        self.assertGreaterEqual(s["gpu_total_GB"], 6.789)
        self.assertLessEqual(s["gpu_total_GB"], 8.0)
        self.assertGreaterEqual(s["ram_ai_total_GB"], 10.234)
        self.assertEqual(s["gpu_kv_tokens"] + s["ram_kv_tokens"], 152152)

    def test_model_builds_on_meta(self):
        total, _, _, _, _ = count(self.cfg)
        with torch.device("meta"):
            model = FusionModel(self.cfg)
        n = sum(p.numel() for p in model.parameters())
        self.assertLess(abs(n - total) / total, 1e-3)

    def test_hybrid_16g_budget(self):
        total, active, active_all, parts, stats = count(self.hybrid_cfg)
        self.assertGreater(total, 14.5e9)
        self.assertLess(total, 15.0e9)
        self.assertGreater(active, 1.0e9)
        self.assertLess(active, 1.3e9)
        self.assertEqual(stats, (7, 14, 7, 26, 2))
        b = compute_hybrid_budget(self.hybrid_cfg, vram_gb=8.0, ram_gb=16.0,
                                  reserve_vram_gb=1.5, reserve_ram_gb=6.0, gpu_weight_gb=5.0)
        self.assertTrue(b["fits_hybrid"])
        self.assertAlmostEqual(b["gpu_weight_GB"], 5.0, places=2)
        self.assertGreater(b["ram_weight_GB"], 3.0)
        self.assertGreaterEqual(b["gpu_free_after_reserve_GB"], 1.4)
        self.assertGreaterEqual(b["ram_free_after_reserve_GB"], 6.0)
        self.assertGreaterEqual(b["max_context_expanded_kv"], 32000)
        self.assertGreaterEqual(b["max_context_compressed_kv"], 128000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
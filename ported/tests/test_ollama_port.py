"""验证 QW 混合版 -> Ollama 标准 GQA+MoE 架构：参数、KV 与 4060 预算对齐。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import FusionConfig  # noqa: E402
from vram_budget import compute_hybrid_budget  # noqa: E402
import ollama_port  # noqa: E402


class TestOllamaPort(unittest.TestCase):
    def setUp(self):
        self.cfg = ollama_port.load_config(ROOT / "config_ollama_4060.json")
        self.fusion = FusionConfig.from_json(str(ROOT / "config_hybrid_4060_16g.json"))

    def test_params_and_weight_match_qw_hybrid(self):
        c = ollama_port.count_standard(self.cfg)
        # 原混合版：14.772B 总参 / 1.153B 激活 / 8.309GB 4bit 权重
        self.assertAlmostEqual(c["total_params_B"], 14.772, delta=0.02)
        self.assertGreaterEqual(c["active_params_B"], 1.153)   # 略高，不降
        self.assertLess(c["active_params_B"], 1.20)
        self.assertAlmostEqual(c["weight_4bit_GB"], 8.31, delta=0.01)

    def test_kv_same_as_fusion_hybrid(self):
        b = compute_hybrid_budget(self.fusion, vram_gb=8.0, ram_gb=16.0,
                                  reserve_vram_gb=0.8, reserve_ram_gb=0.0,
                                  gpu_weight_gb=4.8)
        self.assertEqual(ollama_port.kv_bytes_per_token(self.cfg), b["kv_expanded_bytes_per_token"])
        self.assertEqual(ollama_port.kv_bytes_per_token(self.cfg), 57344)

    def test_memory_plan_keeps_previous_budget(self):
        m = ollama_port.memory_plan(self.cfg)
        self.assertEqual(m["context_tokens"], 152152)
        self.assertAlmostEqual(m["gpu_total_GB"], 7.60, places=2)
        self.assertAlmostEqual(m["ram_ai_total_GB"], 10.234, places=3)
        self.assertTrue(m["fits_vram"])
        self.assertTrue(m["meets_gpu_floor"])
        self.assertTrue(m["meets_ram_floor"])
        self.assertEqual(m["gpu_kv_tokens"], 34877)
        self.assertEqual(m["ram_kv_tokens"], 117275)

    def test_metadata_and_modelfile(self):
        meta = ollama_port.gguf_metadata(self.cfg)
        self.assertEqual(meta["general.architecture"], "qwen2moe")
        self.assertEqual(meta["qwen2moe.expert_count"], 168)
        self.assertEqual(meta["qwen2moe.expert_used_count"], 8)
        self.assertEqual(meta["qwen2moe.attention.head_count_kv"], 4)
        mf = ollama_port.modelfile(self.cfg)
        self.assertIn("PARAMETER num_ctx 152152", mf)
        self.assertIn("FROM ./qw-hybrid-4060-ollama.gguf", mf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
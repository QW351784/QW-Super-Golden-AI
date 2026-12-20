"""验证 QW 混合版 -> Ollama Qwen3-Next 混合架构：长上下文算力、参数、KV 与 4060 预算。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import FusionConfig  # noqa: E402
from count_params import count as fusion_count  # noqa: E402
from vram_budget import compute_hybrid_budget  # noqa: E402
import ollama_port  # noqa: E402


class TestOllamaPort(unittest.TestCase):
    def setUp(self):
        self.cfg = ollama_port.load_config(ROOT / "config_ollama_4060.json")
        self.fusion = FusionConfig.from_json(str(ROOT / "config_hybrid_4060_16g.json"))

    def test_params_and_weight_match_qw_hybrid(self):
        c = ollama_port.count_standard(self.cfg)
        total, active, _, _, _ = fusion_count(self.fusion)
        # 原混合版：14.7717B 总参 / 1.1530B 激活 / 8.3091GB 4bit 权重
        self.assertAlmostEqual(c["total_params_B"], total / 1e9, delta=0.01)
        self.assertGreaterEqual(c["active_params_B"], active / 1e9)   # 略高，不降
        self.assertLess(c["active_params_B"], 1.20)
        self.assertAlmostEqual(c["weight_4bit_GB"], 8.31, delta=0.01)
        self.assertEqual(c["full_attention_layers"], 7)
        self.assertEqual(c["linear_attention_layers"], 21)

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

    def test_long_context_prefill_closes_gap(self):
        new = ollama_port.prefill_flops_estimate(self.cfg, 152152)
        # 原混合版 7 层全注意力 + 1.153B 激活的近似预填充量（约 1015 TFLOP）
        orig_attn = 7 * 16 * 4 * 128 * (152152 * 152152 / 2) / 1e12
        _, active, _, _, _ = fusion_count(self.fusion)
        orig_active = 2 * active * 152152 / 1e12
        orig_total = orig_attn + orig_active
        self.assertLess(new["total_TFLOPs"], orig_total * 1.05)  # 差距从约 3 倍压到 <5%
        self.assertEqual(new["attention_TFLOPs"] > 600, True)

    def test_metadata_and_modelfile(self):
        meta = ollama_port.gguf_metadata(self.cfg)
        self.assertEqual(meta["general.architecture"], "qwen3next")
        self.assertEqual(meta["qwen3next.full_attention_interval"], 4)
        self.assertEqual(meta["qwen3next.expert_count"], 138)
        self.assertEqual(meta["qwen3next.expert_used_count"], 6)
        self.assertEqual(meta["qwen3next.attention.head_count_kv"], 8)
        self.assertEqual(meta["qwen3next.ssm.group_count"], 8)
        self.assertEqual(meta["qwen3next.ssm.inner_size"], 2048)
        mf = ollama_port.modelfile(self.cfg)
        self.assertIn("PARAMETER num_ctx 152152", mf)
        self.assertIn("FROM ./qw-hybrid-4060-ollama.gguf", mf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
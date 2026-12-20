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
        # 按新要求：总参 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB
        self.assertAlmostEqual(c["total_params_B"], 14.789, delta=0.01)
        self.assertAlmostEqual(c["active_params_B"], 1.234, delta=0.002)
        self.assertAlmostEqual(c["weight_4bit_GB"], 8.319, delta=0.005)
        self.assertEqual(c["full_attention_layers"], 7)
        self.assertEqual(c["linear_attention_layers"], 21)
        self.assertEqual(c["head_dim"], 224)
        self.assertEqual(c["experts"], 319)

    def test_kv_same_as_fusion_hybrid(self):
        b = compute_hybrid_budget(self.fusion, vram_gb=8.0, ram_gb=16.0,
                                  reserve_vram_gb=0.8, reserve_ram_gb=0.0,
                                  gpu_weight_gb=4.8)
        # 单 token KV 从 56KB 降到 49KB（head_dim 256→224），总 KV 内存靠更长上下文保持
        self.assertEqual(ollama_port.kv_bytes_per_token(self.cfg), 50176)
        old_total_kv = b["kv_expanded_bytes_per_token"] * 153490
        new_total_kv = ollama_port.kv_bytes_per_token(self.cfg) * ollama_port.CONTEXT_TOKENS
        self.assertAlmostEqual(new_total_kv / 1e9, old_total_kv / 1e9, delta=0.01)

    def test_memory_plan_keeps_previous_budget(self):
        m = ollama_port.memory_plan(self.cfg)
        self.assertEqual(m["context_tokens"], 175417)
        self.assertAlmostEqual(m["gpu_total_GB"], 7.89, places=2)
        self.assertGreaterEqual(m["ram_ai_total_GB"], 10.234)
        self.assertAlmostEqual(m["ram_ai_total_GB"], 10.311, places=3)
        self.assertTrue(m["fits_vram"])
        self.assertTrue(m["meets_gpu_floor"])
        self.assertTrue(m["meets_ram_floor"])
        self.assertEqual(m["gpu_kv_tokens"], 40047)
        self.assertEqual(m["ram_kv_tokens"], 135370)

    def test_long_context_prefill_closes_gap(self):
        new = ollama_port.prefill_flops_estimate(self.cfg, 152152)
        # 原混合版 7 层全注意力 + 1.153B 激活的近似预填充量（约 1015 TFLOP）
        orig_attn = 7 * 16 * 4 * 128 * (152152 * 152152 / 2) / 1e12
        _, active, _, _, _ = fusion_count(self.fusion)
        orig_active = 2 * active * 152152 / 1e12
        orig_total = orig_attn + orig_active
        # 重排后 152K 预填充低于原混合版约 1015 TFLOP，也低于 1023 目标
        self.assertLessEqual(new["total_TFLOPs"], 1023)
        self.assertLess(new["total_TFLOPs"], orig_total)
        self.assertAlmostEqual(new["attention_TFLOPs"], 580.79, delta=0.5)
        self.assertAlmostEqual(new["total_TFLOPs"], 956.35, delta=0.5)

    def test_metadata_and_modelfile(self):
        meta = ollama_port.gguf_metadata(self.cfg)
        self.assertEqual(meta["general.architecture"], "qwen3next")
        self.assertEqual(meta["qwen3next.full_attention_interval"], 4)
        self.assertEqual(meta["qwen3next.expert_count"], 319)
        self.assertEqual(meta["qwen3next.expert_used_count"], 6)
        self.assertEqual(meta["qwen3next.expert_feed_forward_length"], 242)
        self.assertEqual(meta["qwen3next.expert_shared_feed_forward_length"], 752)
        self.assertEqual(meta["qwen3next.attention.head_count_kv"], 8)
        self.assertEqual(meta["qwen3next.attention.key_length"], 224)
        self.assertEqual(meta["qwen3next.ssm.group_count"], 16)
        self.assertEqual(meta["qwen3next.ssm.inner_size"], 4096)
        mf = ollama_port.modelfile(self.cfg)
        self.assertIn("PARAMETER num_ctx 175417", mf)
        self.assertIn("FROM ./qw-hybrid-4060-ollama.gguf", mf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
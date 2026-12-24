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
        self.assertEqual(c["head_dim"], 256)
        self.assertEqual(c["experts"], 269)

    def test_kv_same_as_fusion_hybrid(self):
        b = compute_hybrid_budget(self.fusion, vram_gb=8.0, ram_gb=16.0,
                                  reserve_vram_gb=0.8, reserve_ram_gb=0.0,
                                  gpu_weight_gb=4.8)
        # KV 保持 f16 56KB/token 不变
        self.assertEqual(ollama_port.kv_bytes_per_token(self.cfg, "f16"), b["kv_expanded_bytes_per_token"])
        self.assertEqual(ollama_port.kv_bytes_per_token(self.cfg), 57344)

    def test_memory_plan_keeps_previous_budget(self):
        m = ollama_port.memory_plan(self.cfg)
        self.assertEqual(m["context_tokens"], 170929)
        self.assertEqual(m["kv_cache_type"], "gpu=q8_0/ram=f16")
        self.assertEqual(m["gpu_kv_bytes_per_token"], 30464)
        self.assertEqual(m["ram_kv_bytes_per_token"], 57344)
        self.assertAlmostEqual(m["gpu_total_GB"], 7.1396, places=3)
        self.assertAlmostEqual(m["ram_ai_total_GB"], 10.234, places=4)
        self.assertAlmostEqual(m["vram_saved_GB"], 0.7504, places=3)
        self.assertAlmostEqual(m["ram_saved_GB"], 1.0769, places=3)
        self.assertTrue(m["fits_vram"])
        self.assertTrue(m["meets_gpu_floor"])
        self.assertTrue(m["meets_ram_floor"])
        self.assertEqual(m["gpu_kv_tokens"], 53820)
        self.assertEqual(m["ram_kv_tokens"], 117109)

    def test_long_context_prefill_closes_gap(self):
        new = ollama_port.prefill_flops_estimate(self.cfg, 152152)
        # 原混合版 7 层全注意力 + 1.153B 激活的近似预填充量（约 1015 TFLOP）
        orig_attn = 7 * 16 * 4 * 128 * (152152 * 152152 / 2) / 1e12
        _, active, _, _, _ = fusion_count(self.fusion)
        orig_active = 2 * active * 152152 / 1e12
        orig_total = orig_attn + orig_active
        # 全部指标追平或超越：152K 预填充高于 1023 目标，也高于原混合版约 1015 TFLOP
        self.assertGreater(new["total_TFLOPs"], 1023)
        self.assertGreater(new["total_TFLOPs"], orig_total)
        self.assertAlmostEqual(new["attention_TFLOPs"], orig_attn, delta=1.0)
        self.assertAlmostEqual(new["total_TFLOPs"], 1039.22, delta=0.5)

    def test_metadata_and_modelfile(self):
        meta = ollama_port.gguf_metadata(self.cfg)
        self.assertEqual(meta["general.architecture"], "qwen3next")
        self.assertEqual(meta["qwen3next.full_attention_interval"], 4)
        self.assertEqual(meta["qwen3next.expert_count"], 269)
        self.assertEqual(meta["qwen3next.expert_used_count"], 6)
        self.assertEqual(meta["qwen3next.expert_feed_forward_length"], 288)
        self.assertEqual(meta["qwen3next.expert_shared_feed_forward_length"], 384)
        self.assertEqual(meta["qwen3next.attention.head_count_kv"], 8)
        self.assertEqual(meta["qwen3next.attention.key_length"], 256)
        self.assertEqual(meta["qwen3next.ssm.group_count"], 16)
        self.assertEqual(meta["qwen3next.ssm.inner_size"], 4096)
        mf = ollama_port.modelfile(self.cfg)
        self.assertIn("PARAMETER num_ctx 170929", mf)
        self.assertIn("PARAMETER num_batch 256", mf)
        self.assertIn("FROM ./qw-hybrid-4060-ollama.gguf", mf)
        self.assertIn("PARAMETER num_thread 6", ollama_port.modelfile(self.cfg, num_thread=6))
        env = ollama_port.runtime_env()
        self.assertEqual(env["OLLAMA_KEEP_ALIVE"], "30m")
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")
        self.assertEqual(env["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertEqual(env["OLLAMA_GPU_OVERHEAD"], "700000000")
        self.assertEqual(env["OLLAMA_IGPU_ENABLE"], "0")
        self.assertEqual(env["OLLAMA_GPU_KV_CACHE_TYPE"], "q8_0")
        perf = ollama_port.performance_plan()
        self.assertEqual(perf["same_vram_budget_GB"], 7.89)
        self.assertEqual(perf["same_ram_ai_GB"], 10.234)
        self.assertTrue(perf["prefix_kv_reuse"])
        self.assertFalse(perf["reload_each_request"])
        self.assertTrue(perf["warmup_after_deploy"])
        self.assertTrue(perf["high_priority_after_warmup"])
        self.assertTrue(perf["physical_core_affinity"])
        self.assertTrue(perf["high_performance_power_plan_switch"])
        self.assertTrue(perf["mixed_kv_runtime_patch_required"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
"""CPU checks for packing, backend dispatch and benchmark attribution."""

import random
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import backend_bench
from scripts.backend_bench import first_difference, load_cases, summarize_trace
from src.phase5_backend import _earlier_dequant, marlin_awq_zeros, marlin_group_layout
from src.phase5_backend_check import hf_fp16_buffers, logical_awq_words, repeat_stats, undo_marlin_weight_tiles
from src.phase5_backend_replay import boundary_scores


def pack_awq_group(row):
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    words = []
    for start in range(0, len(row), 8):
        value = sum(row[start + channel] << (4 * lane) for lane, channel in enumerate(order))
        words.append(value if value < (1 << 31) else value - (1 << 32))
    return words


class AwqLayout(unittest.TestCase):
    def test_native_weight_word_reconstructs_its_eight_channels_in_the_right_tile(self):
        words = torch.zeros(2, 256, dtype=torch.int32)  # K=32, N=128
        # Tile (1,1), lane 7, warp 1. Branch offsets give rows 6,7,14,15 and columns 17,25.
        words[1, 128 + 7 * 4 + 1] = pack_awq_group([1, 2, 3, 4, 5, 6, 7, 8])[0]
        recovered = undo_marlin_weight_tiles(words, 32, 128)
        expected = torch.zeros((32, 128), dtype=torch.int32)
        for j, row in enumerate((22, 23, 30, 31)):
            expected[row, 81] = j + 1
            expected[row, 89] = j + 5
        self.assertTrue(torch.equal(recovered, expected))

    def test_repeated_outputs_use_full_pairwise_span_not_only_delta_from_first(self):
        values = [torch.tensor([3.0, 2.0]), torch.tensor([3.0, 1.0]), torch.tensor([3.0, 4.0])]
        stats = repeat_stats(values, values[0])
        self.assertEqual(stats["varying_elements"], 1)
        self.assertEqual(stats["varying_fraction"], 0.5)
        self.assertEqual(stats["max_abs_between_any_two_trials"], 3.0)
        self.assertEqual(stats["trials_equal_to_first"], 1)
        self.assertEqual(stats["distribution_vs_cpu_fp32"]["max_abs"], {"min": 0.0, "median": 1.0, "max": 2.0})

    def test_disk_bfloat_scales_follow_fp16_model_loading_and_packed_words_keep_dtype(self):
        words = torch.tensor([[-2147483648, 305419896]], dtype=torch.int32)
        scales = torch.tensor([[0.03125, 0.015625]], dtype=torch.bfloat16)
        runtime = hf_fp16_buffers({"qweight": words, "qzeros": words, "scales": scales})
        self.assertIs(runtime["qweight"], words)
        self.assertIs(runtime["qzeros"], words)
        self.assertEqual(runtime["scales"].dtype, torch.float16)
        self.assertTrue(torch.equal(runtime["scales"].float(), scales.float()))

    def test_logical_channels_match_each_marlin_scale_and_zero(self):
        rng = random.Random(934)
        scales = torch.arange(3 * 128, dtype=torch.float16).reshape(3, 128)
        zeros = [[rng.randrange(16) for _ in range(128)] for group in range(3)]
        original = torch.tensor([pack_awq_group(row) for row in zeros], dtype=torch.int32)
        channel_order = [tile + column + row * 8 for tile in (0, 64)
                         for column in range(8) for row in range(8)]
        expected = [pack_awq_group([row[c] for c in channel_order]) for row in zeros]
        self.assertEqual(marlin_awq_zeros(original).tolist(), expected)
        self.assertTrue(torch.equal(marlin_group_layout(scales), scales[:, channel_order]))
        self.assertTrue((original < 0).any())  # cover the sign bit in packed int32 words
        self.assertEqual(logical_awq_words(original).tolist(), zeros)

    def test_prefill_threshold_preserves_decode_and_restores_installed_kernel(self):
        calls = []
        weight = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        def original(x, qweight, scales, qzeros, split_k_iters):
            calls.append(("fused", split_k_iters))
            return x * 10

        def dequant(qweight, scales, qzeros):
            calls.append(("dequant",))
            return weight

        gemm = SimpleNamespace(awq_gemm_triton=original, awq_dequantize_triton=dequant)
        with _earlier_dequant(gemm):
            for count in (1, 63, 64):
                x = torch.ones((count, 2))
                y = gemm.awq_gemm_triton(x, None, None, None, split_k_iters=1)
                self.assertTrue(torch.equal(y, x * 10 if count < 64 else x @ weight))
        self.assertEqual(calls, [("fused", 1), ("fused", 1), ("dequant",)])
        self.assertIs(gemm.awq_gemm_triton, original)


class TargetBenchmark(unittest.TestCase):
    def test_free_decode_probe_records_the_selected_row_without_changing_greedy_history(self):
        class Adapter:
            def __init__(self, model):
                pass

            def prefill(self, ids):
                return torch.tensor([0.0, 2.0, 0.5])

            def append(self, ids):
                output = torch.zeros((1, 3))
                output[0, (ids[0] + 1) % 3] = 3.0
                return output

        with ExitStack() as checks:
            checks.enter_context(patch.dict(sys.modules, {"src.cached_qwen": SimpleNamespace(CachedQwen=Adapter)}))
            for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
                checks.enter_context(patch.object(torch.cuda, name, return_value=0))
            regular = backend_bench.request(None, [7], 4)
            captured = backend_bench.request(None, [7], 4, capture_decode_position=2)
        self.assertEqual(captured["output_ids"], regular["output_ids"])
        self.assertEqual(regular["output_ids"], [1, 2, 0, 1])
        self.assertEqual(captured["captured_logits"].argmax().item(), regular["output_ids"][2])
        self.assertNotIn("captured_logits", regular)

    def test_boundary_report_retains_named_competitors_and_host_visible_tie_choice(self):
        row = torch.tensor([1.0, 3.0, 2.0, 3.0], dtype=torch.float16)
        scores = boundary_scores(row, [1, 3], 1)
        self.assertEqual(scores["argmax"], 1)
        self.assertEqual(set(scores["top2_ids"]), {1, 3})
        self.assertEqual(scores["tracked_logits"], [3.0, 3.0])
        self.assertEqual(scores["baseline_id_minus_marlin_id_score"], 0.0)

    def test_six_actual_requests_have_fixed_hf_oracles(self):
        cases = load_cases(16)
        self.assertEqual([(c["task"], c["nominal"]) for c in cases],
                         [(task, n) for n in (128, 512, 1024) for task in ("qa", "code")])
        self.assertEqual([len(c["input_ids"]) for c in cases], [125, 128, 507, 505, 1020, 1007])
        self.assertTrue(all(len(c["reference_ids"]) == 16 for c in cases))

    def test_first_difference_handles_changed_or_missing_token(self):
        self.assertIsNone(first_difference([8, 2], [8, 2]))
        self.assertEqual(first_difference([8, 2], [8, 3]), dict(position=1, reference_id=2, observed_id=3))
        self.assertEqual(first_difference([8, 2], [8]), dict(position=1, reference_id=2, observed_id=None))

    def test_profile_links_async_gpu_kernels_to_cpu_launch_inside_each_projection(self):
        # GPU timestamps can be well beyond the parent CPU scope's end.
        events = [
            dict(cat="user_annotation", name="phase5/quantized_projection", pid=3, tid=7, ts=8, dur=8),
            dict(cat="cuda_driver", pid=3, tid=7, ts=9, args={"correlation": 21}),
            dict(cat="cuda_runtime", pid=3, tid=7, ts=17, args={"correlation": 22}),
            dict(cat="cpu_op", pid=3, tid=7, ts=12, args={"External id": 23}),
            dict(cat="kernel", ts=90, name="awq", dur=300, args={"correlation": 21}),
            dict(cat="kernel", ts=390, name="matmul", dur=200, args={"External id": 23}),
            dict(cat="kernel", ts=590, name="other", dur=500, args={"correlation": 22}),
            dict(cat="gpu_memcpy", ts=1090, name="copy", dur=50, args={"correlation": 22}),
        ]
        stats = summarize_trace(events)
        self.assertEqual(stats["projection_calls"], 1)
        self.assertEqual(stats["cuda_kernel_calls"], 3)
        self.assertEqual(stats["projection_kernel_share"], 0.5)
        self.assertEqual(stats["all_kernel_ms"], 1.0)
        self.assertEqual(stats["kernel_ms_without_cpu_link"], 0.0)

    def test_paired_report_keeps_a_post_eos_change_and_right_censored_output(self):
        ids = ([8, 151645, 3], [4, 5, 6])
        with tempfile.TemporaryDirectory() as tmp, patch.object(backend_bench, "OUT", Path(tmp)):
            for name, pid in (("autoawq", 12), ("marlin", 13)):
                rows = []
                for i, oracle in enumerate(ids):
                    rows.append(dict(id=str(i), round=0, input_ids=[13], input_tokens=1, reference_ids=oracle,
                                     output_ids=[8, 151645, 4] if name == "marlin" and i == 0 else oracle,
                                     ttft_ms=2.0, post_first_ms=2.0, tpot_ms=1.0, e2e_ms=4.0,
                                     peak_allocated_mib=1.0, peak_reserved_mib=2.0))
                run = dict(environment=dict(pid=pid, backend=name, date_utc=str(pid), model_idle={}), rows=rows,
                           complete=True, round=0, output_budget=3, prompt_order=["0", "1"])
                backend_bench.save(Path(tmp) / "rounds" / f"0-{name}.json", run)
            with redirect_stdout(StringIO()):
                backend_bench.compare("marlin")
            result = backend_bench.read(Path(tmp) / "comparison-marlin.json")
        self.assertEqual(result["id_counts"]["both_match_oracle"], 1)
        self.assertEqual(result["per_round"]["0"]["both_oracle_exact"]["pairs"], 1)
        self.assertEqual(result["natural_stops"]["completed_and_equal"], 1)
        self.assertEqual(result["natural_stops"]["paired_equal_to_eos_or_cap"], 2)
        self.assertEqual(result["natural_stops"]["right_censored_either"], 1)
        entry = result["paired_logit_evidence"][0]
        self.assertEqual(entry["position"], 2)
        self.assertEqual(entry["shared_generated_ids"], [8, 151645])


if __name__ == "__main__":
    unittest.main()

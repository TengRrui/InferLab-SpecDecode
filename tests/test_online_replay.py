"""CPU regressions for the event-triggered client and its offline denominators."""
import asyncio
import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import online_bench as bench


class ReplayAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.trace = bench.experiment_trace(bench.read_json(bench.DEFAULT_TRACE))

    def test_original_arrivals_work_and_counterbalanced_positions(self):
        rows = self.trace["requests"]
        self.assertEqual([r["input_tokens"] for r in rows], [128, 1536, 1536, 1536])
        self.assertEqual([len(r["input_ids"]) for r in rows], [128, 1536, 1536, 1536])
        self.assertEqual([r["at_s"] for r in rows], [0, 0, .03, .03])
        self.assertEqual([r["original_max_tokens"] for r in rows], [128, 64, 64, 64])
        self.assertEqual([r["max_tokens"] for r in rows], [16, 8, 8, 8])
        plan = bench.make_plan(self.trace)
        measured = [c for c in plan["cases"] if c["stage"] == "measured"]
        self.assertEqual(sum(c["clients"] for c in measured), 63)
        caps = {r["trace_id"]: r["max_tokens"] for r in rows}
        self.assertEqual(sum(caps[t] for c in measured for t in c["trace_ids"]), 720)
        for n in (1, 2, 4):
            orders = [[c["policy"] for c in measured if c["clients"] == n and c["repeat"] == rep]
                      for rep in (1, 2, 3)]
            self.assertTrue(all(set(position) == set(bench.POLICIES) for position in zip(*orders)))

    def test_slo_goodput_keeps_late_mismatched_failed_and_partial_requests(self):
        def metric(ids, times, ref, oracle, status="completed", error_code=None):
            return bench.request_metrics(
                dict(case_id="trial", trace_id="sentinel", input_tokens=128, max_tokens=2, status=status,
                     token_ids=ids, client_token_times=times, client_send=0, target_send_raw=0, client_completed=6,
                     server_final={"error_code": error_code}), ref, bench.SLO, oracle, True)

        good = metric([1, 2], [4, 4.5], [1, 2], [1, 2])
        equal_itl = metric([1, 2], [0, .8], [1, 2], [1, 2])
        late = metric([1, 2], [4.1, 4.6], [1, 2], [1, 2])
        slow_gap = metric([1, 2], [1, 1.81], [1, 2], [1, 2])
        disagree = metric([1, 3], [1, 1.5], [1, 2], [1, 2])
        wrong_ref = metric([1, 3], [1, 1.5], [1, 3], [1, 2])
        failed = metric([1], [2], [1, 2], [1, 2], "resource_exhausted", "cuda_oom")
        self.assertTrue(good["qualifies_for_goodput"] and equal_itl["qualifies_for_goodput"])
        self.assertFalse(slow_gap["latency_slo_met"])
        self.assertTrue(wrong_ref["matches_serial"] and not wrong_ref["matches_hf_oracle"])
        self.assertEqual((disagree["first_different_ordinal"], disagree["actual_id"]), (2, 3))
        self.assertEqual((failed["first_different_ordinal"], failed["actual_id"]), (2, None))
        combined = bench.summarize([good, late, disagree, wrong_ref, failed], [6, 4])
        self.assertEqual((combined["ttft_samples"], combined["actual_output_tokens"], combined["oom_requests"]), (5, 9, 1))
        self.assertEqual((combined["goodput_requests_per_s"], combined["goodput_tokens_per_s"]), (.1, .2))
        self.assertAlmostEqual(combined["client_ttft_p95_s"], 4.08)
        self.assertIsNone(bench.summarize([good], [None])["goodput_requests_per_s"])

    def test_report_keeps_unrecorded_case_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            bench.write_json(out / "trace.json", self.trace)
            bench.write_json(out / "plan.json", bench.make_plan(self.trace, 1, [2], ["serial"]))
            result = bench.report(out)
            group = result["groups"][0]
            self.assertEqual(group["status_counts"], {"missing_record": 2})
            self.assertEqual((group["requests"], group["actual_output_tokens"], group["unverified_output_requests"]), (2, 0, 2))
            self.assertIsNone(group["duration_s"])
            self.assertEqual(len(result["missing_references"]), 4)


class ConstantBackend:
    vocab_size = 160000
    eos_ids = set()
    info = {"model": "CPU constant-token test backend"}

    def new_cache(self):
        return []

    def advance(self, cache, ids, emit_token):
        cache.extend(ids)
        return 37 if emit_token else None

    def decode(self, ids):
        return " ".join(map(str, ids))


@unittest.skipUnless(importlib.util.find_spec("httpx"), "live HTTP client uses httpx")
class LoopbackReplayTests(unittest.TestCase):
    def worker(self, **limits):
        from scripts.serve8 import LocalServer
        from src.online8 import Limits, OnlineBroker

        broker = OnlineBroker(ConstantBackend(), Limits(**limits))
        broker.start()
        self.addCleanup(broker.close)
        server = LocalServer(0)
        server.broker = broker
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_real_http_run_matches_full_sequences_and_uses_receipt_relative_offsets(self):
        url = self.worker()
        trace = bench.experiment_trace(bench.read_json(bench.DEFAULT_TRACE))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected = [dict(r, output_ids=[37] * r["max_tokens"]) for r in trace["requests"]]
            expected[-1]["output_ids"][-1] = 99
            oracle, out = root / "independent.json", root / "replay"
            bench.write_json(oracle, {"backend": "CPU fixture", "requests": expected})
            args = SimpleNamespace(trace=bench.DEFAULT_TRACE, policies=["serial", "chunked"], clients=[4],
                                   repeats=1, chunk_size=256, base_url=url, oracle=oracle, output_dir=out)
            asyncio.run(bench.run(args))
            summary = bench.read_json(out / "summary.json")
            self.assertEqual((summary["overall"]["requests"], summary["overall"]["actual_output_tokens"]), (8, 80))
            self.assertEqual((summary["overall"]["exact_output_requests"], summary["overall"]["exact_hf_requests"]), (8, 6))
            self.assertEqual(summary["overall"]["failures"], 0)
            self.assertEqual([r["first_hf_different_ordinal"] for r in summary["differing_or_unverified"]], [8, 8])
            self.assertIs(summary["hf_oracle"]["isolated_serial_matches"]["D-long-2"], False)
            measured = [r for r in bench.read_rows(out / "client-requests.jsonl") if r["case_id"] == "r1-c4-chunked"]
            sentinel = measured[0]
            for row in measured[1:]:
                self.assertEqual(row["target_send_raw"], sentinel["client_token_times"][1] + row["target_offset_s"])
                self.assertGreaterEqual(row["client_send"], row["target_send_raw"])
                self.assertEqual(row["server_final"]["prefill_steps"], 6)
            for row in measured:
                self.assertEqual(row["token_ids"], row["server_final"]["token_ids"])
                self.assertEqual(len(row["client_token_unix_s"]), row["max_tokens"])
                self.assertTrue(row["client_send_unix_s"] <= row["client_ack_unix_s"] <= row["client_completed_unix_s"])

    def test_failed_observer_releases_and_records_every_unsent_burst_request(self):
        import httpx

        url = self.worker(kv_budget_tokens=1)
        trace = bench.experiment_trace(bench.read_json(bench.DEFAULT_TRACE))
        case = bench.make_plan(trace, 1, [4], ["serial"])["cases"][-1]

        async def invoke():
            async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
                return await asyncio.wait_for(bench.replay(client, case, trace["requests"]), 3)

        rows, trigger = asyncio.run(invoke())
        self.assertEqual(trigger, {})
        self.assertEqual([r["status"] for r in rows], ["capacity_rejected"] + ["not_submitted_trigger_failed"] * 3)
        self.assertTrue(all("client_send" not in r for r in rows[1:]))


if __name__ == "__main__":
    unittest.main()

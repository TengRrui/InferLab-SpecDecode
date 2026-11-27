"""CPU scheduler and loopback SSE regressions; no checkpoint or CUDA required."""
import http.client
import json
import os
import threading
import unittest

from scripts.serve8 import LocalServer
from src.online8 import BackendOOM, Limits, OnlineBroker, ServiceError


class Backend:
    vocab_size = 256
    eos_ids = {15}
    info = {"model": "CPU test sequence"}

    def __init__(self, pause_at=None):
        self.calls = []
        self.pause_at = pause_at
        self.entered, self.release = threading.Event(), threading.Event()
        self.oom_calls = 0

    def encode(self, prompt):
        return list(prompt.encode("utf-8"))

    def decode(self, ids):
        return " ".join(map(str, ids))

    def new_cache(self):
        return []

    def advance(self, cache, ids, emit_token):
        cache.extend(ids)
        self.calls.append((cache[0], list(ids)))
        if len(self.calls) == self.pause_at:
            self.entered.set()
            if not self.release.wait(5):
                raise RuntimeError("test did not release the model step")
        if ids == [250]:
            raise BackendOOM("simulated allocator exhaustion")
        return (cache[-1] + len(cache)) % 251 if emit_token else None

    def release_after_oom(self):
        self.oom_calls += 1


class BrokerTests(unittest.TestCase):
    def broker(self, backend=None, policy="interleaved", chunk=2, clock=None, **limits):
        backend = backend or Backend()
        options = {"clock": clock} if clock else {}
        broker = OnlineBroker(backend, Limits(**limits), policy, chunk, **options)
        broker.start()
        self.addCleanup(broker.close)
        self.addCleanup(backend.release.set)
        return broker, backend

    def submit(self, broker, tokens, cap, **opts):
        return broker.submit(dict(token_ids=tokens, max_tokens=cap, **opts))["request_id"]

    def events(self, broker, rid):
        with broker.subscribe(rid) as events:
            return [event for event in events if event is not None]

    def test_chunk_control_preserves_output_and_splits_only_long_prefills(self):
        broker, backend = self.broker()
        prompt = [2, 3, 4, 5, 6]
        for policy, chunk, sizes in (("serial", 2, [5]), ("interleaved", 1536, [5]),
                                     ("interleaved", 2, [2, 2, 1])):
            with self.subTest(policy=policy, chunk=chunk):
                health = broker.set_policy(dict(policy=policy, chunk_size=chunk))
                self.assertEqual((health["policy"], health["chunk_size"]), (policy, chunk))
                events = self.events(broker, self.submit(broker, prompt, 3))
                self.assertEqual([e["token_id"] for e in events[:-1]], [11, 17, 24])
                self.assertEqual([e["phase"] for e in events[:-1]], ["prefill", "decode", "decode"])
                final = events[-1]
                self.assertEqual([span["input_tokens"] for span in final["prefill_spans"]], sizes)
                self.assertEqual(final["token_ids"], [11, 17, 24])
                self.assertEqual(final["reserved_kv_tokens"], 7)
                self.assertEqual((final["prefill_steps"], final["decode_steps"]), (len(sizes), 2))
                self.assertEqual(broker.health()["reserved_kv_tokens"], 0)

    def test_new_request_shares_turns_only_with_interleaved_policy(self):
        for policy, expected in (("serial", [2, 2, 2, 9, 9]),
                                 ("interleaved", [2, 9, 2, 9, 2, 2, 2])):
            with self.subTest(policy=policy):
                broker, backend = self.broker(Backend(pause_at=1), policy=policy)
                long = self.submit(broker, [2, 3, 4, 5, 6], 3)
                self.assertTrue(backend.entered.wait(3))
                short = self.submit(broker, [9], 2)
                with self.assertRaises(ServiceError) as busy:
                    broker.set_policy(dict(policy="serial"))
                self.assertEqual(busy.exception.status, 409)
                backend.release.set()
                self.assertEqual(self.events(broker, long)[-1]["status"], "completed")
                self.assertEqual(self.events(broker, short)[-1]["status"], "completed")
                self.assertEqual([marker for marker, _ in backend.calls], expected)

    def test_quota_pending_limit_cancel_and_permanent_capacity_rejection(self):
        broker, backend = self.broker(Backend(pause_at=1), kv_budget_tokens=5, max_pending=1)
        active = self.submit(broker, [2, 3], 4)
        self.assertTrue(backend.entered.wait(3))
        waiting = self.submit(broker, [8], 5)
        with self.assertRaises(ServiceError) as full:
            self.submit(broker, [7], 1)
        self.assertEqual(full.exception.status, 429)
        self.assertEqual(broker.health()["reserved_kv_tokens"], 5)
        broker.cancel(active)
        backend.release.set()
        cancelled = self.events(broker, active)
        self.assertEqual([e["type"] for e in cancelled], ["terminal"])
        self.assertEqual(cancelled[0]["status"], "cancelled")
        self.assertEqual(broker.cancel(active)["status"], "cancelled")
        self.assertEqual(self.events(broker, waiting)[-1]["status"], "completed")
        impossible = self.events(broker, self.submit(broker, [1, 2], 5))[-1]
        self.assertEqual((impossible["status"], impossible["error_code"]),
                         ("capacity_rejected", "kv_capacity"))
        health = broker.health()
        self.assertEqual((health["live"], health["reserved_kv_tokens"],
                          health["peak_reserved_kv_tokens"]), (0, 0, 5))

    def test_expiry_discards_inflight_result_and_pending_work(self):
        now = [100.0]
        broker, backend = self.broker(Backend(pause_at=1), clock=lambda: now[0])
        active = self.submit(broker, [5], 2, timeout_seconds=2)
        self.assertTrue(backend.entered.wait(3))
        waiting = self.submit(broker, [8], 2, timeout_seconds=1)
        now[0] += 3
        backend.release.set()
        for rid in (active, waiting):
            final = self.events(broker, rid)[-1]
            self.assertEqual((final["status"], final["token_ids"]), ("timeout", []))
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(broker.health()["reserved_kv_tokens"], 0)

    def test_allocator_stats_are_sampled_and_reset_only_between_cases(self):
        class MeasuredBackend(Backend):
            def __init__(self):
                super().__init__(pause_at=1)
                self.reads, self.resets = 0, 0
                self.peaks = (600, 1000)

            def cuda_allocator_stats(self):
                self.reads += 1
                return dict(device="test", allocated_bytes=100, reserved_bytes=250,
                            peak_allocated_bytes=self.peaks[0], peak_reserved_bytes=self.peaks[1])

            def reset_cuda_peaks(self):
                self.resets += 1
                self.peaks = (100, 250)

        broker, backend = self.broker(MeasuredBackend())
        self.assertEqual(broker.health()["cuda_allocator"]["peak_reserved_bytes"], 1000)
        rid = self.submit(broker, [5], 3)
        self.assertTrue(backend.entered.wait(3))
        self.assertIsNone(broker.health()["cuda_allocator"])
        with self.assertRaises(ServiceError):
            broker.set_policy(dict(policy="serial"))
        backend.release.set()
        self.assertEqual(self.events(broker, rid)[-1]["status"], "completed")
        self.assertEqual((backend.reads, backend.resets), (1, 0))
        switched = broker.set_policy(dict(policy="serial"))
        self.assertEqual(switched["cuda_allocator"], dict(device="test", allocated_bytes=100,
                         reserved_bytes=250, peak_allocated_bytes=100, peak_reserved_bytes=250))
        self.assertEqual((backend.reads, backend.resets), (2, 1))
        self.assertEqual(broker.health()["cuda_allocator"]["allocated_bytes"], 100)
        self.assertEqual(backend.resets, 1)

    def test_natural_eos_and_oom_release_only_the_affected_request(self):
        broker, backend = self.broker()
        oom = self.events(broker, self.submit(broker, [250], 4))[-1]
        self.assertEqual((oom["status"], oom["error_code"]), ("resource_exhausted", "cuda_oom"))
        self.assertEqual(backend.oom_calls, 1)
        stopped = self.events(broker, self.submit(broker, [14], 4, ignore_eos=False))[-1]
        self.assertEqual((stopped["finish_reason"], stopped["token_ids"]), ("stop", [15]))
        self.assertEqual(broker.health()["reserved_kv_tokens"], 0)

    def test_disconnected_consumer_cancels_paused_decode_without_exposing_next_token(self):
        broker, backend = self.broker(Backend(pause_at=2))
        rid = self.submit(broker, [5], 8)
        with broker.subscribe(rid) as events:
            first = next(events)
            self.assertEqual((first["ordinal"], first["token_id"]), (1, 6))
            self.assertTrue(backend.entered.wait(3))
        self.assertTrue(broker.get(rid)["cancel_requested"])
        backend.release.set()
        final = self.events(broker, rid)[-1]
        self.assertEqual((final["status"], final["token_ids"]), ("cancelled", [6]))
        self.assertEqual(broker.health()["reserved_kv_tokens"], 0)

    def test_terminal_retention_and_invalid_ids(self):
        broker, _ = self.broker(terminal_retention=2)
        for payload in ({"token_ids": [True]}, {"token_ids": [256]}, {"prompt": "hi", "token_ids": [1]},
                        {"token_ids": [1], "temperature": 0.5}, {"token_ids": [1], "max_tokens": 0}):
            with self.subTest(payload=payload), self.assertRaises(ServiceError) as invalid:
                broker.submit(payload)
            self.assertEqual(invalid.exception.status, 422)
        ids = []
        for i in range(4):
            rid = self.submit(broker, [i], 1)
            self.events(broker, rid)
            ids.append(rid)
        self.assertEqual(broker.health()["retained"], 2)
        with self.assertRaises(ServiceError) as expired:
            broker.get(ids[0])
        self.assertEqual(expired.exception.status, 404)

    def test_real_http_frames_arrive_before_terminal_and_stream_consumer_is_exclusive(self):
        broker, backend = self.broker(Backend(pause_at=2), policy="serial")
        server = LocalServer(0)
        server.broker = broker
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

        def request(method, path, body=None):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            self.addCleanup(connection.close)
            connection.request(method, path, body=json.dumps(body) if body is not None else None,
                               headers={"Content-Type": "application/json"})
            return connection.getresponse()

        health = json.load(request("GET", "/health"))
        self.assertEqual((health["ready"], health["pid"]), (True, os.getpid()))
        ack = request("POST", "/requests", {"prompt": "a", "max_tokens": 3, "trace_id": "live"})
        self.assertEqual(ack.status, 202)
        urls = json.load(ack)
        stream = request("GET", urls["stream_url"])
        self.assertEqual(stream.getheader("Content-Type").split(";")[0], "text/event-stream")
        self.assertEqual(stream.readline(), b"event: token\n")
        event = json.loads(stream.readline()[6:])
        self.assertEqual((event["trace_id"], event["ordinal"], event["token_id"]), ("live", 1, 98))
        self.assertEqual(stream.readline(), b"\n")
        self.assertTrue(backend.entered.wait(3))
        duplicate = request("GET", urls["stream_url"])
        self.assertEqual(duplicate.status, 409)
        delete = request("DELETE", urls["cancel_url"])
        self.assertEqual(delete.status, 202)
        backend.release.set()
        self.assertEqual(stream.readline(), b"event: terminal\n")
        final = json.loads(stream.readline()[6:])
        self.assertEqual((final["status"], final["token_ids"], final["text"]), ("cancelled", [98], "98"))
        self.assertEqual(stream.readline(), b"\n")
        self.assertEqual(stream.read(), b"")
        switch = request("POST", "/policy", {"policy": "interleaved", "chunk_size": 256})
        self.assertEqual((switch.status, json.load(switch)["chunk_size"]), (200, 256))


class ModelCacheTests(unittest.TestCase):
    def test_chunked_qwen_cache_matches_uncached_greedy_on_cpu(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            self.skipTest("Qwen3 requires the project's Transformers runtime")
        import torch
        from src.online8_qwen import QwenBackend

        class Tokenizer:
            def __len__(self):
                return 67

            def decode(self, ids, skip_special_tokens=False):
                return " ".join(map(str, ids))

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            config = Qwen3Config(vocab_size=67, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                 pad_token_id=0, eos_token_id=1, max_position_embeddings=128)
            model = Qwen3ForCausalLM(config).cpu().eval()
        prompt = [2, 3, 4, 24, 7]
        expected = []
        with torch.inference_mode():
            for _ in range(4):
                full = torch.tensor([prompt + expected])
                logits = model(input_ids=full, use_cache=False).logits[0, -1]
                expected.append(int(logits.argmax()))

        broker = OnlineBroker(QwenBackend(model, Tokenizer(), {"model": "tiny CPU Qwen3"}),
                              Limits(), "interleaved", 2)
        broker.start()
        self.addCleanup(broker.close)
        rid = broker.submit(dict(token_ids=prompt, max_tokens=4, ignore_eos=True))["request_id"]
        with broker.subscribe(rid) as events:
            final = [event for event in events if event is not None][-1]
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(final["token_ids"], expected)
        self.assertEqual([s["input_tokens"] for s in final["prefill_spans"]], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()

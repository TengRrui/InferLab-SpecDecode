import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.bench_decode import choose_k, decode


PROMPT = [8, 9]
EOS = 0


class ControlledModel:
    """Predict by the exact prefix stored in CachedQwen's real DynamicCache."""

    device = torch.device("cpu")

    def __init__(self, sequence=(), overrides=None):
        self.next_ids = {tuple(sequence[:i]): token for i, token in enumerate(sequence)}
        self.next_ids.update(overrides or {})
        self.calls = []

    def __call__(self, *, input_ids, past_key_values, logits_to_keep, **kwargs):
        self.calls.append(input_ids[0].tolist())
        start = past_key_values.get_seq_length()
        keys = input_ids.reshape(1, 1, -1, 1)
        full, _ = past_key_values.update(keys, keys, 0)
        prefix = full.flatten().tolist()
        positions = range(start, len(prefix)) if logits_to_keep == 0 else [len(prefix) - 1]
        predictions = [self.next_ids.get(tuple(prefix[len(PROMPT):p + 1]), 7) for p in positions]
        logits = torch.full((1, len(predictions), 10), -3.0)
        logits[0, torch.arange(len(predictions)), predictions] = 5.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def run(target, draft, k, cap, **kwargs):
    return decode(target, draft, PROMPT, k=k, max_new_tokens=cap, eos_ids=[EOS], **kwargs)


class BenchDecodeTests(unittest.TestCase):
    def test_direct_uses_prefill_then_one_target_forward_per_token(self):
        target, draft = ControlledModel([1, 2, EOS]), ControlledModel()
        with patch("src.bench_decode.summarize_logits", side_effect=AssertionError("untimed diagnostic")):
            result = run(target, draft, 0, 8)
        self.assertEqual(result["output_ids"], [1, 2, EOS])
        self.assertEqual((result["target_prefill_calls"], result["draft_prefill_calls"]), (1, 0))
        self.assertEqual([r["verify_calls"] for r in result["rounds"]], [0, 1, 1])
        self.assertEqual([r["direct"] for r in result["rounds"]], [1, 2, EOS])
        self.assertTrue(result["rounds"][0]["first_row_from_prefill"])
        self.assertEqual(target.calls, [PROMPT, [1], [2]])
        self.assertEqual(draft.calls, [])
        self.assertNotIn("verify_ms", result["rounds"][0])
        self.assertNotIn("target_top2", result["rounds"][0])

    def test_all_accepted_replays_last_candidate_and_bonus_in_one_draft_call(self):
        expected = [1, 2, 3, 4, 5, EOS]
        target, draft = ControlledModel(expected), ControlledModel(expected)
        result = run(target, draft, 2, 12, diagnostic=True, profile=True)
        first, second = result["rounds"]
        self.assertEqual(result["output_ids"], expected)
        self.assertEqual(target.calls, [PROMPT, [1, 2], [3, 4, 5]])
        self.assertEqual(draft.calls, [PROMPT, [1], [2, 3], [4]])
        self.assertEqual([r["draft_calls"] for r in (first, second)], [1, 2])
        self.assertEqual([r["bonus"] for r in (first, second)], [3, EOS])
        self.assertEqual(second["cache_before"], {"target": 4, "draft": 3})
        self.assertEqual(second["verification_input_ids"], [3, 4, 5])
        self.assertEqual(second["prefix_ids"], [*PROMPT, 1, 2, 3])
        self.assertEqual(second["pending_at_start"], 3)
        self.assertFalse(second["first_row_from_prefill"])
        self.assertEqual([s["argmax"] for r in (first, second) for s in r["target_top2"]], expected)
        self.assertEqual((result["target_prefill_calls"], result["draft_prefill_calls"]), (1, 1))
        self.assertGreaterEqual(result["target_prefill_ms"], 0)
        self.assertGreaterEqual(result["draft_prefill_ms"], 0)
        for r in (first, second):
            self.assertEqual((r["accepted"], r["proposed"], r["verify_calls"]), (2, 2, 1))
            self.assertGreaterEqual(r["draft_ms"], 0)
            self.assertGreaterEqual(r["verify_ms"], 0)
            self.assertNotIn("policy_draft_ms", r)

    def test_fixed_k_rejects_and_rolls_back_to_the_target_prefix(self):
        expected = [1, 2, 3, 4, 5, EOS]
        for k in (1, 2, 4, 8):
            with self.subTest(k=k):
                target = ControlledModel(expected)
                draft = ControlledModel(expected, {(1,): 6, (1, 2, 3, 4): 7})
                result = run(target, draft, k, 10, diagnostic=True)
                self.assertEqual(result["output_ids"], expected)
                self.assertEqual([s["argmax"] for r in result["rounds"] for s in r["target_top2"]], expected)
                for r in result["rounds"]:
                    self.assertEqual(r["k"], k)
                    self.assertEqual(r["proposed"], len(r["candidates"]))
                    if r["candidates"][-1] != EOS:
                        self.assertEqual(r["proposed"], min(k, 10 - r["committed_before"]))
                if k >= 2:
                    first = result["rounds"][0]
                    self.assertEqual((first["accepted"], first["correction"]), (1, 2))
                    self.assertEqual(first["cache_after_crop"], {"target": 3, "draft": 3})

    def test_eos_and_remaining_budget_count_only_actual_proposals(self):
        for draft_seq, cap, want in (([1, EOS], 8, [1, EOS]), ([1, 2, 3], 2, [1, 2])):
            with self.subTest(cap=cap):
                result = run(ControlledModel(draft_seq), ControlledModel(draft_seq), 8, cap)
                step, = result["rounds"]
                self.assertEqual(result["output_ids"], want)
                self.assertEqual((step["k"], step["proposed"], step["accepted"]), (8, 2, 2))
                self.assertIsNone(step["bonus"])

    def test_disabling_after_correction_or_bonus_reuses_the_target_cache(self):
        expected = [1, 2, 3, 4, EOS]
        policy = dict(start_k=2, explore_rounds=1, draft_ms=10, verify_ms=10, target_ms=1,
                      online_weight=0, margin=0)
        for draft_seq, first_commit, pending in (([EOS], 1, 1), (expected, 3, 3)):
            with self.subTest(first_commit=first_commit):
                target, draft = ControlledModel(expected), ControlledModel(draft_seq)
                result = run(target, draft, 2, 12, policy=policy, diagnostic=True)
                first, *tail = result["rounds"]
                self.assertEqual(result["output_ids"], expected)
                self.assertEqual(first["proposed"], min(2, len(draft_seq)))
                self.assertEqual(first["committed"], expected[:first_commit])
                self.assertEqual(first["verify_calls"], 1)
                self.assertEqual(tail[0]["verification_input_ids"], [pending])
                self.assertEqual(tail[0]["pending_at_start"], pending)
                self.assertFalse(tail[0]["first_row_from_prefill"])
                self.assertEqual([r["direct"] for r in tail], expected[first_commit:])
                self.assertTrue(all((r["k"], r["verify_calls"], r["draft_calls"]) == (0, 1, 0) for r in tail))
                self.assertEqual(len(draft.calls), 1 + first["draft_calls"])
                self.assertGreaterEqual(first["policy_draft_ms"], 0)
                self.assertGreaterEqual(first["policy_verify_ms"], 0)
                self.assertNotIn("policy_verify_ms", tail[0])

    def test_policy_uses_online_costs_and_keeps_direct_mode_after_shutdown(self):
        policy = dict(start_k=2, explore_rounds=1, draft_ms=0.1, verify_ms=1, target_ms=1, margin=0)
        fast = dict(k=2, proposed=2, accepted=2, verify_calls=1)
        slow = dict(fast, policy_draft_ms=8, policy_verify_ms=9)
        self.assertEqual(choose_k([], policy), 2)
        self.assertEqual(choose_k([fast], policy), 8)
        self.assertEqual(choose_k([slow], policy), 0)
        self.assertEqual(choose_k([slow], dict(policy, online_weight=0)), 8)
        self.assertEqual(choose_k([dict(fast, accepted=0)], policy), 0)
        self.assertEqual(choose_k([fast], policy, remaining=1), 0)
        self.assertEqual(choose_k([fast, dict(k=0)], policy), 0)

    def test_diagnostic_replays_a_measured_adaptive_schedule(self):
        expected = [1, 2, 3, 4, 5, EOS]
        policy = dict(start_k=2, draft_ms=100, verify_ms=100, target_ms=1, margin=0,
                      replay_ks=[1, 2, 0])
        result = run(ControlledModel(expected), ControlledModel(expected), 2, 10,
                     policy=policy, diagnostic=True)
        self.assertEqual([r["k"] for r in result["rounds"]], [1, 2, 0])
        self.assertEqual(result["output_ids"], expected)


    def test_prefill_rejection_skips_forwards_and_replays_only_the_correction(self):
        sequence = [1, 2, 3, EOS]
        def models():
            return ControlledModel(sequence), ControlledModel(sequence, {(): 6})
        target_old, draft_old = models()
        target_new, draft_new = models()
        old = run(target_old, draft_old, 4, 10, diagnostic=True)
        new = run(target_new, draft_new, 4, 10, diagnostic=True, profile=True, skip_known_rejection=True)
        self.assertEqual(new["output_ids"], old["output_ids"])
        first, second = new["rounds"][:2]
        self.assertTrue(first["prefill_rejection"])
        self.assertEqual((first["proposed"], first["accepted"], first["correction"]), (1, 0, 1))
        self.assertEqual((first["draft_calls"], first["verify_calls"]), (0, 0))
        self.assertEqual(first["verification_input_ids"], [])
        self.assertEqual(first["cache_after_crop"], {"target": len(PROMPT), "draft": len(PROMPT)})
        self.assertEqual(first["target_top2"][0]["argmax"], 1)
        self.assertEqual(second["pending_at_start"], 1)
        self.assertEqual(draft_new.calls[1], [1])
        self.assertEqual(target_new.calls, [PROMPT, *target_old.calls[2:]])
        self.assertEqual(first["verify_ms"], 0)

    def test_prefill_rejection_handles_eos_and_last_output_slot_for_all_k(self):
        for k in (1, 2, 4, 8):
            for sequence, candidate, cap in (([EOS], 5, 8), ([1], EOS, 1)):
                with self.subTest(k=k, sequence=sequence, cap=cap):
                    t, d = ControlledModel(sequence), ControlledModel([candidate])
                    new = run(t, d, k, cap, skip_known_rejection=True)
                    self.assertEqual(new["output_ids"], sequence)
                    self.assertEqual((t.calls, d.calls), ([PROMPT], [PROMPT]))
                    self.assertEqual(new["rounds"][0]["correction"], sequence[0])
                    self.assertEqual(new["stop_reason"], "eos" if sequence[0] == EOS else "budget")

    def test_prefill_match_and_direct_path_keep_the_original_forwards(self):
        for k in (0, 1, 2, 4, 8):
            for draft_ids in ([1, 2, 3, EOS], [1, 6, EOS]):
                models = [(ControlledModel([1, 2, 3, EOS]), ControlledModel(draft_ids)) for _ in (0, 1)]
                old = run(*models[0], k, 8, diagnostic=True)
                new = run(*models[1], k, 8, diagnostic=True, skip_known_rejection=True)
                self.assertEqual(old["output_ids"], new["output_ids"])
                for before, after in zip(models[0], models[1]):
                    self.assertEqual(before.calls, after.calls)

    def test_prefill_switch_keeps_adaptive_exploration_semantics(self):
        policy = dict(start_k=2, explore_rounds=1, draft_ms=10, verify_ms=10, target_ms=1,
                      online_weight=0, margin=0)
        t, d = ControlledModel([1,2,EOS]), ControlledModel([6])
        new = run(t,d,2,8,policy=policy,skip_known_rejection=True)
        self.assertEqual(new["output_ids"], [1,2,EOS])
        self.assertEqual(new["rounds"][0]["verify_calls"],1)
        self.assertEqual([r["k"] for r in new["rounds"]], [2,0,0])


if __name__ == "__main__":
    unittest.main()

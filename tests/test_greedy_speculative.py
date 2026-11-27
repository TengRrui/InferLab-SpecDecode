import unittest

import torch

from src.greedy_speculative import greedy_speculative


PROMPT = [8, 9]
EOS = 0


class TableModel:
    """Return a prescribed next-token logit row for the exact cached prefix."""

    def __init__(self, next_tokens):
        self.next_tokens = next_tokens
        self.cache = []
        self.blocks = []

    @property
    def cache_length(self):
        return len(self.cache)

    def logits(self):
        token = self.next_tokens.get(tuple(self.cache[len(PROMPT):]), 7)
        row = torch.full((10,), -5.0)
        row[token] = 4.0
        return row

    def prefill(self, ids):
        self.cache = list(ids)
        return self.logits()

    def append(self, ids):
        self.blocks.append(list(ids))
        rows = []
        for token in ids:
            self.cache.append(token)
            rows.append(self.logits())
        return torch.stack(rows)

    def crop(self, length):
        del self.cache[length:]


class GreedySpeculativeTests(unittest.TestCase):
    def run_case(self, target_ids, draft_ids, *, limit, k=2):
        target = TableModel(target_ids)
        draft = TableModel(draft_ids)
        result = greedy_speculative(target, draft, PROMPT, k=k, max_new_tokens=limit, eos_token_ids=[EOS])
        self.assertEqual(target.cache, draft.cache)
        return result, target

    def test_first_rejection_replays_correction_with_next_block(self):
        result, target = self.run_case(
            {(): 1, (1,): 2},
            {(): 4, (4,): 5, (1,): 2},
            limit=2,
        )
        first, second = result["rounds"]
        self.assertEqual(result["output_token_ids"], [1, 2])
        self.assertEqual(first["candidates"], [4, 5])
        self.assertEqual(first["first_candidate_score_position"], 1)
        self.assertEqual(first["matched"], 0)
        self.assertEqual(first["correction_token"], 1)
        self.assertEqual(first["cache_after_crop"], {"draft": 2, "target": 2})
        self.assertEqual(second["pending_at_start"], 1)
        self.assertEqual(second["first_candidate_score_position"], 2)
        self.assertEqual(target.blocks, [[4, 5], [1, 2]])

    def test_middle_rejection_retains_only_accepted_prefix(self):
        result, target = self.run_case(
            {(): 1, (1,): 2}, {(): 1, (1,): 5}, limit=2,
        )
        step, = result["rounds"]
        self.assertEqual(result["output_token_ids"], [1, 2])
        self.assertEqual(step["candidates"], [1, 5])
        self.assertEqual(step["target_argmax"][:2], [1, 2])
        self.assertEqual(step["matched"], 1)
        self.assertEqual(step["correction_token"], 2)
        self.assertEqual(step["cache_after_forward"], {"draft": 4, "target": 4})
        self.assertEqual(target.cache, [8, 9, 1])
        self.assertEqual(step["pending_at_end"], 2)

    def test_all_accepted_commits_bonus_from_final_block_row(self):
        result, target = self.run_case(
            {(): 1, (1,): 2, (1, 2): 3}, {(): 1, (1,): 2}, limit=3,
        )
        step, = result["rounds"]
        self.assertEqual(result["output_token_ids"], [1, 2, 3])
        self.assertEqual(target.blocks, [[1, 2]])
        self.assertEqual(step["matched"], 2)
        self.assertEqual(step["bonus_token"], 3)
        self.assertEqual(step["pending_at_end"], 3)
        self.assertEqual(target.cache, [8, 9, 1, 2])

    def test_consecutive_rollbacks_never_reuse_rejected_tokens(self):
        result, target = self.run_case({(): 1, (1,): 2, (1, 2): 3}, {}, limit=3)
        self.assertEqual(result["output_token_ids"], [1, 2, 3])
        self.assertEqual([turn["matched"] for turn in result["rounds"]], [0, 0, 0])
        self.assertEqual([turn["cache_after_crop"]["target"] for turn in result["rounds"]], [2, 3, 4])
        self.assertEqual(target.blocks, [[7, 7], [1, 7, 7], [2, 7]])
        self.assertEqual(target.cache, [8, 9, 1, 2])

    def test_k_one(self):
        result, target = self.run_case({(): 1, (1,): 2}, {(): 1}, limit=2, k=1)
        self.assertEqual(target.blocks, [[1]])
        self.assertEqual(result["output_token_ids"], [1, 2])

    def test_accepted_eos_truncates_candidates_and_suppresses_bonus(self):
        result, target = self.run_case({(): 1, (1,): EOS}, {(): 1, (1,): EOS}, limit=7, k=4)
        self.assertEqual(result["output_token_ids"], [1, EOS])
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(target.blocks, [[1, EOS]])
        self.assertIsNone(result["rounds"][0]["bonus_token"])
        self.assertIsNone(result["rounds"][0]["pending_at_end"])

    def test_correction_eos_stops_immediately(self):
        result, target = self.run_case({(): EOS}, {(): 1, (1,): 2}, limit=7)
        self.assertEqual(result["output_token_ids"], [EOS])
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(result["rounds"][0]["correction_token"], EOS)
        self.assertEqual(target.cache, PROMPT)

    def test_bonus_eos_stops_immediately(self):
        result, _ = self.run_case({(): 1, (1,): EOS}, {(): 1}, limit=7, k=1)
        self.assertEqual(result["output_token_ids"], [1, EOS])
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(result["rounds"][0]["bonus_token"], EOS)

    def test_a_rejected_draft_eos_does_not_stop_the_target(self):
        result, target = self.run_case({(): 1, (1,): EOS}, {(): EOS, (1,): EOS}, limit=7)
        self.assertEqual(result["output_token_ids"], [1, EOS])
        self.assertEqual(target.blocks, [[EOS], [1, EOS]])

    def test_one_remaining_slot_caps_proposal_and_suppresses_bonus(self):
        result, target = self.run_case(
            {(): 1, (1,): 2, (1, 2): 3, (1, 2, 3): 4},
            {(): 1, (1,): 2, (1, 2, 3): 4},
            limit=4,
        )
        self.assertEqual(result["output_token_ids"], [1, 2, 3, 4])
        self.assertEqual(result["stop_reason"], "budget")
        self.assertEqual(target.blocks, [[1, 2], [3, 4]])
        self.assertEqual(result["rounds"][-1]["candidates"], [4])
        self.assertIsNone(result["rounds"][-1]["bonus_token"])

"""Batch-one greedy speculative decoding with independent, crop-able KV caches."""

import torch

from src.logits import summarize_logits


def greedy_speculative(target, draft, input_ids, *, k, max_new_tokens, eos_token_ids):
    if not input_ids or k <= 0 or max_new_tokens <= 0:
        raise ValueError("A non-empty prompt, positive K and positive output budget are required")

    eos = set(eos_token_ids)
    target_next = target.prefill(input_ids)
    draft_next = draft.prefill(input_ids)
    pending = None
    output = []
    rounds = []

    while len(output) < max_new_tokens:
        prefix_length = len(input_ids) + len(output)
        remaining = max_new_tokens - len(output)
        before = {"draft": draft.cache_length, "target": target.cache_length}
        pending_at_start = pending
        if pending_at_start is not None:
            draft_next = draft.append([pending_at_start])[-1]

        candidates = []
        for _ in range(min(k, remaining)):
            token = int(draft_next.argmax().item())
            candidates.append(token)
            draft_next = draft.append([token])[-1]
            if token in eos:
                break

        block = candidates if pending_at_start is None else [pending_at_start, *candidates]
        block_logits = target.append(block)
        # Logits at token position p predict p + 1. Candidate zero uses
        # prefix_length - 1: the prefill row or the row of the pending token.
        verification = (
            torch.cat((target_next.unsqueeze(0), block_logits), dim=0)
            if pending_at_start is None
            else block_logits
        )
        choices = summarize_logits(verification)
        target_ids = [row["argmax"] for row in choices]
        matched = next(
            (i for i, (candidate, expected) in enumerate(zip(candidates, target_ids))
             if candidate != expected),
            len(candidates),
        )
        committed = candidates[:matched]
        correction = None
        bonus = None
        if matched < len(candidates):
            correction = target_ids[matched]
        elif matched < remaining and candidates[-1] not in eos:
            bonus = target_ids[-1]

        pending = correction if correction is not None else bonus
        if pending is not None:
            committed.append(pending)

        after_forward = {"draft": draft.cache_length, "target": target.cache_length}
        keep = prefix_length + matched
        draft.crop(keep)
        target.crop(keep)
        output.extend(committed)
        rounds.append({
            "round": len(rounds) + 1,
            "committed_before": prefix_length - len(input_ids),
            "prefix_length": prefix_length,
            "first_candidate_score_position": prefix_length - 1,
            "pending_at_start": pending_at_start,
            "cache_before": before,
            "candidates": candidates,
            "verification_input_ids": block,
            "target_argmax": target_ids,
            "target_logits_top2": choices,
            "matched": matched,
            "correction_token": correction,
            "bonus_token": bonus,
            "committed": committed,
            "committed_output": output.copy(),
            "cache_after_forward": after_forward,
            "cache_after_crop": {"draft": draft.cache_length, "target": target.cache_length},
            "pending_at_end": pending,
        })
        if output[-1] in eos:
            break

    return {
        "output_token_ids": output,
        "stop_reason": "eos" if output[-1] in eos else "budget",
        "rounds": rounds,
    }

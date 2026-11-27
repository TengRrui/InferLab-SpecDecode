"""Batch-one cached greedy decoding for the target, fixed K and adaptive K."""

import time

import torch

from src.cached_qwen import CachedQwen
from src.logits import summarize_logits


SPECULATIVE_K = (1, 2, 4, 8)


def choose_k(rounds, policy, remaining=None):
    """Use only prior rounds of this request and the supplied development costs.

    With p = sum(accepted) / sum(proposed), an unbounded round commits an
    estimated 1 + p + ... + p**K tokens for verify_ms + K * draft_ms.
    A final round cannot emit a bonus beyond the output budget. A score must
    exceed (1 + margin) / target_ms to beat direct generation. Ties favor
    the cheaper, smaller block. Once direct is selected it stays selected.
    """
    start = policy["start_k"]
    if remaining == 0 or start == 0 or (rounds and rounds[-1]["k"] == 0):
        return 0
    if not rounds or len(rounds) < policy.get("explore_rounds", 2):
        return start

    window = policy.get("window", 4)
    if window < 1:
        raise ValueError("The acceptance/cost window must contain at least one round")
    recent = rounds[-window:]
    p = sum(r["accepted"] for r in recent) / sum(r["proposed"] for r in recent)
    draft_ms, verify_ms = policy["draft_ms"], policy["verify_ms"]
    measured = [r for r in recent if "policy_draft_ms" in r and "policy_verify_ms" in r]
    if measured:
        weight = policy.get("online_weight", 0.5)
        observed_draft = sum(r["policy_draft_ms"] for r in measured) / sum(r["proposed"] for r in measured)
        observed_verify = sum(r["policy_verify_ms"] for r in measured) / sum(r["verify_calls"] for r in measured)
        draft_ms = (1 - weight) * draft_ms + weight * observed_draft
        verify_ms = (1 - weight) * verify_ms + weight * observed_verify

    chosen = 0
    best_rate = (1 + policy["margin"]) / policy["target_ms"]
    for k in SPECULATIVE_K:
        proposed = k if remaining is None else min(k, remaining)
        last_power = proposed if remaining is None else min(proposed, remaining - 1)
        expected_tokens = sum(p ** j for j in range(last_power + 1))
        rate = expected_tokens / (verify_ms + proposed * draft_ms)
        if rate > best_rate:
            chosen, best_rate = k, rate
    return chosen


class _Timings:
    """Collect optional CUDA intervals and resolve them once per request."""

    def __init__(self, profile):
        self.profile = profile
        self.events = []
        self.devices = set()

    def run(self, dest, name, device, fn, *args, online=False):
        if not self.profile and not online:
            return fn(*args)

        cuda = self.profile and torch.device(device).type == "cuda"
        if cuda:
            stream = torch.cuda.current_stream(device)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(stream)
        if online or not cuda:
            start = time.perf_counter()
        value = fn(*args)
        if online or not cuda:
            elapsed = (time.perf_counter() - start) * 1000
        if cuda:
            end.record(stream)
            self.events.append((dest, name, begin, end))
            self.devices.add(stream.device)
        elif self.profile:
            dest[name + "_ms"] = elapsed
        if online:
            dest["policy_" + name + "_ms"] = elapsed
        return value

    def resolve(self):
        for device in self.devices:
            torch.cuda.synchronize(device)
        for dest, name, begin, end in self.events:
            dest[name + "_ms"] = begin.elapsed_time(end)


def _scalar_id(logits, trace):
    index = logits.argmax()
    return int(index.item() if trace is None else trace.readback(index, "item"))


def _prefill(adapter, ids, trace=None):
    logits = adapter.prefill(ids)
    # Materialize the already-needed first choice here, so queued prefill work
    # is charged to prefill even by the adaptive policy's host clock.
    return _scalar_id(logits, trace), logits


def _propose(draft, first_id, catch_up, limit, eos, trace=None):
    calls = 0
    token = first_id
    if catch_up:
        token = _scalar_id(draft.append(catch_up)[-1], trace)
        calls = 1
    candidates = [token]
    while len(candidates) < limit and token not in eos:
        token = _scalar_id(draft.append([token])[-1], trace)
        calls += 1
        candidates.append(token)
    return candidates, calls


def _verify(target, block, trace=None):
    rows = target.append(block)
    indices = rows.argmax(dim=-1)
    return (indices.tolist() if trace is None else trace.readback(indices, "tolist")), rows


def _cache_lengths(target, draft):
    return {"target": target.cache_length, "draft": None if draft is None else draft.cache_length}


@torch.inference_mode()
def decode(target_model, draft_model, input_ids, *, max_new_tokens, eos_ids, k,
           policy=None, profile=False, diagnostic=False, trace=None, skip_known_rejection=False):
    """Generate output IDs with a fresh KV cache per active model and request.

    With a policy, start_k overrides fixed k. Only adaptive speculative rounds
    read a host clock around the already-required token ID transfers. The
    independent profile uses CUDA events (host time on CPU) and includes the
    replay of uncached committed tokens in the following round's model cost.
    Diagnostic replay can supply the original per-round decisions in replay_ks.
    For fixed K, skip_known_rejection can use both prefill argmax IDs to reject
    the first candidate before either cache has advanced beyond the prompt.
    """
    if torch.is_tensor(input_ids):
        if input_ids.ndim == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids[0]
        if input_ids.ndim != 1:
            raise ValueError("Expected one flat prompt or a batch of one prompt")
        input_ids = input_ids.tolist()
    else:
        input_ids = list(input_ids)
    if not input_ids or max_new_tokens < 0:
        raise ValueError("A nonempty prompt and a nonnegative output budget are required")
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
    replay = policy.get("replay_ks") if policy is not None and diagnostic else None
    selected = policy["start_k"] if policy is not None else k
    if replay:
        selected = replay[0]
    if selected not in (0, *SPECULATIVE_K):
        raise ValueError("K must be 0, 1, 2, 4 or 8")

    output, rounds = [], []
    result = dict(output_ids=output, rounds=rounds, stop_reason="budget",
                  target_prefill_calls=0, draft_prefill_calls=0)
    if profile:
        result.update(target_prefill_ms=0.0, draft_prefill_ms=0.0)
    if max_new_tokens == 0:
        return result

    timings = _Timings(profile)
    run = timings.run if trace is None else trace.instrument(timings.run)
    target = CachedQwen(target_model)
    if trace is not None:
        target = trace.observe(target, "target")
    target_first, anchor = run(result, "target_prefill", target.device, _prefill, target, input_ids, trace)
    first_top2 = summarize_logits(anchor.unsqueeze(0))[0] if diagnostic else None
    del anchor
    result["target_prefill_calls"] = 1
    draft, draft_first = None, None
    if selected:
        draft = CachedQwen(draft_model)
        if trace is not None:
            draft = trace.observe(draft, "draft")
        draft_first, anchor = run(result, "draft_prefill", draft.device, _prefill, draft, input_ids, trace)
        del anchor
        result["draft_prefill_calls"] = 1
    if trace is not None:
        trace.prefilled(target, draft, target_first, draft_first)

    pending = None
    draft_catch_up = []
    while len(output) < max_new_tokens:
        remaining = max_new_tokens - len(output)
        if trace is not None:
            trace.begin_round(selected, pending, draft_catch_up, remaining, len(output), target, draft)
        if selected and policy is not None and rounds:
            if trace is not None:
                decision = trace.begin("policy_decision")
            if replay is not None and len(rounds) < len(replay):
                selected = replay[len(rounds)]
            else:
                selected = choose_k(rounds, policy, remaining)
            if trace is not None:
                trace.decided(decision, selected)
        first = pending is None
        step = dict(k=selected, proposed=0, accepted=0, correction=None, bonus=None, direct=None,
                    draft_calls=0, verify_calls=0, first_row_from_prefill=first)
        if profile:
            step.update(draft_ms=0.0, verify_ms=0.0)
        if diagnostic:
            step.update(committed_before=len(output), prefix_ids=input_ids + output,
                        pending_at_start=pending, cache_before=_cache_lengths(target, draft))

        online = policy is not None and selected > 0
        # Both models have already returned their first greedy ID to the host.
        # A mismatch commits only target_first. Neither KV needs to advance until
        # the next round consumes that correction as pending.
        prefill_rejection = first and skip_known_rejection and selected > 0 and policy is None and draft_first != target_first
        if prefill_rejection:
            step["prefill_rejection"] = True
            candidates = [draft_first]
        elif selected:
            candidates, step["draft_calls"] = run(
                step, "draft", draft.device, _propose, draft, draft_first, draft_catch_up,
                min(selected, remaining), eos, trace, online=online,
            )
        else:
            candidates = []
            if trace is not None and draft is not None:
                trace.before_direct(target, draft)
            draft = None

        block = candidates if first else [pending, *candidates]
        if prefill_rejection:
            block = []
        if block:
            choices, rows = run(step, "verify", target.device, _verify, target, block, trace, online=online)
            step["verify_calls"] = 1
        else:
            choices, rows = [], None
        if first:
            choices.insert(0, target_first)
        if diagnostic:
            step["cache_after_forward"] = _cache_lengths(target, draft)

        if trace is not None:
            commit = trace.begin("commit", target.device)
        if selected:
            proposed = len(candidates)
            matched = next((i for i, token in enumerate(candidates) if token != choices[i]), proposed)
            step.update(proposed=proposed, accepted=matched)
            committed = candidates[:matched]
            pending = None
            if matched < proposed:
                pending = step["correction"] = choices[matched]
                keep = len(input_ids) + len(output) + matched
                if block:
                    if trace is not None:
                        rollback = trace.begin("rollback", target.device)
                    target.crop(keep)
                    if matched < proposed - 1:
                        draft.crop(keep)
                    if trace is not None:
                        trace.end(rollback)
                draft_catch_up = [pending]
            elif matched < remaining and candidates[-1] not in eos:
                pending = step["bonus"] = choices[-1]
                # Generating a candidate does not materialize its own KV.
                # Append the final accepted candidate and bonus together if
                # this request actually needs another speculative round.
                draft_catch_up = [candidates[-1], pending]
            if pending is not None:
                committed.append(pending)
        else:
            pending = step["direct"] = choices[0]
            committed = [pending]

        if diagnostic:
            actual = [first_top2] if first else []
            count = len(committed) - len(actual)
            if count:
                actual.extend(summarize_logits(rows[:count]))
            step.update(candidates=candidates, verification_input_ids=block, target_choices=choices,
                        committed=committed, target_top2=actual, cache_after_crop=_cache_lengths(target, draft))
        del rows
        output.extend(committed)
        rounds.append(step)
        if trace is not None:
            trace.end(commit)
            trace.finish_round(step, candidates, block, committed, target, draft, pending)
        if output[-1] in eos:
            result["stop_reason"] = "eos"
            break

    if trace is not None:
        trace.cache_snapshot("request_end", target, draft)
    if profile:
        timings.resolve()
    return result

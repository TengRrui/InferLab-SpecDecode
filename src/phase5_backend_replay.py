"""Repeat the two observed greedy boundaries with new target KV histories."""

from collections import Counter

import torch

from scripts.backend_bench import eos_ids, first_difference, read, request, save, source, through_eos
from src.phase5_backend import MarlinLinear


def observed_boundaries(directory, cases):
    result = {}
    for case_id, r in (("holdout-qa-128", 0), ("holdout-code-128", 2)):
        observed = {}
        paths = {}
        for backend in ("autoawq", "marlin"):
            path = directory / "rounds" / f"{r}-{backend}.json"
            receipt = read(path)
            row = next(row for row in receipt["rows"] if row["id"] == case_id)
            if not receipt["complete"] or row["input_ids"] != cases[case_id]["input_ids"]:
                raise ValueError(f"Could not align the prompt with the completed measurement {path}")
            paths[backend] = source(path)
            observed[backend] = row["output_ids"]
        difference = first_difference(observed["autoawq"], observed["marlin"])
        if difference is None:
            raise ValueError(f"The selected receipts contain no first divergence for {case_id}")
        position = difference["position"]
        prefix = observed["autoawq"][:position]
        result[case_id] = dict(position=position, shared_output_prefix=prefix,
                               tracked_ids=[difference["reference_id"], difference["observed_id"]],
                               observed_round=r, source_receipts=paths,
                               first_eos_in_shared_prefix=through_eos(prefix, eos_ids())[1])
    return result


def boundary_scores(row, tracked, gpu_id):
    top, top_ids = row.float().topk(2)
    a, b = (row[i].item() for i in tracked)
    return dict(argmax=gpu_id, top2_ids=top_ids.tolist(), top2_logits=top.tolist(),
                top2_margin=(top[0].item() - top[1].item()), tracked_ids=tracked,
                tracked_logits=[a, b], baseline_id_minus_marlin_id_score=a - b)


def same_prefix(model, input_ids, spec, *, whole=False):
    from src.cached_qwen import CachedQwen

    torch.cuda.synchronize()
    adapter = CachedQwen(model)
    prefix = spec["shared_output_prefix"]
    if whole:
        row = adapter.prefill(input_ids + prefix)
        earlier = None
    else:
        row = adapter.prefill(input_ids)
        earlier = []
        for token in prefix:
            # Match the ordinary host-visible choice at each preceding position
            # while feeding the same specified token to both backends.
            earlier.append(row.argmax().item())
            del row
            row = adapter.append([token])[-1]
    choice = row.argmax().item()
    return dict(**boundary_scores(row.detach().cpu(), spec["tracked_ids"], choice),
                cache_length=adapter.cache_length, preceding_argmax_ids=earlier)


def workspace_snapshot(model):
    workspaces = [layer.workspace for layer in model.modules() if isinstance(layer, MarlinLinear)]
    if not workspaces:
        return None
    torch.cuda.synchronize()
    words = torch.stack(workspaces).cpu()
    return dict(layer_count=len(workspaces), words_per_layer=words.shape[1], dtype=str(words.dtype),
                sm_count=torch.cuda.get_device_properties(workspaces[0].device).multi_processor_count,
                nonzero_words=torch.count_nonzero(words).item(),
                layers_with_nonzero_words=words.ne(0).any(1).sum().item())


def counts(trials):
    return {
        "free_boundary_ids": dict(Counter(r["free_boundary"]["argmax"] for r in trials)),
        "teacher_forced_boundary_ids": dict(Counter(r["same_prefix_cached"]["argmax"] for r in trials)),
        "free_runs_with_shared_prefix": sum(r["free_used_shared_prefix"] for r in trials),
        "free_first_difference_positions_vs_oracle": dict(Counter(
            "exact" if r["free_first_difference"] is None else str(r["free_first_difference"]["position"])
            for r in trials)),
    }


def replay_boundaries(model, args, cases, info, out):
    cases = {c["id"]: c for c in cases}
    directory = args.measurement_dir.expanduser().resolve()
    specs = observed_boundaries(directory, cases)
    path = directory / "rounds" / f"2-{args.backend}.json"
    original = read(path)
    archived = {r["id"]: r for r in original["rows"]}
    result = dict(environment=info, repeats_per_case=args.repeats, overall_budget=args.tokens,
                  method="The warmup and the first six requests use the ordinary timing path. "
                         "Each subsequent trial uses an independent greedy cache and an independent "
                         "teacher-forced cache. Candidate scores are taken after the greedy ID is chosen. "
                         "Whole-prefix forwards use one new cache per distinct pair of observed boundary IDs.",
                  formal_r2_source=source(path), specs=specs, r2_warmup_ids={}, r2_replay=[], trials={})
    for key in original["environment"]["warm_ids"]:
        result["r2_warmup_ids"][key] = request(model, cases[key]["input_ids"], 2)["output_ids"]
    result["warm_ids_match_r2"] = result["r2_warmup_ids"] == original["environment"]["warm_ids"]
    for key in original["prompt_order"]:
        got = request(model, cases[key]["input_ids"], args.tokens)["output_ids"]
        result["r2_replay"].append(dict(
            id=key, output_ids=got, archived_backend_ids=archived[key]["output_ids"],
            first_difference_vs_r2_backend=first_difference(archived[key]["output_ids"], got),
            first_difference_vs_oracle=first_difference(cases[key]["reference_ids"], got)))
    result["workspace_after_r2"] = workspace_snapshot(model)
    output = out / f"boundary-replay-{args.backend}.json"
    result["trials"] = {key: [] for key in specs}
    seen = {key: set() for key in specs}
    save(output, result)
    for trial in range(args.repeats):
        order = list(specs) if trial % 2 == 0 else list(reversed(specs))
        for key in order:
            c, spec = cases[key], specs[key]
            position = spec["position"]
            free = request(model, c["input_ids"], args.tokens, capture_decode_position=position)
            ids = free["output_ids"]
            scores = boundary_scores(free.pop("captured_logits"), spec["tracked_ids"], ids[position])
            cached = same_prefix(model, c["input_ids"], spec)
            pair = (ids[position], cached["argmax"])
            whole = None
            if pair not in seen[key]:
                whole = same_prefix(model, c["input_ids"], spec, whole=True)
                seen[key].add(pair)
            result["trials"][key].append(dict(
                trial=trial, free_ids=ids, free_first_difference=first_difference(c["reference_ids"], ids),
                free_used_shared_prefix=ids[:position] == spec["shared_output_prefix"], free_boundary=scores,
                same_prefix_cached=cached, same_prefix_whole_for_new_pair=whole))
        result["counts"] = {key: counts(trials) for key, trials in result["trials"].items()}
        save(output, result)
        print(args.backend, "boundary replay", trial + 1, result["counts"], flush=True)
    result["workspace_after_trials"] = workspace_snapshot(model)
    result["complete"] = True
    save(output, result)

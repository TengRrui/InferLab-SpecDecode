"""Target-only, batch-one HF benchmark. Run from the project root after sourcing scripts/env.sh."""

import argparse
import gzip
import json
import os
import platform
import statistics
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/phase5/backend"
OUT = Path(os.environ.get("INFERLAB_BACKEND_RESULTS") or DEFAULT_OUT).expanduser().resolve()
INPUTS = ROOT / "data/phase3/inputs.jsonl"
ORACLES = ROOT / "results/phase3/oracle"
BACKENDS = ("autoawq", "marlin", "prefill-dequant")
MIB = 1024 ** 2


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}-{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cases(budget):
    rows = [json.loads(s) for s in INPUTS.read_text(encoding="utf-8").splitlines() if s.strip()]
    cases = []
    for row in rows:
        if row["split"] != "holdout" or row["task"] not in ("qa", "code"):
            continue
        oracle_path = ORACLES / f"{row['id']}-fixed.json"
        oracle = read(oracle_path)
        if (oracle["status"] != "ok" or oracle["input_ids"] != row["input_ids"]
                or oracle["output_ids"] != oracle["direct_ids"] or budget > len(oracle["output_ids"])):
            raise ValueError(f"Input or fixed-output oracle mismatch for {row['id']} at budget {budget}")
        cases.append(dict(id=row["id"], task=row["task"], nominal=row["nominal"],
                          input_ids=row["input_ids"], reference_ids=oracle["output_ids"][:budget],
                          oracle=oracle_path.relative_to(ROOT).as_posix()))
    return sorted(cases, key=lambda case: (case["nominal"], case["task"] != "qa"))


def first_difference(reference, actual):
    for position, (a, b) in enumerate(zip(reference, actual)):
        if a != b:
            return dict(position=position, reference_id=a, observed_id=b)
    if len(reference) != len(actual):
        position = min(len(reference), len(actual))
        return dict(position=position, reference_id=reference[position] if position < len(reference) else None,
                    observed_id=actual[position] if position < len(actual) else None)
    return None


def through_eos(ids, eos):
    end = next((i for i, token in enumerate(ids) if token in eos), None)
    return (ids if end is None else ids[:end + 1]), end


def eos_ids():
    target = Path(os.environ.get("SPECDECODE_TARGET") or ROOT / "models/Qwen3-8B-AWQ")
    config = target / "generation_config.json"
    ids = read(config)["eos_token_id"] if config.is_file() else read(ROOT / "results/phase3/config.json")["eos_token_ids"]
    return [ids] if isinstance(ids, int) else ids


def source(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def memory():
    import torch
    return dict(allocated_mib=torch.cuda.memory_allocated() / MIB,
                reserved_mib=torch.cuda.memory_reserved() / MIB)


def request(model, input_ids, budget, *, capture_decode_position=None):
    """Model TTFT ends at the first greedy ID available at the host."""
    import torch
    from src.cached_qwen import CachedQwen

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter_ns()
    adapter = CachedQwen(model)
    token = adapter.prefill(input_ids).argmax().item()
    first_ready = time.perf_counter_ns()
    ids = [token]
    for position in range(1, budget):
        if position == capture_decode_position:
            logits = adapter.append([token])[-1]
            token = logits.argmax().item()
            # Diagnostic callers copy the row only after the measured choice
            # has reached the host. Formal latency runs take the other branch.
            captured = logits.detach().cpu()
            del logits
        else:
            token = adapter.append([token])[-1].argmax().item()
        ids.append(token)
    torch.cuda.synchronize()
    finished = time.perf_counter_ns()
    ttft_ms = (first_ready - started) / 1e6
    decode_ms = (finished - first_ready) / 1e6
    result = dict(output_ids=ids, ttft_ms=ttft_ms, post_first_ms=decode_ms,
                  tpot_ms=decode_ms / (budget - 1) if budget > 1 else None,
                  e2e_ms=(finished - started) / 1e6,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB)
    if capture_decode_position is not None:
        if not 1 <= capture_decode_position < budget:
            raise ValueError("A captured decode position must be after the first token and inside the output budget")
        result["captured_logits"] = captured
    return result


def measure(model, args, cases, info):
    import torch
    # Warm every complete prompt shape and the one-token KV continuation before
    # timing. Keeping the first two output IDs also checks what actually ran.
    warm = {}
    for case in cases:
        warm[case["id"]] = request(model, case["input_ids"], 2)["output_ids"]
    info = {**info, "warm_ids": warm, "idle_after_warm": memory()}
    for r in ([args.round] if args.round is not None else range(3)):
        start = (2 * r) % len(cases)
        ordered = cases[start:] + cases[:start]
        result = dict(environment=info, round=r, output_budget=args.tokens, batch=1,
                      eos_stopping=False, input_source=INPUTS.relative_to(ROOT).as_posix(),
                      method="fresh DynamicCache; SDPA; synchronized wall clock; host-visible first token; "
                             "no tokenizer, queue, disk, or model load in timing",
                      prompt_order=[c["id"] for c in ordered], complete=False, rows=[])
        path = OUT / "rounds" / f"{r}-{args.backend}.json"
        for order, case in enumerate(ordered):
            row = request(model, case["input_ids"], args.tokens)
            difference = first_difference(case["reference_ids"], row["output_ids"])
            row.update(case, input_tokens=len(case["input_ids"]), order=order, round=r,
                       backend=args.backend, matches_oracle=difference is None, first_divergence=difference)
            result["rows"].append(row)
            save(path, result)
            print(f"{args.backend} r{r} {case['id']}  TTFT {row['ttft_ms']:.1f} ms  "
                  f"TPOT {row['tpot_ms']:.1f} ms  exact={difference is None}", flush=True)
        result["complete"] = True
        save(path, result)
    torch.cuda.synchronize()


def _summary(pairs):
    if not pairs:
        return {"pairs": 0}
    result = {"pairs": len(pairs)}
    for name in ("baseline", "candidate"):
        rows = [p[name] for p in pairs]
        e2e = sum(row["e2e_ms"] for row in rows)
        decode = sum(row["post_first_ms"] for row in rows)
        tokens = sum(len(row["output_ids"]) for row in rows)
        result[name] = {
            "tokens": tokens, "total_e2e_ms": e2e, "total_post_first_ms": decode,
            "throughput_e2e_tok_s": tokens * 1000 / e2e,
            "throughput_post_first_tok_s": (tokens - len(rows)) * 1000 / decode,
            "median_ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
            "median_tpot_ms": statistics.median(row["tpot_ms"] for row in rows),
            "median_e2e_ms": statistics.median(row["e2e_ms"] for row in rows),
            "max_allocated_mib": max(row["peak_allocated_mib"] for row in rows),
            "max_reserved_mib": max(row["peak_reserved_mib"] for row in rows),
        }
    for metric in ("ttft_ms", "post_first_ms", "e2e_ms"):
        b = sum(p["baseline"][metric] for p in pairs)
        c = sum(p["candidate"][metric] for p in pairs)
        result[metric.removesuffix("_ms") + "_speedup"] = b / c
    return result


def indexed_rounds(backend):
    rounds = OUT / "rounds"
    runs = [read(path) for path in rounds.glob(f"*-{backend}.json")]
    return {r["round"]: r for r in runs if r["complete"]}


def disagreement_prefixes(backend, budget):
    """Free-running common prefixes at the first mismatched ID in each actual pair."""
    contexts = defaultdict(lambda: defaultdict(list))
    bases = indexed_rounds("autoawq")
    for candidate in (BACKENDS[1:] if backend == "autoawq" else [backend]):
        tests = indexed_rounds(candidate)
        for r in sorted(bases.keys() & tests.keys()):
            base, test = bases[r], tests[r]
            if base["output_budget"] != budget or test["output_budget"] != budget:
                continue
            refs = {row["id"]: row for row in base["rows"]}
            for row in test["rows"]:
                ref = refs[row["id"]]
                if ref["input_ids"] != row["input_ids"]:
                    raise ValueError(f"Cannot compare different prompt IDs for {row['id']}")
                diff = first_difference(ref["output_ids"], row["output_ids"])
                if diff is not None:
                    prefix = tuple(ref["output_ids"][:diff["position"]])
                    contexts[row["id"]][prefix].append(dict(candidate=candidate, round=r, **diff))
    return contexts


def compare(candidate):
    bases, candidates = indexed_rounds("autoawq"), indexed_rounds(candidate)
    common = sorted(bases.keys() & candidates.keys())
    if not common:
        raise ValueError(f"No complete pair of autoawq/{candidate} repetitions in {OUT / 'rounds'}")
    budgets = {bases[r]["output_budget"] for r in common}
    if len(budgets) != 1:
        raise ValueError("Compare one output budget per results directory")
    eos = eos_ids()
    pairs, observations, workers = [], [], []
    for r in common:
        base, test = bases[r], candidates[r]
        reference = {row["id"]: row for row in base["rows"]}
        if (base["output_budget"] != test["output_budget"] or base["prompt_order"] != test["prompt_order"]
                or set(reference) != {row["id"] for row in test["rows"]}):
            raise ValueError(f"Round {r} has incompatible budgets, cases or execution order")
        workers.append({"round": r, "workers": sorted(
            [{k: run["environment"][k] for k in ("backend", "pid", "date_utc", "model_idle")}
             for run in (base, test)], key=lambda env: env["date_utc"])})
        for row in test["rows"]:
            ref = reference[row["id"]]
            if ref["input_ids"] != row["input_ids"] or ref["reference_ids"] != row["reference_ids"]:
                raise ValueError(f"Stored input/reference IDs differ for {row['id']} in round {r}")
            a = first_difference(ref["reference_ids"], ref["output_ids"])
            b = first_difference(ref["reference_ids"], row["output_ids"])
            paired = first_difference(ref["output_ids"], row["output_ids"])
            natural_ref, eos_ref = through_eos(ref["reference_ids"], eos)
            natural_a, eos_a = through_eos(ref["output_ids"], eos)
            natural_b, eos_b = through_eos(row["output_ids"], eos)
            pairs.append(dict(baseline=ref, candidate=row, matched=a is None and b is None))
            observations.append(dict(round=r, id=row["id"], input_tokens=row["input_tokens"],
                                     baseline_vs_oracle=a, candidate_vs_oracle=b,
                                     candidate_vs_paired_baseline=paired, oracle_first_eos=eos_ref,
                                     baseline_first_eos=eos_a, candidate_first_eos=eos_b,
                                     natural_pair_equal_to_eos_or_cap=natural_a == natural_b,
                                     natural_both_match_oracle_to_eos_or_cap=natural_a == natural_b == natural_ref))
    matched = [p for p in pairs if p["matched"]]
    by_case = defaultdict(list)
    by_repetition = defaultdict(list)
    for p in pairs:
        by_case[p["baseline"]["id"]].append(p)
        by_repetition[p["baseline"]["round"]].append(p)
    result = dict(baseline="autoawq", candidate=candidate, paired_rounds=common,
                  unpaired_baseline_rounds=sorted(bases.keys() - candidates.keys()),
                  unpaired_candidate_rounds=sorted(candidates.keys() - bases.keys()),
                  worker_order=workers, id_counts={
                      "requests": len(pairs),
                      "baseline_matches_oracle": sum(r["baseline_vs_oracle"] is None for r in observations),
                      "candidate_matches_oracle": sum(r["candidate_vs_oracle"] is None for r in observations),
                      "paired_outputs_identical": sum(r["candidate_vs_paired_baseline"] is None for r in observations),
                      "both_match_oracle": len(matched)},
                  natural_stops=dict(
                      eos_ids=eos, cap=next(iter(budgets)),
                      method="Derived from fixed-budget greedy IDs through the first EOS inclusive. "
                             "Sequences without EOS at the cap are right-censored.",
                      paired_equal_to_eos_or_cap=sum(o["natural_pair_equal_to_eos_or_cap"] for o in observations),
                      both_oracle_exact_to_eos_or_cap=sum(o["natural_both_match_oracle_to_eos_or_cap"]
                                                          for o in observations),
                      both_reached_eos=sum(o["baseline_first_eos"] is not None and o["candidate_first_eos"] is not None
                                           for o in observations),
                      completed_and_equal=sum(o["natural_pair_equal_to_eos_or_cap"] and o["baseline_first_eos"] is not None
                                              for o in observations),
                      right_censored_either=sum(o["baseline_first_eos"] is None or o["candidate_first_eos"] is None
                                                for o in observations)),
                  all_pairs=_summary(pairs), both_oracle_exact=_summary(matched),
                  per_round={r: dict(all_pairs=_summary(rows),
                                     both_oracle_exact=_summary([p for p in rows if p["matched"]]))
                             for r, rows in by_repetition.items()},
                  per_case={case: dict(**_summary(rows),
                            both_oracle_exact_pairs=sum(p["matched"] for p in rows))
                            for case, rows in by_case.items()}, observations=observations)
    diagnostics = {}
    for backend in ("autoawq", candidate):
        path = OUT / f"logits-{backend}.json"
        if path.exists():
            diagnostics[backend] = {(case["id"], tuple(item["shared_generated_ids"])): item
                                    for case in read(path)["cases"]
                                    for item in case.get("first_disagreements", [])}
    result["paired_logit_evidence"] = [
        dict(id=case_id, shared_generated_ids=list(prefix), position=len(prefix), observations=pairs,
             baseline=diagnostics.get("autoawq", {}).get((case_id, prefix)),
             candidate=diagnostics.get(candidate, {}).get((case_id, prefix)))
        for case_id, prefixes in disagreement_prefixes(candidate, next(iter(budgets))).items()
        for prefix, pairs in prefixes.items()]
    save(OUT / f"comparison-{candidate}.json", result)
    print(json.dumps({k: result[k] for k in ("id_counts", "natural_stops", "all_pairs", "both_oracle_exact")}, indent=2))


def summarize_trace(events):
    """Attribute actual GPU kernels using the CPU launch that issued each one."""
    windows = defaultdict(list)
    launches, cpu_ops = {}, {}
    kernels = []
    for event in events:
        category = event.get("cat")
        args = event.get("args", {})
        if category == "user_annotation" and event["name"] == "phase5/quantized_projection":
            windows[event["pid"], event["tid"]].append((event["ts"], event["ts"] + event["dur"]))
        elif category in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            launches[args["correlation"]] = event
        elif category == "cpu_op" and "External id" in args:
            cpu_ops[args["External id"]] = event
        elif category == "kernel":
            kernels.append(event)
    index = {}
    for thread, ranges in windows.items():
        ranges.sort()
        index[thread] = ([start for start, end in ranges], [end for start, end in ranges])
    quant_us, total_us, unlinked_us = 0.0, 0.0, 0.0
    counts = defaultdict(lambda: [0, 0.0, 0.0])
    for kernel in kernels:
        duration = kernel["dur"]
        total_us += duration
        args = kernel.get("args", {})
        origin = launches.get(args.get("correlation")) or cpu_ops.get(args.get("External id"))
        attributed = False
        if origin is None:
            unlinked_us += duration
        elif (origin["pid"], origin["tid"]) in index:
            starts, ends = index[origin["pid"], origin["tid"]]
            slot = bisect_right(starts, origin["ts"]) - 1
            attributed = slot >= 0 and origin["ts"] < ends[slot]
        if attributed:
            quant_us += duration
        bucket = counts[kernel["name"]]
        bucket[0] += 1
        bucket[1] += duration
        bucket[2] += duration if attributed else 0
    return dict(
        projection_calls=sum(len(ranges) for ranges in windows.values()), cuda_kernel_calls=len(kernels),
        all_kernel_ms=total_us / 1000, projection_kernel_ms=quant_us / 1000,
        projection_kernel_share=quant_us / total_us if total_us else None,
        kernel_ms_without_cpu_link=unlinked_us / 1000,
        kernels=[{"name": name, "calls": count, "kernel_ms": duration / 1000,
                  "projection_kernel_ms": quant / 1000}
                 for name, (count, duration, quant) in sorted(counts.items(), key=lambda kv: -kv[1][1])],
    )


def profile(model, args, cases, info):
    import torch
    from awq.modules.linear.gemm import WQLinear_GEMM
    from src.cached_qwen import CachedQwen
    from src.phase5_backend import MarlinLinear

    case = max(cases, key=lambda row: len(row["input_ids"]))
    request(model, case["input_ids"], 2)
    adapter = CachedQwen(model)
    path = OUT / "profiles"
    path.mkdir(parents=True, exist_ok=True)
    result = dict(environment=info, id=case["id"], input_tokens=len(case["input_ids"]),
                  method="separate warmed Kineto windows; GPU kernel duration sums, excluding copies, "
                         "memsets and idle periods; associate CUDA launches with quantized projection hooks",
                  stages={})
    active = []
    def enter(module, inputs):
        scope = torch.profiler.record_function("phase5/quantized_projection")
        scope.__enter__()
        active.append(scope)

    def leave(module, inputs, output):
        active.pop().__exit__(None, None, None)

    with ExitStack() as hooks:
        for layer in model.modules():
            if isinstance(layer, (WQLinear_GEMM, MarlinLinear)):
                hooks.callback(layer.register_forward_pre_hook(enter).remove)
                hooks.callback(layer.register_forward_hook(leave).remove)
        stages = [("prefill", lambda: adapter.prefill(case["input_ids"])),
                  ("decode", lambda: adapter.append([case["reference_ids"][0]])[-1])]
        for stage, fn in stages:
            torch.cuda.synchronize()
            cache_before = adapter.cache_length
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                choice = fn().argmax().item()
                torch.cuda.synchronize()
            trace = path / f"{args.backend}-{stage}.kineto.json.gz"
            prof.export_chrome_trace(str(trace))
            with gzip.open(trace, "rt", encoding="utf-8") as stream:
                stats = summarize_trace(json.load(stream)["traceEvents"])
            stats.update(cache_before=cache_before, cache_after=adapter.cache_length,
                         input_rows=len(case["input_ids"]) if stage == "prefill" else 1,
                         output_id=choice, forced_input_id=None if stage == "prefill" else case["reference_ids"][0],
                         trace=source(trace))
            result["stages"][stage] = stats
            save(path / f"{args.backend}.json", result)
            print(args.backend, stage, stats["cuda_kernel_calls"], "kernels; projection share",
                  stats["projection_kernel_share"], flush=True)


def audit(model, args, cases, info):
    """Teacher-force the independent oracle using one identical prefix per output row."""
    import numpy as np
    import torch
    from src.cached_qwen import CachedQwen
    from src.logits import summarize_logits

    cache_root = ROOT / "cache/phase5-backend-reference" if OUT == DEFAULT_OUT else OUT / ".cache/oracle-logits"
    cache = cache_root / str(args.tokens)
    cache.mkdir(parents=True, exist_ok=True)
    disagreements = disagreement_prefixes(args.backend, args.tokens)
    eos = eos_ids()
    result = dict(environment=info, input_source=source(INPUTS), reference_cache=source(cache),
                  method="fresh cache per prompt, prefill once; then one oracle ID per "
                  "forward, full-vocabulary logits compared at the same position, outside latency runs",
                  cases=[])
    for case in cases:
        adapter = CachedQwen(model)
        logits = [adapter.prefill(case["input_ids"]).detach().cpu()]
        for forced in case["reference_ids"][:-1]:
            logits.append(adapter.append([forced])[-1].detach().cpu())
        logits = torch.stack(logits)
        del adapter
        ref_path = cache / f"{case['id']}.npz"
        reference = None
        if args.backend == "autoawq":
            temp = ref_path.with_name(f".{ref_path.name}-{os.getpid()}.tmp")
            try:
                with temp.open("wb") as stream:
                    np.savez(stream, input_ids=case["input_ids"], forced_ids=case["reference_ids"],
                             model_revision=info["model_revision"], logits=logits.numpy())
                temp.replace(ref_path)
            finally:
                temp.unlink(missing_ok=True)
        elif ref_path.is_file():
            with np.load(ref_path, allow_pickle=False) as ref:
                if (ref["input_ids"].tolist() != case["input_ids"]
                        or ref["forced_ids"].tolist() != case["reference_ids"]
                        or str(ref["model_revision"]) != info["model_revision"]):
                    raise ValueError(f"Cached common-prefix reference differs for {case['id']}")
                reference = torch.from_numpy(ref["logits"])
        positions = summarize_logits(logits)
        if reference is not None:
            base_top = summarize_logits(reference)
            diff = logits.float() - reference.float()
            max_abs = diff.abs().amax(1).tolist()
            mean_abs = diff.abs().mean(1).tolist()
            rms = diff.square().mean(1).sqrt().tolist()
            for i, row in enumerate(positions):
                row.update(baseline=base_top[i], logits_max_abs_delta=max_abs[i],
                           logits_mean_abs_delta=mean_abs[i], logits_rms_delta=rms[i])
        for i, row in enumerate(positions):
            row.update(position=i, oracle_id=case["reference_ids"][i],
                       matches_oracle=row["argmax"] == case["reference_ids"][i])
        recomputed = []
        for prefix, observed in disagreements[case["id"]].items():
            position = len(prefix)
            first_eos = through_eos(prefix, eos)[1]
            if list(prefix) == case["reference_ids"][:position] and position < len(logits):
                cached = logits[position:position + 1]
            else:
                replay = CachedQwen(model)
                cached = replay.prefill(case["input_ids"])
                for token in prefix:
                    cached = replay.append([token])[-1]
                cached = cached.detach().cpu().unsqueeze(0)
                del replay
            full_ids = [*case["input_ids"], *prefix]
            whole = CachedQwen(model).prefill(full_ids).detach().cpu().unsqueeze(0)
            recomputed.append(dict(
                position=position, shared_generated_ids=list(prefix), prefix_tokens=len(full_ids),
                first_eos_in_shared_output=first_eos, after_natural_eos=first_eos is not None,
                paired_observations=observed, cached_one_step=summarize_logits(cached)[0],
                whole_prefix_one_forward=summarize_logits(whole)[0],
                cached_vs_whole_logits_max_abs=(cached.float() - whole.float()).abs().max().item(),
            ))
        result["cases"].append(dict(id=case["id"], input_tokens=len(case["input_ids"]), input_ids=case["input_ids"],
                                    oracle=case["oracle"],
                                    reference_ids=case["reference_ids"], logits_dtype=str(logits.dtype),
                                    vocab=logits.shape[-1], compared_full_logits=reference is not None,
                                    positions=positions, first_disagreements=recomputed))
        save(OUT / f"logits-{args.backend}.json", result)
        print(args.backend, "common-prefix logits", case["id"],
              sum(p["matches_oracle"] for p in positions), "/", len(positions), flush=True)


def gpu_worker(args):
    import torch
    from scripts.phase2 import CUDA, TARGET, load_model
    from src.phase5_backend import use_backend

    cases = load_cases(args.tokens)
    started = time.perf_counter()
    with torch.inference_mode():
        model = load_model(TARGET, CUDA, torch.float16)
        torch.cuda.synchronize()
        loaded = time.perf_counter()
        with use_backend(model, args.backend) as backend_info:
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            torch.cuda.empty_cache()
            info = dict(backend_info, pid=os.getpid(), date_utc=datetime.now(timezone.utc).isoformat(),
                        python=platform.python_version(), packages={p: metadata.version(p) for p in
                        ["torch", "triton", "transformers", "autoawq"]}, cuda=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                        model=TARGET.name, model_revision=read(ROOT / "STATE.json")["target"]["revision"],
                        attention="sdpa", dtype="float16", load_seconds=loaded - started,
                        backend_setup_seconds=prepared - loaded, model_idle=memory(),
                        primary_device=str(model.device))
            if args.command == "run":
                measure(model, args, cases, info)
            elif args.command == "profile":
                profile(model, args, cases, info)
            elif args.command == "audit":
                audit(model, args, cases, info)
            else:
                from src.phase5_backend_replay import replay_boundaries
                replay_boundaries(model, args, cases, info, OUT)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output-dir", type=Path, default=OUT,
                        help="Result and trace directory. Also settable with INFERLAB_BACKEND_RESULTS.")
    for action in ("run", "profile", "audit"):
        p = commands.add_parser(action, parents=[output])
        p.add_argument("--backend", choices=BACKENDS, required=True)
        p.add_argument("--tokens", type=int, default=16, choices=range(2, 25), metavar="2..24")
        if action == "run":
            p.add_argument("--round", type=int,
                           help="One zero-based repetition in a fresh process. Default runs 0,1,2.")
    p = commands.add_parser("compare", parents=[output])
    p.add_argument("--candidate", choices=BACKENDS[1:], required=True)
    p = commands.add_parser("check-layer", parents=[output])
    p.add_argument("--layer", default="model.layers.0.self_attn.k_proj",
                   help="An actual AWQ projection in the local target checkpoint.")
    p.add_argument("--repeats", type=int, default=1, help="Repeat each fixed GPU input and compare every output element.")
    p = commands.add_parser("replay-boundary", parents=[output])
    p.add_argument("--backend", choices=("autoawq", "marlin"), required=True)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--measurement-dir", type=Path, default=DEFAULT_OUT,
                   help="Existing formal receipts containing the two observed first divergences.")
    p.set_defaults(tokens=16)
    args = parser.parse_args()
    OUT = args.output_dir.expanduser().resolve()
    if getattr(args, "round", None) is not None and args.round < 0:
        parser.error("--round must be nonnegative")
    if getattr(args, "repeats", 1) < 1:
        parser.error("--repeats must be positive")
    if args.command == "compare":
        compare(args.candidate)
    elif args.command == "check-layer":
        from src.phase5_backend_check import check_layer
        result = check_layer(args.layer, args.repeats)
        suffix = "" if args.repeats == 1 else f"-repeats{args.repeats}"
        save(OUT / f"layer-check-{args.layer}{suffix}.json", result)
        print(json.dumps(result, indent=2))
    else:
        gpu_worker(args)


if __name__ == "__main__":
    main()

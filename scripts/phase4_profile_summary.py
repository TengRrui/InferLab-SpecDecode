"""Reconcile Phase 4 request traces, independent event samples, wall timings and raw Kineto windows."""

import sys

sys.dont_write_bytecode = True

import gzip
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase4"
TRACES = OUT / "timelines"
EXAMPLES = ("faster", "similar", "slower", "longer-request", "policy")
VARIANTS = ("old", "new")
WINDOWS = {"old": "old-slower-ops", "new": "new-slower-ops", "new_same_first_round": "new-slower-first-ops"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def source(path):
    return path.relative_to(ROOT).as_posix()


def by(items, field):
    groups = defaultdict(list)
    for item in items:
        groups[item[field]].append(item)
    return groups


def readbacks(trace):
    transfers = [t for t in trace["transfers"] if t["direction"] == "D2H"]
    stages = {}
    for stage, group in by(transfers, "stage").items():
        stages[stage] = dict(calls=len(group), elements=sum(t["elements"] for t in group),
                             bytes=sum(t["bytes"] for t in group), methods=Counter(t["method"] for t in group),
                             elements_per_call=Counter(t["elements"] for t in group),
                             devices=sorted({t["device"] for t in group}))
    per_round = by(transfers, "round")
    appends = by([f for f in trace["forwards"] if f["op"] == "append"], "round")
    block_calls = direct_calls = block_reads = direct_reads = 0
    verify_issues, draft_issues = [], []
    for step in trace["rounds"]:
        reads = per_round[step["round"]]
        verify = [t for t in reads if t["stage"] == "verify"]
        draft = [t for t in reads if t["stage"] == "draft"]
        target_appends = [f for f in appends[step["round"]] if f["role"] == "target"]
        draft_appends = [f for f in appends[step["round"]] if f["role"] == "draft"]
        width = len(step["verification_input_ids"])
        if (step["verify_calls"] != int(width > 0) or len(verify) != step["verify_calls"]
                or len(target_appends) != len(verify)
                or any(f.get("input_ids") != step["verification_input_ids"] for f in target_appends)
                or any(t["method"] != "tolist" or t["shape"] != [width] or t["elements"] != width for t in verify)):
            verify_issues.append(step["round"])
        if (len(draft) != step["draft_calls"] or len(draft_appends) != len(draft)
                or any(t["method"] != "item" or t["shape"] != [] or t["elements"] != 1 for t in draft)):
            draft_issues.append(step["round"])
        if step["k"] == 0:
            direct_calls += step["verify_calls"]
            direct_reads += len(verify)
        else:
            block_calls += step["verify_calls"]
            block_reads += len(verify)
    return dict(by_stage=stages, speculative_verify_calls=block_calls, speculative_verify_readbacks=block_reads,
                direct_verify_calls=direct_calls, direct_verify_readbacks=direct_reads,
                verify_shape_or_count_issue_rounds=verify_issues, draft_shape_or_count_issue_rounds=draft_issues)


def crops(trace):
    output = {}
    for role in ("target", "draft"):
        group = [c for c in trace["crops"] if c["role"] == role]
        unchanged = [c for c in group if c["storage_ptr_same"] and not c["changed_tensors"]
                     and c["kv_tensors_compared"] > 0 and c["example_storage_before"] == c["example_storage_after"]]
        first = group[0] if group else {}
        output[role] = dict(
            calls=len(group), length_reduced_to_keep=sum(c["after_length"] == c["keep"] < c["before_length"] for c in group),
            unchanged_backing_storage_calls=len(unchanged), tensor_comparisons=sum(c["kv_tensors_compared"] for c in group),
            tensor_counts_per_call=Counter(c["kv_tensors_compared"] for c in group),
            known_hook_counts=sum(c["model_calls_during_crop"] is not None for c in group),
            model_calls_inside=sum(c["model_calls_during_crop"] or 0 for c in group),
            cpu_call_ms_sum=sum(c["crop_cpu_ms"] for c in group),
            cpu_call_ms_median=statistics.median(c["crop_cpu_ms"] for c in group) if group else None,
            example={field: first[field] for field in ("round", "before_length", "keep", "after_length", "example_tensor",
                    "example_storage_before", "example_storage_after", "model_calls_during_crop")} if first else None)
    return output


def switch_evidence(trace):
    transitions = [s for s in trace["spans"] if s["name"] == "policy_switch"]
    zero = next((s for s in transitions if s["to_k"] == 0), None)
    if zero is None:
        return None
    start = zero["round"]
    tail = [r for r in trace["rounds"] if r["round"] >= start]
    forwards = [f for f in trace["forwards"] if f["round"] >= start]
    targets = by([f for f in forwards if f["role"] == "target"], "round")
    invalid = []
    for step in tail:
        current = targets[step["round"]]
        if len(current) != 1:
            invalid.append(step["round"])
            continue
        call = current[0]
        if (call["op"] != "append" or call.get("input_ids") != [step["pending_at_start"]]
                or call["cache_before"] != step["cache_before"]["target"]
                or call["cache_after"] != call["cache_before"] + 1
                or call["cache_after"] != step["cache_after"]["target"]):
            invalid.append(step["round"])
    return dict(transitions=[{k: s[k] for k in ("round", "from_k", "to_k")} for s in transitions],
                direct_rounds=len(tail), all_remaining_k_zero=all(r["k"] == 0 for r in tail),
                switch_pending=tail[0]["pending_at_start"], deferred_draft_ids_at_switch=tail[0]["draft_catch_up_at_start"],
                switch_cache_before=tail[0]["cache_before"], switch_cache_after=tail[0]["cache_after"],
                end_cache_after=tail[-1]["cache_after"],
                draft_forwards=sum(f["role"] == "draft" for f in forwards),
                draft_d2h=sum(t["round"] >= start and t["stage"] == "draft" and t["direction"] == "D2H"
                              for t in trace["transfers"]),
                prefill_calls=sum(f["op"] == "prefill" for f in forwards),
                target_forward_calls=sum(len(group) for group in targets.values()),
                non_pending_or_recomputed_target_rounds=invalid,
                draft_weight_device_at_transition=trace["placement"]["models_before_direct"]["draft"]["device"])


def timeline(label):
    path = TRACES / f"{label}.json"
    receipt_path = TRACES / f"{label}-receipt.json"
    trace, receipt = read(path), read(receipt_path)
    ref_path = OUT.parent / "phase3" / "oracle" / f"{receipt['case_id']}-{receipt['mode']}.json"
    ref = read(ref_path)
    correct = (trace["summary"]["output_ids"] == receipt["output_ids"] == ref["output_ids"] == ref["direct_ids"]
               and trace["request"]["input_ids"] == ref["input_ids"])
    hooks = trace["summary"]["model_forward_calls"]
    dispatches = Counter(f["role"] for f in trace["forwards"])
    first = trace["rounds"][0]
    stage_times = {}
    for name, group in by(trace["spans"], "name").items():
        cuda = [s["cuda_ms"] for s in group if s.get("cuda_ms") is not None]
        stage_times[name] = dict(calls=len(group), cpu_ms=sum(s["cpu_ms"] for s in group),
                                 cuda_stream_ms=sum(cuda) if cuda else None)
    evidence = dict(
        file=source(path), receipt=source(receipt_path), oracle=source(ref_path), input_id=receipt["case_id"],
        mode=receipt["mode"], input_tokens=trace["request"]["input_tokens"],
        output_tokens=len(trace["summary"]["output_ids"]), exact_ids_and_prompt=correct,
        rounds=len(trace["rounds"]), instrumented_request_ms=trace["summary"]["wall_ms"],
        span_totals=stage_times, model_hook_counts=hooks, adapter_forward_counts=dispatches,
        hooks_equal_adapter_forwards=(dispatches == Counter(hooks)), d2h=readbacks(trace), crops=crops(trace),
        first_round={k: first[k] for k in ("target_first", "draft_first", "proposed", "accepted", "candidates",
                     "verification_input_ids", "committed", "draft_calls", "verify_calls", "cache_before", "cache_after")},
        policy=switch_evidence(trace), kv_snapshots=trace["placement"]["kv"])
    evidence["first_round"]["prefill_rejection"] = first.get("prefill_rejection", False)
    return evidence, trace["placement"]["models"], ref["output_ids"]


def timeline_totals(traces):
    reads = Counter()
    for trace in traces:
        reads.update({name: data["calls"] for name, data in trace["d2h"]["by_stage"].items()})
    crop_fields = ("calls", "length_reduced_to_keep", "unchanged_backing_storage_calls",
                   "tensor_comparisons", "known_hook_counts", "model_calls_inside", "cpu_call_ms_sum")
    return dict(example_count=len(traces), exact=sum(t["exact_ids_and_prompt"] for t in traces),
                output_tokens=sum(t["output_tokens"] for t in traces), token_d2h=reads,
                model_hook_calls={role: sum(t["model_hook_counts"][role] for t in traces) for role in ("target", "draft")},
                all_hook_counts_equal_adapter_forwards=all(t["hooks_equal_adapter_forwards"] for t in traces),
                speculative_verify_calls=sum(t["d2h"]["speculative_verify_calls"] for t in traces),
                speculative_verify_readbacks=sum(t["d2h"]["speculative_verify_readbacks"] for t in traces),
                direct_verify_calls=sum(t["d2h"]["direct_verify_calls"] for t in traces),
                direct_verify_readbacks=sum(t["d2h"]["direct_verify_readbacks"] for t in traces),
                verify_or_draft_readback_issue_rounds=sum(len(t["d2h"][key]) for t in traces for key in
                    ("verify_shape_or_count_issue_rounds", "draft_shape_or_count_issue_rounds")),
                crops_by_role={role: {field: sum(t["crops"][role][field] for t in traces) for field in crop_fields}
                               for role in ("target", "draft")})


def matches_reference(row, ref, status_field):
    return (row[status_field] and row["input_id"] == ref["input_id"] and row.get("mode", ref["mode"]) == ref["mode"]
            and row["output_ids"] == ref["output_ids"])


def first_round_estimates(expected):
    walls = read_lines(OUT / "discovery-wall.jsonl")
    events = {v: read_lines(OUT / f"events-{v}.jsonl") for v in VARIANTS}
    result = {}
    for name in EXAMPLES:
        arms, valid_wall = {}, {}
        wall_by_method = by([r for r in walls if r["example"] == name], "method")
        for arm, group in wall_by_method.items():
            valid = sorted((r for r in group if matches_reference(r, expected[name], "matched")),
                           key=lambda r: r["repeat"])
            valid_wall[arm] = {r["repeat"]: r["seconds"] for r in valid}
            ms = [r["seconds"] * 1000 for r in valid]
            arms[arm] = dict(attempts=len(group), valid_repeats=[r["repeat"] for r in valid],
                             request_ms=ms, mean_request_ms=statistics.mean(ms) if ms else None,
                             pooled_tps=1000 * sum(r["output_tokens"] for r in valid) / sum(ms) if ms else None)
        estimates = {}
        for variant, collected in events.items():
            group = [r for r in collected if r["example"] == name and r["method"] == variant]
            valid = sorted((r for r in group if matches_reference(r, expected[name], "matches_target")),
                           key=lambda r: r["repeat"])
            samples = []
            for row in valid:
                first = row["rounds"][0]
                samples.append(dict(repeat=row["repeat"], draft_ms=first["draft_ms"], verify_ms=first["verify_ms"],
                                    sum_ms=first["draft_ms"] + first["verify_ms"],
                                    draft_calls=first["draft_calls"], verify_calls=first["verify_calls"]))
            median = statistics.median(s["sum_ms"] for s in samples) if samples else None
            mean_wall = arms.get(variant, {}).get("mean_request_ms")
            estimates[variant] = dict(attempts=len(group), samples=samples, median_first_draft_plus_verify_ms=median,
                                      same_variant_unprofiled_mean_request_ms=mean_wall,
                                      fraction_of_same_variant_unprofiled_request=median / mean_wall if
                                      mean_wall and median is not None else None)
        common = sorted(valid_wall["old"].keys() & valid_wall["target"].keys())
        base = sum(valid_wall["old"][rep] for rep in common)
        target = sum(valid_wall["target"][rep] for rep in common)
        result[name] = dict(wall=arms, first_round_events=estimates, discovery_paired_repeats=common,
                            discovery_old_over_target_tps_ratio=target / base if base and target else None)
    return result


def paired_wall_examples(expected, first_round):
    results = {}
    for name, group in by(read_lines(OUT / "paired-examples.jsonl"), "example").items():
        repeats = by(group, "repeat")
        matched = {}
        for rep, attempts in sorted(repeats.items()):
            arms = {r["method"]: r for r in attempts}
            if (len(attempts) == len(arms) == 3 and set(arms) == {"target", "old", "new"}
                    and all(matches_reference(r, expected[name], "matched") for r in attempts)):
                matched[rep] = arms
        stats = {}
        for method in ("target", "old", "new"):
            selected = [arms[method] for arms in matched.values()]
            if not selected:
                continue
            times = [1000 * r["seconds"] for r in selected]
            mean_ms = statistics.mean(times)
            event = first_round[name]["first_round_events"].get(method, {})
            median = event.get("median_first_draft_plus_verify_ms")
            stats[method] = dict(mean_request_ms=mean_ms, request_ms=times, order=[r["order"] for r in selected],
                                 pooled_tps=sum(r["output_tokens"] for r in selected) / sum(r["seconds"] for r in selected),
                                 first_draft_plus_verify_event_median_ms=median,
                                 event_median_over_paired_mean_wall=median / mean_ms if median is not None else None)
        differences = {rep: 1000 * (arms["old"]["seconds"] - arms["new"]["seconds"])
                       for rep, arms in matched.items()}
        results[name] = dict(attempts=len(group), complete_exact_triples=sorted(matched),
                             unpaired_repeats=sorted(set(repeats) - set(matched)), arms=stats,
                             new_over_old_tps=stats["new"]["pooled_tps"] / stats["old"]["pooled_tps"] if matched else None,
                             new_over_target_tps=stats["new"]["pooled_tps"] / stats["target"]["pooled_tps"] if matched else None,
                             old_minus_new_ms_by_repeat=differences, new_faster_repeats=sum(v > 0 for v in differences.values()),
                             mean_old_minus_new_ms=statistics.mean(differences.values()) if differences else None)
    return results


def event_stats(events):
    return dict(count=len(events), summed_inclusive_ms=sum(e["dur"] for e in events) / 1000)


def kineto_window(label):
    path = TRACES / f"{label}.kineto.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    events = [e for e in raw["traceEvents"] if e.get("ph") == "X"]
    categories = defaultdict(list)
    for event in events:
        categories[event.get("cat", "uncategorized")].append(event)
    categories_of_interest = ("kernel", "gpu_memcpy", "gpu_memset", "cpu_op", "cuda_runtime", "cuda_driver")
    markers = sorted((m for m in categories["user_annotation"] if m["name"].startswith("phase4/")),
                     key=lambda m: m["dur"])
    # CPU ops nest. Attribute each to its innermost request marker; GPU events carry the host op's External id.
    attributed = {m["name"]: defaultdict(list) for m in markers}
    hosts = {}
    for e in [*markers, *categories["cpu_op"]]:
        owner = next((m["name"] for m in markers if (m["pid"], m["tid"]) == (e["pid"], e["tid"])
                      and m["ts"] <= e["ts"] and e["ts"] + e["dur"] <= m["ts"] + m["dur"] + .002), "unattributed")
        external_id = e.get("args", {}).get("External id")
        if external_id is not None:
            hosts[external_id] = owner
        if e["cat"] == "cpu_op":
            attributed.setdefault(owner, defaultdict(list))["cpu_op"].append(e)
    for cat in ("kernel", "gpu_memcpy", "gpu_memset"):
        for e in categories[cat]:
            owner = hosts.get(e.get("args", {}).get("External id"), "unattributed")
            attributed.setdefault(owner, defaultdict(list))[cat].append(e)
    by_marker = {}
    for name, group in attributed.items():
        by_marker[name] = {cat: event_stats(group[cat]) for cat in ("kernel", "gpu_memcpy", "gpu_memset", "cpu_op")}
        if name.endswith("/rollback"):
            by_marker[name]["cpu_op_names"] = Counter(e["name"] for e in group["cpu_op"])
    transfers = {name: {**event_stats(group), "bytes": sum(e["args"]["bytes"] for e in group)}
                 for name, group in by(categories["gpu_memcpy"], "name").items()}
    detail = read(TRACES / f"{label}.json")
    receipt = read(TRACES / f"{label}-receipt.json")
    mode = "natural" if detail["request"]["eos_ids"] else "fixed"
    ref = read(OUT.parent / "phase3" / "oracle" / f"{receipt['case_id']}-{mode}.json")
    captured_round = detail["kineto"]["round"]
    calls = [f for f in detail["forwards"] if f["round"] == captured_round]
    return dict(file=source(path), captured_round=captured_round,
                full_request_matches_reference=(detail["request"]["input_ids"] == ref["input_ids"] and
                    detail["summary"]["output_ids"] == receipt["output_ids"] == ref["output_ids"] == ref["direct_ids"]),
                model_forwards_in_captured_round={role: sum(f["role"] == role for f in calls) for role in ("draft", "target")},
                devices=[d["name"] for d in raw.get("deviceProperties", [])],
                activities=detail["kineto"]["activities_requested"],
                complete_event_categories={cat: event_stats(categories[cat]) for cat in categories_of_interest},
                markers={m["name"]: m["dur"] / 1000 for m in markers},
                categories_by_innermost_marker=by_marker, memcpy_by_raw_name=transfers,
                cuda_runtime_calls_by_name=Counter(e["name"] for e in categories["cuda_runtime"]))


def main():
    for variable in ("TEMP", "TMP", "TMPDIR"):
        os.environ[variable] = str(ROOT / "tmp")
    traces, layouts, expected, totals = {}, {}, {}, {}
    for variant in VARIANTS:
        traces[variant] = {}
        for example in EXAMPLES:
            label = f"{variant}-{example}"
            row, layout, ids = timeline(label)
            traces[variant][example] = row
            layouts[label] = layout
            expected[example] = dict(input_id=row["input_id"], mode=row["mode"], output_ids=ids)
        totals[variant] = timeline_totals(traces[variant].values())
    representative = layouts["old-faster"]
    weight_devices = {role: sorted({key.split("/", 1)[0] for layout in layouts.values()
                                   for part in ("parameters", "buffers") for key in layout[role][part]})
                      for role in ("target", "draft")}
    kv_device_dtypes = {role: sorted({key for group in traces.values() for trace in group.values()
                                      for snap in trace["kv_snapshots"] if snap[role] is not None
                                      for key in snap[role]["by_device_dtype"]})
                        for role in ("target", "draft")}
    placements = dict(reference_trace=traces["old"]["faster"]["file"], observed_models=representative,
                      parameter_and_buffer_devices=weight_devices, observed_kv_device_and_dtype=kv_device_dtypes,
                      differing_layouts={label: data for label, data in layouts.items() if data != representative},
                      sampled_traces=list(layouts))
    first_round = first_round_estimates(expected)
    report = dict(
        units={"time": "milliseconds except where named otherwise; Chrome X dur is microseconds",
               "d2h": "explicit token-ID reads via trace.readback, separate from framework-level CUPTI memcpy",
               "first_round": "median of per-request first draft_ms + verify_ms from CUDA events, excluding prefill; "
                              "divide by mean of independent uninstrumented wall requests for the same case and version",
               "kineto": "CPU op durations are inclusive and nested; GPU is joined to innermost host marker by External id",
               "placement": "tensor device, dtype and storage observed by PyTorch; WSL/CUDA device location is logical"},
        sources=[source(OUT / f"events-{v}.jsonl") for v in VARIANTS]
                + [source(OUT / name) for name in ("discovery-wall.jsonl", "paired-examples.jsonl")],
        model_placement=placements, totals_five_examples=totals, traces=traces, first_round=first_round,
        paired_examples=paired_wall_examples(expected, first_round),
        kineto={name: kineto_window(label) for name, label in WINDOWS.items()})
    destination = OUT / "profile-summary.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{source(destination)}: {len(layouts)} timelines, {len(report['kineto'])} Kineto windows")


if __name__ == "__main__":
    main()

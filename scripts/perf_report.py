"""Tabulate matched trials; detailed timing uses the independent profiling passes."""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict

from scripts.phase3 import EOS, INPUTS, KS, MIB, OUT, cases, clean_name, read_lines, save


def write_csv(path, records):
    if not records:
        raise ValueError(f"No records for {path}")
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def totals(rows):
    secs = sum(r["seconds"] for r in rows)
    counts = {k: sum(r[k] for r in rows) for k in
              ["output_tokens", "proposed", "accepted", "correction", "bonus", "direct", "round_count",
               "draft_prefill_calls", "target_prefill_calls", "draft_calls", "verify_calls"]}
    rates = [r["tokens_per_s"] for r in rows]
    single_memory = rows[0]["method"] == "target"
    return {**counts, "total_seconds": secs, "tokens_per_s": counts["output_tokens"]/secs,
            "acceptance_rate": counts["accepted"]/counts["proposed"] if counts["proposed"] else None,
            "commits_per_round": counts["output_tokens"]/counts["round_count"],
            "peak_mib": max(r["clean_target_peak_bytes"] if single_memory else r["peak_bytes"] for r in rows)/MIB,
            "timing_process_peak_mib": max(r["peak_bytes"] for r in rows)/MIB,
            "timing_reserved_mib": max(r["reserved_bytes"] for r in rows)/MIB,
            "min_tps": min(rates), "max_tps": max(rates),
            "sd_tps": statistics.stdev(rates) if len(rates)>1 else None,
            "min_seconds": min(r["seconds"] for r in rows), "max_seconds": max(r["seconds"] for r in rows),
            "sd_seconds": statistics.stdev(r["seconds"] for r in rows) if len(rows)>1 else None}


def repeat_rates(rows):
    repeats = (1,2,3) if rows[0]["split"] == "holdout" else (0,)
    by_rep = {rep:{r["input_id"]:r for r in rows if r["repeat"]==rep} for rep in repeats}
    balanced = sorted(set.intersection(*(set(v) for v in by_rep.values())))
    return ({rep:totals([by_rep[rep][i] for i in balanced])["tokens_per_s"] for rep in repeats}
            if balanced else {}), len(balanced)


def check_records(rows, policy):
    by_case = {c["id"]: c for c in read_lines(INPUTS)}
    seen = set()
    for row in rows:
        key = (row["stage"], row["input_id"], row["mode"], row["method"], row["repeat"])
        if key in seen:
            raise ValueError(f"Duplicate result: {key}")
        seen.add(key)
        if row["status"] != "ok":
            continue
        case = by_case[row["input_id"]]
        oracle = json.loads(clean_name(case, row["mode"]).read_text())
        assert row["output_ids"] == oracle["output_ids"] == oracle["direct_ids"]
        assert row["seconds"] > 0 and math.isclose(row["tokens_per_s"], row["output_tokens"]/row["seconds"])
        assert row["accepted"] + row["correction"] + row["bonus"] + row["direct"] == len(row["output_ids"])
        assert row["proposed"] == sum(row["proposed_by_round"]) and row["accepted"] == sum(row["accepted_by_round"])
        assert all(0 <= a <= p <= k for a,p,k in zip(row["accepted_by_round"], row["proposed_by_round"],
                                                       row["k_by_round"], strict=True))
        assert row["target_prefill_calls"] == 1
        if row["mode"] == "fixed":
            assert row["output_tokens"] == row["limit"]
            # Away from the budget boundary every fixed-K round must propose exactly K.
            if "-k" in row["method"]:
                committed = 0
                for idx,(p,a) in enumerate(zip(row["proposed_by_round"], row["accepted_by_round"], strict=True)):
                    assert p == min(row["k"], row["limit"] - committed), (key, idx, p)
                    committed += a + int(a < p or committed + a < row["limit"])
                assert committed == row["limit"]
    expected = set()
    for case in cases("dev"):
        for m in ["target", *(f"bf16-k{k}" for k in KS)]:
            expected.add(("screen", case["id"], "fixed", m, 0))
        for m in ["target", f"bf16-k{policy['best_fixed_k']}"]:
            expected.add(("dev-profile", case["id"], "fixed", m, 0))
        for m in policy["threshold_grid"]:
            expected.add(("tune", case["id"], "fixed", m, 0))
    for case in cases("holdout"):
        best = policy["best_fixed_k"]
        for m in [f"bf16-k{best}", f"int4-k{best}"]:
            expected.add(("holdout-profile",case["id"],"fixed",m,1))
        for rep in (1,2,3):
            for m in ["target", *(f"bf16-k{k}" for k in KS), "adaptive", f"int4-k{best}"]:
                expected.add(("holdout",case["id"],"fixed",m,rep))
            if case["nominal"] == 128:
                for m in ["target", f"bf16-k{best}", "adaptive", f"int4-k{best}"]:
                    expected.add(("holdout",case["id"],"natural",m,rep))
    return {"scheduled": len(expected), "recorded": len(seen), "missing": sorted(expected - seen),
            "unexpected": sorted(seen - expected), "statuses": dict(Counter(r["status"] for r in rows)),
            "oracle_files": len(list((OUT/"oracle").glob("*.json")))}


def report():
    # A retry can supersede a transient failure. Preserve all attempts in the raw JSONL/CSV.
    all_rows = read_lines(OUT / "trials.jsonl")
    latest = {(r["stage"], r["input_id"], r["mode"], r["method"], r["repeat"]): r for r in all_rows}
    rows = list(latest.values())
    policy = json.loads((OUT/"policy.json").read_text())
    coverage = check_records(rows, policy)
    differences = []
    for r in rows:
        if r["status"] != "divergence":
            continue
        detail = json.loads((OUT/r["diagnostic"]).read_text())
        index = detail["index"]
        first_eos = next((i for i,t in enumerate(detail["expected_ids"]) if t in EOS), None)
        direct = detail.get("direct_round", {}).get("target_top2", [])
        block = detail.get("block_round", {}).get("target_top2", [])
        differences.append({k:r[k] for k in ("stage","input_id","mode","method","repeat","diagnostic")} |
                           {"index_zero_based":index, "first_reference_eos":first_eos,
                            "after_reference_eos":first_eos is not None and index > first_eos,
                            "expected_id":detail["expected_ids"][index], "observed_id":detail["observed_ids"][index],
                            "single_top2":direct[0] if direct else None,
                            "block_top2":block[detail["row_in_round"]] if block else None,
                            "classification":detail["classification"]})
    if differences:
        write_csv(OUT/"divergences.csv", differences)
    coverage["diagnosed_differences"] = dict(Counter(d["classification"] for d in differences))
    coverage["differences_after_reference_eos"] = sum(d["after_reference_eos"] for d in differences)
    save(OUT/"coverage.json", coverage)
    write_csv(OUT/"trials.csv", [{k:v for k,v in r.items() if k != "profile_rounds"} for r in all_rows])
    formal = [r for r in rows if r["stage"] in ("screen", "holdout") and r["status"] == "ok"]
    outcomes = Counter((r["stage"],r["mode"],r["task"],r["nominal"],r["method"],r["status"]) for r in rows)
    write_csv(OUT/"outcomes.csv", [dict(stage=g[0],mode=g[1],task=g[2],nominal=g[3],method=g[4],status=g[5],attempts=n)
                                  for g,n in sorted(outcomes.items())])
    groups = defaultdict(list)
    for r in formal:
        groups[(r["split"], r["mode"], r["input_id"], r["task"], r["nominal"], r["method"])].append(r)
    summary = []
    for (split, mode, case, task, size, method), group in sorted(groups.items()):
        summary.append(dict(split=split, mode=mode, input_id=case, task=task, nominal=size, method=method,
                            repetitions=len(group), input_tokens=group[0]["input_tokens"], **totals(group)))
    write_csv(OUT/"summary.csv", summary)
    pairs = []
    for split in ("dev", "holdout"):
        for mode in ("fixed", "natural"):
            part = [r for r in formal if r["split"] == split and r["mode"] == mode]
            by_method = {m: {(r["input_id"],r["repeat"]):r for r in part if r["method"] == m}
                         for m in {r["method"] for r in part}}
            if "target" not in by_method:
                continue
            common = set.intersection(*(set(v) for v in by_method.values()))
            for task in ("all","qa","code","structured"):
                for size in (0,128,512,1024):
                    ids = sorted(i for i in common if (task=="all" or by_method["target"][i]["task"]==task)
                                 and (not size or by_method["target"][i]["nominal"]==size))
                    if not ids:
                        continue
                    base_seconds = sum(by_method["target"][i]["seconds"] for i in ids)
                    for m, runs in sorted(by_method.items()):
                        actual = [runs[i] for i in ids]
                        sums = totals(actual)
                        per_rep, balanced_count = repeat_rates(actual)
                        pairs.append(dict(split=split,mode=mode,task=task,nominal=size,method=m,
                                          matched_trials=len(ids),unique_inputs=len({i[0] for i in ids}),
                                          speedup=base_seconds/sums["total_seconds"],rep_tps=per_rep,repeat_balanced_inputs=balanced_count,
                                          rep_sd_tps=statistics.stdev(per_rep.values()) if len(per_rep)>1 else None,**sums))
    write_csv(OUT/"paired.csv", pairs)
    # Keep a pair with valid outputs even if a configuration in a different experiment failed.
    questions = []
    best = policy["best_fixed_k"]
    methods_by_question = {"A": ["target", *(f"bf16-k{k}" for k in KS)],
                           "B": [f"bf16-k{best}", f"int4-k{best}"],
                           "C": ["target", f"bf16-k{best}", "adaptive"],
                           "C-direct": ["target", "adaptive"]}
    for experiment, methods in methods_by_question.items():
        for mode in ("fixed", "natural"):
            if mode == "natural" and experiment == "A":
                continue
            part = [r for r in formal if r["split"] == "holdout" and r["mode"] == mode]
            by_m = {m:{(r["input_id"],r["repeat"]):r for r in part if r["method"] == m} for m in methods}
            common = set.intersection(*(set(v) for v in by_m.values()))
            reference = by_m[methods[0]]
            for task in ("all","qa","code","structured"):
                for size in (0,128,512,1024):
                    ids = sorted(i for i in common if (task=="all" or reference[i]["task"]==task)
                                 and (not size or reference[i]["nominal"]==size))
                    if not ids:
                        continue
                    base_seconds = sum(reference[i]["seconds"] for i in ids)
                    for m in methods:
                        matched = [by_m[m][i] for i in ids]
                        t = totals(matched)
                        rep_tps, balanced_count = repeat_rates(matched)
                        questions.append(dict(experiment=experiment,mode=mode,task=task,nominal=size,method=m,
                                              reference=methods[0],speedup=base_seconds/t["total_seconds"],
                                              matched_trials=len(ids),input_repeats=ids,rep_tps=rep_tps,
                                              repeat_balanced_inputs=balanced_count,
                                              rep_sd_tps=statistics.stdev(rep_tps.values()) if len(rep_tps)>1 else None,**t))
    write_csv(OUT/"paired-by-experiment.csv", questions)
    prof = []
    for r in rows:
        if not r["profile"] or r["status"] != "ok":
            continue
        rounds = r["profile_rounds"]
        prof.append({key:r[key] for key in ("split","input_id","nominal","task","method","repeat","proposed","accepted",
                                            "draft_calls","verify_calls","output_tokens")} |
                    r["prefill_ms"] | {"draft_ms":sum(s["draft_ms"] for s in rounds),
                                      "verify_ms":sum(s["verify_ms"] for s in rounds)})
    write_csv(OUT/"profiles.csv", prof)
    print(json.dumps(coverage, ensure_ascii=False))
    if coverage["missing"] or coverage["unexpected"]:
        raise ValueError("Scheduled trials are missing or unexpected")

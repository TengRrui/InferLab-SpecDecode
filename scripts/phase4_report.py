"""Summarize paired, unprofiled phase 4 timings against the independent target."""

import csv
import json
import math
import statistics as stats
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase4"
METHODS = ("target", "old", "new")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def arm(rows):
    seconds = sum(r["seconds"] for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    proposed = sum(r["proposed"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    return {
        "trials": len(rows), "prompts": len({r["input_id"] for r in rows}), "tokens": tokens,
        "seconds": seconds, "mean_request_ms": 1000 * seconds / len(rows), "tokens_per_s": tokens / seconds,
        "peak_allocated_MiB": max(r["peak_bytes"] for r in rows) / 2**20,
        "peak_reserved_MiB": max(r["reserved_bytes"] for r in rows) / 2**20,
        "draft_calls": sum(r["draft_calls"] for r in rows), "verify_calls": sum(r["verify_calls"] for r in rows),
        "rounds": sum(r["round_count"] for r in rows), "proposed": proposed, "accepted": accepted,
        "acceptance_rate": accepted / proposed if proposed else None,
        "corrections": sum(r["correction"] for r in rows), "bonuses": sum(r["bonus"] for r in rows),
        "direct": sum(r["direct"] for r in rows),
    }


def difference(original, new, repeats):
    # Each repetition is a complete, balanced pass over the same prompt subset.
    per_pass = []
    for rep in repeats:
        a = [r for r in original if r["repeat"] == rep]
        b = [r for r in new if r["repeat"] == rep]
        before, after = sum(r["seconds"] for r in a), sum(r["seconds"] for r in b)
        per_pass.append({"repeat": rep, "ms_saved_per_request": 1000 * (before-after) / len(a),
                         "throughput_ratio": before/after})
    gains = [v["ms_saved_per_request"] for v in per_pass]
    mean = stats.mean(gains)
    # df=5, two-sided t=.975. This estimates repeat noise for this fixed corpus.
    half_width = 2.570581835636305 * stats.stdev(gains) / math.sqrt(len(gains))
    before, after = sum(r["seconds"] for r in original), sum(r["seconds"] for r in new)
    return {"mean_ms_saved": mean, "ms_saved_95pct": [mean-half_width, mean+half_width],
            "latency_reduction_pct": 100*(1-after/before), "throughput_ratio": before/after,
            "per_repetition": per_pass}


def group(table, prompt_ids, repeats):
    rows = {m: [table[rep,p,m] for rep in repeats for p in prompt_ids] for m in METHODS}
    if not prompt_ids:
        return None
    return {"prompt_ids": list(prompt_ids), "arms": {m: arm(rows[m]) for m in METHODS},
            "old_to_new": difference(rows["old"], rows["new"], repeats),
            "target_to_new": difference(rows["target"], rows["new"], repeats)}


def report(folder=OUT):
    prompts = {p["id"]: p for p in lines(ROOT / "data/phase4/final-inputs.jsonl")}
    refs = {p: read(folder / "oracle" / f"{p}.json") for p in prompts}
    trials = lines(folder / "timings.jsonl")
    protocol = read(folder / "protocol.json")
    schedule = protocol["schedule"]
    table = {(r["repeat"],r["input_id"],r["method"]):r for r in trials}
    repeats = sorted({rep for rep, _, _, _ in schedule})
    if len(repeats) != 6:
        raise ValueError("This analysis uses a six-repetition interval")
    if len(trials) != len(table) or set(table) != {(rep,p,m) for rep,p,m,_ in schedule}:
        raise ValueError("Trial keys do not match the completed protocol")
    for rep,p,m,slot in schedule:
        row, ref = table[rep,p,m], refs[p]
        assert row["order"] == slot and row["output_tokens"] == len(row["output_ids"])
        assert ref["input_ids"] == prompts[p]["input_ids"] and ref["match"] and ref["direct_ids"] == ref["expected"]
        assert row["matched"] == (row["output_ids"] == ref["expected"])
        assert table[rep,p,"old"]["output_ids"] == table[rep,p,"new"]["output_ids"]
    exact = {}
    for m in METHODS:
        full = [r for r in trials if r["method"] == m]
        good = [p for p in prompts if all(table[r,p,m]["matched"] for r in repeats)]
        correct = sum(row["matched"] for row in full)
        exact[m] = {"prompts": len(prompts), "prompts_all_repetitions_exact": len(good), "repeats": len(repeats),
                    "trials": len(full), "exact_trials": correct, "divergent_trials": len(full)-correct,
                    "oom_trials": 0, "trial_id_match_rate": correct/len(full)}
    good = [p for p in prompts if all(table[r,p,m]["matched"] for r in repeats for m in METHODS)]
    triggered = {p: all(table[r,p,"new"]["first_round"].get("prefill_rejection", False) for r in repeats)
                 for p in prompts}
    for rep in repeats:
        for p in prompts:
            assert triggered[p] == table[rep,p,"new"]["first_round"].get("prefill_rejection", False)
    inp_rows = []
    for p, inp in prompts.items():
        g = group(table, [p], repeats)
        a = g["arms"]
        inp_rows.append({"id": p, "task": inp["task"], "input_tokens": len(inp["input_ids"]),
                         "target_output_tokens": len(refs[p]["expected"]), "stop": refs[p]["stop"],
                         "early_reject": triggered[p], "strict": p in good,
                         "old_matches": sum(table[r,p,"old"]["matched"] for r in repeats),
                         "new_matches": sum(table[r,p,"new"]["matched"] for r in repeats),
                         **{m+"_mean_ms": a[m]["mean_request_ms"] for m in METHODS},
                         "old_to_new_ratio": g["old_to_new"]["throughput_ratio"],
                         # Equal output lengths are necessary for interpreting wall ratios as throughput ratios.
                         "target_to_new_ratio": g["target_to_new"]["throughput_ratio"] if p in good else None,
                         "old_draft_calls": a["old"]["draft_calls"], "new_draft_calls": a["new"]["draft_calls"],
                         "old_verify_calls": a["old"]["verify_calls"], "new_verify_calls": a["new"]["verify_calls"]})
    with (folder/"per-prompt.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(inp_rows[0]))
        writer.writeheader()
        writer.writerows(inp_rows)
    groups = {"all_correct": group(table, good, repeats),
              "triggered": group(table, [p for p in good if triggered[p]], repeats),
              "untriggered": group(table, [p for p in good if not triggered[p]], repeats)}
    for task in sorted({p["task"] for p in prompts.values()}):
        groups[task] = group(table,[p for p in good if prompts[p]["task"] == task],repeats)
    errors = [read(p) for p in sorted((folder/"final-divergences").glob("*.json"))]
    all_old = [r for r in trials if r["method"]=="old"]
    all_new = [r for r in trials if r["method"]=="new"]
    summary = {
        "raw_trials":len(trials), "independent_prompts":len(prompts), "repetitions":repeats,
        "correctness_against_clean_target":exact, "old_new_identical_pairs":len(all_old),
        "all_old_new_identical_output_comparison":difference(all_old,all_new,repeats),
        "strict_correct_ids":good, "excluded_ids":[p for p in prompts if p not in good],
        "triggered_prompts_all":sum(triggered.values()), "groups":groups,
        "natural_stops":dict(Counter(r["stop"] for r in refs.values())),
        "target_only_fresh_process_peak_MiB":max(r["peak_bytes"] for r in refs.values()) / 2**20,
        "divergence_diagnoses":{r["input_id"]:r["classification"] for r in errors},
        "per_prompt_file":"per-prompt.csv",
    }
    representative_file = folder / "paired-examples.jsonl"
    if representative_file.exists():
        examples = lines(representative_file)
        example_table = {(r["repeat"],r["example"],r["method"]): r for r in examples}
        summary["paired_examples"] = {}
        for name in sorted({r["example"] for r in examples}):
            assert all(example_table[rep,name,m]["matched"] for rep in repeats for m in METHODS)
            summary["paired_examples"][name] = group(example_table,[name],repeats)
    (folder/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{len(trials)} timed requests, {len(good)}/{len(prompts)} prompts exact in all three arms.")
    if groups["all_correct"]:
        comparison = groups["all_correct"]
        print("Paired throughput: "
              f"new/old={comparison['old_to_new']['throughput_ratio']:.4f}x, "
              f"new/target={comparison['target_to_new']['throughput_ratio']:.4f}x")
    return summary


if __name__ == "__main__":
    report()

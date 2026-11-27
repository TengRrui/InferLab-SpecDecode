"""Recompute Phase 3 correctness, diagnostic evidence and matched timings using Python stdlib."""

import sys

sys.dont_write_bytecode = True

import csv
import json
import math
import os
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "phase3"
OUT = ROOT / "results" / "phase4" / "audit"
KEY = ("stage", "mode", "input_id", "method", "repeat")
METHOD = ("stage", "mode", "method")
STATUS_NUMERICAL = "same-prefix numerical top-two reversal "
FORMAL_STAGES = {"screen", "holdout"}


def keyed(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(name, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})


def ids_valid(ids):
    return isinstance(ids, list) and all(type(token) is int and token >= 0 for token in ids)


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def first_difference(expected, observed):
    return next((i for i, (a, b) in enumerate(zip_longest(expected, observed)) if a != b), None)


def read_oracles():
    oracles = {}
    files = []
    for path in sorted((SOURCE / "oracle").glob("*.json")):
        ref = read_json(path)
        key = (ref["input_id"], ref["mode"])
        ref["file"] = path.relative_to(SOURCE).as_posix()
        ref["usable"] = (ref.get("status") == "ok" and ref.get("draft_loaded") is False
                         and ids_valid(ref.get("input_ids")) and len(ref["input_ids"]) == ref.get("input_tokens")
                         and ids_valid(ref.get("output_ids")) and ids_valid(ref.get("direct_ids"))
                         and ref["output_ids"] == ref["direct_ids"])
        if key in oracles:
            oracles[key]["usable"] = ref["usable"] = False
            oracles[key]["ambiguous_reference"] = ref["ambiguous_reference"] = True
        else:
            oracles[key] = ref
        files.append(ref)
    return oracles, files


def inspect_trials(oracles):
    rows = []
    with (SOURCE / "trials.jsonl").open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ref = oracles.get((row["input_id"], row["mode"]), {})
            row["source_line"] = lineno
            row["oracle"] = ref.get("file")
            row["formal"] = row["stage"] in FORMAL_STAGES and row.get("profile") is False
            row["id_outcome"] = "unverifiable"
            row["first_difference_0based"] = None
            observed = row.get("output_ids")
            issues = []
            if not ref.get("usable"):
                issues.append("missing or inconsistent independent target reference")
            elif ref["input_tokens"] != row.get("input_tokens"):
                issues.append("input token count differs from reference")
            elif ids_valid(observed):
                index = first_difference(ref["output_ids"], observed)
                row["first_difference_0based"] = index
                row["id_outcome"] = "exact" if index is None else "divergent"
            else:
                issues.append("full output IDs unavailable")
            reported = row.get("status")
            if reported in {"ok", "divergence"}:
                if row["id_outcome"] != {"ok": "exact", "divergence": "divergent"}[reported]:
                    issues.append("recorded status disagrees with independent sequence comparison")
                if not ids_valid(observed) or row.get("output_tokens") != len(observed):
                    issues.append("output token count does not match full ID sequence")
                elif (not positive(row.get("seconds")) or not positive(row.get("tokens_per_s"))
                      or not math.isclose(row["tokens_per_s"], len(observed) / row["seconds"])):
                    issues.append("recorded throughput disagrees with token count / wall time")
            row["issues"] = issues
            row["diagnostic_status"] = None
            rows.append(row)
    slots = keyed(rows, KEY)
    for key, attempts in slots.items():
        if len(attempts) > 1:
            for row in attempts:
                row["issues"].append("duplicate stage/mode/input/method/repeat")
        for row in attempts:
            row["timing_valid"] = row["id_outcome"] == "exact" and row["status"] == "ok" and not row["issues"]
    for row in rows:
        slot = (row["stage"], row["mode"], row["input_id"], "target", row["repeat"])
        targets = slots.get(slot, [])
        target = targets[0] if len(targets) == 1 else {}
        row["target_source_line"] = target.get("source_line")
        row["target_seconds"] = target.get("seconds") if target.get("timing_valid") else None
        row["formal_pair"] = bool(row["formal"] and row["timing_valid"] and target.get("formal")
                                  and target.get("timing_valid"))
        row["paired_speedup"] = row["target_seconds"] / row["seconds"] if row["formal_pair"] else None
        row["paired_target_tps"] = len(target["output_ids"]) / target["seconds"] if row["formal_pair"] else None
        row["paired_method_tps"] = len(row["output_ids"]) / row["seconds"] if row["formal_pair"] else None
    return rows


def valid_top_two(snap):
    ids = snap["top2_ids"]
    logits = snap["top2_logits"]
    winner = snap["argmax"]
    return (ids_valid(ids) and len(ids) == len(set(ids)) == 2 and len(logits) == 2
            and all(math.isfinite(value) for value in logits) and logits[0] >= logits[1]
            and winner in ids and logits[ids.index(winner)] == max(logits)
            and math.isclose(snap["top2_margin"], logits[0] - logits[1]))


def inspect_diagnostic(row, ref, path, eos):
    result = {key: row[key] for key in KEY}
    result.update(source_line=row["source_line"], file=path.relative_to(SOURCE).as_posix(),
                  audit_status="unresolved", issues=[])
    issues = result["issues"]
    try:
        d = read_json(path)
        idx = row["first_difference_0based"]
        if idx is None or row["id_outcome"] != "divergent":
            issues.append("no independently confirmed divergence")
            return result
        expected, actual = ref["output_ids"], row["output_ids"]
        prefix = ref["input_ids"] + expected[:idx]
        result.update(recorded_class=d.get("classification"), recomputed_class="unresolved",
                      first_difference_0based=idx, prefix_tokens=len(prefix), replay_error=d.get("replay_error"))
        if (d["input_id"] != row["input_id"] or d["expected_ids"] != expected or d["observed_ids"] != actual
                or idx != d["index"] or d["k_by_round"] != row.get("k_by_round")):
            issues.append("diagnostic does not match source trial, reference or first differing position")
        ref_token, actual_token = expected[idx], actual[idx]
        first_eos = next((i for i, token in enumerate(expected) if token in eos), None)
        result.update(reference_id=ref_token, observed_id=actual_token, first_reference_eos_0based=first_eos,
                      divergence_after_reference_eos=(first_eos is not None and idx > first_eos),
                      observed_replay=d.get("diagnostic_output_reproduces"),
                      direct_replay=d.get("direct_reproduces_reference"))
        if d.get("replay_error") or not (result["observed_replay"] and result["direct_replay"]):
            issues.append("replay returned an error or did not reproduce both sequences")
        direct, block, loc = d["direct_round"], d["block_round"], d["row_in_round"]
        score_row = loc - int(block["first_row_from_prefill"])
        block_inputs = block["verification_input_ids"]
        before = block["cache_before"]["target"]
        single_before = direct["cache_before"]["target"]
        block_prefix_ok = (0 <= loc < len(block["committed"]) and idx == block["committed_before"] + loc
                           and block["prefix_ids"] + block["committed"][:loc] == prefix
                           and 0 <= before <= len(prefix) and prefix[:before] + block_inputs[:score_row + 1] == prefix)
        single_prefix_ok = (direct["prefix_ids"] == prefix and direct["committed_before"] == idx
                            and 0 <= single_before <= len(prefix)
                            and prefix[:single_before] + direct["verification_input_ids"] == prefix
                            and len(direct["verification_input_ids"]) <= 1)
        result.update(diagnostic_prefix_ok=(d["prefix_ids"] == prefix), single_prefix_ok=single_prefix_ok,
                      block_prefix_ok=block_prefix_ok, block_kv_before=before, block_input_tokens=len(block_inputs),
                      row_in_round=loc)
        if not all((result["diagnostic_prefix_ok"], single_prefix_ok, block_prefix_ok)):
            issues.append("direct/block history or selected row describes a different textual prefix")
        if (direct["committed"] != [ref_token] or direct["target_choices"][0] != ref_token
                or block["committed"][loc] != actual_token or block["target_choices"][loc] != actual_token):
            issues.append("recorded model choice or committed token disagrees with the divergence")

        snaps = {"direct_step": direct["target_top2"][0], "block_step": block["target_top2"][loc],
                 "full_prefix": d["full_prefix"], "fresh_single": d["fresh_single"], "fresh_block": d["fresh_block"]}
        history = d["history_by_current_forward"]
        for label in ("serial_single", "serial_block", "spec_single", "spec_block"):
            snaps[label] = history[label]
        for label, snap in snaps.items():
            result[label] = snap
            if not valid_top_two(snap):
                issues.append(f"incomplete or inconsistent top two for {label}")
        pair = {ref_token, actual_token}
        if (snaps["direct_step"]["argmax"] != ref_token or snaps["block_step"]["argmax"] != actual_token
                or set(snaps["direct_step"]["top2_ids"]) != pair or set(snaps["block_step"]["top2_ids"]) != pair):
            issues.append("original direct/block top-two scores do not show the reported reversal")
        choices = {key: value["argmax"] for key, value in history.items()}
        if (choices["serial_single"] != ref_token or choices["spec_block"] != actual_token
                or {choices["serial_block"], choices["spec_single"]} - pair):
            issues.append("history-by-current-forward replay does not reproduce the two endpoint choices")
        else:
            cross = choices["serial_block"], choices["spec_single"]
            if cross == (actual_token, ref_token) and len(block_inputs) > 1:
                cause = "from current block shape"
            elif cross == (ref_token, actual_token):
                cause = "from earlier KV computation shapes"
            else:
                cause = "across combinations of KV history and current block"
            result["recomputed_class"] = STATUS_NUMERICAL + cause
        if result["recomputed_class"] != result["recorded_class"]:
            issues.append("crossed-history classification differs from recorded classification")
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        issues.append(f"{type(exc).__name__}: {exc}")
    if not issues:
        result["audit_status"] = "verified"
    return result


def inspect_diagnostics(rows, oracles, eos):
    files = {path.relative_to(SOURCE).as_posix(): path for path in (SOURCE / "divergences").glob("*.json")}
    linked = Counter()
    records = []
    for row in rows:
        if row["id_outcome"] != "divergent" and row["status"] != "divergence" and not row.get("diagnostic"):
            continue
        name = (row.get("diagnostic") or "").replace("\\", "/")
        linked[name] += 1
        if name in files:
            record = inspect_diagnostic(row, oracles.get((row["input_id"], row["mode"]), {}), files[name], eos)
        else:
            record = {key: row[key] for key in KEY}
            record.update(source_line=row["source_line"], file=name, audit_status="unresolved",
                          issues=["missing referenced diagnostic"])
        row["diagnostic_status"] = record["audit_status"]
        records.append(record)
    for name in sorted(set(files) - set(linked)):
        records.append({"file": name, "audit_status": "orphan", "issues": ["no source trial references file"]})
    by_line = {r["source_line"]: r for r in rows}
    for record in records:
        if record.get("file") and linked[record["file"]] > 1:
            record["issues"].append("multiple source trials reference this diagnostic")
            record["audit_status"] = by_line[record["source_line"]]["diagnostic_status"] = "unresolved"
    return records


def summarize(group, repeats):
    per_input = keyed(group, ("input_id",))
    expected = set(repeats[group[0]["stage"]])
    exact_prompts = sum(len(trials) == len(expected) and {r["repeat"] for r in trials} == expected
                        and all(r["id_outcome"] == "exact" for r in trials) for trials in per_input.values())
    exact = sum(r["id_outcome"] == "exact" for r in group)
    paired = [r for r in group if r["formal_pair"]]
    excluded = [r for r in group if r["formal"] and not r["formal_pair"]]
    excluded_targets = [r["target_seconds"] for r in excluded if positive(r["target_seconds"])]
    failed_times = [r["seconds"] for r in group if not r["timing_valid"] and positive(r.get("seconds"))]
    tokens = sum(len(r["output_ids"]) for r in paired)
    target_s = sum(r["target_seconds"] for r in paired)
    method_s = sum(r["seconds"] for r in paired)
    per_rep = keyed(paired, ("repeat",))
    statuses = Counter(r["status"] for r in group)
    seen_repeats = sorted({r["repeat"] for r in group})
    return dict(
        prompts=len(per_input), planned_repeats=sorted(expected),
        repeat_count=len(seen_repeats), observed_repeats=seen_repeats, trials=len(group),
        exact_prompts_all_repeats=exact_prompts, exact_trials=exact, trial_id_match_rate=exact / len(group),
        divergent_trials=sum(r["id_outcome"] == "divergent" for r in group),
        unverifiable_trials=sum(r["id_outcome"] == "unverifiable" for r in group),
        unresolved_diagnostics=sum(r["diagnostic_status"] == "unresolved" for r in group),
        oom_trials=statuses["oom"], error_trials=statuses["error"], recorded_statuses=dict(statuses),
        formal_paired_prompts=len({r["input_id"] for r in paired}), formal_paired_trials=len(paired),
        formal_paired_tokens=tokens if paired else None, paired_target_seconds=target_s if paired else None,
        paired_method_seconds=method_s if paired else None,
        paired_target_tps=tokens / target_s if paired else None, paired_method_tps=tokens / method_s if paired else None,
        paired_speedup=target_s / method_s if paired else None,
        paired_speedup_by_repeat={rep: sum(r["target_seconds"] for r in values) / sum(r["seconds"] for r in values)
                                  for (rep,), values in sorted(per_rep.items())},
        excluded_formal_trials=len(excluded), excluded_timed_targets=len(excluded_targets),
        excluded_target_seconds=sum(excluded_targets) if excluded_targets else None,
        failed_trials_with_seconds=len(failed_times), failed_raw_seconds=sum(failed_times) if failed_times else None,
    )


def main():
    for variable in ("TEMP", "TMP", "TMPDIR"):
        os.environ[variable] = str(ROOT / "tmp")
    OUT.mkdir(parents=True, exist_ok=True)
    config = read_json(SOURCE / "config.json")
    repeats = {"screen": range(config["screen_repetitions"]), "holdout": range(1, config["holdout_repetitions"] + 1),
               "tune": [0], "dev-profile": [0], "holdout-profile": [1]}
    oracles, refs = read_oracles()
    rows = inspect_trials(oracles)
    diags = inspect_diagnostics(rows, oracles, set(config["eos_token_ids"]))
    write_csv("diagnostics.csv", diags)

    trial_fields = (*KEY, "split", "task", "nominal", "input_tokens", "source_line", "oracle", "status",
                    "id_outcome", "first_difference_0based", "output_tokens", "seconds", "formal", "target_source_line",
                    "target_seconds", "formal_pair", "paired_target_tps", "paired_method_tps",
                    "paired_speedup", "diagnostic", "diagnostic_status",
                    "issues", "error_stage", "error_type", "error")
    write_csv("trials.csv", [{key: r.get(key) for key in trial_fields} for r in rows])
    methods = []
    strata = []
    for key, group in sorted(keyed(rows, METHOD).items()):
        descriptor = dict(zip(METHOD, key))
        methods.append({**descriptor, **summarize(group, repeats)})
    # Each method first pairs with its own target. The all-method intersection is a separately labeled population.
    for (stage, mode), group in sorted(keyed(rows, ("stage", "mode")).items()):
        if stage != "holdout":
            continue
        by_method = keyed(group, ("method",))
        common = set.intersection(*({(r["input_id"], r["repeat"]) for r in trials if r["formal_pair"]}
                                    for trials in by_method.values()))
        for (method,), trials in sorted(by_method.items()):
            for r in trials:
                r["cohort"] = ("all methods correct" if (r["input_id"], r["repeat"]) in common
                               else "at least one method excluded")
            for axis in ("task", "nominal", "input_id", "cohort"):
                for (value,), subset in sorted(keyed(trials, (axis,)).items()):
                    record = dict(stage=stage, mode=mode, method=method, axis=axis, value=value)
                    if axis == "input_id":
                        record.update(task=subset[0]["task"], nominal=subset[0]["nominal"],
                                      input_tokens=subset[0]["input_tokens"])
                    strata.append({**record, **summarize(subset, repeats)})
    write_csv("methods.csv", methods)
    write_csv("holdout-strata.csv", strata)
    ids_by_prompt = defaultdict(set)
    oracle_rows = []
    for ref in refs:
        if ids_valid(ref.get("input_ids")):
            ids_by_prompt[ref["input_id"]].add(tuple(ref["input_ids"]))
        has_output = ids_valid(ref.get("output_ids"))
        oracle_rows.append(dict(
            input_id=ref["input_id"], mode=ref["mode"], file=ref["file"], status=ref.get("status"),
            draft_loaded=ref.get("draft_loaded"), input_tokens=ref.get("input_tokens"),
            output_tokens=len(ref["output_ids"]) if has_output else None,
            direct_matches_hf=(ref.get("direct_ids") == ref["output_ids"]) if has_output else None,
            usable=ref["usable"], ambiguous_reference=ref.get("ambiguous_reference", False), error=ref.get("error")))
    write_csv("oracles.csv", oracle_rows)
    summary = dict(
        raw_trials=len(rows), raw_unique_keys=len(keyed(rows, KEY)),
        reported_statuses=Counter(r["status"] for r in rows), independently_compared=Counter(r["id_outcome"] for r in rows),
        trial_rows_with_audit_issues=sum(bool(r["issues"]) for r in rows),
        oracle_files=len(refs), usable_oracles=sum(r["usable"] for r in refs),
        distinct_input_names=len(ids_by_prompt),
        distinct_input_id_sequences=len({ids for sequences in ids_by_prompt.values() for ids in sequences}),
        input_names_with_multiple_sequences=sorted(name for name, ids in ids_by_prompt.items() if len(ids) > 1),
        diagnostics=Counter(d["audit_status"] for d in diags),
        rederived_verified_classes=Counter(d["recomputed_class"] for d in diags if d["audit_status"] == "verified"),
        divergent_after_first_reference_eos=sum(bool(d.get("divergence_after_reference_eos")) for d in diags),
    )
    (OUT / "counts.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

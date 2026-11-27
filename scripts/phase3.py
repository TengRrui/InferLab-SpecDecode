"""Offline, batch-one experiments on a single GPU. See docs/phase3.md."""

import argparse
import gc
import itertools
import json
import os
import platform
import statistics
import subprocess
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch

from scripts.phase2 import CUDA, DRAFT, ROOT, TARGET, load_model, load_target, weight_placement
from src.awq_reduction import single_split_awq
from src.cached_qwen import CachedQwen
from src.logits import summarize_logits


OUT = ROOT / "results/phase3"
INPUTS = ROOT / "data/phase3/inputs.jsonl"
INT4 = ROOT / "models/Qwen3-0.6B-GPTQ-Int4"
KS = (1, 2, 4, 8)
LENGTHS = (128, 512, 1024)
LIMIT = {"fixed": 24, "natural": 48}
MARGINS = (-0.08, 0.0, 0.12)
EOS = json.loads((TARGET / "generation_config.json").read_text())["eos_token_id"]
MIB = 1024 ** 2


def now():
    return datetime.now(timezone.utc).isoformat()


def read_lines(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def cases(split, nominal=None):
    return [r for r in read_lines(INPUTS) if r["split"] == split and (nominal is None or r["nominal"] == nominal)]


def eos_ids(mode):
    return EOS if mode == "natural" else []


def hardware():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm",
         "--format=csv,noheader"], capture_output=True, text=True,
    )
    return result.stdout.strip() or result.stderr.strip()


def environment():
    save(OUT / "environment.json", {
        "date_utc": now(), "python": os.sys.executable, "python_version": platform.python_version(),
        "wsl": os.environ["WSL_DISTRO_NAME"], "kernel": platform.release(), "gpu": hardware(),
        "compute_capability": torch.cuda.get_device_capability(), "cuda": torch.version.cuda,
        "packages": {p: metadata.version(p) for p in
                     ["torch", "triton", "transformers", "autoawq", "accelerate", "safetensors", "numpy"]},
        "target": str(TARGET), "draft_bf16": str(DRAFT), "draft_int4": str(INT4),
        "target_revision": json.loads((ROOT / "STATE.json").read_text())["target"]["revision"],
        "attention": "sdpa", "cache": "DynamicCache", "gpu_device": str(CUDA),
        "awq_triton_split_k_iters": 1, "awq_large_prefill": "installed dequantize + torch.matmul at M >= 1024",
        "env": {k: os.environ.get(k) for k in ["HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE",
                "HF_DATASETS_CACHE", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "TMPDIR",
                "TMP", "TEMP", "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR",
                "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]},
    })
    save(OUT / "config.json", {
        "batch": 1, "do_sample": False, "num_beams": 1, "enable_thinking": False,
        "eos_token_ids": EOS, "limits": LIMIT, "fixed_eos_behavior": "greedy EOS is allowed as a token; stopping is disabled",
        "input_nominal_lengths": LENGTHS, "fixed_k": KS, "screen_repetitions": 1,
        "awq_triton_split_k_iters": 1, "numerical_probe": "awq-reduction-probe.json",
        "holdout_repetitions": 3, "natural_holdout_nominal": 128, "threshold_grid": MARGINS,
        "selection": "maximize correct development coverage, then minimize fixed-length latency sum on common correct inputs",
        "measurement": "warm weights and kernels; synchronize immediately before/after decode; excludes load/tokenization/disk",
        "interleaving": "rotate precision groups across length and repetition, rotate methods per prompt; unload draft for target timing",
        "profiling": "separate trials; no detailed events or top-2 reads in formal runs",
    })


def clean_name(case, mode):
    return OUT / "oracle" / f"{case['id']}-{mode}.json"


def hf_greedy(model, case, mode):
    inputs = torch.tensor([case["input_ids"]], device=CUDA)
    out = model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=LIMIT[mode],
        do_sample=False, num_beams=1, temperature=None, top_k=None, top_p=None,
        use_cache=True, eos_token_id=eos_ids(mode), pad_token_id=151643,
    )
    return out[0, inputs.shape[1]:].tolist()


def errors(exc):
    return {"status": "oom" if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower() else "error",
            "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}


@torch.inference_mode()
def clean_oracle(split):
    from src.bench_decode import decode

    (OUT / "oracle").mkdir(exist_ok=True)
    if split == "dev":
        environment()
    target, load = load_target()
    save(OUT / f"clean-target-{split}.json", {"pid": os.getpid(), "load": load, "gpu": hardware()})
    for size in LENGTHS:
        for case in cases(split, size):
            modes = ("fixed", "natural") if split == "holdout" and size == 128 else ("fixed",)
            for mode in modes:
                path = clean_name(case, mode)
                if path.exists():
                    old = json.loads(path.read_text())
                    if old.get("status") == "ok" and old.get("input_ids") == case["input_ids"]:
                        continue
                rec = {"input_id": case["id"], "input_ids": case["input_ids"],
                       "input_tokens": len(case["input_ids"]), "mode": mode,
                       "pid": os.getpid(), "draft_loaded": False}
                try:
                    reference = hf_greedy(target, case, mode)
                    for warm in (True, False):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        actual = decode(target, None, case["input_ids"], max_new_tokens=3 if warm else LIMIT[mode],
                                        eos_ids=eos_ids(mode), k=0)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                    rec.update(output_ids=reference, direct_ids=actual["output_ids"], seconds=elapsed,
                               status="ok" if actual["output_ids"] == reference else "divergence",
                               peak_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
                    if mode == "fixed" and len(reference) != LIMIT[mode]:
                        raise ValueError("HF target did not generate the fixed output length")
                except Exception as exc:
                    rec.update(errors(exc))
                save(path, rec)
                print("oracle", case["id"], mode, rec["status"], len(rec.get("output_ids", [])), flush=True)
                if rec["status"] not in ("ok", "oom"):
                    raise RuntimeError(f"Independent target check failed; see {path}")


def rotate(values, offset):
    offset %= len(values)
    return values[offset:] + values[:offset]


def method_k(method, policy):
    if method == "target":
        return 0
    if method.startswith("adaptive"):
        return policy["start_k"]
    return int(method.rsplit("k", 1)[1])


def round_totals(result):
    rounds = result["rounds"]
    proposed = sum(r["proposed"] for r in rounds)
    accepted = sum(r["accepted"] for r in rounds)
    origin = {name: sum(r[name] is not None for r in rounds) for name in ("correction", "bonus", "direct")}
    nout = len(result["output_ids"])
    if accepted + sum(origin.values()) != nout:
        raise ValueError("Committed token sources do not sum to the output length")
    return {"output_tokens": nout, "round_count": len(rounds), "proposed": proposed, "accepted": accepted,
            "acceptance_rate": accepted / proposed if proposed else None, "commits_per_round": nout / len(rounds),
            "draft_calls": sum(r["draft_calls"] for r in rounds), "verify_calls": sum(r["verify_calls"] for r in rounds),
            "draft_prefill_calls": result["draft_prefill_calls"], "target_prefill_calls": result["target_prefill_calls"],
            "k_by_round": [r["k"] for r in rounds], "proposed_by_round": [r["proposed"] for r in rounds],
            "accepted_by_round": [r["accepted"] for r in rounds], **origin}


def diagnose(target, draft, case, mode, k, policy, expected, observed, path, choices, *, max_new_tokens=None):
    from src.bench_decode import decode

    index = next(i for i, (a, b) in enumerate(itertools.zip_longest(expected, observed)) if a != b)
    prefix = case["input_ids"] + expected[:index]
    data = {"input_id": case["id"], "index": index, "expected_ids": expected, "observed_ids": observed, "k_by_round": choices,
            "prefix_ids": prefix, "classification": "unresolved"}
    save(path, data)
    cap = LIMIT[mode] if max_new_tokens is None else max_new_tokens
    try:
        replay = decode(target, draft, case["input_ids"], max_new_tokens=cap, eos_ids=eos_ids(mode),
                        k=k, policy={**policy, "replay_ks": choices} if policy else None, diagnostic=True)
        direct = decode(target, None, case["input_ids"], max_new_tokens=cap, eos_ids=eos_ids(mode),
                        k=0, diagnostic=True)
        data["diagnostic_output_reproduces"] = replay["output_ids"] == observed
        data["direct_reproduces_reference"] = direct["output_ids"] == expected
        data["direct_round"] = direct["rounds"][index]
        offset = 0
        for round_index, step in enumerate(replay["rounds"]):
            n = step["accepted"] + sum(step[key] is not None for key in ["direct", "correction", "bonus"])
            if offset <= index < offset + n:
                data["block_round"], data["row_in_round"] = step, index - offset
                break
            offset += n
        save(path, data)
        ids = torch.tensor([prefix], device=CUDA)
        rows = target(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1).logits
        data["full_prefix"] = summarize_logits(rows[0])[0]
        step = data["block_round"]
        if step.get("verification_input_ids"):
            adapter = CachedQwen(target)
            before = step["cache_before"]["target"]
            block = step["verification_input_ids"]
            loc = data["row_in_round"]
            score_row = loc - int(step["first_row_from_prefill"])
            def score(adapter, anchor, style):
                if score_row < 0:
                    return summarize_logits(anchor[None, :])[0]
                if style == "block":
                    row = adapter.append(block)[score_row]
                else:
                    for token in block[:score_row+1]:
                        row = adapter.append([token])[-1]
                return summarize_logits(row[None, :])[0]
            for style in ("single", "block"):
                first = adapter.prefill(prefix[:before])
                data[f"fresh_{style}"] = score(adapter, first, style)
            # Rebuild the exact pre-round KV through both causal histories. The
            # host-side token ledger checks that every crop retained the same text.
            paths = {}
            for history in ("serial", "spec"):
                for style in ("single", "block"):
                    first = adapter.prefill(case["input_ids"])
                    cached_ids = list(case["input_ids"])
                    if history == "serial":
                        for token in prefix[len(cached_ids):before]:
                            adapter.append([token])
                            cached_ids.append(token)
                    else:
                        for prev in replay["rounds"][:round_index]:
                            past_block = prev["verification_input_ids"]
                            if past_block:
                                adapter.append(past_block)
                                cached_ids.extend(past_block)
                            retain = prev["cache_after_crop"]["target"]
                            adapter.crop(retain)
                            del cached_ids[retain:]
                    assert adapter.cache_length == before and cached_ids == prefix[:before]
                    assert cached_ids + block[:score_row+1] == prefix
                    paths[f"{history}_{style}"] = score(adapter, first, style)
            data["history_by_current_forward"] = paths
            a, b = expected[index], observed[index]
            direct_top = data["direct_round"]["target_top2"][0]
            block_top = step["target_top2"][loc]
            if (data["diagnostic_output_reproduces"] and data["direct_reproduces_reference"]
                    and a in block_top["top2_ids"] and b in direct_top["top2_ids"]
                    and paths["serial_single"]["argmax"] == a and paths["spec_block"]["argmax"] == b):
                if paths["spec_single"]["argmax"] == a and paths["serial_block"]["argmax"] == b and len(block)>1:
                    data["classification"] = "same-prefix numerical top-two reversal from current block shape"
                elif paths["spec_single"]["argmax"] == b and paths["serial_block"]["argmax"] == a:
                    data["classification"] = "same-prefix numerical top-two reversal from earlier KV computation shapes"
                else:
                    data["classification"] = "same-prefix numerical top-two reversal across combinations of KV history and current block"
    except Exception as exc:
        data["replay_error"] = errors(exc)
    save(path, data)
    return data["classification"]


class Suite:
    def __init__(self, stage, policy=None):
        self.stage = stage
        self.policy = policy
        self.target, load = load_target()
        self.draft = None
        self.precision = "none"
        self.raw = OUT / "trials.jsonl"
        self.history = {(r["stage"], r["input_id"], r["mode"], r["method"], r["repeat"]) for r in read_lines(self.raw)
                        if r["status"] in ("ok", "divergence", "oom")}
        append(OUT / "loads.jsonl", {"stage": stage, "time": now(), "pid": os.getpid(), "target": load, "gpu": hardware()})

    def set_precision(self, precision):
        if precision == self.precision:
            return
        self.draft = None
        self.precision = "none"
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        if precision != "none":
            path, dtype = (DRAFT, torch.bfloat16) if precision == "bf16" else (INT4, torch.float16)
            self.draft = load_model(path, CUDA, dtype)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.precision = precision
        append(OUT / "loads.jsonl", {"stage": self.stage, "time": now(), "pid": os.getpid(), "precision": precision,
               "before_bytes": base, "loaded_bytes": torch.cuda.memory_allocated(),
               "weights": weight_placement(self.draft) if self.draft is not None else None, "gpu": hardware()})

    def group(self, batch, mode, methods, repeat, precision, offset=0, profile=False, policies=None):
        from src.bench_decode import decode

        planned = [(c, m) for i, c in enumerate(rotate(batch, offset)) for m in rotate(methods, offset+i)
                   if (self.stage, c["id"], mode, m, repeat) not in self.history]
        if not planned:
            return
        load_error = None
        try:
            self.set_precision(precision)
        except Exception as exc:
            load_error = errors(exc)
        warmed = set()
        for case, method in planned:
            policy = (policies or {}).get(method, self.policy) if method.startswith("adaptive") else None
            k = method_k(method, policy)
            rec = {"stage": self.stage, "split": case["split"], "input_id": case["id"], "input_tokens": len(case["input_ids"]),
                   "task": case["task"], "nominal": case["nominal"], "mode": mode, "limit": LIMIT[mode],
                   "method": method, "precision": precision, "k": k, "repeat": repeat, "profile": profile,
                   "device": "cuda:0", "pid": os.getpid(), "time_utc": now()}
            if load_error:
                append(self.raw, {**rec, **load_error, "error_stage": "load"})
                continue
            ref = json.loads(clean_name(case, mode).read_text())
            if ref["input_ids"] != case["input_ids"]:
                raise ValueError(f"Input IDs changed since target-only measurement: {case['id']}")
            if ref["status"] != "ok":
                append(self.raw, {**rec, "status": "oracle_unavailable", "oracle_status": ref["status"]})
                continue
            stage = "warmup"
            try:
                if method not in warmed:
                    decode(self.target, self.draft, case["input_ids"], max_new_tokens=min(10, max(k+2, 4)),
                           eos_ids=[], k=k, policy=policy)
                    warmed.add(method)
                stage = "generation"
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = decode(self.target, self.draft, case["input_ids"], max_new_tokens=LIMIT[mode],
                                eos_ids=eos_ids(mode), k=k, policy=policy, profile=profile)
                torch.cuda.synchronize()
                secs = time.perf_counter() - start
                peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                ids = result["output_ids"]
                rec.update(**round_totals(result), output_ids=ids, seconds=secs, tokens_per_s=len(ids)/secs,
                           peak_bytes=peak, reserved_bytes=reserved, clean_target_peak_bytes=ref["peak_bytes"],
                           stop="eos" if mode == "natural" and ids[-1] in EOS else "limit",
                           status="ok" if ids == ref["output_ids"] else "divergence")
                if policy is not None:
                    rec["policy_draft_ms_by_round"] = [s.get("policy_draft_ms") for s in result["rounds"]]
                    rec["policy_verify_ms_by_round"] = [s.get("policy_verify_ms") for s in result["rounds"]]
                if profile:
                    rec["profile_rounds"] = result["rounds"]
                    rec["prefill_ms"] = {name: value for name, value in result.items() if "prefill" in name and "ms" in name}
                if rec["status"] == "divergence":
                    folder = OUT / "divergences"
                    folder.mkdir(exist_ok=True)
                    path = folder / f"{self.stage}-{case['id']}-{mode}-{method}-r{repeat}.json"
                    diagnose(self.target, self.draft, case, mode, k, policy, ref["output_ids"], ids, path, rec["k_by_round"])
                    rec["diagnostic"] = str(path.relative_to(OUT))
            except Exception as exc:
                rec.update(errors(exc), error_stage=stage)
            append(self.raw, rec)
            print(self.stage, case["id"], mode, method, repeat, rec["status"], round(rec.get("seconds", 0), 3), flush=True)
            if rec["status"] in ("oom", "error"):
                gc.collect()
                torch.cuda.empty_cache()
            if rec["status"] == "error":
                raise RuntimeError(f"{method} failed during {stage}: {rec['error']}")


def select_fixed(rows):
    methods = [f"bf16-k{k}" for k in KS]
    expected = {c["id"] for c in cases("dev")}
    valid = {m: {r["input_id"]: r for r in rows if r["method"] == m and r["status"] == "ok"}
             for m in [*methods, "target"]}
    # Prefer complete methods, then pair on common inputs if all fixed methods have gaps.
    coverage = max(len(valid[m]) for m in methods)
    eligible = [m for m in methods if len(valid[m]) == coverage]
    common = expected.intersection(valid["target"], *(valid[m] for m in eligible))
    if not common:
        raise RuntimeError("No common correct development inputs for K selection")
    totals = {m: sum(valid[m][i]["seconds"] for i in sorted(common)) for m in eligible}
    return int(min(totals, key=totals.get).rsplit("k", 1)[1]), {
        "paired_ids": sorted(common), "sum_seconds": totals, "coverage": {m: len(valid[m]) for m in methods}}


@torch.inference_mode()
def screen():
    suite = Suite("screen")
    for i, size in enumerate(LENGTHS):
        batch = cases("dev", size)
        halves = [[f"bf16-k{k}" for k in KS[:2]], [f"bf16-k{k}" for k in KS[2:]]]
        for methods in ([["target"], *halves] if i == 0 else [halves[i%2], ["target"], halves[1-i%2]]):
            suite.group(batch, "fixed", methods, 0, "none" if methods == ["target"] else "bf16", i)


@torch.inference_mode()
def tune():
    all_rows = read_lines(OUT / "trials.jsonl")
    best, selection = select_fixed([r for r in all_rows if r["stage"] == "screen"])
    suite = Suite("dev-profile")
    for i, size in enumerate(LENGTHS):
        batch = cases("dev", size)
        suite.group(batch, "fixed", ["target"], 0, "none", i, profile=True)
        suite.group(batch, "fixed", [f"bf16-k{best}"], 0, "bf16", i, profile=True)
    rows = [r for r in read_lines(suite.raw) if r["stage"] == "dev-profile" and r["status"] == "ok"]
    if not rows:
        raise RuntimeError("No valid development profiles")
    fixed = [s for r in rows if r["precision"] == "bf16" for s in r["profile_rounds"]]
    direct = [s for r in rows if r["method"] == "target" for s in r["profile_rounds"] if s["verify_calls"]]
    base = {"start_k": best, "window": 4, "explore_rounds": 2, "online_weight": 0.5,
            "draft_ms": sum(s["draft_ms"] for s in fixed)/sum(s["proposed"] for s in fixed),
            "verify_ms": statistics.median(s["verify_ms"] for s in fixed),
            "target_ms": statistics.median(s["verify_ms"] for s in direct)}
    if min(base["draft_ms"], base["verify_ms"], base["target_ms"]) <= 0:
        raise ValueError(f"Invalid profile costs: {base}")
    policies = {f"adaptive-{margin:+.2f}": {**base, "margin": margin} for margin in MARGINS}
    suite.stage = "tune"
    for i, size in enumerate(LENGTHS):
        suite.group(cases("dev", size), "fixed", list(policies), 0, "bf16", i, policies=policies)
    trials = [r for r in read_lines(suite.raw) if r["stage"] == "tune" and r["status"] == "ok"]
    valid = {m: {r["input_id"]: r for r in trials if r["method"] == m} for m in policies}
    coverage = max(map(len, valid.values()))
    eligible = [m for m in policies if len(valid[m]) == coverage]
    common = set(selection["paired_ids"]).intersection(*(valid[m] for m in eligible))
    if not common:
        raise RuntimeError("No valid paired development trials to select adaptive threshold")
    totals = {m: sum(valid[m][i]["seconds"] for i in sorted(common)) for m in eligible}
    chosen = min(totals, key=totals.get)
    save(OUT / "policy.json", {"selected_utc": now(), "source_split": "dev", "best_fixed_k": best,
         "fixed_selection": selection, "parameters": policies[chosen], "threshold_grid": policies,
         "online_timing": "request-local draft/verify wall time at existing token-ID transfers; no added CUDA barrier",
         "threshold_sum_seconds": totals, "threshold_common_ids": sorted(common),
         "threshold_coverage": {m: len(v) for m,v in valid.items()}})
    print("selected", best, chosen, policies[chosen], flush=True)


@torch.inference_mode()
def holdout(profile=False):
    policy = json.loads((OUT / "policy.json").read_text())
    best = policy["best_fixed_k"]
    suite = Suite("holdout-profile" if profile else "holdout", policy["parameters"])
    for rep in range(1 if profile else 3):
        for size in rotate(list(LENGTHS), rep):
            offset = rep + LENGTHS.index(size)
            batch = cases("holdout", size)
            for mode in (["fixed", "natural"] if size == 128 and not profile else ["fixed"]):
                fixed = [f"bf16-k{k}" for k in KS] if mode == "fixed" and not profile else [f"bf16-k{best}"]
                groups = ([("none", ["target"]), ("bf16", fixed + ["adaptive"]), ("int4", [f"int4-k{best}"])]
                          if not profile else [("bf16", fixed), ("int4", [f"int4-k{best}"])])
                for precision, methods in rotate(groups, offset):
                    suite.group(batch, mode, methods, rep+1, precision, offset, profile=profile)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["inputs", "oracle", "screen", "tune", "holdout", "profile", "report", "plot"])
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "inputs":
        from scripts.perf_inputs import main as prepare_inputs
        prepare_inputs()
    elif args.action in ("oracle", "screen", "tune", "holdout", "profile"):
        with single_split_awq():
            if args.action == "oracle":
                clean_oracle(args.split)
            elif args.action == "screen":
                screen()
            elif args.action == "tune":
                tune()
            else:
                holdout(args.action == "profile")
    elif args.action == "report":
        from scripts.perf_report import report
        report()
    else:
        from scripts.plot_phase3 import main as plot
        plot([])


if __name__ == "__main__":
    main()

"""Replay InferLab's event-triggered burst against a resident 8B HTTP/SSE worker.

    python -m scripts.online_bench run --base-url http://127.0.0.1:18081
    python -m scripts.online_bench report --output-dir results/phase5/online

The replay, interval clock and request metrics adapt benchmarks/online_load.py,
benchmarks/clock.py and benchmarks/online_metrics.py from TengRrui/InferLab,
18f4a62fe6cc05da4cc570ba081cda5e33e73528 (MIT, see third_party/InferLab-LICENSE).
The offline report requires only the standard library. Live replay uses httpx.
"""

import argparse
import asyncio
import csv
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations, zip_longest
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE = ROOT / "data/phase5/online-trace.json"
DEFAULT_OUT = ROOT / "results/phase5/online"
DEFAULT_ORACLE = ROOT / "results/phase5/online-oracle.json"
POLICIES = ("serial", "full_prefill", "chunked")
CLIENTS = (1, 2, 4)
SLO = {"client_ttft_limit_s": 4.0, "client_max_itl_limit_s": 0.8}
CLOCK = "CLOCK_MONOTONIC_RAW" if hasattr(time, "CLOCK_MONOTONIC_RAW") else "perf_counter"


def wall_time():
    if CLOCK == "CLOCK_MONOTONIC_RAW":
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    return time.perf_counter()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data, mode="w"):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open(mode, encoding="utf-8") as stream:
        stream.write(payload + "\n")


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_rows(path, rows):
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False,
                                    allow_nan=False) + "\n")


def experiment_trace(original):
    rows = []
    for spec in original["requests"]:
        if len(spec["input_ids"]) != spec["input_tokens"]:
            raise ValueError(f"input length differs from trace for {spec['trace_id']}")
        cap = 16 if spec["trace_id"] == "sentinel" else 8
        rows.append(dict(spec, original_max_tokens=spec["max_tokens"], max_tokens=cap,
                         temperature=0.0, ignore_eos=True, timeout_seconds=90))
    return dict(original, requests=rows,
                adaptation=("The 8B replay uses fixed greedy output budgets of 16 tokens for "
                            "the observer and 8 for each burst arrival. This keeps the initial "
                            "interference window and allows three paired passes on one 8 GB GPU. "
                            "Original caps are 128/64 and original sampling temperature is 0.6."))


def make_plan(trace, repeats=3, clients=CLIENTS, policies=POLICIES, chunk_size=256):
    if repeats < 1 or chunk_size < 1:
        raise ValueError("repeats and chunk size must be positive")
    if not clients or not policies or len(set(clients)) != len(clients) or len(set(policies)) != len(policies):
        raise ValueError("choose distinct client levels and policies")
    prompt_ids = [r["trace_id"] for r in trace["requests"]]
    full = max(r["input_tokens"] for r in trace["requests"])
    settings = {"serial": {"policy": "serial", "chunk_size": full},
                "full_prefill": {"policy": "interleaved", "chunk_size": full},
                "chunked": {"policy": "interleaved", "chunk_size": chunk_size}}
    cases = []

    def add(case_id, stage, policy, ids, repeat=0):
        cases.append(dict(case_id=case_id, stage=stage, policy=policy, trace_ids=ids,
                          clients=len(ids), repeat=repeat))

    for name in prompt_ids:
        add("reference-" + name, "reference", "serial", [name])
    for policy in policies:
        add("warmup-" + policy, "warmup", policy, prompt_ids)
    for repeat in range(repeats):
        for i in range(len(clients)):
            client_index = (i + repeat) % len(clients)
            n = clients[client_index]
            for j in range(len(policies)):
                policy = policies[(j + repeat + client_index) % len(policies)]
                add(f"r{repeat + 1}-c{n}-{policy}", "measured", policy, prompt_ids[:n], repeat + 1)
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), clock=CLOCK,
                unix_timestamps="time.time() at send, ack, token receipt and terminal/error",
                repeats=repeats, client_levels=list(clients), measured_policies=list(policies),
                policy_settings=settings, example_slo=dict(SLO), cases=cases,
                reference="Full, isolated greedy generation under the serial policy for each prompt.",
                warmup="One unmeasured four-client burst per selected policy after serial references.",
                order="Rotate client levels and policy position across paired repetitions.",
                goodput=("Completed requests meeting both example limits and matching every serial "
                         "output ID and, when supplied, every independent HF oracle ID, divided "
                         "by total client measurement wall seconds. Each window "
                         "begins with its first POST and ends at its last client terminal/error. "
                         "Token goodput uses tokens from the same qualifying requests."),
                p95="Linear interpolation at (n-1)*0.95 over all observed client TTFTs, including "
                    "requests which later fail; n and failure counts are reported.")


async def wait_raw(target):
    while True:
        remaining = target - wall_time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, 0.02))


def new_row(case, spec):
    independent = case["stage"] == "reference"
    return dict(case_id=case["case_id"], trace_id=spec["trace_id"], input_tokens=spec["input_tokens"],
                max_tokens=spec["max_tokens"], target_offset_s=0 if independent else spec["at_s"],
                trigger="start" if independent else spec["trigger"], client_token_times=[],
                client_token_unix_s=[], token_ids=[], token_events=[], server_final=None,
                status="client_error", error=None)


async def replay(client, case, specs):
    """The arrival origin is the client's receipt of ordinal 2, as in the original load driver."""
    start, decoded, trigger = wall_time(), asyncio.Event(), {}

    async def send(spec):
        row = new_row(case, spec)
        rid = None
        try:
            if row["trigger"] == "sentinel_decode":
                await decoded.wait()
                if "received_raw" not in trigger:
                    row.update(status="not_submitted_trigger_failed", error="observer did not emit its decode trigger")
                    return row
                target = trigger["received_raw"] + row["target_offset_s"]
            else:
                target = start + row["target_offset_s"]
            await wait_raw(target)
            body = {k: spec[k] for k in ("trace_id", "max_tokens", "temperature", "ignore_eos", "timeout_seconds")}
            body["token_ids"] = spec["input_ids"]
            row["target_send_raw"], row["client_send"], row["client_send_unix_s"] = target, wall_time(), time.time()
            response = await client.post("/requests", json=body)
            row["client_ack"], row["client_ack_unix_s"] = wall_time(), time.time()
            row["http_status"] = response.status_code
            if response.status_code != 202:
                row.update(status=f"rejected_{response.status_code}", error=response.text,
                           client_completed=row["client_ack"], client_completed_unix_s=row["client_ack_unix_s"])
                return row
            ack = response.json()
            rid = row["request_id"] = ack["request_id"]
            async with client.stream("GET", ack["stream_url"]) as stream:
                stream.raise_for_status()
                async for line in stream.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    received, unix = wall_time(), time.time()
                    event = json.loads(line[5:].lstrip())
                    if event["request_id"] != rid:
                        raise ValueError("SSE request ID mismatch")
                    if event["type"] == "token":
                        ordinal = len(row["token_ids"]) + 1
                        if event["ordinal"] != ordinal:
                            raise ValueError("SSE token ordinal gap or duplicate")
                        row["token_ids"].append(event["token_id"])
                        row["client_token_times"].append(received)
                        row["client_token_unix_s"].append(unix)
                        row["token_events"].append(dict(event, client_receive_raw=received))
                        if row["trace_id"] == "sentinel" and ordinal == 2 and event["phase"] == "decode":
                            trigger.update(received_raw=received, received_unix_s=unix, event=event)
                            decoded.set()
                    elif event["type"] == "terminal":
                        row.update(client_completed=received, client_completed_unix_s=unix,
                                   server_final=event, status=event["status"], error=event.get("error"))
                        if event["token_ids"] != row["token_ids"]:
                            raise ValueError("SSE token IDs differ from the terminal sequence")
                        if row["status"] == "completed" and len(row["token_ids"]) != spec["max_tokens"]:
                            raise ValueError("completed output did not reach the fixed ignore_eos budget")
                        break
                else:
                    raise RuntimeError("SSE stream closed without a terminal event")
        except Exception as exc:
            row.update(status="client_error", error=f"{type(exc).__name__}: {exc}")
            row.setdefault("client_completed", wall_time())
            row.setdefault("client_completed_unix_s", time.time())
            if rid and row["server_final"] is None:
                try:
                    await client.delete("/requests/" + rid)
                except Exception as cancel_error:
                    row["cancel_error"] = str(cancel_error)
        finally:
            # A broken observer must account for every dependent arrival and release its waiters.
            if row["trace_id"] == "sentinel":
                decoded.set()
            row.setdefault("client_completed", wall_time())
            row.setdefault("client_completed_unix_s", time.time())
        return row

    rows = await asyncio.gather(*(send(spec) for spec in specs))
    return rows, trigger


async def configure(client, settings):
    # A terminal can reach the client while the worker is releasing its last KV reservation.
    deadline = wall_time() + 5
    while True:
        response = await client.post("/policy", json=settings)
        if response.status_code != 409 or wall_time() >= deadline:
            break
        await asyncio.sleep(0.05)
    response.raise_for_status()
    health = response.json()
    if any(health.get(k) != v for k, v in settings.items()):
        raise RuntimeError(f"worker reported policy {health.get('policy')}/{health.get('chunk_size')}, expected {settings}")
    return health


async def run(args):
    import httpx

    trace = experiment_trace(read_json(args.trace))
    plan = make_plan(trace, args.repeats, args.clients, args.policies, args.chunk_size)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in ("plan.json", "trace.json", "hf-oracle.json", "client-requests.jsonl", "cases.jsonl"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} already exists; choose a fresh --output-dir for a new run")
    source = args.oracle or (DEFAULT_ORACLE if DEFAULT_ORACLE.exists() else None)
    oracle = read_json(source) if source is not None else None
    plan["independent_oracle"] = source.name if source is not None else None
    # Exclusive creation keeps concurrent replays from appending to the same request log.
    write_json(out / "plan.json", dict(plan, base_url=args.base_url, httpx_version=httpx.__version__), "x")
    write_json(out / "trace.json", trace)
    if oracle is not None:
        write_json(out / "hf-oracle.json", oracle)
    inputs = {r["trace_id"]: r for r in trace["requests"]}
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(base_url=args.base_url, trust_env=False, limits=limits,
                                 timeout=httpx.Timeout(120, connect=5)) as client:
        for case in plan["cases"]:
            specs = [inputs[name] for name in case["trace_ids"]]
            outcome = dict(case_id=case["case_id"], trigger=None)
            try:
                outcome["health_before"] = await configure(client, plan["policy_settings"][case["policy"]])
            except Exception as exc:
                outcome["configuration_error"] = f"{type(exc).__name__}: {exc}"
                rows = [dict(new_row(case, spec), status="not_submitted_policy_error",
                             error=outcome["configuration_error"]) for spec in specs]
            else:
                rows, outcome["trigger"] = await replay(client, case, specs)
            # Persist the complete burst before polling health or starting another measurement.
            append_rows(out / "client-requests.jsonl", rows)
            try:
                health = await client.get("/health")
                health.raise_for_status()
                outcome["health_after"] = health.json()
            except Exception as exc:
                outcome["health_error"] = f"{type(exc).__name__}: {exc}"
            append_rows(out / "cases.jsonl", [outcome])
            counts = dict(Counter(row["status"] for row in rows))
            print(f"{case['case_id']}: {counts}", flush=True)
    report(out)


def percentile(values, p=0.95):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def comparison(ids, expected, status):
    if expected is None or status == "missing_record":
        return None, None
    first = next((i for i, (a, b) in enumerate(zip_longest(expected, ids), 1) if a != b), None)
    return first is None, first


def request_metrics(row, expected, slo, oracle_ids=None, check_oracle=False):
    times = row["client_token_times"]
    intervals = [b - a for a, b in zip(times, times[1:])]
    sent, done = row.get("client_send"), row.get("client_completed")
    ttft = times[0] - sent if times and sent is not None else None
    max_itl = max(intervals, default=None)
    server = row.get("server_final") or {}
    completed = row["status"] == "completed" and len(row["token_ids"]) == row["max_tokens"]
    latency_met = (completed and ttft is not None and ttft <= slo["client_ttft_limit_s"]
                   and max_itl is not None and max_itl <= slo["client_max_itl_limit_s"])
    ids = row["token_ids"]
    exact, first = comparison(ids, expected, row["status"])
    hf_exact, hf_first = comparison(ids, oracle_ids, row["status"])
    error = row.get("error") or server.get("error")
    oom = (server.get("error_code") == "cuda_oom" or "out of memory" in str(error).lower()
           or "cuda_oom" in str(error).lower() or "outofmemoryerror" in str(error).lower())
    generated = server.get("token_times", [])
    server_itls = [b - a for a, b in zip(generated, generated[1:])]
    queued, scheduled = server.get("arrival"), server.get("first_scheduled")
    return dict(case_id=row["case_id"], trace_id=row["trace_id"], request_id=row.get("request_id"),
                input_tokens=row["input_tokens"], requested_tokens=row["max_tokens"],
                output_tokens=len(ids), status=row["status"], completed=completed,
                error=error, error_code=server.get("error_code"), oom=oom,
                client_send=sent, client_completed=done,
                send_lateness_s=sent - row["target_send_raw"] if sent is not None else None,
                client_ttft_s=ttft, client_itl_s=intervals, client_max_itl_s=max_itl,
                client_tpot_s=(times[-1] - times[0]) / (len(times) - 1) if len(times) >= 2 else None,
                client_e2e_s=done - sent if done is not None and sent is not None else None,
                server_max_itl_s=max(server_itls, default=None),
                queue_wait_s=scheduled - queued if scheduled is not None and queued is not None else None,
                prefill_steps=server.get("prefill_steps"), decode_steps=server.get("decode_steps"),
                max_prefill_step_tokens=server.get("max_prefill_step_tokens"),
                latency_slo_met=latency_met, matches_serial=exact, first_different_ordinal=first,
                expected_id=expected[first-1] if first and first <= len(expected) else None,
                actual_id=ids[first-1] if first and first <= len(ids) else None,
                matches_hf_oracle=hf_exact, first_hf_different_ordinal=hf_first,
                hf_expected_id=oracle_ids[hf_first-1] if hf_first and hf_first <= len(oracle_ids) else None,
                hf_actual_id=ids[hf_first-1] if hf_first and hf_first <= len(ids) else None,
                qualifies_for_goodput=latency_met and exact is True and (not check_oracle or hf_exact is True))


def summarize(rows, windows):
    seconds = sum(windows) if windows and all(s is not None for s in windows) else None
    tokens = sum(r["output_tokens"] for r in rows)
    good = [r for r in rows if r["qualifies_for_goodput"]]
    ttft = [r["client_ttft_s"] for r in rows if r["client_ttft_s"] is not None]
    sentinel_gaps = [r["client_itl_s"] for r in rows if r["trace_id"] == "sentinel"]
    latency_met = sum(r["latency_slo_met"] for r in rows)
    completed = sum(r["completed"] for r in rows)
    return dict(trials=len(windows), requests=len(rows), completed=completed, failures=len(rows)-completed,
                status_counts=dict(Counter(r["status"] for r in rows)),
                oom_requests=sum(r["oom"] for r in rows), duration_s=seconds,
                timed_trials=sum(s is not None for s in windows),
                requested_output_tokens=sum(r["requested_tokens"] for r in rows),
                actual_output_tokens=tokens, output_tokens_per_s=tokens / seconds if seconds else None,
                ttft_samples=len(ttft), client_ttft_p95_s=percentile(ttft),
                client_max_itl_p95_s=percentile(r["client_max_itl_s"] for r in rows),
                client_itl_p95_s=percentile(t for r in rows for t in r["client_itl_s"]),
                sentinel_max_itl_s=max((t for gaps in sentinel_gaps for t in gaps), default=None),
                sentinel_max_posttrigger_itl_s=max((t for gaps in sentinel_gaps for t in gaps[1:]), default=None),
                exact_output_requests=sum(r["matches_serial"] is True for r in rows),
                differing_output_requests=sum(r["matches_serial"] is False for r in rows),
                unverified_output_requests=sum(r["matches_serial"] is None for r in rows),
                exact_hf_requests=sum(r["matches_hf_oracle"] is True for r in rows),
                differing_hf_requests=sum(r["matches_hf_oracle"] is False for r in rows),
                unverified_hf_requests=sum(r["matches_hf_oracle"] is None for r in rows),
                latency_slo_met_requests=latency_met,
                latency_slo_met_requests_per_s=latency_met / seconds if seconds else None,
                good_requests=len(good), goodput_requests_per_s=len(good) / seconds if seconds else None,
                good_output_tokens=sum(r["output_tokens"] for r in good),
                goodput_tokens_per_s=sum(r["output_tokens"] for r in good) / seconds if seconds else None)


def sentinel_gap(raw):
    """Attribute the worst post-trigger client gap to the same ordinal pair on the server clock."""
    observer = next((r for r in raw if r["trace_id"] == "sentinel"), None)
    if observer is None or len(observer["client_token_times"]) < 3:
        return None
    times = observer["client_token_times"]
    i = max(range(2, len(times)), key=lambda j: times[j]-times[j-1])
    gap = dict(from_ordinal=i, to_ordinal=i+1, client_gap_s=times[i]-times[i-1])
    generated = (observer.get("server_final") or {}).get("token_times", [])
    if len(generated) <= i:
        return gap
    begin, end = generated[i-1], generated[i]
    others = [r.get("server_final") or {} for r in raw if r["trace_id"] != "sentinel"]
    spans = [s for data in others for s in data.get("prefill_spans", [])
             if s["start"] < end and s["end"] > begin]
    gap.update(server_gap_s=end-begin, burst_requests_with_spans=sum("prefill_spans" in d for d in others),
               overlapping_long_prefill_steps=len(spans),
               overlapping_long_prefill_s=sum(min(end, s["end"]) - max(begin, s["start"]) for s in spans),
               overlapping_long_prefill_tokens=[s["input_tokens"] for s in spans])
    return gap


def paired_comparisons(groups, plan):
    comparisons = []
    index = {(g["repeat"], g["clients"], g["policy"]): g for g in groups}
    for clients in plan["client_levels"]:
        for first, second in combinations(plan["measured_policies"], 2):
            differences = []
            for rep in range(1, plan["repeats"] + 1):
                a, b = index[rep, clients, first], index[rep, clients, second]
                delta = {}
                for k in ("client_ttft_p95_s", "sentinel_max_itl_s", "goodput_requests_per_s", "output_tokens_per_s"):
                    delta[k] = b[k] - a[k] if a[k] is not None and b[k] is not None else None
                differences.append(delta)
            averages = {k: mean(d[k] for d in differences) if all(d[k] is not None for d in differences) else None
                        for k in differences[0]}
            comparisons.append(dict(clients=clients, reference=first, candidate=second,
                                    delta="candidate minus reference", by_repeat=differences, mean_delta=averages))
    return comparisons


def oracle_for_inputs(artifact, inputs):
    ids, issues = {}, {}
    for oracle in artifact["requests"]:
        name = oracle["trace_id"]
        if name not in inputs:
            issues[name] = "independent oracle contains a prompt outside this trace"
            continue
        if name in ids or name in issues:
            ids.pop(name, None)
            issues[name] = "independent oracle has duplicate records for this prompt"
            continue
        spec = inputs[name]
        if (oracle["input_ids"] != spec["input_ids"] or oracle["input_tokens"] != spec["input_tokens"]
                or oracle["max_tokens"] != spec["max_tokens"] or len(oracle["output_ids"]) != spec["max_tokens"]):
            issues[name] = "independent oracle input IDs, input count or fixed output budget differ"
        else:
            ids[name] = oracle["output_ids"]
    for name in inputs.keys() - ids.keys() - issues.keys():
        issues[name] = "missing independent oracle record"
    return ids, issues


def report(out, oracle_path=None):
    trace, plan = read_json(out / "trace.json"), read_json(out / "plan.json")
    inputs = {r["trace_id"]: r for r in trace["requests"]}
    saved = out / "hf-oracle.json"
    if oracle_path is None and saved.exists():
        oracle_path = saved
    check_oracle = oracle_path is not None or bool(plan.get("independent_oracle"))
    oracle_ids, oracle_issues, backend = {}, {}, None
    if oracle_path is not None:
        oracle = read_json(oracle_path)
        oracle_ids, oracle_issues = oracle_for_inputs(oracle, inputs)
        backend = oracle.get("backend")
    elif check_oracle:
        oracle_issues = {k: "planned independent oracle snapshot is missing" for k in inputs}
    raw_rows = read_rows(out / "client-requests.jsonl")
    raw = {(r["case_id"], r["trace_id"]): r for r in raw_rows}
    outcomes = {o["case_id"]: o for o in read_rows(out / "cases.jsonl")}
    expected_keys = {(c["case_id"], t) for c in plan["cases"] for t in c["trace_ids"]}
    if len(raw) != len(raw_rows) or raw.keys() - expected_keys:
        raise ValueError("raw request log contains duplicate or unplanned (case_id, trace_id) records")
    refs = {}
    for case in plan["cases"]:
        if case["stage"] == "reference":
            trace_id = case["trace_ids"][0]
            row = raw.get((case["case_id"], trace_id))
            if row and row["status"] == "completed" and len(row["token_ids"]) == inputs[trace_id]["max_tokens"]:
                refs[trace_id] = row["token_ids"]

    case_stats, requests = [], []
    for case in plan["cases"]:
        records, metrics = [], []
        for trace_id in case["trace_ids"]:
            row = raw.get((case["case_id"], trace_id))
            if row is None:
                row = dict(new_row(case, inputs[trace_id]), status="missing_record", error="planned request has no raw row")
            detail = request_metrics(row, refs.get(trace_id), plan["example_slo"], oracle_ids.get(trace_id), check_oracle)
            detail.update(stage=case["stage"], policy=case["policy"], clients=case["clients"], repeat=case["repeat"])
            records.append(row)
            metrics.append(detail)
        sends = [r["client_send"] for r in records if r.get("client_send") is not None]
        ends = [r["client_completed"] for r in records if r.get("client_completed") is not None]
        duration = max(ends) - min(sends) if sends and ends and all(r["status"] != "missing_record" for r in records) else None
        outcome = outcomes.get(case["case_id"], {})
        before, after = outcome.get("health_before") or {}, outcome.get("health_after") or {}
        case_result = dict(case, **summarize(metrics, [duration]), worst_posttrigger_gap=sentinel_gap(records),
                           worker_pid=before.get("pid"), worker_policy=before.get("policy"),
                           worker_chunk_size=before.get("chunk_size"),
                           peak_reserved_kv_tokens=after.get("peak_reserved_kv_tokens"),
                           final_reserved_kv_tokens=after.get("reserved_kv_tokens"),
                           live_requests_after=after.get("live"), worker_error=after.get("error"),
                           outcome_recorded=bool(outcome), health_error=outcome.get("health_error"),
                           configuration_error=outcome.get("configuration_error"))
        if "cuda_allocator" in after:
            case_result["cuda_allocator"] = after["cuda_allocator"]
        case_stats.append(case_result)
        requests.extend(metrics)

    measured = [r for r in requests if r["stage"] == "measured"]
    measured_cases = [c for c in case_stats if c["stage"] == "measured"]
    groups = []
    for clients in plan["client_levels"]:
        for policy in plan["measured_policies"]:
            chosen = [c for c in measured_cases if c["policy"] == policy and c["clients"] == clients]
            selection = [r for r in measured if r["policy"] == policy and r["clients"] == clients]
            groups.append(dict(clients=clients, policy=policy, **summarize(selection, [c["duration_s"] for c in chosen])))
    result = dict(example_slo=plan["example_slo"], definitions={k: plan[k] for k in ("goodput", "p95", "order")},
                  serial_reference_ids=refs, missing_references=sorted(inputs.keys()-refs.keys()),
                  hf_oracle=dict(source=oracle_path.name if oracle_path else None, backend=backend,
                                 used_for_goodput=check_oracle, issues=oracle_issues,
                                 isolated_serial_matches={k: comparison(refs[k], oracle_ids.get(k), "completed")[0]
                                                          if k in refs else None for k in inputs}),
                  overall=summarize(measured, [c["duration_s"] for c in measured_cases]),
                  groups=groups, measured_cases=measured_cases, paired=paired_comparisons(measured_cases, plan),
                  reference_and_warmup=[c for c in case_stats if c["stage"] != "measured"],
                  differing_or_unverified=[{k: r[k] for k in ("case_id", "trace_id", "status", "first_different_ordinal",
                                                                "expected_id", "actual_id", "matches_serial", "matches_hf_oracle",
                                                                "first_hf_different_ordinal", "hf_actual_id", "hf_expected_id", "error")}
                                           for r in measured if not r["completed"] or r["matches_serial"] is not True
                                           or (check_oracle and r["matches_hf_oracle"] is not True)])
    write_json(out / "summary.json", result)
    with (out / "per-request.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[k for k in requests[0] if k != "client_itl_s"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(requests)
    print(f"{out / 'summary.json'} ({len(measured)} measured requests, {result['overall']['failures']} failures, "
          f"{result['overall']['exact_output_requests']} complete-ID matches)", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "plan"):
        sub = commands.add_parser(command, help="replay on the live worker" if command == "run" else "print predeclared cases and SLO")
        sub.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
        sub.add_argument("--repeats", type=int, default=3)
        sub.add_argument("--clients", type=int, choices=CLIENTS, nargs="+", default=CLIENTS)
        sub.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
        sub.add_argument("--chunk-size", type=int, default=256, help="prefill slice in tokens for the chunked policy")
        if command == "run":
            sub.add_argument("--base-url", default="http://127.0.0.1:18081")
            sub.add_argument("--output-dir", "--out", type=Path, default=DEFAULT_OUT)
            sub.add_argument("--oracle", "--against", type=Path, help="independent HF output JSON; default: results/phase5/online-oracle.json if present")
    offline = commands.add_parser("report", help="recompute pooled and paired statistics from client rows, including missing records")
    offline.add_argument("--output-dir", "--out", type=Path, default=DEFAULT_OUT)
    offline.add_argument("--oracle", "--against", type=Path, help="compare input and output IDs against this independent artifact (default: recorded copy)")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    elif args.command == "report":
        report(args.output_dir, args.oracle)
    else:
        print(json.dumps(make_plan(experiment_trace(read_json(args.trace)), args.repeats, args.clients,
                                   args.policies, args.chunk_size), indent=2))


if __name__ == "__main__":
    main()

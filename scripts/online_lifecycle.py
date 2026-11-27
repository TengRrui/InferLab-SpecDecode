"""Exercise cancellation, timeout, natural EOS and follow-up work over a live 8B SSE connection."""
import argparse
import json
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]


def exercise(client, name, ids, budget, *, deadline=60.0, natural=False, cancel_at=None):
    response = client.post("/requests", json=dict(token_ids=ids, max_tokens=budget, temperature=0,
                           ignore_eos=not natural, timeout_seconds=deadline, trace_id=name))
    result = dict(name=name, http_status=response.status_code, input_tokens=len(ids), events=[])
    if response.status_code != 202:
        result["response"] = response.text
        return result
    rid = response.json()["request_id"]
    with client.stream("GET", f"/requests/{rid}/events") as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:].strip())
            result["events"].append(event)
            if event["type"] == "token" and event["ordinal"] == cancel_at:
                cancellation = client.delete(f"/requests/{rid}")
                result["cancel_http_status"] = cancellation.status_code
                cancellation.raise_for_status()
            if event["type"] == "terminal":
                result["terminal"] = event
                break
    result["stream_ids"] = [e["token_id"] for e in result["events"] if e["type"] == "token"]
    result["agrees_with_terminal"] = result["stream_ids"] == result.get("terminal", {}).get("token_ids")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--output", type=Path, default=ROOT / "results/phase5/lifecycle.json")
    parser.add_argument("--capacity-test", action="store_true",
                        help="server has a KV budget below 1543 tokens, e.g. --kv-budget-tokens 1536")
    args = parser.parse_args()
    oracle = json.loads((ROOT / "results/phase5/online-oracle.json").read_text())["requests"]
    short, long = oracle[:2]
    natural = json.loads((ROOT / "results/phase3/oracle/holdout-qa-128-natural.json").read_text())
    with httpx.Client(base_url=args.base_url, timeout=90, trust_env=False) as client:
        before = client.get("/health").json()
        checks = []
        if args.capacity_test:
            capacity = exercise(client, "capacity", long["input_ids"], 8)
            terminal = capacity.get("terminal", {})
            capacity["passed"] = (terminal.get("status") == "capacity_rejected"
                                  and terminal.get("error_code") == "kv_capacity"
                                  and capacity.get("stream_ids") == [])
            checks.append(capacity)
        cancelled = exercise(client, "cancel", short["input_ids"], 64, cancel_at=2)
        cancelled["passed"] = (cancelled.get("terminal", {}).get("status") == "cancelled"
                               and cancelled["agrees_with_terminal"] and 2 <= len(cancelled["stream_ids"]) < 64)
        checks.append(cancelled)
        timed = exercise(client, "timeout", short["input_ids"], 32, deadline=0.05)
        timed["passed"] = timed.get("terminal", {}).get("status") == "timeout" and timed["agrees_with_terminal"]
        checks.append(timed)
        recovered = exercise(client, "after_cancel_timeout", short["input_ids"], short["max_tokens"])
        recovered["passed"] = (recovered.get("terminal", {}).get("status") == "completed"
                               and recovered["agrees_with_terminal"] and recovered["stream_ids"] == short["output_ids"])
        checks.append(recovered)
        eos = exercise(client, "natural_eos", natural["input_ids"], 32, natural=True)
        eos["passed"] = (eos.get("terminal", {}).get("finish_reason") == "stop" and eos["agrees_with_terminal"]
                         and eos["stream_ids"] == natural["output_ids"] and eos["stream_ids"][-1] in (151645, 151643))
        checks.append(eos)
        after = client.get("/health").json()
    report = dict(health_before=before, health_after=after, cases=checks)
    report["passed"] = all(x["passed"] for x in checks) and after["reserved_kv_tokens"] == 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in checks:
        print(row["name"], row.get("terminal", {}).get("status", row["http_status"]), row["passed"])
    if not report["passed"]:
        raise SystemExit("see per-case events and final KV usage in " + str(args.output))


if __name__ == "__main__":
    main()

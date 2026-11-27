"""Run standalone HF greedy on the four inputs used by the streaming replay."""
import argparse
import json
from pathlib import Path

import torch

from scripts.online_bench import experiment_trace
from scripts.phase2 import CUDA, ROOT, load_target
from src.awq_reduction import single_split_awq


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT / "data/phase5/online-trace.json")
    parser.add_argument("--trace-key", help="also accepts the legacy InferLab study-02 trace bundle")
    parser.add_argument("--output", type=Path, default=ROOT / "results/phase5/online-oracle.json")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8-sig"))
    requests = experiment_trace(trace[args.trace_key] if args.trace_key else trace)["requests"]
    model, _ = load_target()
    rows = []
    with single_split_awq():
        for item in requests:
            ids = item["input_ids"]
            budget = item["max_tokens"]
            inputs = torch.tensor([ids], device=CUDA)
            output = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget,
                do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                eos_token_id=[], pad_token_id=151643, use_cache=True,
            )[0, len(ids):].tolist()
            rows.append(dict(trace_id=item["trace_id"], input_tokens=len(ids), max_tokens=budget,
                             input_ids=ids, output_ids=output))
            print(item["trace_id"], output, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"backend": "Transformers.generate AutoAWQ split-K=1",
                                      "fixed_length": True, "requests": rows}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

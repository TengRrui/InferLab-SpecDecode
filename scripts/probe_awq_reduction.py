"""Reproduce the first-token divergence with a fixed prompt and empty KV each time."""

import inspect
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from awq.modules.linear import gemm
from awq.modules.triton import gemm as triton_gemm

from scripts.phase2 import CUDA, TARGET, load_target, local_tokenizer
from scripts.phase3 import OUT, cases, clean_name, now, read_lines, save
from src.awq_reduction import single_split_awq
from src.cached_qwen import CachedQwen
from src.logits import summarize_logits


@torch.inference_mode()
def main():
    archived = OUT / "pilot-split8/inputs.jsonl"
    rows = read_lines(archived) if archived.exists() else cases("holdout", 128)
    case = next(r for r in rows if r["id"] == "holdout-qa-128")
    path = OUT / "awq-reduction-probe.json"
    pilot = OUT / "pilot-split8" / "oracle" / clean_name(case, "natural").name
    old = json.loads((pilot if pilot.exists() else clean_name(case, "natural")).read_text())
    result = {"time": now(), "case": case["id"], "prefix_ids": case["input_ids"], "cache_before": 0,
              "original_failed_run": old, "implementations": [str(Path(inspect.getfile(mod))) for mod in (gemm, triton_gemm)],
              "runtime": {"native_extension": bool(gemm.awq_ext), "triton": gemm.TRITON_AVAILABLE}, "runs": {}}
    save(path, result)
    target, _ = load_target()
    tokenizer = local_tokenizer(TARGET)
    inp = torch.tensor([case["input_ids"]], device=CUDA)
    mask = torch.ones_like(inp)
    for split in (8, 1):
        rows = []
        for repeat in range(16):
            for route in ("direct", "hf_natural", "full_no_cache"):
                with nullcontext() if split == 8 else single_split_awq():
                    if route == "direct":
                        adapter = CachedQwen(target)
                        row = adapter.prefill(case["input_ids"])[None, :]
                        cache_length = adapter.cache_length
                    elif route == "hf_natural":
                        g = target.generate(input_ids=inp, attention_mask=mask, max_new_tokens=1,
                            do_sample=False, num_beams=1, temperature=None, top_k=None, top_p=None,
                            use_cache=True, eos_token_id=[151645,151643], pad_token_id=151643,
                            return_dict_in_generate=True, output_logits=True)
                        row = g.logits[0]
                        cache_length = g.past_key_values.get_seq_length()
                        del g
                    else:
                        row = target(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[0]
                        cache_length = 0
                    scores = summarize_logits(row)[0]
                    rows.append({"route": route, "repeat": repeat, "cache_length": cache_length,
                                 "token_text": tokenizer.decode([scores["argmax"]]), **scores})
        groups = {route: dict(Counter(r["argmax"] for r in rows if r["route"] == route))
                  for route in ("direct", "hf_natural", "full_no_cache")}
        result["runs"][str(split)] = {"counts": groups, "observations": rows}
        print("split_k_iters",split,groups,flush=True)
        save(path, result)


if __name__ == "__main__":
    main()

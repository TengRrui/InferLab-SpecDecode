"""Offline experiments with the two checkpoints recorded in the model manifest."""

import argparse
import json
import os
import subprocess
import tempfile
import time
import traceback
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.smoke import memory, report
from src.cached_qwen import CachedQwen
from src.greedy_speculative import greedy_speculative
from src.logits import summarize_logits


ROOT = Path(os.environ["SPECDECODE_ROOT"])
DRAFT = Path(os.environ["SPECDECODE_DRAFT"])
TARGET = Path(os.environ["SPECDECODE_TARGET"])
RESULTS = ROOT / "results" / "phase2"
CUDA = torch.device("cuda:0")
PROMPTS = {
    "long": (
        "在大语言模型的自回归推理中，系统逐个生成 token。"
        "一份课堂笔记写道：小模型先连续猜测几个候选 token，大模型读取同一段前缀，"
        "一次前向给出每个位置的判断。匹配的候选可以一起提交，首个不匹配的位置改用大模型的预测，"
        "后续候选随即作废。每一轮仍然以大模型的选择为准，最终得到与逐 token greedy 生成相同的结果。"
        "请把这段笔记概括成一句话，从「草稿模型」开始。"
    ),
    "short": "请用一句话说明投机解码为何能加速大模型推理。",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=RESULTS, delete=False) as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def local_tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def special_ids(tokenizer):
    return {
        "roles": {
            role: getattr(tokenizer, f"{role}_token_id")
            for role in ("bos", "pad", "eos", "unk", "sep", "cls", "mask")
        },
        "special_tokens": {
            token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens
        },
        "added_special_tokens": {
            str(token): key for key, token in tokenizer.added_tokens_decoder.items() if token.special
        },
    }


def prepare():
    draft, target = local_tokenizer(DRAFT), local_tokenizer(TARGET)
    draft_special, target_special = special_ids(draft), special_ids(target)
    draft_config, target_config = (read_json(path / "config.json") for path in (DRAFT, TARGET))
    draft_gen, target_gen = (read_json(path / "generation_config.json") for path in (DRAFT, TARGET))
    checks = {
        "identical_token_to_id": draft.get_vocab() == target.get_vocab(),
        "identical_added_vocabulary": draft.get_added_vocab() == target.get_added_vocab(),
        "identical_special_tokens": draft_special == target_special,
        "identical_model_vocab_size": draft_config["vocab_size"] == target_config["vocab_size"],
        "identical_model_eos": draft_config["eos_token_id"] == target_config["eos_token_id"],
        "identical_generation_eos": draft_gen["eos_token_id"] == target_gen["eos_token_id"],
        "identical_generation_pad": draft_gen["pad_token_id"] == target_gen["pad_token_id"],
    }
    receipt = {
        "checks": checks,
        "mapped_token_count": len(target.get_vocab()),
        "model_vocab_size": target_config["vocab_size"],
        "draft_special_ids": draft_special,
        "target_special_ids": target_special,
        "draft_generation_eos": draft_gen["eos_token_id"],
        "target_generation_eos": target_gen["eos_token_id"],
        "target_generation_pad": target_gen["pad_token_id"],
    }
    save_json("tokenizer-compatibility.json", receipt)
    report("tokenizer_checks", checks)
    if not all(checks.values()):
        raise ValueError("Draft and target token IDs are incompatible")

    supports_thinking = "enable_thinking" in target.chat_template
    template_options = {"enable_thinking": False} if supports_thinking else {}
    for name, prompt in PROMPTS.items():
        rendered = target.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        target_ids = target(rendered, add_special_tokens=False)["input_ids"]
        if target_ids != draft(rendered, add_special_tokens=False)["input_ids"]:
            raise ValueError(f"Tokenization differs for the target-formatted prompt {name}")
        save_json(
            f"input-{name}.json",
            {
                "template_model": str(TARGET),
                "enable_thinking": template_options.get("enable_thinking"),
                "prompt": prompt,
                "rendered": rendered,
                "input_token_ids": target_ids,
                "input_token_count": len(target_ids),
                "eos_token_ids": target_gen["eos_token_id"],
                "pad_token_id": target_gen["pad_token_id"],
            },
        )
        report("prepared_prompt", {"case": name, "tokens": len(target_ids)})


def tensor_placement(tensors):
    by_device_dtype = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    for tensor in tensors:
        entry = by_device_dtype[f"{tensor.device}/{tensor.dtype}"]
        entry["tensors"] += 1
        entry["bytes"] += tensor.numel() * tensor.element_size()
    return dict(by_device_dtype)


def weight_placement(model):
    return {
        "parameters": tensor_placement(model.parameters()),
        "buffers": tensor_placement(model.buffers()),
        "device_map": model.hf_device_map,
    }


def load_model(path, device, dtype):
    return AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        device_map={"": str(device)},
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).eval()


def load_target():
    target = load_model(TARGET, CUDA, torch.float16)
    torch.cuda.synchronize()
    before_release = memory(torch, CUDA)
    torch.cuda.empty_cache()
    return target, {
        "weights": weight_placement(target),
        "cuda_after_load": before_release,
        "cuda_after_releasing_unused_allocator_blocks": memory(torch, CUDA),
    }


def generate(target, case, max_new_tokens, *, assistant=None):
    inputs = torch.tensor([case["input_token_ids"]], device=CUDA)
    output = target.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        assistant_model=assistant,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=case["pad_token_id"],
        eos_token_id=case["eos_token_ids"],
        temperature=None,
        top_k=None,
        top_p=None,
        return_dict_in_generate=True,
        output_logits=True,
    )
    ids = output.sequences[0, inputs.shape[1]:].tolist()
    logits = summarize_logits(torch.stack(output.logits).squeeze(1))
    cache = output.past_key_values
    return {
        "input_token_ids": case["input_token_ids"],
        "eos_token_ids": case["eos_token_ids"],
        "pad_token_id": case["pad_token_id"],
        "max_new_tokens": max_new_tokens,
        "output_token_ids": ids,
        "logits_top2": logits,
        "final_target_cache_length": cache.get_seq_length(),
        "target_kv": cache_placement(cache),
    }


def cache_placement(cache):
    return tensor_placement([*cache.key_cache, *cache.value_cache])


@torch.inference_mode()
def baseline(case_name, max_new_tokens):
    case = read_json(RESULTS / f"input-{case_name}.json")
    target, load = load_target()
    report("baseline_load", load)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = generate(target, case, max_new_tokens)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result.update(
        {
            "method": "transformers_target_greedy",
            "output_text": local_tokenizer(TARGET).decode(result["output_token_ids"], skip_special_tokens=True),
            "seconds": elapsed,
            "target": load,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    )
    save_json(f"baseline-{case_name}.json", result)
    report("baseline_output_ids", result["output_token_ids"])
    report("baseline_text", result["output_text"])


def compare_and_recompute(baseline_result, observed, target, tokenizer, label, rounds=None):
    baseline_ids = baseline_result["output_token_ids"]
    observed_ids = observed["output_token_ids"]
    first_difference = next(
        (i for i, (left, right) in enumerate(zip_longest(baseline_ids, observed_ids)) if left != right),
        None,
    )
    comparison = {
        "identical": first_difference is None,
        "matching_prefix_tokens": len(baseline_ids) if first_difference is None else first_difference,
        "baseline_tokens": len(baseline_ids),
        "observed_tokens": len(observed_ids),
    }
    if first_difference is None:
        return comparison

    index = first_difference
    prefix = baseline_result["input_token_ids"] + baseline_ids[:index]
    path = f"divergence-{label}.json"
    comparison["diagnostic"] = path

    def side(result):
        ids, scores = result["output_token_ids"], result["logits_top2"]
        return {
            "token": ids[index] if index < len(ids) else None,
            "logits_top2": scores[index] if index < len(scores) else None,
            "final_target_cache_length": result["final_target_cache_length"],
        }

    diagnostic = {
        "output_index_zero_based": index,
        "prefix_token_ids": prefix,
        "prefix_text": tokenizer.decode(prefix, skip_special_tokens=False),
        "baseline": side(baseline_result),
        "observed": side(observed),
        "baseline_prefix_length_at_prediction": len(prefix),
    }
    round_info = None
    if rounds is not None:
        round_info = next(
            (step for step in rounds
             if step["committed_before"] <= index < len(step["committed_output"])),
            None,
        )
        diagnostic["observed_round"] = round_info
    save_json(path, diagnostic)
    stage = "full_prefix_recompute"
    try:
        ids = torch.tensor([prefix], device=CUDA)
        row = target(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
        diagnostic["full_prefix_recompute"] = summarize_logits(row.logits[0])[0]
        fresh = diagnostic["full_prefix_recompute"]["argmax"]
        diagnostic["full_prefix_agrees_with"] = [
            name for name in ("baseline", "observed") if diagnostic[name]["token"] == fresh
        ]
        save_json(path, diagnostic)
        if round_info is not None:
            stage = "fresh_cache_block_recompute"
            adapter = CachedQwen(target)
            before = round_info["cache_before"]["target"]
            anchor = adapter.prefill(prefix[:before])
            block_rows = adapter.append(round_info["verification_input_ids"])
            if round_info["pending_at_start"] is None:
                block_rows = torch.cat((anchor.unsqueeze(0), block_rows), dim=0)
            offset = index - round_info["committed_before"]
            diagnostic["fresh_cache_block_recompute"] = summarize_logits(block_rows[offset:offset + 1])[0]
    except RuntimeError as error:
        diagnostic["recompute_failure"] = failure(error, stage)
        traceback.print_exc()
    save_json(path, diagnostic)
    report("divergence", {"path": str(RESULTS / path), **comparison})
    return comparison


def failure(error, stage):
    message = str(error)
    oom = isinstance(error, torch.OutOfMemoryError) or "cuda out of memory" in message.lower()
    return {
        "status": "cuda_oom" if oom else "error",
        "stage": stage,
        "error": type(error).__name__,
        "message": message,
        "cuda_at_error": memory(torch, CUDA) if torch.cuda.is_initialized() else None,
    }


def configure_assistant(draft, k):
    config = draft.generation_config
    config.num_assistant_tokens = k
    config.num_assistant_tokens_schedule = "constant"
    config.assistant_confidence_threshold = 0.0
    config.do_sample = False
    config.num_beams = 1
    config.temperature = None
    config.top_k = None
    config.top_p = None


@torch.inference_mode()
def dual_run(case_name, max_new_tokens, k, draft_device):
    case = read_json(RESULTS / f"input-{case_name}.json")
    expected = read_json(RESULTS / f"baseline-{case_name}.json")
    shared_settings = ("input_token_ids", "eos_token_ids", "pad_token_id")
    if (any(expected.get(key) != case[key] for key in shared_settings)
            or expected["max_new_tokens"] != max_new_tokens):
        raise ValueError("The separate target-only run must use the same input IDs, EOS, PAD and output cap")
    label = f"{case_name}-{draft_device}"
    draft_location = CUDA if draft_device == "cuda" else torch.device("cpu")
    draft_dtype = torch.bfloat16 if draft_device == "cuda" else torch.float32
    if draft_device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    load = {
        "input_tokens": case["input_token_count"],
        "k": k,
        "max_new_tokens": max_new_tokens,
        "target_device": str(CUDA),
        "draft_device": str(draft_location),
        "draft_dtype": str(draft_dtype),
        "cache": "DynamicCache",
    }
    stage = "target_load"
    try:
        target, load["target"] = load_target()
        report("target_loaded", load["target"])
        stage = "draft_load"
        report("loading_draft", {"device": str(draft_location), "dtype": str(draft_dtype)})
        draft = load_model(DRAFT, draft_location, draft_dtype)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv"],
            capture_output=True, text=True, check=False,
        )
        load.update(
            status="loaded",
            draft_weights=weight_placement(draft),
            cuda_after_both_loads=memory(torch, CUDA),
            wsl_nvml_compute_processes={"output": query.stdout, "error": query.stderr, "exit_code": query.returncode},
        )
    except Exception as error:
        load.update(failure(error, stage))
        save_json(f"dual-{label}.json", load)
        report("dual_load_failure", load)
        raise
    save_json(f"dual-{label}.json", load)
    report("dual_loaded", load)

    tokenizer = local_tokenizer(TARGET)
    configure_assistant(draft, k)
    report("starting_assistant_model", {"case": label, "k": k})
    torch.cuda.reset_peak_memory_stats()
    try:
        start = time.perf_counter()
        reference = generate(target, case, max_new_tokens, assistant=draft)
        torch.cuda.synchronize()
        reference.update(
            status="generated",
            method="transformers_assistant_model",
            k=k,
            seconds=time.perf_counter() - start,
            output_text=tokenizer.decode(reference["output_token_ids"], skip_special_tokens=True),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        reference["comparison"] = compare_and_recompute(expected, reference, target, tokenizer, f"reference-{label}")
    except Exception as error:
        reference = failure(error, "assistant_model")
        traceback.print_exc()
    save_json(f"reference-{label}.json", reference)
    report("assistant_model_result", {key: reference.get(key) for key in ("status", "comparison", "output_token_ids")})
    torch.cuda.empty_cache()

    report("starting_custom", {"case": label, "k": k})
    target_cache, draft_cache = CachedQwen(target), CachedQwen(draft)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        spec = greedy_speculative(
            target_cache, draft_cache, case["input_token_ids"],
            k=k, max_new_tokens=max_new_tokens, eos_token_ids=case["eos_token_ids"],
        )
        torch.cuda.synchronize()
    except Exception as error:
        result = failure(error, "custom_generation")
        save_json(f"speculative-{label}.json", result)
        report("custom_failure", result)
        raise

    elapsed = time.perf_counter() - start
    rounds = spec.pop("rounds")
    for step in rounds:
        step["candidate_text"] = tokenizer.decode(step["candidates"], skip_special_tokens=False)
        step["committed_text"] = tokenizer.decode(step["committed"], skip_special_tokens=False)
    trace_name = f"trace-{label}.json"
    save_json(trace_name, {
        "input_token_ids": case["input_token_ids"], "eos_token_ids": case["eos_token_ids"],
        "pad_token_id": case["pad_token_id"], **spec, "rounds": rounds,
    })
    spec.update(
        status="generated",
        method="cached_greedy_speculative",
        k=k,
        max_new_tokens=max_new_tokens,
        input_token_ids=case["input_token_ids"],
        eos_token_ids=case["eos_token_ids"],
        pad_token_id=case["pad_token_id"],
        output_text=tokenizer.decode(spec["output_token_ids"], skip_special_tokens=True),
        seconds=elapsed,
        rounds=len(rounds),
        proposed_tokens=sum(len(step["candidates"]) for step in rounds),
        accepted_draft_tokens=sum(step["matched"] for step in rounds),
        final_target_cache_length=target_cache.cache_length,
        final_draft_cache_length=draft_cache.cache_length,
        target_kv=cache_placement(target_cache.cache),
        draft_kv=cache_placement(draft_cache.cache),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        trace=trace_name,
    )
    spec["comparison"] = compare_and_recompute(expected, spec | {
        "logits_top2": [
            score for step in rounds for score in step["target_logits_top2"][:len(step["committed"])]
        ]
    }, target, tokenizer, f"custom-{label}", rounds)
    save_json(f"speculative-{label}.json", spec)
    report("custom_result", spec)
    if not spec["comparison"]["identical"]:
        raise RuntimeError("The custom and target-only generations diverged; see the diagnostic JSON")
    if not reference.get("comparison", {}).get("identical"):
        raise RuntimeError("The assistant_model reference errored or diverged; see the reference JSON")


def main():
    parser = argparse.ArgumentParser()
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser("prepare")
    baseline_parser = tasks.add_parser("baseline")
    dual_parser = tasks.add_parser("dual")
    tasks.add_parser("test")
    for command in (baseline_parser, dual_parser):
        command.add_argument("--case", choices=PROMPTS, default="long")
        command.add_argument("--max-new-tokens", type=int, default=32)
    dual_parser.add_argument("--draft-device", choices=("cuda", "cpu"), default="cuda")
    dual_parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare()
    elif args.task == "baseline":
        baseline(args.case, args.max_new_tokens)
    elif args.task == "dual":
        dual_run(args.case, args.max_new_tokens, args.k, args.draft_device)
    else:
        import unittest

        tests = unittest.defaultTestLoader.discover("tests")
        if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
            raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Build a local GPTQ draft and smoke-test the saved checkpoint in a fresh process.

From the project root, source scripts/env.sh and run two separate invocations:
  "$SPECDECODE_PYTHON" -m scripts.quantize_draft build
  "$SPECDECODE_PYTHON" -m scripts.quantize_draft smoke
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AwqConfig

from scripts.phase2 import CUDA, DRAFT, ROOT, load_model, local_tokenizer, weight_placement
from src.gptq_w4a16 import DAMP_FRACTION, GROUP_SIZE, check_numerics, hessian_factor, pack_gemm, quantize_matrix


ARTIFACT = ROOT / "models" / "Qwen3-0.6B-GPTQ-Int4"
DATA = ROOT / "data" / "phase3"
RESULTS = ROOT / "results" / "phase3"
CALIBRATION_TEXT = DATA / "calibration.txt"
CALIBRATION_IDS = DATA / "calibration-token-ids.json"
REPORT = RESULTS / "quantization.json"
SMOKE = RESULTS / "quantization-smoke.json"
PROJECTION_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def clock():
    torch.cuda.synchronize(CUDA)
    return time.perf_counter()


@contextmanager
def measure(stages, name):
    start = clock()
    torch.cuda.reset_peak_memory_stats(CUDA)
    yield
    stages[name] = {
        "seconds": clock() - start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(CUDA),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(CUDA),
    }


def runtime():
    return {
        "process_id": os.getpid(), "executable": sys.executable,
        "torch": torch.__version__, "transformers": version("transformers"),
        "autoawq": version("autoawq"), "triton": version("triton"), "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(CUDA), "device_capability": list(torch.cuda.get_device_capability(CUDA)),
        "HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"], "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"],
    }


def inventory(path):
    files = {p.name: p.stat().st_size for p in sorted(path.iterdir()) if p.is_file()}
    return {"files": files, "total_file_bytes": sum(files.values()),
            "weight_file_bytes": sum(size for name, size in files.items() if name.endswith(".safetensors"))}


def tensor_header(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {name: {"dtype": handle.get_slice(name).get_dtype(), "shape": handle.get_slice(name).get_shape()}
                for name in handle.keys()}


def prepare_calibration(tokenizer):
    passages = [part.strip() for part in CALIBRATION_TEXT.read_text(encoding="utf-8").split("\n\n") if part.strip()]
    if len(passages) != len(set(passages)):
        raise ValueError("Calibration passages contain a duplicate")
    samples = []
    for index, text in enumerate(passages, start=1):
        ids = tokenizer.encode(text, add_special_tokens=False)
        samples.append({"id": f"cal-{index:03}", "text": text, "token_count": len(ids), "input_token_ids": ids})
    total = sum(sample["token_count"] for sample in samples)
    write_json(CALIBRATION_IDS, {
        "source": "Locally authored independent Chinese and English expository passages.",
        "tokenizer": str(DRAFT), "chat_template": False, "add_special_tokens": False,
        "padding_in_hessian": False, "num_samples": len(samples), "num_tokens": total, "samples": samples,
    })
    width = max(sample["token_count"] for sample in samples)
    ids = torch.full((len(samples), width), tokenizer.pad_token_id, dtype=torch.long, device=CUDA)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for index, sample in enumerate(samples):
        length = sample["token_count"]
        ids[index, :length] = torch.tensor(sample["input_token_ids"], device=CUDA)
        valid[index, :length] = True
    return ids, valid, {"sample_count": len(samples), "valid_tokens": total, "max_tokens_per_sample": width,
                        "text_path": str(CALIBRATION_TEXT.relative_to(ROOT)),
                        "token_ids_path": str(CALIBRATION_IDS.relative_to(ROOT))}


def audit_overlap():
    calibration = json.loads(CALIBRATION_IDS.read_text(encoding="utf-8"))["samples"]
    evaluation_path = DATA / "inputs.jsonl"
    evaluation = [json.loads(line) for line in evaluation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = local_tokenizer(ARTIFACT)

    def normalized(text):
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    normalized_equal, contained, equal_ids = [], [], []
    longest = {"token_count": 0}
    for prompt in evaluation:
        text = normalized(prompt["prompt"])
        ids = tokenizer.encode(prompt["prompt"], add_special_tokens=False)
        for passage in calibration:
            pair = {"evaluation_id": prompt["id"], "calibration_id": passage["id"]}
            prose = normalized(passage["text"])
            if text == prose:
                normalized_equal.append(pair)
            if text in prose or prose in text:
                contained.append(pair)
            if ids == passage["input_token_ids"]:
                equal_ids.append(pair)
            match = SequenceMatcher(None, ids, passage["input_token_ids"], autojunk=False).find_longest_match()
            if match.size > longest["token_count"]:
                span = ids[match.a:match.a + match.size]
                longest = {**pair, "token_count": match.size, "token_ids": span, "text": tokenizer.decode(span)}
    result = {
        "calibration": str(CALIBRATION_IDS.relative_to(ROOT)), "evaluation": str(evaluation_path.relative_to(ROOT)),
        "calibration_passages": len(calibration), "evaluation_prompts": len(evaluation),
        "evaluation_splits": sorted({sample["split"] for sample in evaluation}),
        "pairs_compared": len(evaluation) * len(calibration),
        "matching_record_ids": sorted({p["id"] for p in evaluation} & {p["id"] for p in calibration}),
        "matching_normalized_text_pairs": normalized_equal, "whole_text_containment_pairs": contained,
        "matching_content_token_sequences": equal_ids, "longest_common_contiguous_token_span": longest,
        "comparison": "Raw evaluation prompt bodies with chat wrappers excluded. NFKC/casefold/whitespace removal for text.",
    }
    write_json(RESULTS / "quantization-overlap.json", result)
    print(json.dumps(result, ensure_ascii=False))


def first_layer_inputs(model, ids, valid):
    captured = {}

    def remember(_module, args, kwargs):
        captured.update(hidden=args[0], kwargs=kwargs)

    hook = model.model.layers[0].register_forward_pre_hook(remember, with_kwargs=True)
    try:
        model.model(input_ids=ids, attention_mask=valid.long(), use_cache=False)
    finally:
        hook.remove()
    return captured["hidden"], captured["kwargs"]


def collect_inputs(layer, projection, hidden, kwargs, valid):
    samples = []

    def observe(_module, args):
        samples.append(args[0][valid])

    hook = projection.register_forward_pre_hook(observe)
    try:
        layer(hidden, **kwargs)
    finally:
        hook.remove()
    return samples.pop()


def convert_projection(linear, upper, dead):
    from awq.utils.packing_utils import dequantize_gemm

    codes, scales, zeros = quantize_matrix(linear.weight, upper, dead)
    qweight, qzeros = pack_gemm(codes.T), pack_gemm(zeros)
    decoded = dequantize_gemm(qweight, qzeros, scales, 4, GROUP_SIZE).T
    by_group = codes.reshape(linear.out_features, -1, GROUP_SIZE)
    expected = ((by_group.short() - zeros.T[:, :, None].short()) * scales.T[:, :, None]).reshape_as(decoded)
    if not torch.equal(decoded, expected):
        raise ArithmeticError("AutoAWQ's unpacked weights differ from the GPTQ integer grid")
    original = linear.weight.float()
    error_rms = (original - decoded.float()).square().mean().sqrt().item()
    source_rms = original.square().mean().sqrt().item()
    # Downstream activation statistics now include all upstream quantization errors.
    linear.weight.copy_(decoded)
    packed = {"qweight": qweight.cpu(), "qzeros": qzeros.cpu(), "scales": scales.cpu()}
    metadata = {
        "in_features": linear.in_features, "out_features": linear.out_features,
        "quantized_weight_elements": codes.numel(), "packed_tensor_bytes": sum(t.nbytes for t in packed.values()),
        "packed_tensors": {name: {"shape": list(t.shape), "dtype": str(t.dtype)} for name, t in packed.items()},
        "awq_unpack_matches_gptq": True, "weight_rms": source_rms, "weight_error_rms": error_rms,
    }
    return packed, metadata


def calibrate_blocks(model, ids, valid):
    hidden, kwargs = first_layer_inputs(model, ids, valid)
    packed_state, projections, blocks = {}, {}, []
    for index, layer in enumerate(model.model.layers):
        block_start = clock()
        groups = []
        for names in PROJECTION_GROUPS:
            start = clock()
            x = collect_inputs(layer, layer.get_submodule(names[0]), hidden, kwargs, valid)
            collected = clock()
            upper, dead, damping = hessian_factor(x)
            factored = clock()
            group = {"projections": list(names), "valid_activation_rows": x.shape[0], "hessian_width": x.shape[1],
                     "dead_input_columns": dead.sum().item(), "damping_added": damping,
                     "activation_seconds": collected - start, "hessian_seconds": factored - collected}
            del x
            for name in names:
                prefix = f"model.layers.{index}.{name}"
                packed, projections[prefix] = convert_projection(layer.get_submodule(name), upper, dead)
                packed_state.update({f"{prefix}.{key}": tensor for key, tensor in packed.items()})
            del upper, dead
            group["quantize_pack_feedback_seconds"] = clock() - factored
            groups.append(group)
        start = clock()
        hidden = layer(hidden, **kwargs)[0]
        end = clock()
        blocks.append({"index": index, "groups": groups, "propagate_seconds": end - start, "seconds": end - block_start})
        print(f"quantized decoder block {index + 1}/{len(model.model.layers)} in {end - block_start:.2f} s", flush=True)
    return packed_state, projections, blocks


def save_artifact(model, packed_state, projections):
    from_model = model.state_dict()
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    for name, tensor in from_model.items():
        if (name == "lm_head.weight" and tied) or (name.endswith(".weight") and name[:-7] in projections):
            continue
        packed_state[name] = tensor.cpu().contiguous()
    quant_config = AwqConfig(bits=4, group_size=GROUP_SIZE, zero_point=True, version="gemm").to_dict()
    config = json.loads((DRAFT / "config.json").read_text(encoding="utf-8"))
    config.update(torch_dtype="float16", quantization_config=quant_config,
                  quantization_algorithm={"name": "GPTQ", "damp_fraction": DAMP_FRACTION,
                                          "block_size": GROUP_SIZE, "group_size": GROUP_SIZE,
                                          "desc_act": False, "true_sequential": True,
                                          "packing": "AutoAWQ GEMM", "activation_dtype": "float16"})
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="quantized-draft-") as directory:
        stage = Path(directory)
        for filename in ("generation_config.json", "tokenizer.json", "tokenizer_config.json",
                         "merges.txt", "vocab.json", "LICENSE"):
            shutil.copyfile(DRAFT / filename, stage / filename)
        write_json(stage / "config.json", config)
        save_file(packed_state, stage / "model.safetensors", metadata={"format": "pt"})
        if ARTIFACT.exists():
            for path in sorted(stage.iterdir(), key=lambda item: item.name == "model.safetensors"):
                path.replace(ARTIFACT / path.name)
        else:
            stage.rename(ARTIFACT)
    return quant_config, tied


@torch.inference_mode()
def build():
    start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    stages = {}
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime(),
              "source": str(DRAFT), "artifact": str(ARTIFACT), "source_disk": inventory(DRAFT),
              "algorithm": "GPTQ", "paper": "https://arxiv.org/abs/2210.17323",
              "implementation": "src/gptq_w4a16.py", "packing": "AutoAWQ GEMM",
              "inference": "transformers.from_pretrained with AutoAWQ WQLinear_GEMM", "weight_bits": 4,
              "activation_dtype": "float16", "working_weight_dtype": "float32", "hessian_dtype": "float32",
              "group_size": GROUP_SIZE, "block_size": GROUP_SIZE, "damp_fraction": DAMP_FRACTION,
              "act_order": False, "true_sequential": True, "asymmetric_zero_point": True,
              "decoder_projection_groups": PROJECTION_GROUPS, "stages": stages}
    original_header = tensor_header(DRAFT / "model.safetensors")
    result["source_tensor_dtypes"] = sorted({entry["dtype"] for entry in original_header.values()})
    result["source_tensor_count"] = len(original_header)
    with measure(stages, "numerical_fixture"):
        result["numerical_fixture"] = check_numerics()
    with measure(stages, "tokenize_calibration"):
        ids, valid, result["calibration"] = prepare_calibration(local_tokenizer(DRAFT))
    with measure(stages, "load_dense_draft"):
        model = load_model(DRAFT, CUDA, torch.float16)
        result["initialization_dtype"] = str(model.model.layers[0].self_attn.q_proj.weight.dtype)
        result["initial_placement"] = weight_placement(model)
    with measure(stages, "calibrate_quantize_pack"):
        packed, projections, result["blocks"] = calibrate_blocks(model, ids, valid)
        result["projections"] = projections
    with measure(stages, "serialize"):
        result["loader_quantization_config"], result["tied_embedding_lm_head"] = save_artifact(model, packed, projections)
    result["quantized_projection_count"] = len(projections)
    result["quantized_weight_elements"] = sum(entry["quantized_weight_elements"] for entry in projections.values())
    result["packed_projection_bytes_including_metadata_tensors"] = sum(
        entry["packed_tensor_bytes"] for entry in projections.values())
    result["stored_tensor_count"] = len(packed)
    result["stored_tensor_bytes"] = sum(tensor.nbytes for tensor in packed.values())
    result["unquantized_tensors"] = {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                           "bytes": tensor.nbytes} for name, tensor in packed.items()
                                    if not name.endswith((".qweight", ".qzeros", ".scales"))}
    result["artifact_disk"] = inventory(ARTIFACT)
    result["peak_cuda_allocated_bytes"] = max(entry["peak_cuda_allocated_bytes"] for entry in stages.values())
    result["peak_cuda_reserved_bytes"] = max(entry["peak_cuda_reserved_bytes"] for entry in stages.values())
    result["elapsed_seconds"] = time.perf_counter() - start
    result["status"] = "serialized"
    write_json(REPORT, result)
    print(f"saved {len(projections)} W4 projections to {ARTIFACT}; {result['artifact_disk']['weight_file_bytes']} weight bytes", flush=True)


@torch.inference_mode()
def smoke():
    from awq.modules.linear import gemm

    start = time.perf_counter()
    build_record = json.loads(REPORT.read_text(encoding="utf-8"))
    stages = {}
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime(),
              "quantization_process_id": build_record["runtime"]["process_id"], "artifact": str(ARTIFACT),
              "loader": "scripts.phase2.load_model(path, torch.device('cuda:0'), torch.float16)", "stages": stages}
    with measure(stages, "load_saved_checkpoint"):
        model = load_model(ARTIFACT, CUDA, torch.float16)
        tokenizer = local_tokenizer(ARTIFACT)
    packed_names = [name for name, module in model.named_modules() if isinstance(module, gemm.WQLinear_GEMM)]
    if set(packed_names) != set(build_record["projections"]):
        raise ValueError("Loaded low-bit modules do not match the serialized projection list")
    result.update(runtime_quantized_module_count=len(packed_names), runtime_quantized_class="awq.modules.linear.gemm.WQLinear_GEMM",
                  awq_native_extension_available=gemm.awq_ext is not None, awq_triton_available=gemm.TRITON_AVAILABLE,
                  runtime_backend=("awq_ext" if gemm.awq_ext is not None else "triton" if gemm.TRITON_AVAILABLE else "torch"),
                  placement=weight_placement(model), tied_embedding_lm_head=(
                      model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()))
    prompt = "请把这句话翻译成英文：窗外有一棵高大的橡树。"
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(rendered, return_tensors="pt", add_special_tokens=False).to(CUDA)
    with measure(stages, "greedy_generate"):
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                   num_beams=1, use_cache=True, max_new_tokens=24,
                                   pad_token_id=tokenizer.pad_token_id, temperature=None, top_k=None, top_p=None)
    output = generated[0, ids.shape[1]:].tolist()
    if not output:
        raise RuntimeError("Reloaded draft did not generate a token")
    result.update(status="generated", prompt=prompt, rendered_prompt=rendered, input_token_ids=ids[0].tolist(),
                  output_token_ids=output, output_text=tokenizer.decode(output, skip_special_tokens=True),
                  max_new_tokens=24, do_sample=False, elapsed_seconds=time.perf_counter() - start,
                  artifact_disk=inventory(ARTIFACT))
    write_json(SMOKE, result)
    print(f"fresh process {os.getpid()} loaded {len(packed_names)} packed layers; output={result['output_text']!r}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"build": build, "smoke": smoke, "overlap": audit_overlap}
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()

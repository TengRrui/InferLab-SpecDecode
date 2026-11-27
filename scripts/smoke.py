import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(os.environ["SPECDECODE_ROOT"])
TARGET = Path(os.environ["SPECDECODE_TARGET"])
PROMPT = "请用一句话说明大模型推理的 speculative decoding 如何加速。"
MAX_NEW_TOKENS = 32


def report(label, data):
    print(f"{label}={json.dumps(data, ensure_ascii=False)}", flush=True)


def memory(torch, device):
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "device_used_bytes": total - free,
        "device_free_bytes": free,
        "device_total_bytes": total,
    }


def main():
    stage = "dependencies"
    try:
        import torch
        from awq.modules.linear import gemm
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        device = torch.device("cuda:0")
        torch.cuda.init()
        runtime = {
            "python": sys.executable,
            "python_version": sys.version.split()[0],
            "packages": {
                name: version(name)
                for name in ("torch", "transformers", "autoawq", "triton", "accelerate")
            },
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device),
        }
        report("runtime", runtime)

        stage = "loading"
        report("stage", stage)
        before_load = memory(torch, device)
        report("memory_before_load", before_load)
        tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            TARGET,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        torch.cuda.synchronize(device)
        after_load = memory(torch, device)
        report("memory_after_load", after_load)

        parameters = Counter(str(tensor.device) for tensor in model.parameters())
        buffers = Counter(str(tensor.device) for tensor in model.buffers())
        module_devices = Counter()
        quantized_layers = []
        for name, module in model.named_modules():
            direct_tensors = (*module.parameters(recurse=False), *module.buffers(recurse=False))
            devices = sorted({str(tensor.device) for tensor in direct_tensors})
            if devices:
                module_devices[",".join(devices)] += 1
            if isinstance(module, gemm.WQLinear_GEMM):
                quantized_layers.append((name, module))
        if set(parameters) != {str(device)} or set(buffers) != {str(device)}:
            raise RuntimeError(f"Model tensors are not all on CUDA: {parameters}, {buffers}")
        if not quantized_layers:
            raise RuntimeError("No AutoAWQ GEMM layers were loaded")
        if gemm.awq_ext is not None:
            kernel = "awq_ext CUDA GEMM"
        elif gemm.TRITON_AVAILABLE:
            kernel = "Triton AWQ GEMM"
        else:
            kernel = "PyTorch CUDA dequantize + matmul"
        sample_layer_name, sample_layer = quantized_layers[0]
        placement = {
            "hf_device_map": model.hf_device_map,
            "modules_with_tensors_by_device": dict(module_devices),
            "parameter_tensors_by_device": dict(parameters),
            "buffer_tensors_by_device": dict(buffers),
            "parameter_dtypes": dict(Counter(str(t.dtype) for t in model.parameters())),
            "buffer_dtypes": dict(Counter(str(t.dtype) for t in model.buffers())),
        }
        quantization = {
            "config": model.config.quantization_config.to_dict(),
            "kernel": kernel,
            "gemm_layers": len(quantized_layers),
            "sample_layer": sample_layer_name,
            "qweight_dtype": str(sample_layer.qweight.dtype),
            "qzeros_dtype": str(sample_layer.qzeros.dtype),
            "scales_dtype": str(sample_layer.scales.dtype),
            "attention": model.config._attn_implementation,
        }
        report("placement", placement)
        report("quantization", quantization)

        stage = "generation"
        report("stage", stage)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.inference_mode():
            sequences = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        generation_memory = {
            **memory(torch, device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        input_count = inputs.input_ids.shape[1]
        new_tokens = sequences[:, input_count:]
        generated_ids = new_tokens[0].tolist()
        if sequences.device != device or not 1 <= len(generated_ids) <= MAX_NEW_TOKENS:
            raise RuntimeError("Unexpected generated token count or output device")
        generation = {
            "batch_size": 1,
            "strategy": "greedy",
            "max_new_tokens": MAX_NEW_TOKENS,
            "enable_thinking": False,
            "prompt": PROMPT,
            "input_token_ids": inputs.input_ids[0].tolist(),
            "output_token_ids": generated_ids,
            "output_device": str(sequences.device),
            "output_text": tokenizer.decode(generated_ids, skip_special_tokens=True),
            "output_text_with_special_tokens": tokenizer.decode(generated_ids),
            "seconds_including_kernel_warmup": elapsed,
            "memory": generation_memory,
        }
        report("generation", generation)

        stage = "position_logits"
        report("stage", stage)
        trial_tokens = new_tokens[:, :3]
        attention_mask = torch.ones(
            (1, input_count + trial_tokens.shape[1]),
            device=device,
            dtype=inputs.attention_mask.dtype,
        )
        with torch.inference_mode():
            prefix = model(**inputs, use_cache=True, logits_to_keep=1)
            checked = model(
                input_ids=trial_tokens,
                attention_mask=attention_mask,
                past_key_values=prefix.past_key_values,
                use_cache=True,
                logits_to_keep=0,
            ).logits
        positions = {
            "prefix_tokens": input_count,
            "checked_token_ids": trial_tokens[0].tolist(),
            "shape": list(checked.shape),
            "dtype": str(checked.dtype),
            "device": str(checked.device),
            "finite": torch.isfinite(checked).all().item(),
        }
        expected_shape = (1, trial_tokens.shape[1], model.config.vocab_size)
        if checked.shape != expected_shape or checked.device != device or not positions["finite"]:
            raise RuntimeError(f"Unexpected per-position logits: {positions}")
        report("position_logits", positions)

        result = {
            "time_local": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "model_wsl": str(TARGET),
            "offline": os.environ["HF_HUB_OFFLINE"] == "1",
            "full_gpu_success": True,
            "runtime": runtime,
            "quantization": quantization,
            "placement": placement,
            "memory_before_load": before_load,
            "memory_after_load": after_load,
            "generation": generation,
            "position_logits": positions,
        }
        result_path = ROOT / "results" / "target-smoke.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report("result", str(result_path))
    except Exception as error:
        report("failure", {"stage": stage, "type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()

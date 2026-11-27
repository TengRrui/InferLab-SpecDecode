"""Check a real serialized AWQ projection against an independent CPU FP32 product."""

import json
import os
import statistics
from pathlib import Path

import torch

from src.phase5_backend import use_backend


def logical_awq_words(words):
    """Extract each logical channel directly from its serialized AWQ bit position."""
    logical_shifts = (0, 16, 4, 20, 8, 24, 12, 28)
    return torch.stack([(words >> shift) & 15 for shift in logical_shifts], dim=-1).flatten(1)


def undo_marlin_weight_tiles(words, k, n):
    """Recover every logical nibble from the native 16x64 Marlin tile on CPU.

    The v0.10.2 repacker writes one word per lane/warp. Reading logical nibbles
    undoes its word interleave, then these coordinates undo its tile mapping.
    https://github.com/vllm-project/vllm/blob/v0.10.2/csrc/quantization/gptq_marlin/awq_marlin_repack.cu#L61-L120
    """
    offsets = []
    for lane in range(32):
        for warp in range(4):
            for half in (0, 8):
                col = 16 * warp + lane // 4 + half
                for step in (0, 1, 8, 9):
                    row = 2 * (lane % 4) + step
                    offsets.append(row * 64 + col)
    undo = torch.argsort(torch.tensor(offsets))
    tiles = logical_awq_words(words).reshape(-1, 1024)[:, undo].reshape(k // 16, n // 64, 16, 64)
    return tiles.transpose(1, 2).reshape(k, n)


def hf_fp16_buffers(tensors):
    """Match the live HF target's float16 loader while retaining packed integer words."""
    return {name: value.to(torch.float16) if value.is_floating_point() else value
            for name, value in tensors.items()}


def differences(values, reference):
    delta = values.float() - reference.float()
    return dict(max_abs=delta.abs().max().item(), mean_abs=delta.abs().mean().item(),
                rms=delta.square().mean().sqrt().item(),
                relative_l2=(torch.linalg.vector_norm(delta) /
                             torch.linalg.vector_norm(reference.float())).item())


def repeat_stats(outputs, reference):
    stack = torch.stack(outputs).float()
    span = stack.amax(0) - stack.amin(0)
    changed = torch.count_nonzero(span).item()
    vs_ref = [differences(out, reference) for out in outputs]
    distribution = {}
    for metric in vs_ref[0]:
        values = [sample[metric] for sample in vs_ref]
        distribution[metric] = dict(min=min(values), median=statistics.median(values), max=max(values))
    return dict(output_elements=span.numel(), varying_elements=changed, varying_fraction=changed / span.numel(),
                max_abs_between_any_two_trials=span.max().item(),
                trials_equal_to_first=sum(torch.equal(out, outputs[0]) for out in outputs),
                per_trial_vs_cpu_fp32=vs_ref, distribution_vs_cpu_fp32=distribution)


@torch.inference_mode()
def check_layer(name, repeats=1):
    from awq.modules.linear.gemm import WQLinear_GEMM
    from safetensors import safe_open

    root = Path(__file__).resolve().parents[1]
    target = Path(os.environ.get("SPECDECODE_TARGET") or root / "models/Qwen3-8B-AWQ")
    config = json.loads((target / "config.json").read_text())["quantization_config"]
    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    serialized = {}
    for field in ("qweight", "qzeros", "scales", "bias"):
        key = f"{name}.{field}"
        if field == "bias" and key not in index:
            continue
        with safe_open(target / index[key], framework="pt", device="cpu") as handle:
            serialized[field] = handle.get_tensor(key)
    tensors = hf_fp16_buffers(serialized)
    group = config["group_size"]
    k, n = tensors["qweight"].shape[0], tensors["scales"].shape[1]
    logical_zeros = logical_awq_words(tensors["qzeros"])
    ints = logical_awq_words(tensors["qweight"]).reshape(-1, group, n)
    weight = ((ints - logical_zeros[:, None, :]).float() * tensors["scales"][:, None, :].float())
    weight = weight.reshape(k, n).half().float()
    holder = torch.nn.Module()
    holder.proj = WQLinear_GEMM(config["bits"], group, k, n, "bias" in tensors, "cuda:0").eval()
    for field, tensor in tensors.items():
        setattr(holder.proj, field, tensor.cuda())
    generator = torch.Generator(device="cpu").manual_seed(619)
    inputs = {m: torch.randn(m, k, generator=generator).half() for m in (1, 128)}
    gpu_inputs = {m: x.cuda()[None] for m, x in inputs.items()}
    expected = {}
    for m, x in inputs.items():
        expected[m] = x.float() @ weight
        if "bias" in tensors:
            expected[m] += tensors["bias"].float()
    result = dict(model=target.name, model_revision=json.loads((root / "STATE.json").read_text())["target"]["revision"],
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, cuda=torch.version.cuda,
                  layer=name, input_channels=k, output_channels=n,
                  disk_dtypes={key: str(value.dtype) for key, value in serialized.items()},
                  runtime_dtypes={key: str(value.dtype) for key, value in tensors.items()},
                  source_to_runtime_scales_max_abs=(serialized["scales"].float() -
                                                    tensors["scales"].float()).abs().max().item(),
                  group_size=group, seed=619, activation="seeded Gaussian cast to FP16, with the same GPU "
                                                        "input buffers across trials and backends",
                  reference="CPU. Unpack source AWQ nibbles in logical order, apply FP16-loaded group scales and zero, "
                            "round reconstructed weights to FP16, multiply and accumulate in FP32",
                  zero_point_range=[logical_zeros.min().item(), logical_zeros.max().item()], comparisons={},
                  repeats_per_shape=repeats, repeatability={})
    outputs = {}
    for backend in ("autoawq", "marlin"):
        trials = {m: [] for m in inputs}
        with use_backend(holder, backend):
            for _ in range(repeats):
                for m, x in gpu_inputs.items():
                    trials[m].append(holder.proj(x)[0].cpu())
        outputs[backend] = {m: values[0] for m, values in trials.items()}
        result["repeatability"][backend] = {m: repeat_stats(values, expected[m]) for m, values in trials.items()}
        result["comparisons"][backend + "_vs_cpu_fp32"] = {
            m: differences(out, expected[m]) for m, out in outputs[backend].items()
        }
    result["comparisons"]["marlin_vs_autoawq"] = {
        m: differences(outputs["marlin"][m], outputs["autoawq"][m]) for m in inputs
    }
    # Compare the logical weights, zero points and scales from the actual
    # native layout with the original serialized values after HF dtype loading.
    def undo_tiles(values, shape):
        return values.reshape(-1, 8, 8).transpose(1, 2).reshape(shape)

    recovered_zeros = undo_tiles(logical_awq_words(holder.proj.qzeros.cpu()), logical_zeros.shape)
    recovered_scales = undo_tiles(holder.proj.scales.cpu(), tensors["scales"].shape)
    recovered_weights = undo_marlin_weight_tiles(holder.proj.qweight.cpu(), k, n)
    result.update(weight_nibbles=k * n, unequal_weight_nibbles=(recovered_weights != ints.reshape(k, n)).sum().item(),
                  gpu_input_elements_changed={m: (x[0].cpu() != inputs[m]).sum().item() for m, x in gpu_inputs.items()},
                  zero_values=logical_zeros.numel(), unequal_zero_values=(recovered_zeros != logical_zeros).sum().item(),
                  scale_values=recovered_scales.numel(),
                  unequal_scale_values=(recovered_scales != tensors["scales"]).sum().item())
    return result

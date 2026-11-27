"""Quantized projection backends for the target-only Qwen3-8B-AWQ experiment.

The Marlin ABI and group layouts are those of vLLM v0.10.2:
https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/layers/quantization/utils/marlin_utils.py
https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/scalar_type.py
"""

import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from src.awq_reduction import single_split_awq


BACKENDS = ("autoawq", "marlin", "prefill-dequant")
DEFAULT_LIBRARY = Path(__file__).resolve().parents[1] / "cache/phase5-marlin/_C.abi3.so"
# vLLM ScalarType.uint(4, None): mantissa=4, NanRepr.IEEE_754=1.
MARLIN_UINT4 = (4 << 8) | (1 << 50)
PREFILL_DEQUANT_ROWS = 64


def marlin_group_layout(values):
    """Transpose each tile of 64 output channels for groupwise scales/zeros."""
    return values.reshape(-1, 8, 8).transpose(1, 2).reshape(values.shape).contiguous()


def marlin_awq_zeros(words):
    """Convert AWQ-GEMM uint4 zero words to Marlin uint4 zero words."""
    shifts = torch.arange(0, 32, 4, device=words.device, dtype=torch.int32)
    packed_order = (words.unsqueeze(-1) >> shifts) & 15
    logical = packed_order[..., [0, 4, 1, 5, 2, 6, 3, 7]]
    tiles = marlin_group_layout(logical).reshape(-1, 8)
    physical = tiles[:, [0, 2, 4, 6, 1, 3, 5, 7]]
    return (physical << shifts).sum(-1, dtype=torch.int32).reshape(words.shape).contiguous()


class MarlinLinear(torch.nn.Module):
    """Inference-only Marlin projection converted directly from an AutoAWQ layer."""

    def __init__(self, original):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        k, n = self.in_features, self.out_features
        if (original.w_bit != 4 or original.group_size not in (32, 64, 128)
                or original.group_size >= k or k % 128 or k % original.group_size or n % 64):
            raise ValueError(f"Unsupported AWQ-Marlin geometry K={k}, N={n}, "
                             f"group={original.group_size}, bits={original.w_bit}")
        if original.scales.dtype != torch.float16:
            raise ValueError("This benchmark loads FP16 activations and FP16 AWQ scales")
        device = original.qweight.device
        self.register_buffer("qweight", torch.ops._C.awq_marlin_repack(original.qweight, k, n, 4))
        self.register_buffer("scales", marlin_group_layout(original.scales))
        self.register_buffer("qzeros", marlin_awq_zeros(original.qzeros))
        self.register_buffer("bias", original.bias)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.register_buffer("workspace", torch.zeros(sms, device=device, dtype=torch.int32))
        self.register_buffer("no_group_index", torch.empty(0, device=device, dtype=torch.int32))

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        out = torch.ops._C.gptq_marlin_gemm(
            flat, None, self.qweight, None, self.scales, None, self.qzeros,
            self.no_group_index, self.no_group_index, self.workspace, MARLIN_UINT4,
            flat.shape[0], self.out_features, self.in_features,
            True, False, True, False,  # full K, atomic add off, FP32 reduction, integer zeros
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.out_features)


@contextmanager
def _earlier_dequant(gemm):
    # The installed AutoAWQ already handles >=1024 rows before calling this
    # function. The original callable handles decode with the project's split=1.
    fused = gemm.awq_gemm_triton

    def dispatch(x, qweight, scales, qzeros, split_k_iters, **kwargs):
        if x.shape[0] >= PREFILL_DEQUANT_ROWS:
            weight = gemm.awq_dequantize_triton(qweight, scales, qzeros)
            return x @ weight.to(x.dtype)
        return fused(x, qweight, scales, qzeros, split_k_iters, **kwargs)

    gemm.awq_gemm_triton = dispatch
    try:
        yield
    finally:
        gemm.awq_gemm_triton = fused


@contextmanager
def use_backend(model, backend, *, library=None):
    """Configure one already-loaded HF target for inference and yield run metadata.

    Use one backend per process. AutoAWQ contexts restore the installed Triton
    callable on exit. Marlin replaces the model's quantized layers in memory.
    Unload that model to release its repacked weights. Checkpoint files are
    only read by the caller's ordinary HF loader.
    """
    from awq.modules.linear import gemm

    if backend not in BACKENDS:
        raise ValueError(f"Unknown quantized backend: {backend}")
    names = [
        name for name, layer in model.named_modules()
        if isinstance(layer, gemm.WQLinear_GEMM)
    ]
    if not names:
        raise ValueError("The loaded model has no AutoAWQ GEMM projections")
    shapes = Counter()
    for name in names:
        layer = model.get_submodule(name)
        shapes[(layer.in_features, layer.out_features)] += 1
    info = {
        "backend": backend, "quantized_projections": len(names),
        "projection_shapes": [{"in_features": k, "out_features": n, "layers": count}
                              for (k, n), count in sorted(shapes.items())],
    }
    if backend == "marlin":
        binary = Path(library or os.environ.get("INFERLAB_MARLIN_LIBRARY") or DEFAULT_LIBRARY)
        torch.ops.load_library(str(binary))
        if torch.cuda.get_device_capability(layer.qweight.device)[0] < 8:
            raise ValueError("AWQ-Marlin requires CUDA compute capability >= 8.0")
        # Keep paths only. A list of the old modules would retain a second
        # model's worth of GPU weights until the last projection was repacked.
        del layer
        for name in names:
            path, _, child = name.rpartition(".")
            owner = model.get_submodule(path)
            setattr(owner, child, MarlinLinear(getattr(owner, child)).eval())
        info.update(library=str(binary), native_abi="vLLM 0.10.2", awq_bits=4, fp32_reduce=True, atomic_add=False,
                    operator="torch.ops._C.gptq_marlin_gemm")
        yield info
        return

    if gemm.awq_ext is not None or not gemm.TRITON_AVAILABLE:
        raise RuntimeError("This AutoAWQ comparison requires the installed Triton implementation")
    info.update(awq_bits=4, split_k_iters=1,
                dequant_matmul_min_rows=1024 if backend == "autoawq" else PREFILL_DEQUANT_ROWS)
    with single_split_awq():
        if backend == "prefill-dequant":
            with _earlier_dequant(gemm):
                yield info
        else:
            yield info

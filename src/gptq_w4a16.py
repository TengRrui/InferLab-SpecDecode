"""Blockwise GPTQ for dense CUDA Linear weights and an AutoAWQ GEMM packing adapter.

The column updates follow Algorithm 1 of Frantar et al. (https://arxiv.org/abs/2210.17323).
The inference package only consumes the resulting integer weights, zero points and scales.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


GROUP_SIZE = 128
DAMP_FRACTION = 0.01


@triton.jit
def _quantize_group(weight, inverse_cholesky, scale, zero, codes, errors,
                    WEIGHT_STRIDE: tl.constexpr, HESSIAN_STRIDE: tl.constexpr,
                    ROWS: tl.constexpr, GROUP: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, GROUP)
    offsets = rows[:, None] * WEIGHT_STRIDE + cols[None, :]
    current = tl.load(weight + offsets)
    scales = tl.load(scale + rows).to(tl.float32)
    zeros = tl.load(zero + rows).to(tl.float32)
    all_codes = tl.full((ROWS, GROUP), 0, tl.uint8)
    all_errors = tl.full((ROWS, GROUP), 0.0, tl.float32)
    # Rows are independent. Each column must see all earlier rounding errors.
    for column in range(GROUP):
        active = cols == column
        w = tl.sum(tl.where(active[None, :], current, 0.0), axis=1)
        q = tl.minimum(15.0, tl.maximum(0.0, libdevice.rint(w / scales) + zeros))
        diagonal = tl.load(inverse_cholesky + column * HESSIAN_STRIDE + column)
        error = (w - (q - zeros) * scales) / diagonal
        h_row = tl.load(inverse_cholesky + column * HESSIAN_STRIDE + cols)
        current -= error[:, None] * h_row[None, :]
        all_codes = tl.where(active[None, :], q[:, None].to(tl.uint8), all_codes)
        all_errors = tl.where(active[None, :], error[:, None], all_errors)
    tl.store(codes + offsets, all_codes)
    tl.store(errors + rows[:, None] * GROUP + cols[None, :], all_errors)


def hessian_factor(activations):
    x = activations.float()
    hessian = (x.T @ x).mul_(2.0 / x.shape[0])
    diagonal = hessian.diagonal()
    dead = diagonal == 0
    diagonal.masked_fill_(dead, 1.0)
    damping = DAMP_FRACTION * diagonal.mean()
    diagonal.add_(damping)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
    upper = torch.linalg.cholesky(inverse, upper=True).contiguous()
    return upper, dead, damping.item()


def quantize_matrix(weight, upper, dead):
    rows, width = weight.shape
    if width % GROUP_SIZE or rows % 8:
        raise ValueError(f"Unsupported GEMM W4 group alignment: {weight.shape}")
    working = weight.float().contiguous().clone()
    working[:, dead] = 0
    codes = torch.empty((rows, width), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((width // GROUP_SIZE, rows), dtype=torch.float16, device=weight.device)
    zeros = torch.empty_like(scales, dtype=torch.uint8)
    errors = torch.empty((rows, GROUP_SIZE), dtype=torch.float32, device=weight.device)
    for group, start in enumerate(range(0, width, GROUP_SIZE)):
        end = start + GROUP_SIZE
        block = working[:, start:end]
        low, high = torch.aminmax(block, dim=1)
        low = low.clamp_max(0.0)
        span = high.clamp_min(0.0) - low
        # Use the actual serialized fp16 scale inside the GPTQ error updates as well.
        safe_scale = torch.where(span == 0, 1.0, (span / 15).clamp_min(2 ** -24))
        scales[group].copy_(safe_scale)
        zeros[group].copy_(torch.round(-low / scales[group].float()).clamp_(0, 15))
        _quantize_group[(rows // 8,)](
            block, upper[start:end, start:end], scales[group], zeros[group],
            codes[:, start:end], errors, width, upper.stride(0), 8, GROUP_SIZE,
            enable_fp_fusion=False,
        )
        if end < width:
            # The triangular solve inside the block produced the errors for this update.
            working[:, end:].addmm_(errors, upper[start:end, end:], alpha=-1.0)
    return codes, scales, zeros


def pack_gemm(values):
    """Pack [input (or group), output] uint4 values into AutoAWQ GEMM words."""
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    grouped = values.reshape(values.shape[0], -1, 8)
    words = torch.zeros(grouped.shape[:2], dtype=torch.int32, device=values.device)
    for nibble, position in enumerate(order):
        words.bitwise_or_(grouped[:, :, position].int() << (4 * nibble))
    return words


def check_numerics():
    """A two-group fixture checks within-group and across-group error propagation."""
    rng = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn((400, 256), generator=rng, device="cuda")
    weight = torch.randn((16, 256), generator=rng, device="cuda") * 0.1
    upper, dead, _ = hessian_factor(x)
    actual, scales, zeros = quantize_matrix(weight, upper, dead)
    work = weight.clone()
    expected = torch.empty_like(actual)
    nearest = torch.empty_like(actual)
    for group, start in enumerate(range(0, weight.shape[1], GROUP_SIZE)):
        end = start + GROUP_SIZE
        low, high = torch.aminmax(work[:, start:end], dim=1)
        scale = ((high.clamp_min(0) - low.clamp_max(0)) / 15).half().float()
        zero = (-low.clamp_max(0) / scale).round().clamp_(0, 15)
        if not torch.equal(scales[group], scale.half()) or not torch.equal(zeros[group], zero.byte()):
            raise ArithmeticError("Group parameters differ from the eager GPTQ reference")
        nearest[:, start:end] = (weight[:, start:end] / scale[:, None] + zero[:, None]).round().clamp_(0, 15)
        for column in range(start, end):
            w = work[:, column]
            code = ((w / scale).round() + zero).clamp_(0, 15)
            expected[:, column] = code.byte()
            error = (w - (code - zero) * scale) / upper[column, column]
            work[:, column:] -= error[:, None] * upper[column, column:][None, :]
    different = (actual != nearest).sum().item()
    if not torch.equal(actual, expected) or different == 0:
        raise ArithmeticError("Triton GPTQ disagrees with the sequential reference or reduced to rounding")
    return {"reference_codes_compared": actual.numel(), "reference_code_mismatches": 0,
            "codes_different_from_nearest_rounding": different}

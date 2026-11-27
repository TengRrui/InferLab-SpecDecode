"""Select the installed AutoAWQ Triton kernel's single-writer reduction in this process."""

from contextlib import contextmanager


@contextmanager
def single_split_awq():
    from awq.modules.linear import gemm

    original = gemm.awq_gemm_triton
    def single(input, qweight, scales, qzeros, split_k_iters, **kwargs):
        return original(input, qweight, scales, qzeros, split_k_iters=1, **kwargs)
    gemm.awq_gemm_triton = single
    try:
        yield
    finally:
        gemm.awq_gemm_triton = original

# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import torch
from tokenspeed_kernel.compile_monitor import is_serving
from tokenspeed_kernel.ops.gemm.flashinfer import cublas_fp8_gemm
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, pdl_enabled
from tokenspeed_kernel.registry import Priority, error_fn, register_kernel
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import MAX_M, ll_bf16_router
from tokenspeed_kernel.thirdparty.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    shape_dynamic_skinny_gemm,
)

# ===-----------------------------------------------------------------------===#
# Per-tensor FP8 GEMV (M == 1): CuTe DSL skinny GEMM (NVIDIA SM100+)
# ===-----------------------------------------------------------------------===#


# Captures of an unwarmed shape fall back to the cuBLASLt FP8 GEMM.
if cublas_fp8_gemm is not error_fn:
    from tokenspeed_kernel.ops.gemm.flashinfer import flashinfer_mm_fp8_tensor_scaled

    # 128 threads each load 16 FP8 weights (16 bytes) per K tile.
    _FP8_SKINNY_BLOCK, _FP8_SKINNY_VECTOR = 128, 16
    _fp8_skinny_warmed: set[tuple[int, int, int]] = set()

    @register_kernel(
        "gemm",
        "mm",
        name="cute_dsl_mm_fp8_tensor_scaled_m1",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("a", "b"),
            "scaled-fp8",
            {torch.float8_e4m3fn},
            scale=ScaleFormat(storage_dtype=torch.float32, granularity="tensor"),
        ),
        traits={
            "m": frozenset({1}),
            "n_align": frozenset({4}),
            "k_align": frozenset({_FP8_SKINNY_BLOCK * _FP8_SKINNY_VECTOR}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({False}),
            "out_dtype": frozenset({torch.bfloat16}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_mm_fp8_tensor_scaled_m1(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-tensor scaled FP8 GEMV for one decode row on CUDA cores.

        At M == 1 the weight read is the whole cost, and this streams it at a
        higher fraction of HBM bandwidth than cuBLASLt's FP8 tiles.

        Args:
            A: ``[1, K]`` row-major FP8 activations.
            B: ``[K, N]`` column-major FP8 weights (a transposed ``[N, K]``).
            A_scales: One-element FP32 activation dequant scale.
            B_scales: One-element FP32 weight dequant scale.
            out_dtype: BF16.
            alpha: Must be None; the per-tensor scales carry the dequant.
            block_size: Must be None; the scales are per tensor.
            out: Optional ``[1, N]`` output buffer.

        Returns:
            ``[1, N]`` BF16 output, ``out`` when given.
        """
        if alpha is not None or block_size is not None:
            raise ValueError("per-tensor FP8 GEMM takes no alpha or block_size")
        n, k = B.shape[1], A.shape[1]
        key = (A.device.index or 0, n, k)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and key not in _fp8_skinny_warmed:
            # Compiling inside a capture is unsafe; eager warmup compiles first.
            return flashinfer_mm_fp8_tensor_scaled(
                A, B, A_scales, B_scales, out_dtype, out=out
            )
        config = SkinnyGemmConfig(
            1, _FP8_SKINNY_BLOCK, 2 if k >= 8192 else 4, 1, _FP8_SKINNY_VECTOR
        )
        direct = out is not None and out.is_contiguous()
        result = shape_dynamic_skinny_gemm(
            A.contiguous(),
            # A padded leading dimension needs the dense copy cuBLASLt also makes.
            B.t().contiguous(),
            config,
            out=out if direct else None,
            scales=(A_scales.reshape(1), B_scales.reshape(1)),
        )
        if not capturing:
            _fp8_skinny_warmed.add(key)
        if out is None or direct:
            return result
        return out.copy_(result)


# ===-----------------------------------------------------------------------===#
# BF16 router GEMM: CuTe DSL low-latency (NVIDIA SM90+)
# ===-----------------------------------------------------------------------===#


# Registry entry for the vendored CuTe low-latency BF16 router GEMM.

_BF16_IN_FP32_OUT = {
    format_signature(
        hidden_states=dense_tensor_format(torch.bfloat16),
        weight=dense_tensor_format(torch.bfloat16),
    )
}


@register_kernel(
    "gemm",
    "router_projection",
    name="cute_dsl_ll_bf16_router",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        # Split-K reduces through DSMEM inside a thread block cluster.
        min_arch_version=ArchVersion(9, 0),
    ),
    signatures=_BF16_IN_FP32_OUT,
    priority=Priority.SPECIALIZED,
    traits={"out_dtype": frozenset({torch.float32})},
)
def cute_dsl_ll_bf16_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Router logits in FP32 from BF16 operands, for decode-sized M.

    Args:
        hidden_states: ``[M, K]`` contiguous BF16 activation.
        weight: ``[N, K]`` contiguous BF16 router weight.
        out: Optional ``[M, N]`` FP32 destination; allocated when omitted.

    Returns:
        ``[M, N]`` FP32 router logits, ``out`` when it was given.
    """
    return ll_bf16_router(hidden_states, weight, out, enable_pdl=pdl_enabled())


def ll_bf16_router_supported(
    hidden_states: torch.Tensor, weight: torch.Tensor, m: int
) -> bool:
    """Whether the vendored driver can serve this call.

    Once serving, it declines the calls the dot-product kernel would take: that
    kernel compiles once per exact M, so the caller's other GEMM runs them.
    This guard also applies to DSV4 projection selection; startup CUDA graphs
    retain their captured kernels when serving begins.

    Args:
        hidden_states: ``[M, K]`` activation; weight: ``[N, K]`` weight.
        m: Token count, which selects the dot-product or split-K backend.

    Returns:
        True when a vendored kernel is compilable and applicable here.
    """
    return ll_bf16_router.supports(hidden_states, weight, m) and not (
        is_serving() and ll_bf16_router.uses_dotprod(m, hidden_states.shape[1])
    )


@register_kernel(
    "gemm",
    "dsv4_linear_fp32",
    name="cute_dsl_dsv4_linear_fp32",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(9, 0),
    ),
    signatures=_BF16_IN_FP32_OUT,
    priority=Priority.SPECIALIZED + 1,
    traits={
        "ll_bf16_supported": frozenset({True}),
    },
)
def cute_dsl_dsv4_linear_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    enable_pdl: bool,
) -> torch.Tensor:
    """Project DSV4 inputs with the shared low-latency BF16 router driver.

    Args:
        hidden_states: Contiguous BF16 ``[M, K]`` activations, up to ``MAX_M``
            rows.
        weight: Contiguous BF16 ``[N, K]`` projection weights.
        enable_pdl: PDL policy used for compilation and launch.

    Returns:
        FP32 router logits, accumulated and reduced in FP32.
    """
    return ll_bf16_router(hidden_states, weight, None, enable_pdl=enable_pdl)


# ===-----------------------------------------------------------------------===#
# Dense BF16, a few decode rows: CuTe DSL skinny GEMM (NVIDIA SM90)
# ===-----------------------------------------------------------------------===#

# (M, N, K) -> (block_size, outputs_per_block, k_unroll) where this kernel beat
# cuBLASLt on H200 (CUDA graph of 40 GEMMs over distinct weights larger than
# L2, tokenspeed_h200.md round 56). cuBLASLt picks a split-K GEMM plus a
# separate reduce kernel for these narrow, long-K weights; this kernel reads
# the weight once in one launch. Microseconds per GEMM, cuBLASLt -> this:
#   N 1792 K 5120 (DeepSeek-V4.1 wq_a + wkv, TP4): M 1 9.1 -> 6.0,
#       M 4 9.1 -> 7.0, M 6 9.2 -> 8.7; M 8 loses (11.1).
#   N 1152 K 5120 (V4.1 shared expert gate + up, TP4): M 1 7.8 -> 4.6,
#       M 6 7.9 -> 6.4; M 8 loses (9.0).
#   N 32 and N 8 K 5120 (V4.1 indexer head weights): M 1 5.8 -> 1.5,
#       M 8 5.8 -> 2.4-2.5.
# Row counts and shapes outside the table keep cuBLASLt. The row count is a
# compile-time value of this kernel, so only the listed counts exist, and all
# of a weight's entries are compiled before serving (warm_sm90_bf16_skinny).
_SM90_BF16_SKINNY_CONFIGS = {
    (1, 1792, 5120): (128, 2, 2),
    (2, 1792, 5120): (128, 2, 1),
    (3, 1792, 5120): (128, 2, 1),
    (4, 1792, 5120): (128, 2, 1),
    (5, 1792, 5120): (128, 4, 1),
    (6, 1792, 5120): (128, 4, 1),
    (1, 1152, 5120): (128, 2, 2),
    (2, 1152, 5120): (128, 2, 2),
    (3, 1152, 5120): (128, 2, 2),
    (4, 1152, 5120): (128, 2, 2),
    (5, 1152, 5120): (128, 2, 1),
    (6, 1152, 5120): (128, 2, 1),
    **{(m, n, 5120): (128, 1, 4) for n in (8, 32) for m in (1, 2, 3, 4, 5, 6, 8)},
}
_SKINNY_VECTOR = 8
_sm90_skinny_warmed: set[tuple[int, int, int, int]] = set()


def _sm90_skinny_config(m: int, n: int, k: int) -> SkinnyGemmConfig:
    block, outputs, unroll = _SM90_BF16_SKINNY_CONFIGS[(m, n, k)]
    return SkinnyGemmConfig(m, block, outputs, unroll, _SKINNY_VECTOR)


def _sm90_bf16_skinny_problem(m: int, n: int, k: int) -> bool:
    return (m, n, k) in _SM90_BF16_SKINNY_CONFIGS


def warm_sm90_bf16_skinny(x: torch.Tensor, weight: torch.Tensor) -> None:
    """Compile every table row count of this weight's shape before serving.

    Called by ``mm`` for every BF16 GEMM. Does nothing while serving, while the
    stream is capturing, off SM90, or for a shape outside the table.

    Args:
        x: Activations of the encountered GEMM; only dtype and device are used.
        weight: ``[N, K]`` weight of the encountered GEMM.
    """
    if (
        is_serving()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (9, 0)
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    n, k = weight.shape
    device = x.device.index or 0
    with torch.no_grad():
        for m, n_, k_ in _SM90_BF16_SKINNY_CONFIGS:
            if (n_, k_) != (n, k) or (device, m, n, k) in _sm90_skinny_warmed:
                continue
            shape_dynamic_skinny_gemm(
                x.new_zeros((m, k)), weight, _sm90_skinny_config(m, n, k)
            )
            _sm90_skinny_warmed.add((device, m, n, k))


@register_kernel(
    "gemm",
    "mm",
    name="cute_dsl_mm_bf16_skinny_sm90",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
    traits={
        "a_contiguous": frozenset({True}),
        "a_ndim": frozenset({2}),
        "is_cuda": frozenset({True}),
        "b_contiguous": frozenset({True}),
        "b_layout": frozenset({"NK"}),
        "has_alpha": frozenset({False}),
        "out_contiguous": frozenset({True}),
        "out_dtype": frozenset({torch.bfloat16}),
        "mnk_problem_filter": frozenset({_sm90_bf16_skinny_problem}),
    },
    priority=Priority.SPECIALIZED,
)
def cute_dsl_mm_bf16_skinny_sm90(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None = None,
    block_size: list[int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense BF16 ``A @ B.T`` for the measured few-row shapes on SM90.

    Args:
        A: ``[M, K]`` contiguous BF16 activations.
        B: ``[N, K]`` contiguous BF16 weight.
        A_scales: Must be None (dense).
        B_scales: Must be None (dense).
        out_dtype: Must be BF16.
        alpha: Must be None.
        block_size: Must be None.
        out: Optional contiguous ``[M, N]`` BF16 destination.

    Returns:
        ``[M, N]`` BF16 output, ``out`` when given.
    """
    if (
        A_scales is not None
        or B_scales is not None
        or alpha is not None
        or block_size is not None
        or out_dtype != torch.bfloat16
    ):
        raise ValueError(
            "cute_dsl_mm_bf16_skinny_sm90 is a dense BF16 GEMM: no scales, "
            "alpha or block_size, BF16 output"
        )
    m, k = A.shape
    n = B.shape[0]
    key = (A.device.index or 0, m, n, k)
    if key not in _sm90_skinny_warmed:
        if torch.cuda.is_current_stream_capturing():
            # Compiling inside a capture is unsafe; mm warms every table entry
            # of a weight on its first eager call.
            raise RuntimeError(
                f"cute_dsl_mm_bf16_skinny_sm90 M={m} N={n} K={k} was not warmed "
                "before CUDA graph capture"
            )
        _sm90_skinny_warmed.add(key)
    return shape_dynamic_skinny_gemm(A, B, _sm90_skinny_config(m, n, k), out=out)


__all__ = [
    "MAX_M",
    "cute_dsl_dsv4_linear_fp32",
    "cute_dsl_mm_bf16_skinny_sm90",
    "warm_sm90_bf16_skinny",
    "cute_dsl_ll_bf16_router",
    "ll_bf16_router_supported",
]

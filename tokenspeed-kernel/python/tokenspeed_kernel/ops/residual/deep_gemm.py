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
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_mixes_impl,
    _mhc_pre_impl,
    mhc_pre_mix_hc4,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.deepgemm import deepgemm_supports_sm120

platform = current_platform()

# DeepGEMM's tf32_hc_prenorm_gemm covers Hopper and SM100-SM103, and SM120 in
# builds with SM120 kernels; older builds assert "Unsupported architecture" on
# SM120, which then falls through to the portable Triton mHC kernel.
_DEEP_GEMM_MHC_MAX_ARCH = None if deepgemm_supports_sm120() else ArchVersion(10, 3)


def mega_mhc_eligible(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    sinkhorn_iters,
    norm_weight,
    *,
    quantize_fp8=False,
):
    """Check the native shifted kernel contract without launching GPU work.

    SM100-family GPUs run every variant. Hopper runs the BF16-output variant
    only, and only when the installed DeepGEMM reports a Hopper kernel.
    """
    major = platform.arch_version.major
    if not (
        platform.is_nvidia
        and (major == 10 or (major == 9 and not quantize_fp8))
        and x.is_cuda
        and x.ndim == 2
        and 0 < x.shape[0] <= 1 << 20
        and x.shape[1] > 0
        and x.shape[1] % 1024 == 0
        and sinkhorn_iters >= 1
    ):
        return False
    tokens, hidden = x.shape
    tensors = (
        (x, (tokens, hidden), torch.bfloat16),
        (residual, (tokens, 4, hidden), torch.bfloat16),
        (pre, (tokens, 4), torch.float32),
        (post, (tokens, 4), torch.float32),
        (comb, (tokens, 4, 4), torch.float32),
        (weight, (24, 4 * hidden), torch.float32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (hidden,), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        for t, shape, dtype in tensors
    ):
        return False
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import is_mega_mhc_available

    return is_mega_mhc_available(major)


def mega_mhc_graph_safe():
    """Whether the selected shifted MegaMHC kernel may run in a captured graph."""
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import is_mega_mhc_graph_safe

    return platform.is_nvidia and is_mega_mhc_graph_safe(platform.arch_version.major)


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm",
    name="deep_gemm_mhc_shifted_post_pre_norm",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(10, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset(
        {format_signature(residual=dense_tensor_format(torch.bfloat16))}
    ),
    priority=Priority.PERFORMANT,
)
def deep_gemm_mhc_shifted_post_pre_norm(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import shifted_post_pre_norm

    return shifted_post_pre_norm(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
    )


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm_quantize_fp8",
    name="deep_gemm_mhc_shifted_post_pre_norm_quantize_fp8",
    solution="deep_gemm",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset(
        {format_signature(residual=dense_tensor_format(torch.bfloat16))}
    ),
    priority=Priority.PERFORMANT,
)
def deep_gemm_mhc_shifted_post_pre_norm_quantize_fp8(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import (
        shifted_post_pre_norm_quantize_fp8,
    )

    return shifted_post_pre_norm_quantize_fp8(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
    )


if platform.is_hopper_plus and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    from deep_gemm import (
        get_pdl,
        set_pdl,
        tf32_hc_prenorm_gemm,
    )
    from tokenspeed_kernel.thirdparty.cuda.mhc import mhc_big_fuse

    @register_kernel(
        "residual",
        "mhc_pre",
        name="deep_gemm_mhc_pre",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=_DEEP_GEMM_MHC_MAX_ARCH,
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    fn=dense_tensor_format(torch.float32),
                    hc_scale=dense_tensor_format(torch.float32),
                    hc_base=dense_tensor_format(torch.float32),
                )
            }
        ),
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_mhc_pre(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run mHC pre-mapping with DeepGEMM prenorm and Triton mixing."""
        if get_pdl() != pdl_enabled():
            set_pdl(pdl_enabled())
        return _mhc_pre_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            tf32_hc_prenorm_gemm,
            pre_reduce_apply_impl=mhc_big_fuse,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )

    @register_kernel(
        "residual",
        "mhc_mixes",
        name="deep_gemm_mhc_mixes",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=_DEEP_GEMM_MHC_MAX_ARCH,
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {format_signature(residual=dense_tensor_format(torch.bfloat16))}
        ),
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_mhc_mixes(
        residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
    ):
        if get_pdl() != pdl_enabled():
            set_pdl(pdl_enabled())
        return _mhc_mixes_impl(
            residual,
            weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            tf32_hc_prenorm_gemm,
            mhc_pre_mix_hc4,
        )

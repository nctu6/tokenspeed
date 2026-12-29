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
"""DeepGEMM SM90 FP8 x FP4 MoE (``--moe-backend deep_gemm_fp4``) against a float32 reference.

The reference dequantizes the checkpoint-order MXFP4 weights and repeats the
kernel's activation quantization, so the remaining difference is accumulation
order and the bf16 rounding of the GEMM outputs.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().arch_version.major == 9),
    reason="DeepGEMM SM90 FP8 x FP4 MoE needs a Hopper GPU",
)

deep_gemm = pytest.importorskip("deep_gemm")
if not hasattr(deep_gemm, "sm90_m_grouped_fp8_fp4_gemm_contiguous"):
    pytest.skip("deep_gemm without the SM90 FP8 x FP4 GEMM", allow_module_level=True)

from tokenspeed_kernel.ops.moe import deep_gemm_fp4 as leaf  # noqa: E402
from tokenspeed_kernel.ops.moe._deep_gemm import fp4_w4a8  # noqa: E402
from tokenspeed_kernel.thirdparty.cuda.moe import moe_finalize_fuse_shared  # noqa: E402
from utils import assert_no_triton_compile  # noqa: E402


class _Swiglu:
    def __init__(self, limit: float | None):
        self.alpha = None
        self.limit = limit


class _Experts(torch.nn.Module):
    """The attributes the leaf reads from the expert layer."""

    def __init__(self, w13, w13_scale, w2, w2_scale, limit):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(
            w13_scale.clone(), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(w2_scale.clone(), requires_grad=False)
        self.w13_input_layout = "concatenated"
        self.swiglu_arg = _Swiglu(limit)
        self.swiglu_beta = None
        self.top_k = 3
        self._moe_backend_state = None


def _random_experts(num_experts, hidden, ispp, limit, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mxfp4(n, k):
        w = torch.randint(
            0,
            256,
            (num_experts, n, k // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=g,
        )
        scale = torch.randint(
            112,
            121,
            (num_experts, n, k // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=g,
        )
        return w, scale

    w13, w13_scale = mxfp4(2 * ispp, hidden)
    w2, w2_scale = mxfp4(hidden, ispp)
    return w13, w13_scale, w2, w2_scale


def _quantize_rows(x):
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-4)
    scale = amax / 448.0
    return (x.float() / scale[:, None]).to(torch.float8_e4m3fn).float() * scale[:, None]


def _reference(x, weights, ids, dequantized, limit):
    w13, w2 = dequantized
    tokens, top_k = ids.shape
    inter = w2.shape[2]
    out = torch.zeros(tokens, w2.shape[1], dtype=torch.float32, device=x.device)
    a = _quantize_rows(x)
    for expert in range(w13.shape[0]):
        token, k = (ids == expert).nonzero(as_tuple=True)
        if token.numel() == 0:
            continue
        gate_up = (a[token] @ w13[expert].T).to(torch.bfloat16).float()
        gate, up = gate_up[:, :inter], gate_up[:, inter:]
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        act = _quantize_rows(torch.nn.functional.silu(gate) * up)
        down = (act @ w2[expert].T).to(torch.bfloat16).float()
        out.index_add_(0, token, down * weights[token, k][:, None])
    return out


def _route(tokens, top_k, num_experts, seed, skew=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, num_experts, device="cuda", generator=g)
    if skew:
        # A few hot experts and many empty ones
        scores[:, num_experts // 4 :] -= 2.0
    ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    weights = torch.rand(tokens, top_k, device="cuda", generator=g)
    return ids, weights / weights.sum(-1, keepdim=True)


def _prepared(num_experts, hidden, ispp, limit):
    raw = _random_experts(num_experts, hidden, ispp, limit)
    module = _Experts(*raw, limit)
    state = leaf.deep_gemm_fp4_moe_weights({}, module)
    dequantized = (
        deep_gemm.sm90_dequantize_fp4_weights(raw[0], raw[1]),
        deep_gemm.sm90_dequantize_fp4_weights(raw[2], raw[3]),
    )
    return module, state, dequantized


def _moe_combined(state, module, x, weights, ids, block_m, route_rows_only):
    """Both GEMMs plus the in-leaf combine, for one explicit GEMM row block and glue."""
    down, route_row = leaf._moe(state, module, x, ids, block_m, route_rows_only)
    return fp4_w4a8.combine_routes(down, route_row, weights, x.shape[0])


def _relative_error(actual, expected):
    # The kernel returns bf16: compare with the reference rounded the same way. What
    # remains is the occasional FP8 rounding flip of an activation next to a tie.
    expected = expected.to(torch.bfloat16).float()
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize(
    "tokens,skew", [(1, False), (7, False), (50, True), (300, False), (300, True)]
)
def test_matches_float32_reference(tokens, skew, limit):
    # 20 experts: more than one weight-packing chunk, several empty under skew
    module, state, dequantized = _prepared(20, 256, 192, limit)
    torch.manual_seed(tokens)
    x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
    ids, weights = _route(tokens, 3, 20, seed=tokens, skew=skew)
    # The product silu(gate) * up is heavy-tailed, so one FP8 flip of its largest
    # element moves the output of a single token by up to about 2 %; many rows average it out.
    tolerance = 3e-2 if tokens < 8 else 4e-3
    expected = _reference(x, weights, ids, dequantized, limit)
    block_m = leaf.block_m_for(tokens, 3, 20)
    for choice in {block_m, *leaf.BLOCK_M_CHOICES}:
        out = _moe_combined(state, module, x, weights, ids, choice, False)
        assert _relative_error(out, expected) < tolerance, f"block_m={choice}"
        # The opt-in glue writes route rows only and must not change a bit
        routes_only = _moe_combined(state, module, x, weights, ids, choice, True)
        assert torch.equal(routes_only, out), f"block_m={choice}"


def test_v41_tp4_shapes():
    # DeepSeek-V4.1-Flash at TP=4: hidden 5120, intermediate 576 per rank, no padding
    module, state, dequantized = _prepared(16, 5120, 576, 10.0)
    tokens = 200
    torch.manual_seed(0)
    x = torch.randn(tokens, 5120, dtype=torch.bfloat16, device="cuda")
    ids, weights = _route(tokens, 6, 16, seed=1)
    out = _moe_combined(state, module, x, weights, ids, 64, False)
    assert torch.equal(_moe_combined(state, module, x, weights, ids, 64, True), out)
    assert _relative_error(out, _reference(x, weights, ids, dequantized, 10.0)) < 4e-3


@pytest.mark.parametrize("tokens", [1, 6, 48, 300])
def test_deferred_finalize_adds_the_shared_expert_in_one_launch(tokens):
    module, state, dequantized = _prepared(20, 256, 192, 10.0)
    torch.manual_seed(tokens)
    x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
    shared = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
    ids, weights = _route(tokens, 3, 20, seed=tokens)
    down, route_weights, route_idx = leaf.deep_gemm_fp4_mxfp4_moe_apply(
        {}, x, module, None, weights, ids, do_finalize=False
    )
    assert route_weights.dtype == torch.float32
    assert route_idx.shape == (tokens * 3,) and route_idx.dtype == torch.int32
    out = torch.empty(tokens, 256, dtype=torch.bfloat16, device="cuda")
    result = moe_finalize_fuse_shared(
        down, route_idx, route_weights, shared, top_k=3, hidden_dim=256, out=out
    )
    assert result.data_ptr() == out.data_ptr()
    # One bf16 rounding of routed + shared, not two
    expected = _reference(x, weights, ids, dequantized, 10.0) + shared.float()
    assert _relative_error(result, expected) < (3e-2 if tokens < 8 else 4e-3)


def test_every_route_owns_a_row_without_a_fill():
    from tokenspeed_kernel.thirdparty.cuda.marlin_moe import moe_align_block_size

    for tokens in (1, 6, 48, 300):
        ids, _ = _route(tokens, 3, 20, seed=tokens, skew=True)
        block_m = leaf.block_m_for(tokens, 3, 20)
        sorted_ids, expert_ids, total = moe_align_block_size(ids, block_m, 20)
        rows = -(-sorted_ids.numel() // block_m) * block_m
        # Dirty memory for the allocator to hand back
        torch.full((tokens * 3 + 1,), -7, dtype=torch.int32, device="cuda")
        _, route_row = fp4_w4a8.prepare_rows(
            sorted_ids, expert_ids, total, tokens * 3, block_m, rows
        )
        row = route_row[: tokens * 3].long()
        assert bool(((row >= 0) & (row < total)).all())
        assert torch.equal(
            sorted_ids[row].long(), torch.arange(tokens * 3, device="cuda")
        )


def _aligned(tokens, top_k, num_experts, seed):
    from tokenspeed_kernel.thirdparty.cuda.marlin_moe import moe_align_block_size

    ids, _ = _route(tokens, top_k, num_experts, seed=seed, skew=True)
    block_m = leaf.block_m_for(tokens, top_k, num_experts)
    sorted_ids, expert_ids, total = moe_align_block_size(ids, block_m, num_experts)
    rows = -(-sorted_ids.numel() // block_m) * block_m
    _, route_row = fp4_w4a8.prepare_rows(
        sorted_ids, expert_ids, total, tokens * top_k, block_m, rows
    )
    return sorted_ids, total, route_row, rows


@pytest.mark.parametrize("tokens", [1, 7, 300])
@pytest.mark.parametrize("hidden", [256, 320])
def test_scatter_quantize_stores_each_token_at_its_route_rows(tokens, hidden):
    # 320 = a power-of-two block plus a tail block
    top_k = 3
    sorted_ids, _, route_row, rows = _aligned(tokens, top_k, 20, seed=tokens)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda") * 3
    x[0] = 0.0  # an all-zero token keeps a finite scale
    a, scale = fp4_w4a8.scatter_quantize_fp8(x, route_row, top_k, rows)
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-4)
    ref_scale = amax / 448.0
    ref = (x.float() / ref_scale[:, None]).to(torch.float8_e4m3fn)
    row = route_row[: tokens * top_k].long()
    token = torch.arange(tokens * top_k, device="cuda") // top_k
    assert torch.equal(scale[row], ref_scale[token])
    assert torch.equal(a[row].view(torch.uint8), ref[token].view(torch.uint8))


def test_swiglu_quantize_matches_reference_on_route_rows_only():
    tokens, top_k, inter = 300, 3, 320
    sorted_ids, total, _, rows = _aligned(tokens, top_k, 20, seed=5)
    gate_up = torch.randn(rows, 2 * inter, dtype=torch.bfloat16, device="cuda") * 4
    a, scale = fp4_w4a8.activate_quantize_routes_fp8(
        gate_up, sorted_ids, total, tokens * top_k, 10.0
    )
    live = torch.arange(rows, device="cuda") < total
    # ``sorted_ids`` may be shorter than the GEMM row capacity; rows past it are dead
    holds_route = torch.zeros(rows, dtype=torch.bool, device="cuda")
    holds_route[: sorted_ids.numel()] = sorted_ids < tokens * top_k
    route = live & holds_route
    assert bool((live & ~route).any())  # the routing leaves padding rows
    gate = gate_up[route, :inter].float().clamp(max=10.0)
    up = gate_up[route, inter:].float().clamp(-10.0, 10.0)
    act = torch.nn.functional.silu(gate) * up
    ref_scale = act.abs().amax(dim=-1).clamp(min=1e-4) / 448.0
    torch.testing.assert_close(scale[route], ref_scale, rtol=1e-6, atol=0)
    ref = (act / ref_scale[:, None]).to(torch.float8_e4m3fn)
    # Triton's and torch's sigmoid may round a value on an E4M3 boundary apart:
    # at most one code step, on a handful of elements
    step = (a[route].view(torch.int8).int() - ref.view(torch.int8).int()).abs()
    assert int(step.max()) <= 1
    assert int((step > 0).sum()) <= step.numel() // 1000


def test_weights_are_repacked_in_place_without_a_second_copy():
    raw = _random_experts(20, 256, 192, None)
    module = _Experts(*raw, None)
    before = module.w13_weight.data_ptr()
    leaf.deep_gemm_fp4_moe_weights({}, module)
    assert module.w13_weight.data_ptr() == before
    tiles, scale_tiles = deep_gemm.sm90_pack_fp4_weights(raw[0], raw[1])
    assert torch.equal(module.w13_weight.data, tiles)
    assert torch.equal(module.w13_weight_scale.data, scale_tiles)


def test_misaligned_intermediate_size_is_rejected():
    raw = _random_experts(2, 256, 96, None)
    with pytest.raises(ValueError, match="ispp % 64"):
        leaf.deep_gemm_fp4_moe_weights({}, _Experts(*raw, None))


@pytest.mark.parametrize("route_rows_only", [False, True])
def test_graph_replay_matches_eager_on_new_routing(route_rows_only):
    module, state, _ = _prepared(20, 256, 192, 10.0)
    tokens, top_k = 64, 3
    x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
    ids, weights = _route(tokens, top_k, 20, seed=3)
    block_m = leaf.block_m_for(tokens, top_k, 20)
    # warm the JIT kernels
    _moe_combined(state, module, x, weights, ids, block_m, route_rows_only)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _moe_combined(state, module, x, weights, ids, block_m, route_rows_only)
    # New routing and values written into the captured buffers
    new_ids, new_weights = _route(tokens, top_k, 20, seed=4, skew=True)
    x.copy_(torch.randn_like(x))
    ids.copy_(new_ids)
    weights.copy_(new_weights)
    graph.replay()
    expected = _moe_combined(state, module, x, weights, ids, block_m, route_rows_only)
    assert torch.equal(out, expected)


def test_glue_kernels_do_not_recompile_per_batch():
    module, state, _ = _prepared(20, 256, 192, 10.0)
    leaf.deep_gemm_fp4_moe_warmup({}, module)
    x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
    ids, weights = _route(8, 3, 20, seed=8)
    for route_rows_only in (False, True):
        _moe_combined(state, module, x, weights, ids, 16, route_rows_only)
    kernels = (
        fp4_w4a8._prepare_rows_kernel,
        fp4_w4a8._gather_quantize_kernel,
        fp4_w4a8._scatter_quantize_kernel,
        fp4_w4a8._activate_quantize_kernel,
        fp4_w4a8._activate_quantize_routes_kernel,
        fp4_w4a8._combine_kernel,
    )
    with assert_no_triton_compile(*kernels):
        for tokens in (1, 9, 16, 17, 100, 333):
            x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
            ids, weights = _route(tokens, 3, 20, seed=tokens)
            for route_rows_only in (False, True):
                _moe_combined(
                    state,
                    module,
                    x,
                    weights,
                    ids,
                    leaf.block_m_for(tokens, 3, 20),
                    route_rows_only,
                )


def test_block_m_follows_average_rows_per_expert():
    assert [
        leaf.block_m_for(t, 6, 256) for t in (1, 512, 1024, 1536, 4096, 16384, 131072)
    ] == [
        16,
        16,
        32,
        64,
        64,
        64,
        128,
    ]

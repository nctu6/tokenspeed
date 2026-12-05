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

"""Per-expert LoRA on the Triton BF16 routed MoE against a torch reference."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe._triton.bf16 import _moe
from tokenspeed_kernel.ops.moe_lora.triton import RoutedLora

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="MoE LoRA tests require a GPU."
)

DTYPE = torch.bfloat16
E, H, I, TOP_K, SLOTS, R = 8, 256, 128, 2, 2, 16


def _setup(num_tokens, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale):
        return (torch.randn(shape, device="cuda", generator=g) * scale).to(DTYPE)

    x = rnd(num_tokens, H, scale=1.0)
    w13 = rnd(E, 2 * I, H, scale=H**-0.5)
    w2 = rnd(E, H, I, scale=I**-0.5)
    logits = torch.randn(num_tokens, E, device="cuda", generator=g)
    topk_weights, topk_ids = torch.softmax(logits, -1).topk(TOP_K, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).float()
    topk_ids = topk_ids.to(torch.int32)
    # Slot 0 holds rank 16, slot 1 rank 8 (zero-padded to R).
    ranks = [16, 8]
    a13 = torch.zeros(SLOTS, E, R, H, device="cuda", dtype=DTYPE)
    b13 = torch.zeros(SLOTS, E, 2 * I, R, device="cuda", dtype=DTYPE)
    a2 = torch.zeros(SLOTS, E, R, I, device="cuda", dtype=DTYPE)
    b2 = torch.zeros(SLOTS, E, H, R, device="cuda", dtype=DTYPE)
    for s, r in enumerate(ranks):
        a13[s, :, :r] = rnd(E, r, H, scale=H**-0.5)
        b13[s, :, :, :r] = rnd(E, 2 * I, r, scale=0.1)
        a2[s, :, :r] = rnd(E, r, I, scale=I**-0.5)
        b2[s, :, :, :r] = rnd(E, H, r, scale=0.1)
    weights = (a13, b13, a2, b2)
    return x, w13, w2, topk_weights, topk_ids, weights


def _lora(row_slots, weights):
    a13, b13, a2, b2 = weights
    return RoutedLora(
        row_slots=row_slots,
        num_slots=SLOTS,
        gate_up_a=a13.reshape(SLOTS * E, R, H),
        gate_up_b=b13.reshape(SLOTS * E, 2 * I, R),
        down_a=a2.reshape(SLOTS * E, R, I),
        down_b=b2.reshape(SLOTS * E, H, R),
    )


def _reference(x, w13, w2, topk_weights, topk_ids, weights, row_slots):
    a13, b13, a2, b2 = (w.float() for w in weights)
    out = torch.zeros(x.shape, device="cuda", dtype=torch.float32)
    for t in range(x.shape[0]):
        slot = int(row_slots[t])
        xt = x[t].float()
        for k in range(TOP_K):
            e = int(topk_ids[t, k])
            h = w13[e].float() @ xt
            if slot >= 0:
                h = h + b13[slot, e] @ (a13[slot, e] @ xt)
            act = torch.nn.functional.silu(h[:I]) * h[I:]
            act = act.to(DTYPE).float()
            y = w2[e].float() @ act
            if slot >= 0:
                y = y + b2[slot, e] @ (a2[slot, e] @ act)
            out[t] += topk_weights[t, k] * y
    return out


def _run(x, w13, w2, topk_weights, topk_ids, lora):
    return _moe(
        x, w13, w2, topk_weights, topk_ids, "silu", 1.0, None, False, 1.0, lora=lora
    )


def test_mixed_slots_match_reference_and_base_rows_are_exact():
    num_tokens = 37
    x, w13, w2, tw, ti, weights = _setup(num_tokens)
    row_slots = torch.tensor(
        [(-1, 0, 1)[t % 3] for t in range(num_tokens)], dtype=torch.int32, device="cuda"
    )
    out = _run(x, w13, w2, tw, ti, _lora(row_slots, weights))
    base = _run(x, w13, w2, tw, ti, None)
    expected = _reference(x, w13, w2, tw, ti, weights, row_slots)
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
    base_rows = row_slots < 0
    assert torch.equal(out[base_rows], base[base_rows])
    # The adapters change every adapted row.
    assert (out[~base_rows] != base[~base_rows]).any(dim=-1).all()


def test_graph_replay_follows_routing_and_slots():
    num_tokens = 16
    x, w13, w2, tw, ti, weights = _setup(num_tokens, seed=1)
    row_slots = torch.full((num_tokens,), -1, dtype=torch.int32, device="cuda")
    lora = _lora(row_slots, weights)
    _run(x, w13, w2, tw, ti, lora)  # compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run(x, w13, w2, tw, ti, lora)
    for seed in (2, 3):
        nx, _, _, ntw, nti, _ = _setup(num_tokens, seed=seed)
        x.copy_(nx)
        tw.copy_(ntw)
        ti.copy_(nti)
        g = torch.Generator(device="cuda").manual_seed(seed)
        row_slots.copy_(
            torch.randint(-1, SLOTS, (num_tokens,), device="cuda", generator=g)
        )
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(x, w13, w2, tw, ti, weights, row_slots)
        torch.testing.assert_close(captured.float(), expected, atol=3e-2, rtol=3e-2)


class _Fp8Experts(torch.nn.Module):
    """128 x 128 block-scaled E4M3 experts, the layout the Triton FP8 MoE reads."""

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        super().__init__()
        self.w13_weight, self.w13_weight_scale_inv, self.w13_dequant = _quantize(w13)
        self.w2_weight, self.w2_weight_scale_inv, self.w2_dequant = _quantize(w2)


def _quantize(w: torch.Tensor, block: int = 128):
    e, rows, cols = w.shape
    tiles = w.float().reshape(e, rows // block, block, cols // block, block)
    scale = tiles.abs().amax(dim=(2, 4)).clamp_min(1e-12) / 448.0
    q = (tiles / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    dequant = (q.float() * scale[:, :, None, :, None]).reshape(e, rows, cols)
    return q.reshape(e, rows, cols).contiguous(), scale.contiguous(), dequant.to(DTYPE)


@pytest.mark.parametrize("num_tokens", [8, 37])  # route-parallel, grouped launch
def test_fp8_experts_match_reference_and_base_rows_are_exact(num_tokens):
    from tokenspeed_kernel.ops.moe._triton import fp8

    x, w13, w2, tw, ti, weights = _setup(num_tokens, seed=4)
    experts = _Fp8Experts(w13, w2)
    row_slots = torch.tensor(
        [(-1, 0, 1)[t % 3] for t in range(num_tokens)], dtype=torch.int32, device="cuda"
    )
    out = fp8._triton_fp8_moe_impl(x, experts, tw, ti, lora=_lora(row_slots, weights))
    base = fp8._triton_fp8_moe_impl(x, experts, tw, ti, lora=None)
    expected = _reference(
        x, experts.w13_dequant, experts.w2_dequant, tw, ti, weights, row_slots
    )
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
    base_rows = row_slots < 0
    assert torch.equal(out[base_rows], base[base_rows])
    assert (out[~base_rows] != base[~base_rows]).any(dim=-1).all()

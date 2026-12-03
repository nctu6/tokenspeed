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

"""Segmented LoRA shrink/expand Triton kernels against a torch reference."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.ops.lora.triton import (
    lora_expand_fwd,
    lora_expand_grouped_v2_fwd,
    lora_expand_prefill_fwd,
    lora_gate_up_expand_fwd,
    lora_qkv_expand_fwd,
    lora_shrink_fwd,
    lora_shrink_prefill_fwd,
)
from tokenspeed_kernel.ops.lora.triton.lora_expand import _lora_expand_kernel
from tokenspeed_kernel.ops.lora.triton.lora_expand_prefill import (
    _lora_expand_prefill_kernel,
)
from tokenspeed_kernel.ops.lora.triton.lora_shrink import _lora_shrink_kernel
from tokenspeed_kernel.ops.lora.triton.lora_shrink_prefill import (
    _lora_shrink_prefill_kernel,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="LoRA kernel tests require a GPU."
)

DTYPE = torch.bfloat16
NO_LORA = -1
# One bf16 ulp near 1.0 is 2**-7; outputs below are O(1).
ATOL = 2e-2
RTOL = 1e-2


@dataclass
class Segments:
    """The ``batch_info`` fields the kernels read, built from host lists."""

    bs: int
    max_len: int
    seg_lens: torch.Tensor
    seg_indptr: torch.Tensor
    weight_indices: torch.Tensor
    lora_ranks: torch.Tensor
    scalings: torch.Tensor
    permutation: torch.Tensor | None
    sort_order: torch.Tensor | None
    group_slots: torch.Tensor | None
    group_starts: torch.Tensor | None
    group_sizes: torch.Tensor | None
    num_groups: int
    max_group_size: int


def make_segments(
    seg_lens: list[int], slots: list[int], ranks: list[int], scalings: list[float]
) -> Segments:
    indptr = [0]
    for n in seg_lens:
        indptr.append(indptr[-1] + n)
    dev = "cuda"
    return Segments(
        bs=len(seg_lens),
        max_len=max(seg_lens),
        seg_lens=torch.tensor(seg_lens, dtype=torch.int32, device=dev),
        seg_indptr=torch.tensor(indptr, dtype=torch.int32, device=dev),
        weight_indices=torch.tensor(slots, dtype=torch.int32, device=dev),
        lora_ranks=torch.tensor(ranks, dtype=torch.int32, device=dev),
        scalings=torch.tensor(scalings, dtype=torch.float32, device=dev),
        permutation=None,
        sort_order=None,
        group_slots=None,
        group_starts=None,
        group_sizes=None,
        num_groups=0,
        max_group_size=0,
    )


def add_decode_groups(seg: Segments, slots: list[int]) -> None:
    """Fill the adapter-group fields for one-token-per-request decode."""
    order = sorted(
        (i for i, s in enumerate(slots) if s != NO_LORA), key=slots.__getitem__
    )
    group_slots, group_starts, group_sizes = [], [], []
    for pos, i in enumerate(order):
        if group_slots and group_slots[-1] == slots[i]:
            group_sizes[-1] += 1
        else:
            group_slots.append(slots[i])
            group_starts.append(pos)
            group_sizes.append(1)
    dev = "cuda"
    seg.sort_order = torch.tensor(order, dtype=torch.int32, device=dev)
    seg.group_slots = torch.tensor(group_slots, dtype=torch.int32, device=dev)
    seg.group_starts = torch.tensor(group_starts, dtype=torch.int32, device=dev)
    seg.group_sizes = torch.tensor(group_sizes, dtype=torch.int32, device=dev)
    seg.num_groups = len(group_slots)
    seg.max_group_size = max(group_sizes, default=0)


def row_slots(seg_lens: list[int], slots: list[int]) -> list[int]:
    return [s for n, s in zip(seg_lens, slots, strict=True) for _ in range(n)]


def ref_shrink(x, a, rows, ranks, stack):
    """x[t] @ A[slot, :rank*stack].T; base-model rows stay NaN (unwritten)."""
    out = torch.full((x.shape[0], a.shape[1]), float("nan"), device=x.device)
    for t, slot in enumerate(rows):
        if slot == NO_LORA:
            continue
        n = ranks[slot] * stack
        out[t, :n] = x[t].float() @ a[slot, :n].float().T
    return out


def ref_expand(lora_a, b, base, rows, ranks, scalings, slices):
    """base[t, slice] += scaling * lora_a[t, i*r:(i+1)*r] @ B[slot, slice, :r].T."""
    out = base.clone()
    for t, slot in enumerate(rows):
        if slot == NO_LORA:
            continue
        r = ranks[slot]
        for i in range(len(slices) - 1):
            lo, hi = slices[i], slices[i + 1]
            delta = (
                lora_a[t, i * r : (i + 1) * r].float() @ b[slot, lo:hi, :r].float().T
            )
            # The kernel rounds the scaled delta to bf16, then adds in bf16.
            delta = (delta * scalings[slot]).to(DTYPE)
            out[t, lo:hi] = base[t, lo:hi] + delta
    return out


def assert_rows(actual, expected, rows, width_of):
    for t, slot in enumerate(rows):
        if slot == NO_LORA:
            continue
        n = width_of(slot)
        torch.testing.assert_close(
            actual[t, :n].float(), expected[t, :n].float(), atol=ATOL, rtol=RTOL
        )


# Mixed batch: a base-model segment, two adapters with different ranks, and
# a repeated adapter. Ranks below the buffer's max rank exercise the masks.
SEG_LENS = [3, 1, 40, 1, 7]
SLOTS = [0, NO_LORA, 1, 2, 0]
RANKS = [16, 8, 3]
SCALINGS = [2.0, 0.5, 1.0]
MAX_RANK = 16


def _inputs(in_dim, n_rows, stack, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((n_rows, in_dim), device="cuda", generator=g).to(DTYPE)
    # Scale so each output is O(1): sum of in_dim products of N(0, 1/in_dim).
    a = (
        torch.randn((len(RANKS), stack * MAX_RANK, in_dim), device="cuda", generator=g)
        / in_dim**0.5
    ).to(DTYPE)
    return x, a


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("stack", [1, 2, 3])
# 1000 is not a multiple of any BLOCK_K; 1536 and 3584 are Qwen2.5 widths.
@pytest.mark.parametrize("in_dim", [1000, 1536, 3584])
def test_shrink(prefill, stack, in_dim):
    seg = make_segments(SEG_LENS, SLOTS, RANKS, SCALINGS)
    rows = row_slots(SEG_LENS, SLOTS)
    x, a = _inputs(in_dim, len(rows), stack)
    fn = lora_shrink_prefill_fwd if prefill else lora_shrink_fwd
    out = fn(x, a, seg, stack_num=stack)
    expected = ref_shrink(x, a, rows, RANKS, stack)
    assert_rows(out, expected, rows, lambda s: RANKS[s] * stack)


def _lora_a(n_rows, stack, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((n_rows, stack * MAX_RANK), device="cuda", generator=g).to(DTYPE)


def _b(out_dim, seed=2):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn((len(RANKS), out_dim, MAX_RANK), device="cuda", generator=g) / 4
    ).to(DTYPE)


def _base(n_rows, out_dim, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((n_rows, out_dim), device="cuda", generator=g).to(DTYPE)


def _check_expand(out, expected, base, rows):
    for t, slot in enumerate(rows):
        if slot == NO_LORA:
            # A base-model row must come back bit-identical.
            assert torch.equal(out[t], base[t])
    assert_rows(out, expected, rows, lambda s: out.shape[1])


@pytest.mark.parametrize("out_dim", [1000, 1536])
def test_expand(out_dim):
    seg = make_segments(SEG_LENS, SLOTS, RANKS, SCALINGS)
    rows = row_slots(SEG_LENS, SLOTS)
    lora_a, b, base = _lora_a(len(rows), 1), _b(out_dim), _base(len(rows), out_dim)
    expected = ref_expand(lora_a, b, base, rows, RANKS, SCALINGS, [0, out_dim])
    out = lora_expand_fwd(lora_a, b, seg, base_output=base.clone())
    _check_expand(out, expected, base, rows)


@pytest.mark.parametrize("q,kv", [(1536, 256), (128, 512)])
def test_qkv_expand(q, kv):
    seg = make_segments(SEG_LENS, SLOTS, RANKS, SCALINGS)
    rows = row_slots(SEG_LENS, SLOTS)
    slices = [0, q, q + kv, q + 2 * kv]
    lora_a, b, base = (
        _lora_a(len(rows), 3),
        _b(slices[-1]),
        _base(len(rows), slices[-1]),
    )
    expected = ref_expand(lora_a, b, base, rows, RANKS, SCALINGS, slices)
    offsets = torch.tensor(slices, dtype=torch.int32, device="cuda")
    out = lora_qkv_expand_fwd(
        lora_a, b, seg, offsets, max(q, kv), base_output=base.clone()
    )
    _check_expand(out, expected, base, rows)


@pytest.mark.parametrize("inter", [1000, 8960])
def test_gate_up_expand(inter):
    seg = make_segments(SEG_LENS, SLOTS, RANKS, SCALINGS)
    rows = row_slots(SEG_LENS, SLOTS)
    slices = [0, inter, 2 * inter]
    lora_a, b, base = _lora_a(len(rows), 2), _b(2 * inter), _base(len(rows), 2 * inter)
    expected = ref_expand(lora_a, b, base, rows, RANKS, SCALINGS, slices)
    out = lora_gate_up_expand_fwd(lora_a, b, seg, inter, base_output=base.clone())
    _check_expand(out, expected, base, rows)


@pytest.mark.parametrize("slices", [[0, 1536], [0, 1000, 2000], [0, 1536, 1792, 2048]])
def test_expand_prefill(slices):
    seg = make_segments(SEG_LENS, SLOTS, RANKS, SCALINGS)
    rows = row_slots(SEG_LENS, SLOTS)
    stack = len(slices) - 1
    lora_a, b = _lora_a(len(rows), stack), _b(slices[-1])
    base = _base(len(rows), slices[-1])
    expected = ref_expand(lora_a, b, base, rows, RANKS, SCALINGS, slices)
    offsets = torch.tensor(slices, dtype=torch.int32, device="cuda")
    max_slice = max(hi - lo for lo, hi in zip(slices, slices[1:]))
    out = lora_expand_prefill_fwd(
        lora_a, b, seg, offsets, max_slice, base_output=base.clone()
    )
    _check_expand(out, expected, base, rows)


def test_expand_grouped_decode():
    slots = [1, NO_LORA, 0, 1, 2, 1, 0, NO_LORA, 1]
    seg_lens = [1] * len(slots)
    seg = make_segments(seg_lens, slots, RANKS, SCALINGS)
    add_decode_groups(seg, slots)
    out_dim = 1536
    lora_a, b, base = _lora_a(len(slots), 1), _b(out_dim), _base(len(slots), out_dim)
    expected = ref_expand(lora_a, b, base, slots, RANKS, SCALINGS, [0, out_dim])
    out = lora_expand_grouped_v2_fwd(lora_a, b, seg, base_output=base.clone())
    _check_expand(out, expected, base, slots)


def test_batch_shape_does_not_recompile():
    in_dim, out_dim = 1536, 1536
    x, a = _inputs(in_dim, 64, 1)
    b = _b(out_dim)

    def run(seg_lens, slots):
        seg = make_segments(seg_lens, slots, RANKS, SCALINGS)
        n = sum(seg_lens)
        lora_a = lora_shrink_fwd(x[:n], a, seg)
        lora_expand_fwd(lora_a, b, seg, base_output=_base(n, out_dim))
        lora_a = lora_shrink_prefill_fwd(x[:n], a, seg)
        offsets = torch.tensor([0, out_dim], dtype=torch.int32, device="cuda")
        lora_expand_prefill_fwd(
            lora_a, b, seg, offsets, out_dim, base_output=_base(n, out_dim)
        )

    run([1, 1], [0, 1])
    run([16, 16], [0, 1])
    with assert_no_triton_compile(
        _lora_shrink_kernel.fn,
        _lora_expand_kernel.fn,
        _lora_shrink_prefill_kernel.fn,
        _lora_expand_prefill_kernel.fn,
    ):
        run([1, 3, 1], [0, NO_LORA, 2])
        run([17, 5, 32, 9], [1, 0, 2, NO_LORA])
        run([64], [2])


def test_expand_slot_offset_past_int32():
    # Slot 2 starts past 2**31 elements, so w_index * stride must be int64.
    rank, out_dim = 16, (1 << 26) + 64
    n_slots = 3
    weights = torch.empty((n_slots, out_dim, rank), device="cuda", dtype=DTYPE)
    assert 2 * out_dim * rank > 2**31
    g = torch.Generator(device="cuda").manual_seed(4)
    weights[2] = (torch.randn((out_dim, rank), device="cuda", generator=g) / 4).to(
        DTYPE
    )
    seg = make_segments([1], [2], [rank] * n_slots, [1.0] * n_slots)
    lora_a = _lora_a(1, 1)[:, :rank].contiguous()
    base = torch.zeros((1, out_dim), device="cuda", dtype=DTYPE)
    out = lora_expand_fwd(lora_a, weights, seg, base_output=base)
    tail = slice(out_dim - 4096, out_dim)
    expected = (lora_a[0].float() @ weights[2, tail].float().T).to(DTYPE)
    torch.testing.assert_close(out[0, tail], expected, atol=ATOL, rtol=RTOL)

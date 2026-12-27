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
"""The fused verify epilogue equals the Torch ops it replaces, bit for bit."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton import (
    accumulate_accepted_counts,
    merge_exact_verify,
)
from tokenspeed_kernel.ops.sampling.triton import verify as verify_module
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

EPS = 1e-6
TOP_K_DISABLED = 1 << 30
POOL = 128
VOCAB = 513


def _pools(device, generator):
    temperature = torch.rand(POOL, device=device, generator=generator) + 0.1
    temperature[::7] = 0.0
    top_k = torch.full((POOL,), TOP_K_DISABLED, dtype=torch.int32, device=device)
    top_k[3::11] = 40
    top_p = torch.ones(POOL, device=device)
    top_p[5::13] = 0.9
    min_p = torch.zeros(POOL, device=device)
    min_p[8::17] = 0.05
    valid = torch.rand(POOL, device=device, generator=generator) > 0.2
    return valid, temperature, top_k, top_p, min_p


def _chains(bs, width, device, generator):
    predict = torch.randint(
        0, VOCAB, (bs * width,), dtype=torch.int32, device=device, generator=generator
    )
    length = torch.randint(
        0, width, (bs,), dtype=torch.int32, device=device, generator=generator
    )
    index = torch.full((bs, width), -1, dtype=torch.int32, device=device)
    for row in range(bs):
        take = int(length[row]) + 1
        index[row, :take] = row * width + torch.arange(take, device=device)
    return predict, index, length


@pytest.mark.parametrize("bs", [1, 3, 8, 32, 96])
@pytest.mark.parametrize("width", [2, 6])
def test_merge_exact_verify_matches_the_torch_formulation(bs, width):
    device = "cuda"
    generator = torch.Generator(device).manual_seed(bs * 31 + width)
    valid, temperature, top_k, top_p, min_p = _pools(device, generator)
    slots = torch.randperm(POOL, device=device, generator=generator)[:bs].to(
        torch.int32
    )
    predict, index, length = _chains(bs, width, device, generator)
    exact_predict, exact_index, exact_length = _chains(bs, width, device, generator)
    slot_long = slots.long()
    exact = (
        (valid[slot_long] == 0)
        | (temperature[slot_long] <= EPS)
        | (top_k[slot_long] != TOP_K_DISABLED)
        | (top_p[slot_long] < 1.0)
        | (min_p[slot_long] > 0.0)
    )
    assert exact.any() and not exact.all() or bs < 8
    want_predict = torch.where(
        exact[:, None], exact_predict.view(bs, width), predict.view(bs, width)
    ).reshape(-1)
    want_index = torch.where(exact[:, None], exact_index, index)
    want_length = torch.where(exact, exact_length, length) + 1

    merge_exact_verify(
        predict=predict,
        accept_index=index,
        accept_length=length,
        exact_predict=exact_predict,
        exact_index=exact_index,
        exact_length=exact_length,
        slots=slots,
        block_valid=valid,
        temperature_pool=temperature,
        top_k_pool=top_k,
        top_p_pool=top_p,
        min_p_pool=min_p,
        sampling_eps=EPS,
        top_k_disabled=TOP_K_DISABLED,
    )
    torch.testing.assert_close(predict, want_predict, rtol=0, atol=0)
    torch.testing.assert_close(index, want_index, rtol=0, atol=0)
    torch.testing.assert_close(length, want_length, rtol=0, atol=0)


@pytest.mark.parametrize("bs", [1, 5, 32, 96])
@pytest.mark.parametrize("width", [2, 6])
def test_accumulate_accepted_counts_matches_the_torch_formulation(bs, width):
    device = "cuda"
    generator = torch.Generator(device).manual_seed(bs * 17 + width)
    slots = torch.randint(
        0, POOL, (bs,), dtype=torch.int32, device=device, generator=generator
    )
    predict, index, _ = _chains(bs, width, device, generator)
    bad = torch.tensor([-1, VOCAB, VOCAB + 5], dtype=torch.int32, device=device)
    predict[: min(3, predict.numel())] = bad[: predict.numel()]  # out of range
    counts = torch.randint(
        0, 5, (POOL, VOCAB), dtype=torch.int32, device=device, generator=generator
    )
    want = counts.clone()
    valid = index >= 0
    tokens = predict.long().gather(0, index.clamp(min=0).long().view(-1))
    pool = slots.unsqueeze(-1).expand(-1, width).reshape(-1).long()
    keep = valid.reshape(-1) & (tokens >= 0) & (tokens < VOCAB)
    want.index_put_(
        (pool[keep], tokens[keep]),
        torch.ones_like(tokens[keep], dtype=torch.int32),
        accumulate=True,
    )

    accumulate_accepted_counts(counts, slots, predict, index)
    torch.testing.assert_close(counts, want, rtol=0, atol=0)


def test_verify_epilogue_replays_in_a_graph_without_recompiling():
    device = "cuda"
    generator = torch.Generator(device).manual_seed(5)
    valid, temperature, top_k, top_p, min_p = _pools(device, generator)
    width = 6
    kwargs = dict(
        block_valid=valid,
        temperature_pool=temperature,
        top_k_pool=top_k,
        top_p_pool=top_p,
        min_p_pool=min_p,
        sampling_eps=EPS,
        top_k_disabled=TOP_K_DISABLED,
    )
    counts = torch.zeros(POOL, VOCAB, dtype=torch.int32, device=device)

    def run(bs, predict, index, length, exact, slots):
        merge_exact_verify(
            predict=predict,
            accept_index=index,
            accept_length=length,
            exact_predict=exact[0],
            exact_index=exact[1],
            exact_length=exact[2],
            slots=slots,
            **kwargs,
        )
        accumulate_accepted_counts(counts, slots, predict, index)

    bs = 24
    slots = torch.arange(bs, dtype=torch.int32, device=device)
    predict, index, length = _chains(bs, width, device, generator)
    exact = _chains(bs, width, device, generator)
    run(bs, predict, index, length, exact, slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(bs, predict, index, length, exact, slots)
    before = counts.clone()
    fresh = _chains(bs, width, device, generator)
    predict.copy_(fresh[0])
    index.copy_(fresh[1])
    length.copy_(fresh[2])
    graph.replay()
    assert (counts != before).any()

    with assert_no_triton_compile(
        verify_module._merge_exact_verify_kernel,
        verify_module._accepted_counts_kernel,
    ):
        for rows in (1, 2, 7, 33, 96):
            slots = torch.arange(rows, dtype=torch.int32, device=device)
            p, i, n = _chains(rows, width, device, generator)
            e = _chains(rows, width, device, generator)
            run(rows, p, i, n, e, slots)

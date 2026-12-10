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
import sys
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.layers.attention import decode_head_exchange as exchange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")


@pytest.mark.parametrize(
    "rows, heads, size, minimum, expected",
    [
        (1800, 16, 4, 0, False),  # off
        (1800, 16, 4, 1024, True),
        (1023, 16, 4, 1024, False),  # below the threshold
        (1024, 16, 4, 1024, True),
        (1026, 16, 4, 1024, False),  # rows do not split evenly
        (1800, 64, 1, 1024, False),  # no group
        (1800, 8, 8, 1024, True),
        (1800, 16, 8, 1024, False),  # the group's heads must fill the kernel
        (1800, 32, 4, 1024, False),
    ],
)
def test_threshold_and_layout_gate(rows, heads, size, minimum, expected):
    assert (
        exchange.should_exchange_decode_heads(
            num_rows=rows, local_heads=heads, group_size=size, min_rows=minimum
        )
        is expected
    )


def test_rank_rows_cover_every_row_once():
    covered = []
    for rank in range(4):
        rows = exchange.rank_rows(12, 4, rank)
        covered.extend(range(12)[rows])
    assert covered == list(range(12))


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_rows_heads_and_sink_follow_the_exchange(monkeypatch, rank):
    """Every rank attends its rows with all heads in rank order, then gets its heads back."""
    group = (4, 5, 6, 7)
    world, heads, dim, tokens = 4, 16, 8, 12
    rows = exchange.rank_rows(tokens, world, rank)
    full_q = torch.randn(tokens, world * heads, dim)
    q = torch.zeros(tokens, 64, dim)  # kernel padding after the live heads
    q[:, :heads] = full_q[:, rank * heads : (rank + 1) * heads]
    full_sink = torch.randn(world * heads)
    swa_slots = torch.arange(tokens * 3).reshape(tokens, 3)
    swa_lens = torch.arange(tokens)
    sentinel = object()
    calls = {}

    def transpose(value, actual_group, splits, backend):
        assert actual_group == group and splits == [tokens // world] * world
        torch.testing.assert_close(
            value, full_q[:, rank * heads : (rank + 1) * heads].flatten(1)
        )
        return full_q[rows].flatten(1)

    def attention(
        query,
        swa_cache,
        slots,
        lens,
        gc,
        gs,
        gl,
        sink,
        scale,
        out,
        chunk,
        schedule,
        pk,
        pi,
        *,
        lse
    ):
        calls["schedule"] = schedule
        assert query.shape == (tokens // world, 64, dim)
        torch.testing.assert_close(query, full_q[rows])
        torch.testing.assert_close(sink, full_sink)
        assert (gc, gs, gl, out, pk, pi, lse) == (None,) * 7
        torch.testing.assert_close(slots, swa_slots[rows])
        torch.testing.assert_close(lens, swa_lens[rows])
        return query * sink[None, :, None]

    def scatter(value, actual_group, splits, backend):
        assert actual_group == group and splits == [tokens // world] * world
        expected = full_q * full_sink[None, :, None]
        torch.testing.assert_close(value, expected[rows])
        return expected[:, rank * heads : (rank + 1) * heads].contiguous()

    monkeypatch.setattr(exchange, "all_to_all_transpose", transpose)
    monkeypatch.setattr(exchange, "all_to_all_head_scatter", scatter)
    monkeypatch.setattr(exchange.dsv41, "selected_attention", attention)
    actual = exchange.selected_decode_with_head_exchange(
        q,
        None,
        swa_slots[rows],
        swa_lens[rows],
        None,
        None,
        None,
        full_sink,
        sentinel,
        softmax_scale=0.1,
        group=group,
        heads=heads,
    )
    assert calls["schedule"] is sentinel
    expected = full_q * full_sink[None, :, None]
    torch.testing.assert_close(actual, expected[:, rank * heads : (rank + 1) * heads])


def test_sink_gather_takes_only_live_heads(monkeypatch):
    group = (0, 1, 2, 3)
    padded = torch.cat([torch.arange(16.0), torch.full((48,), -torch.inf)])

    def gather(value, actual_group, dim, backend):
        assert actual_group == group and dim == 0 and backend is None
        torch.testing.assert_close(value, torch.arange(16.0))
        return torch.zeros(64)

    monkeypatch.setattr(exchange, "all_gather", gather)
    assert exchange.gather_decode_sink(padded, group, 16).shape == (64,)

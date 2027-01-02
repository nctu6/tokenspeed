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
"""One-CTA MoE route plan (``moe_route_plan``) against the three-launch sequence it replaces.

``moe_align_block_size`` + ``prepare_rows`` sort the routes by expert with an
atomic arrival order, so the order of routes inside an expert is not fixed. The
checks are therefore on what the GEMM relies on: the padded total, the group of
every block, a permutation of the routes that keeps each one in its expert's
block, and the route -> row map being its inverse.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().arch_version.major == 9),
    reason="the route plan serves the Hopper DeepGEMM FP8 x FP4 MoE",
)

from tokenspeed_kernel.ops.moe._deep_gemm.fp4_w4a8 import prepare_rows  # noqa: E402
from tokenspeed_kernel.thirdparty.cuda.marlin_moe import (  # noqa: E402
    moe_align_block_size,
)
from tokenspeed_kernel.thirdparty.cuda.moe import moe_route_plan  # noqa: E402

EXPERTS = 384
TOP_K = 6


def _routes(tokens: int, seed: int, masked: bool = False) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    # A skewed draw: a few hot experts plus a long tail, as real routing has.
    weights = torch.rand(EXPERTS, generator=g, device="cuda") ** 6
    ids = torch.multinomial(
        weights.expand(tokens, -1).contiguous(), TOP_K, generator=g
    ).to(torch.int32)
    if masked:
        ids[torch.rand(ids.shape, generator=g, device="cuda") < 0.1] = -1
    return ids


def _check(ids: torch.Tensor, block_m: int) -> None:
    num_routes = ids.numel()
    sorted_ids, total, layout, route_row, rows = moe_route_plan(ids, EXPERTS, block_m)
    old_sorted, old_experts, old_total = moe_align_block_size(ids, block_m, EXPERTS)
    old_rows = -(-old_sorted.numel() // block_m) * block_m
    old_layout, _ = prepare_rows(
        old_sorted, old_experts, old_total, num_routes, block_m, old_rows
    )
    assert rows == old_rows
    total_value = int(total)
    assert total_value == int(old_total)

    starts = torch.arange(0, total_value, block_m, device="cuda")
    torch.testing.assert_close(layout[starts], old_layout[starts], rtol=0, atol=0)
    assert bool((layout[torch.arange(total_value, rows, block_m)] == -1).all())

    flat = ids.flatten().long()
    live = sorted_ids[:total_value].long()
    routed = live < num_routes
    # Every route appears once, in a block of its own expert.
    assert sorted(live[routed].tolist()) == list(range(num_routes))
    row_group = layout[(torch.arange(total_value, device="cuda") // block_m) * block_m]
    assert torch.equal(row_group[routed].long(), flat[live[routed]])
    # Rows of padding hold the sentinel; the map is the inverse of the sort.
    assert int(routed.sum()) == num_routes
    row_of = route_row[:num_routes].long()
    assert torch.equal(live[row_of], torch.arange(num_routes, device="cuda"))


@pytest.mark.parametrize("tokens", [1, 2, 6, 7, 48, 96, 168, 682])
@pytest.mark.parametrize("block_m", [16, 32, 64])
def test_route_plan_matches_the_three_launch_sequence(tokens, block_m):
    _check(_routes(tokens, seed=tokens), block_m)


def test_masked_routes_take_rows_of_the_invalid_group():
    ids = _routes(48, seed=3, masked=True)
    assert bool((ids == -1).any())
    _check(ids, 16)


def test_one_expert_takes_every_route():
    ids = torch.full((40, TOP_K), 17, dtype=torch.int32, device="cuda")
    ids += torch.arange(TOP_K, dtype=torch.int32, device="cuda")
    _check(ids, 16)


def test_graph_replay_follows_new_routing():
    ids = _routes(24, seed=5)
    graph_ids = ids.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = moe_route_plan(graph_ids, EXPERTS, 16)
    for seed in (6, 7, 8):
        graph_ids.copy_(_routes(24, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        sorted_ids, total, layout, route_row, _ = outputs
        live = sorted_ids[: int(total)].long()
        routed = live < ids.numel()
        assert sorted(live[routed].tolist()) == list(range(ids.numel()))
        assert torch.equal(
            live[route_row[: ids.numel()].long()],
            torch.arange(ids.numel(), device="cuda"),
        )


def test_out_of_range_expert_id_traps_with_a_message():
    # A stray id must fail explicitly, not index shared memory past its counters. The
    # child's CUDA context dies with the trap.
    code = (
        "import torch\n"
        "from tokenspeed_kernel.thirdparty.cuda.moe import moe_route_plan\n"
        "ids = torch.zeros(6, 6, dtype=torch.int32, device='cuda')\n"
        f"ids[2, 3] = {EXPERTS}\n"
        f"moe_route_plan(ids, {EXPERTS}, 16)\n"
        "torch.cuda.synchronize()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert done.returncode != 0
    assert "moe_route_plan: route 15 has expert id 384 outside [-1, 384)" in (
        done.stdout + done.stderr
    )

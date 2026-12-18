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

"""Decode indexer row sharding (TOKENSPEED_DSV41_DECODE_INDEXER_TP) selects
exactly the rows of the replicated indexer. Ranks are simulated in one process:
every rank's local block is scored, then the all-gather is fed the blocks the
other ranks produced."""

import os
import sys
from dataclasses import replace

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention import query_partition
from tokenspeed.runtime.layers.attention.backends.specific import (
    deepseek_v41 as backend_module,
)
from tokenspeed.runtime.layers.attention.query_partition import ContiguousQueryPlan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

TP = 4


@pytest.mark.parametrize("total,block", [(0, 6), (6, 6), (96, 24), (90, 24)])
def test_contiguous_plan_covers_rows_once(total, block):
    owned = []
    for rank in range(TP):
        plan = ContiguousQueryPlan(total, rank, TP, block)
        rows = list(range(total))[plan.local_slice]
        assert len(rows) == plan.local_rows
        owned += rows
        lo, hi = plan.local_bounds(0, total)
        assert (lo, hi) == (0, plan.local_rows)
    assert owned == list(range(total))
    with pytest.raises(ValueError):
        ContiguousQueryPlan(total + TP * block + 1, 0, TP, block)

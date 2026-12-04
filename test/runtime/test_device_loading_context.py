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

"""Post-load staging keeps host-resident (UVA) tables on the host."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from tokenspeed.runtime.layers.ple_lookup import materialize_ngram_table_on_host
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.loader import device_loading_context

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="staging targets a CUDA device"
)


def test_host_resident_table_stays_on_host_while_others_are_staged():
    with torch.device("meta"):
        embedding = VocabParallelEmbedding(64, 8, params_dtype=torch.bfloat16)
    materialize_ngram_table_on_host(embedding)
    table = embedding.weight
    table.data.fill_(1.5)
    embedding.bias = nn.Parameter(torch.full((8,), 2.0), requires_grad=False)
    device = torch.device("cuda", torch.cuda.current_device())

    with device_loading_context(embedding, device):
        assert embedding.weight is table
        assert embedding.weight.device.type == "cpu"
        assert embedding.weight.is_pinned()
        assert embedding.bias.device == device

    assert embedding.weight is table and embedding.weight.is_pinned()
    assert torch.all(embedding.weight == 1.5)
    assert embedding.bias.device.type == "cpu"
    assert torch.all(embedding.bias == 2.0)

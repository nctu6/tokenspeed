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

"""Packed verify on the triton backend emits what the native window emits.

A packed verify computes only each request's first rows of its window. Every
packed row draws with its native row's (seed, position) key, so the packed
verify emits the native verify's tokens, cut at the rows each request
computed.
"""

from __future__ import annotations

import pytest
import torch

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

VOCAB = 512
POOL = 8
BS = 3
WIDTH = 4
# Rows each request computes, and their native rows.
QUERY_START_LOC = [0, 4, 6, 7]
COMPUTED_ROWS = [0, 1, 2, 3, 4, 5, 8]


def _backend(greedy: bool):
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend

    backend = TritonSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=BS,
            max_draft_tokens_per_req=WIDTH,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
        )
    )
    params = []
    for i in range(BS):
        sp = (
            SamplingParams(temperature=0.0, top_k=-1, top_p=1.0)
            if greedy
            else SamplingParams(temperature=0.8, top_k=40, top_p=0.95)
        )
        sp.resolve_seed(f"packed_{i}")
        sp.normalize(None)
        params.append(sp)
    backend.prepare_step(
        admission_ids=list(range(1, BS + 1)),
        request_pool_indices=list(range(BS)),
        sampling_params_list=params,
        num_tokens_per_req=WIDTH,
    )
    return backend


def _apply_bitmask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    """Bit ``j`` of word ``w`` allows token ``32 * w + j``."""
    bits = (vocab_mask[:, :, None] >> torch.arange(32, device=vocab_mask.device)) & 1
    allowed = bits.flatten(1)[:, : logits.shape[1]].bool()
    logits.masked_fill_(~allowed, float("-inf"))


def _verify(greedy, logits, candidates, *, packed: bool, vocab_mask=None):
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(BS, dtype=torch.int64, device="cuda"),
        valid_cache_lengths=torch.arange(
            100, 100 + POOL + 1, dtype=torch.int32, device="cuda"
        ),
        vocab_size=VOCAB,
        device="cuda",
        vocab_mask=vocab_mask,
        apply_vocab_mask=None if vocab_mask is None else _apply_bitmask,
    )
    query_start_loc = None
    if packed:
        logits = logits[torch.tensor(COMPUTED_ROWS, device="cuda")]
        query_start_loc = torch.tensor(
            QUERY_START_LOC, dtype=torch.int32, device="cuda"
        )
    predict, lengths = _backend(greedy).verify(
        LogitsProcessorOutput(next_token_logits=logits.clone()),
        info,
        candidates,
        tree=None,
        query_start_loc=query_start_loc,
    )
    return predict.view(BS, WIDTH).clone(), lengths.clone()


def _window():
    """Peaked rows whose peaks the drafts follow, and one flat row."""
    torch.manual_seed(7)
    logits = torch.randn(BS * WIDTH, VOCAB, device="cuda")
    peaks = torch.randint(0, VOCAB, (BS, WIDTH), device="cuda")
    logits[torch.arange(BS * WIDTH, device="cuda"), peaks.flatten()] += 30.0
    candidates = torch.zeros((BS, WIDTH), dtype=torch.int32, device="cuda")
    candidates[:, 1:] = peaks[:, :-1].to(torch.int32)
    # Request 0's third row is flat and rules out the draft after it.
    logits[2] = torch.randn(VOCAB, device="cuda")
    logits[2, candidates[0, 3]] = -30.0
    return logits, candidates


@requires_cuda
@pytest.mark.parametrize("greedy", [True, False], ids=["greedy", "stochastic"])
def test_packed_verify_emits_the_native_tokens_up_to_the_computed_rows(greedy):
    logits, candidates = _window()
    native, native_lengths = _verify(greedy, logits, candidates, packed=False)
    packed, packed_lengths = _verify(greedy, logits, candidates, packed=True)
    # Request 0 rejects at its flat row; the others accept every draft.
    assert native_lengths.tolist() == [3, WIDTH, WIDTH]
    assert packed_lengths.tolist() == [3, 2, 1]
    for request, length in enumerate(packed_lengths.tolist()):
        assert torch.equal(packed[request, :length], native[request, :length])


@requires_cuda
def test_packed_verify_masks_each_row_with_its_window_position():
    logits, candidates = _window()
    words = (VOCAB + 31) // 32
    mask = torch.full((BS * WIDTH, words), -1, dtype=torch.int32, device="cuda")
    # Request 0's second row may not emit the draft that follows it.
    banned = int(candidates[0, 2])
    # Bit 31 wraps to the int32 sign bit.
    bit = torch.tensor(1 << (banned % 32), dtype=torch.int64).to(torch.int32)
    mask[1, banned // 32] &= ~bit.to("cuda")
    native, native_lengths = _verify(
        False, logits, candidates, packed=False, vocab_mask=mask.clone()
    )
    packed, packed_lengths = _verify(
        False, logits, candidates, packed=True, vocab_mask=mask.clone()
    )
    assert native_lengths.tolist() == [2, WIDTH, WIDTH]
    assert packed_lengths.tolist() == [2, 2, 1]
    assert int(packed[0, 1]) != banned
    for request, length in enumerate(packed_lengths.tolist()):
        assert torch.equal(packed[request, :length], native[request, :length])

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

"""Capacity prefill of the paged MHA backend: full attention inside a graph.

A captured prefill shape keeps its extend metadata at fixed addresses, every
request slot of the shape, an unused one with no rows. Through the real
backend, layer and kernels: attention over that storage equals the live
extend on the real rows and leaves the padding rows zero, and a CUDA graph
recorded over it replays any batch that fits the shape."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

KV_HEADS, Q_HEADS, HEAD_DIM, PAGE_SIZE = 2, 8, 64, 64
MAX_BS, CONTEXT = 4, 1 << 12
# The captured shape: total query rows and request slots.
TOKENS, SLOTS = 128, 4


@pytest.fixture(scope="module", autouse=True)
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("the paged MHA kernels need a GPU")


class _Cache:
    """KV storage only, already holding every row the prologue would write;
    the backend and the kernels stay real."""

    def __init__(self, generator: torch.Generator):
        pages = MAX_BS * CONTEXT // PAGE_SIZE
        self.key, self.value = (
            torch.randn(
                pages * PAGE_SIZE,
                KV_HEADS,
                HEAD_DIM,
                generator=generator,
                device="cuda",
            ).bfloat16()
            for _ in range(2)
        )

    def get_key_buffer(self, layer_id):
        return self.key

    def get_value_buffer(self, layer_id):
        return self.value


def _backend(is_draft: bool = False):
    from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=CONTEXT,
        max_bs=MAX_BS,
        max_resident_requests=MAX_BS,
        speculative_num_draft_tokens=1,
        is_draft=is_draft,
        draft_block_decode=False,
        components=(spec,),
    )
    backend = MHAAttnBackend(config, spec, kernel_page_size=PAGE_SIZE)
    backend.init_cuda_graph_state(MAX_BS)
    return backend


def _layer():
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    return PagedAttention(
        Q_HEADS,
        HEAD_DIM,
        HEAD_DIM**-0.5,
        KV_HEADS,
        0,
        sliding_window_size=-1,
        rotary_emb=None,
        qk_norm=None,
    )


class _Batch:
    """An extend batch: per request a cached prefix and new rows."""

    def __init__(self, prefixes, extends, page_table, generator):
        self.prefixes = torch.tensor(prefixes, dtype=torch.int32)
        self.extends = torch.tensor(extends, dtype=torch.int32)
        self.bs = len(prefixes)
        self.rows = int(self.extends.sum())
        self.page_table = page_table
        self.q, self.k, self.v = (
            torch.randn(
                self.rows, heads * HEAD_DIM, generator=generator, device="cuda"
            ).bfloat16()
            for heads in (Q_HEADS, KV_HEADS, KV_HEADS)
        )

    def init(self, backend):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        backend.init_forward_metadata(
            self.bs,
            self.bs,
            (self.prefixes + self.extends).cuda(),
            self.page_table[: self.bs],
            ForwardMode.EXTEND,
            extend_seq_lens=self.extends.cuda(),
            extend_seq_lens_cpu=self.extends,
            extend_prefix_lens=self.prefixes.cuda(),
            extend_prefix_lens_cpu=self.prefixes,
            extend_with_prefix=True,
            query_shard=None,
            page_table_cpu=None,
        )


def _setup(seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages = CONTEXT // PAGE_SIZE
    page_table = (
        torch.randperm(MAX_BS * pages, generator=generator, device="cuda")
        .to(torch.int32)
        .view(MAX_BS, pages)
    )
    return generator, _Cache(generator), page_table


def _padded(t: torch.Tensor, rows: int) -> torch.Tensor:
    out = t.new_zeros((rows, *t.shape[1:]))
    out[: t.shape[0]] = t
    return out


def test_capacity_extend_equals_live_extend_and_zeroes_padding():
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    generator, cache, page_table = _setup(5)
    layer = _layer()
    batch = _Batch([70, 2 * PAGE_SIZE + 9], [33, 20], page_table, generator)
    backend = _backend()
    batch.init(backend)
    live = backend.forward_extend(
        batch.q, batch.k, batch.v, layer, None, cache, batch.bs
    )
    assert backend.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=True
    )
    assert backend.prefill_metadata_is_capture_ready
    capacity = backend.forward_extend(
        _padded(batch.q, TOKENS),
        _padded(batch.k, TOKENS),
        _padded(batch.v, TOKENS),
        layer,
        None,
        cache,
        batch.bs,
    )
    assert tuple(capacity.shape) == (TOKENS, Q_HEADS * HEAD_DIM)
    torch.testing.assert_close(capacity[: batch.rows], live, atol=0, rtol=0)
    assert not capacity[batch.rows :].any()


def test_a_captured_shape_replays_another_batch_that_fits():
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    generator, cache, page_table = _setup(7)
    layer = _layer()
    backend = _backend()
    captured = _Batch([64, 10, 300, 1], [40, 20, 30, 38], page_table, generator)
    captured.init(backend)
    assert backend.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=True
    )
    q, k, v = (_padded(t, TOKENS) for t in (captured.q, captured.k, captured.v))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend.forward_extend(q, k, v, layer, None, cache, SLOTS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = backend.forward_extend(q, k, v, layer, None, cache, SLOTS)

    # Fewer requests, other prefixes and lengths: refresh in place, replay.
    batch = _Batch([5, 2 * PAGE_SIZE + 1], [61, 17], page_table, generator)
    reference = _backend()
    batch.init(reference)
    live = reference.forward_extend(
        batch.q, batch.k, batch.v, layer, None, cache, batch.bs
    )
    batch.init(backend)
    assert backend.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=False
    )
    for static, rows in zip((q, k, v), (batch.q, batch.k, batch.v)):
        static.zero_()
        static[: batch.rows] = rows
    graph.replay()
    torch.testing.assert_close(out[: batch.rows], live, atol=0, rtol=0)
    assert not out[batch.rows :].any()


def test_only_captured_target_extend_shapes_run_inline():
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    generator, _, page_table = _setup(9)
    layer = _layer()
    backend = _backend()
    assert backend.admits_prefill_graph(TOKENS, SLOTS, ForwardMode.EXTEND)
    assert not backend.admits_prefill_graph(TOKENS, SLOTS, ForwardMode.MIXED)
    assert not _backend(is_draft=True).admits_prefill_graph(
        TOKENS, SLOTS, ForwardMode.EXTEND
    )
    batch = _Batch([3, 9], [10, 11], page_table, generator)
    batch.init(backend)
    # An uncaptured shape keeps the live metadata, so its layers keep their breaks.
    assert backend.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=False
    )
    assert not backend.prefill_metadata_is_capture_ready
    assert not backend.runs_attention_inline(layer, sinks=False)
    assert backend.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=True
    )
    assert backend.runs_attention_inline(layer, sinks=False)
    # The next forward's live metadata replaces it.
    batch.init(backend)
    assert not backend.runs_attention_inline(layer, sinks=False)
    # A batch wider than the shape cannot use it.
    wide = _Batch([1] * 4, [40] * 4, page_table, generator)
    wide.init(backend)
    with pytest.raises(ValueError, match="exceeds"):
        backend.prepare_prefill_metadata(64, SLOTS, ForwardMode.EXTEND, capture=True)


def _routed(backend):
    """The production router over one full-history group served by ``backend``."""
    from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
        CacheGroupGeometry,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )

    geometry = CacheGroupGeometry(
        granularities={"full": PAGE_SIZE},
        attn_kinds={"full": "full_history"},
        full_history_group_id="full",
        row_geometry={"full": (PAGE_SIZE, 1)},
        windows={"full": None},
    )
    router = CacheGroupRouter(
        None,
        is_draft=False,
        spec_num_tokens=1,
        device="cuda",
        consumed_group_ids=None,
    )
    router.bind(geometry, {"full": backend})
    router.init_cuda_graph_state(MAX_BS)
    return router


def _init_routed(router, batch):
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    tables = batch.page_table[: batch.bs]
    router.init_forward_metadata(
        batch.bs,
        batch.bs,
        torch.arange(batch.bs, dtype=torch.int32, device="cuda"),
        (batch.prefixes + batch.extends).cuda(),
        ForwardMode.EXTEND,
        block_tables={"full": tables},
        extend_seq_lens=batch.extends.cuda(),
        extend_seq_lens_cpu=batch.extends,
        extend_prefix_lens=batch.prefixes.cuda(),
        extend_prefix_lens_cpu=batch.prefixes,
        extend_replay_lens_cpu=torch.zeros(batch.bs, dtype=torch.int32),
        extend_prompt_lens_cpu=batch.prefixes + batch.extends,
        extend_with_prefix=True,
        query_shard=None,
        block_tables_cpu={"full": tables.cpu()},
    )


@pytest.mark.parametrize("captured", [False, True], ids=["live", "capacity"])
def test_a_captured_shape_records_attention_without_a_break(captured):
    """Through the router a prefill graph records: an eager break per layer
    over live metadata, one graph segment over a captured shape's storage."""
    from tokenspeed.runtime.execution.breakable_cuda_graph import BreakableCapture
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    generator, cache, page_table = _setup(13)
    layer = _layer()
    layer.bind_cache_group("full")
    router = _routed(_backend())
    batch = _Batch([7, 70], [30, 26], page_table, generator)
    _init_routed(router, batch)
    assert router.admits_prefill_graph(TOKENS, SLOTS, ForwardMode.EXTEND)
    assert router.prepare_prefill_metadata(
        TOKENS, SLOTS, ForwardMode.EXTEND, capture=captured
    )
    assert router.prefill_metadata_is_capture_ready is captured
    q, k, v = (_padded(t, TOKENS) for t in (batch.q, batch.k, batch.v))
    cap = BreakableCapture()
    with cap:
        router.forward(
            q, k, v, layer, cache, ForwardMode.EXTEND, batch.bs, save_kv_cache=False
        )
    assert cap.num_segments == (1 if captured else 3)

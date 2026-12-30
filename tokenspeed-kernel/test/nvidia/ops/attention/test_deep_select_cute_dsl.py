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

"""The CuTe DSL DeepSelect-style selector against torch.topk.

Hopper runs the full-size profile; workstation Blackwell (SM120) runs the
compact profile that fits its 99 KiB of shared memory. Both must select the
same entries, so the correctness tests below run unchanged on either.
"""

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not (
        current_platform().is_hopper
        or (
            current_platform().is_nvidia and current_platform().arch_version.major == 12
        )
    ),
    reason="requires an NVIDIA Hopper or SM120 GPU",
)

deep_select = pytest.importorskip(
    "tokenspeed_kernel.ops.attention.dsa._cute_dsl.deep_select"
)


def _scores(rows, width, distribution, generator):
    device = torch.device("cuda")
    if distribution == "randn":
        values = torch.randn((rows, width), device=device, generator=generator)
    elif distribution == "ties":
        values = torch.randint(0, 8, (rows, width), device=device, generator=generator)
        values = values.float()
    elif distribution == "ascending":
        values = torch.arange(width, device=device).float().repeat(rows, 1)
    elif distribution == "descending":
        values = -torch.arange(width, device=device).float().repeat(rows, 1)
    elif distribution == "masked":
        values = torch.randn((rows, width), device=device, generator=generator)
        values[:, ::3] = -torch.inf
    else:
        raise ValueError(distribution)
    # Rows are padded to the load granularity with NaN, which must never leak.
    padded = -(-width // deep_select.SCORE_ALIGNMENT) * deep_select.SCORE_ALIGNMENT
    storage = torch.full((rows, padded), torch.nan, device=device)
    storage[:, :width] = values
    return storage[:, :width]


def _check_row(scores, end, topk, indices, values):
    if end <= topk:
        assert indices.tolist() == list(range(end)) + [-1] * (topk - end)
        torch.testing.assert_close(values[:end], scores[:end], atol=0, rtol=0)
        assert (values[end:] == -torch.inf).all()
        return
    assert indices.min() >= 0 and indices.max() < end
    assert indices.unique().numel() == topk
    torch.testing.assert_close(values, scores[indices.long()], atol=0, rtol=0)
    reference = torch.topk(scores[:end], topk).values
    chosen = values.sort(descending=True).values
    torch.testing.assert_close(chosen, reference, atol=0, rtol=0, equal_nan=True)


def _require_cluster(cluster_size, topk):
    if cluster_size not in deep_select.cluster_sizes_for(
        deep_select.capacity_for(topk)
    ):
        pytest.skip("cluster does not fit the candidate buffer for this topk")


def _select(scores, ends, topk, cluster_size, **kwargs):
    return deep_select.deepselect_topk(
        scores,
        ends,
        topk,
        capacity=deep_select.capacity_for(topk),
        cluster_size=cluster_size,
        **kwargs,
    )


@pytest.mark.parametrize("cluster_size", [1, 2, 4, 8])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize(
    "width", [1000, 4096, 8192, 8193, 12000, 40000, 65536, 131072 + 777]
)
@pytest.mark.parametrize(
    "distribution", ["randn", "ties", "ascending", "descending", "masked"]
)
def test_selects_the_top_values(width, topk, cluster_size, distribution):
    _require_cluster(cluster_size, topk)
    generator = torch.Generator(device="cuda").manual_seed(width * 7 + topk)
    rows = 3
    scores = _scores(rows, width, distribution, generator)
    ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(scores, ends, topk, cluster_size)
    torch.cuda.synchronize()
    for row in range(rows):
        _check_row(scores[row], width, topk, indices[row], values[row])


@pytest.mark.parametrize("cluster_size", [1, 2, 4, 8])
def test_ragged_ends_and_shortcut_rows(cluster_size):
    _require_cluster(cluster_size, 512)
    generator = torch.Generator(device="cuda").manual_seed(11)
    width = 131072
    scores = _scores(6, width, "randn", generator)
    # Below topk, exactly topk, one above, one init window, tail-only splits,
    # and the full row.
    ends = torch.tensor(
        [100, 512, 513, 8192, 8193, width], dtype=torch.int32, device="cuda"
    )
    indices, values = _select(scores, ends, 512, cluster_size)
    torch.cuda.synchronize()
    for row in range(6):
        _check_row(scores[row], int(ends[row]), 512, indices[row], values[row])


@pytest.mark.parametrize("cluster_size", [1, 4])
def test_nan_entries_are_never_selected(cluster_size):
    width = 65536
    scores = _scores(2, width, "randn", torch.Generator(device="cuda").manual_seed(3))
    # Row 0 spreads NaN over the scanned segments (5, 15000) and the init
    # window's tail, where a positive quiet NaN would sort above +inf if its
    # key were not sanitized.
    nan_positions = (5, 15000, width - 1, width - 4096)
    for position in nan_positions:
        scores[0, position] = torch.nan
    # Row 1 holds nothing but NaN, so every slot must be a placeholder.
    scores[1] = torch.nan
    ends = torch.full((2,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(scores, ends, 512, cluster_size)
    torch.cuda.synchronize()
    picked = indices[0]
    assert not any(position in picked.tolist() for position in nan_positions)
    valid = picked[picked >= 0]
    assert not torch.isnan(scores[0, valid.long()]).any()
    assert not torch.isnan(values[0]).any()
    assert (values[0][picked < 0] == -torch.inf).all()
    assert (indices[1] == -1).all()
    assert (values[1] == -torch.inf).all()


def test_shortcut_rows_replace_nan_with_placeholders():
    scores = _scores(1, 4096, "randn", torch.Generator(device="cuda").manual_seed(7))
    scores[0, 7] = torch.nan
    ends = torch.tensor([100], dtype=torch.int32, device="cuda")
    indices, values = _select(scores, ends, 512, 1)
    torch.cuda.synchronize()
    expected = list(range(100))
    expected[7] = -1
    assert indices[0].tolist() == expected + [-1] * 412
    assert values[0, 7] == -torch.inf
    assert (values[0, 100:] == -torch.inf).all()
    kept = [i for i in range(100) if i != 7]
    torch.testing.assert_close(values[0, kept], scores[0, kept], atol=0, rtol=0)


@pytest.mark.parametrize("cluster_size", [1, 2])
def test_index_base_offsets_every_selected_column(cluster_size):
    # A row reports `index_base[row] + column`; the -1 placeholders of short and
    # NaN slots stay -1. Both the shortcut (end <= topk) and the selecting path.
    _require_cluster(cluster_size, 512)
    generator = torch.Generator(device="cuda").manual_seed(21)
    width = 20000
    scores = _scores(5, width, "randn", generator)
    scores[1, 3] = torch.nan
    ends = torch.tensor([width, 300, 512, 513, 0], dtype=torch.int32, device="cuda")
    bases = torch.tensor([0, 17, 5000, 123456, 9], dtype=torch.int32, device="cuda")
    plain, plain_values = _select(scores, ends, 512, cluster_size)
    shifted, shifted_values = _select(scores, ends, 512, cluster_size, index_base=bases)
    expected = torch.where(plain >= 0, plain + bases[:, None], plain)
    assert torch.equal(shifted, expected)
    assert torch.equal(shifted_values, plain_values)


def test_default_index_base_survives_the_graph_that_first_needed_it():
    # The zero offsets of a call without `index_base` are cached per device. A
    # first call inside a capture must not cache a buffer from the graph's pool:
    # once that graph is freed the next call would read freed memory.
    deep_select.warmup((512,), torch.device("cuda"))
    deep_select._ZERO_BASES.clear()
    generator = torch.Generator(device="cuda").manual_seed(31)
    scores = _scores(4, 9000, "randn", generator)
    ends = torch.full((4,), 9000, dtype=torch.int32, device="cuda")
    indices = torch.empty((4, 512), dtype=torch.int32, device="cuda")
    values = torch.empty((4, 512), dtype=torch.float32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        _select(scores, ends, 512, 1, indices=indices, values=values)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    for row in range(4):
        _check_row(scores[row], 9000, 512, indices[row], values[row])
    del graph
    torch.cuda.empty_cache()
    other_indices, other_values = _select(scores, ends, 512, 1)
    torch.cuda.synchronize()
    for row in range(4):
        _check_row(scores[row], 9000, 512, other_indices[row], other_values[row])


def test_warmup_serves_an_index_less_device():
    deep_select.warmup((512,), torch.device("cuda"))
    misses_after_warmup = deep_select.compiled_selector.cache_info().misses
    scores = _scores(1, 8192, "randn", torch.Generator(device="cuda").manual_seed(9))
    ends = torch.full((1,), 8192, dtype=torch.int32, device="cuda")
    _select(scores, ends, 512, 1)
    assert deep_select.compiled_selector.cache_info().misses == misses_after_warmup


def test_new_shapes_reuse_the_compiled_selector():
    # Rows, width and top-k are runtime arguments: only the survivor capacity
    # and the cluster size select a binary.
    deep_select.warmup((512,), torch.device("cuda"))
    misses = deep_select.compiled_selector.cache_info().misses
    for rows, width, topk in [(1, 5000, 100), (3, 70000, 512), (7, 9001, 300)]:
        scores = _scores(
            rows, width, "randn", torch.Generator(device="cuda").manual_seed(width)
        )
        ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        cluster = deep_select.choose_cluster_size(rows, width, 512, 188)
        indices, values = _select_capacity(scores, ends, topk, 512, cluster)
        torch.cuda.synchronize()
        for row in range(rows):
            _check_row(scores[row], width, topk, indices[row], values[row])
    assert deep_select.compiled_selector.cache_info().misses == misses


def _select_capacity(scores, ends, topk, capacity, cluster_size):
    return deep_select.deepselect_topk(
        scores, ends, topk, capacity=capacity, cluster_size=cluster_size
    )


def test_replays_inside_a_cuda_graph():
    generator = torch.Generator(device="cuda").manual_seed(5)
    scores = _scores(4, 65536, "randn", generator)
    ends = torch.tensor([65536, 30000, 700, 65536], dtype=torch.int32, device="cuda")
    out = torch.empty((4, 512), dtype=torch.int32, device="cuda")
    values = torch.empty((4, 512), dtype=torch.float32, device="cuda")
    deep_select.warmup((512,), scores.device)
    stream = torch.cuda.Stream()
    cluster = max(deep_select.cluster_sizes_for(512))
    with torch.cuda.stream(stream):
        _select(scores, ends, 512, cluster, indices=out, values=values)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _select(scores, ends, 512, cluster, indices=out, values=values)
    for _ in range(2):
        out.fill_(-7)
        scores.copy_(_scores(4, 65536, "randn", generator))
        graph.replay()
        torch.cuda.synchronize()
        for row in range(4):
            _check_row(scores[row], int(ends[row]), 512, out[row], values[row])


@pytest.mark.skipif(
    not current_platform().is_hopper, reason="residency limits of the full profile"
)
def test_cluster_choice_keeps_every_cluster_resident():
    choose = deep_select.choose_cluster_size
    assert choose(1, 8192, 512, 78) == 1
    assert choose(1, 131072, 512, 78) == 8
    assert choose(6, 131072, 512, 78) == 8
    assert choose(7, 131072, 512, 78) == 4
    assert choose(12, 131072, 512, 78) == 4
    assert choose(13, 131072, 512, 78) == 2
    assert choose(32, 131072, 512, 78) == 2
    assert choose(33, 131072, 512, 78) == 1
    # 2048 survivors per CTA only leave room to gather three peers.
    assert choose(1, 131072, 2048, 78) == 4


@pytest.mark.skipif(
    current_platform().is_hopper, reason="residency limits of the compact profile"
)
def test_compact_cluster_choice_keeps_every_cluster_resident():
    # RTX PRO 6000: 188 SMs, one CTA per SM. Below 32768 entries a split costs
    # more than it saves; 4-CTA clusters stay in one wave up to 40 rows (160 of
    # the 188 SMs) and 2-CTA clusters up to 89 rows (178), then rows run alone.
    choose = deep_select.choose_cluster_size
    assert choose(1, 16384, 512, 188) == 1
    assert choose(1, 131072, 512, 188) == 4
    assert choose(39, 131072, 512, 188) == 4
    assert choose(40, 131072, 512, 188) == 2
    assert choose(89, 131072, 512, 188) == 2
    assert choose(90, 131072, 512, 188) == 1
    # 2048 survivors per CTA only leave room to gather one peer.
    assert deep_select.cluster_sizes_for(2048) == (1, 2)
    assert choose(1, 131072, 2048, 188) == 2


def test_rejects_unaligned_rows():
    scores = torch.randn((2, 4098), device="cuda")[:, :4097]
    ends = torch.full((2,), 4097, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="stride"):
        _select(scores, ends, 512, 1)
    aligned = torch.randn((2, 4096), device="cuda")
    full = torch.full((2,), 4096, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cluster_size"):
        _select(aligned, full, 2048, 8)
    with pytest.raises(ValueError, match="capacity"):
        deep_select.deepselect_topk(aligned, full, 600, capacity=512, cluster_size=1)


def _many_rows():
    """Rows that outnumber the SMs enough for the dense profile."""
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    return (deep_select.DENSE_ROWS_PER_SM or 0) * sm_count + 9


def test_profile_choice_follows_rows_and_cluster():
    dense_rows = deep_select.DENSE_ROWS_PER_SM
    if dense_rows is None:
        pytest.skip("the compact CTA is already the only profile")
    sm = 132
    wide = deep_select.DEFAULT_PROFILE
    choose = deep_select.choose_profile
    assert choose(dense_rows * sm, 1, 512, sm) is wide
    assert choose(dense_rows * sm + 1, 1, 512, sm) is deep_select.DENSE
    assert choose(dense_rows * sm + 1, 2, 512, sm) is wide
    assert choose(dense_rows * sm + 1, 1, 1024, sm) is wide


@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("width", [4096, 8193, 40000, 131072 + 777])
@pytest.mark.parametrize("distribution", ["randn", "ties", "ascending", "masked"])
def test_many_rows_select_the_top_values(width, topk, distribution):
    # More rows than DENSE_ROWS_PER_SM waves of SMs: the launch runs on the dense profile.
    rows = _many_rows()
    generator = torch.Generator(device="cuda").manual_seed(width + topk)
    scores = _scores(rows, width, distribution, generator)
    ends = torch.randint(
        1, width + 1, (rows,), dtype=torch.int32, device="cuda", generator=generator
    )
    ends[::5] = width
    indices, values = _select(scores, ends, topk, 1)
    torch.cuda.synchronize()
    for row in range(0, rows, 7):
        _check_row(scores[row], int(ends[row]), topk, indices[row], values[row])
    full = ends == width
    reference = torch.topk(scores[full], topk, dim=1).values
    chosen = values[full].sort(dim=1, descending=True).values
    torch.testing.assert_close(chosen, reference, atol=0, rtol=0, equal_nan=True)


def test_many_rows_nan_entries_are_never_selected():
    rows = _many_rows()
    width = 20000
    scores = _scores(
        rows, width, "randn", torch.Generator(device="cuda").manual_seed(3)
    )
    scores[:, 5::97] = torch.nan
    ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(scores, ends, 512, 1)
    torch.cuda.synchronize()
    assert not torch.isnan(values).any()
    finite = torch.nan_to_num(scores, nan=-torch.inf)
    reference = torch.topk(finite, 512, dim=1).values
    torch.testing.assert_close(
        values.sort(dim=1, descending=True).values, reference, atol=0, rtol=0
    )


def test_many_rows_replay_in_a_cuda_graph_and_reuse_the_warmed_binary():
    deep_select.warmup((512,), torch.device("cuda"))
    misses = deep_select.compiled_selector.cache_info().misses
    rows = _many_rows()
    width = 30000
    scores = _scores(
        rows, width, "randn", torch.Generator(device="cuda").manual_seed(8)
    )
    ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
    values = torch.empty((rows, 512), dtype=torch.float32, device="cuda")
    _select(scores, ends, 512, 1, indices=indices, values=values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _select(scores, ends, 512, 1, indices=indices, values=values)
    values.zero_()
    graph.replay()
    torch.cuda.synchronize()
    reference = torch.topk(scores, 512, dim=1).values
    torch.testing.assert_close(
        values.sort(dim=1, descending=True).values, reference, atol=0, rtol=0
    )
    assert deep_select.compiled_selector.cache_info().misses == misses

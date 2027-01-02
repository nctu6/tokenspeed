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
"""SM90 16-head sparse MLA decode (DeepGEMM) against a float32 reference built from the cache bytes."""

import functools
import os
import subprocess
import sys

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41.deep_gemm_h16 import h16_num_splits
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from utils import assert_no_cute_compile, move_pages_past_int32  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_hopper
    or not dsv41.is_h16_decode_available(),
    reason="requires SM90 and the DeepGEMM sm90_sparse_mla_decode_h16 kernel",
)

# Most checks run the kernel without fused RoPE (q arrives rotated, the output stays rotated).
_h16 = functools.partial(dsv41.selected_attention_h16, rope=None)
ROW, DATA, PAGE = 584, 576, 64
SCALE = 512**-0.5
# Output is BF16 and P is rounded to FP16/BF16: the observed error is 0.2-0.5 % of
# the largest reference value; 1 % catches any indexing, scaling or masking bug.
REL_TOL = 0.01


def _quantize(x):
    n = x.shape[0]
    nope = x[:, :448].reshape(n, 7, 64)
    exp = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / 448.0))
    codes = (nope / torch.exp2(exp)[..., None]).to(torch.float8_e4m3fn)
    data = torch.empty(n, DATA, dtype=torch.uint8, device=x.device)
    data[:, :448] = codes.reshape(n, 448).view(torch.uint8)
    data[:, 448:] = x[:, 448:].to(torch.bfloat16).view(torch.uint8).reshape(n, 128)
    scales = torch.zeros(n, 8, dtype=torch.uint8, device=x.device)
    scales[:, :7] = (exp + 127).to(torch.uint8)
    return data, scales


def _make_cache(pages, gen, page_stride=PAGE * ROW):
    """V4 cache [pages, 64, 584]: per page 64 data rows then 64 scale rows."""
    x = torch.randn(pages * PAGE, 512, generator=gen, device="cuda")
    data, scales = _quantize(x)
    store = torch.zeros(pages, page_stride, dtype=torch.uint8, device="cuda")
    store[:, : PAGE * DATA] = data.reshape(pages, PAGE * DATA)
    store[:, PAGE * DATA : PAGE * ROW] = scales.reshape(pages, PAGE * 8)
    return store.view(-1).as_strided((pages, PAGE, ROW), (page_stride, ROW, 1))


def _dequant(cache):
    pages = cache.shape[0]
    flat = cache.as_strided((pages, PAGE * ROW), (cache.stride(0), 1))
    data = flat[:, : PAGE * DATA].reshape(pages * PAGE, DATA)
    scales = flat[:, PAGE * DATA :].reshape(pages * PAGE, 8)
    codes = data[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    nope = (
        codes.reshape(-1, 7, 64) * torch.exp2(scales[:, :7].float() - 127.0)[..., None]
    )
    rope = data[:, 448:].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope.reshape(-1, 448), rope], dim=1)


def _reference(q, swa, swa_slots, swa_lens, glb, glb_slots, glb_lens, sink):
    rows, heads, _ = q.shape
    kv_swa = _dequant(swa)
    kv_glb = None if glb is None else _dequant(glb)
    out = torch.zeros(rows, heads, 512, dtype=torch.float32, device=q.device)
    for r in range(rows):
        parts = []
        n = min(max(int(swa_lens[r]), 0), swa_slots.shape[1])
        slots = swa_slots[r, :n].long()
        parts.append(kv_swa[slots[slots >= 0]])
        if glb is not None:
            n = min(max(int(glb_lens[r]), 0), glb_slots.shape[1])
            slots = glb_slots[r, :n].long()
            parts.append(kv_glb[slots[slots >= 0]])
        k = torch.cat(parts, 0)
        if k.shape[0] == 0:
            continue
        scores = (q[r].float() @ k.T) * SCALE
        if sink is not None:
            scores = torch.cat([scores, sink[:, None]], 1)
        probs = torch.softmax(scores, dim=1)
        out[r] = probs[:, : k.shape[0]] @ k
    return out


def _inputs(rows, pages, seed, swa_cap=128, glb_cap=512, with_global=True, short=False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    swa = _make_cache(pages, gen, page_stride=PAGE * ROW + 512)
    glb = _make_cache(pages, gen) if with_global else None
    n = pages * PAGE

    def selection(cap):
        slots = torch.randint(
            0, n, (rows, cap), generator=gen, device="cuda", dtype=torch.int32
        )
        lens = torch.randint(
            0, cap + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32
        )
        if not short:
            lens[: rows // 2] = cap
        slots[torch.rand(rows, cap, generator=gen, device="cuda") < 0.05] = -1
        return slots, lens

    swa_slots, swa_lens = selection(swa_cap)
    glb_slots = glb_lens = None
    if with_global:
        glb_slots, glb_lens = selection(glb_cap)
    q = (torch.randn(rows, 16, 512, generator=gen, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    sink = torch.randn(16, generator=gen, device="cuda")
    return q, swa, swa_slots, swa_lens, glb, glb_slots, glb_lens, sink


def _check(rows, pages=48, seed=0, **kwargs):
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(rows, pages, seed, **kwargs)
    if rows > 2:
        ss[1] = -1  # one row with no live SWA slot at all
        if glb is not None:
            gl[1] = 0
    out = _h16(q, swa, ss, sl, glb, gs, gl, sink, SCALE)
    ref = _reference(q, swa, ss, sl, glb, gs, gl, sink)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    err = (out.float() - ref).abs().amax()
    assert torch.isfinite(out.float()).all()
    assert err <= REL_TOL * ref.abs().amax().clamp_min(1e-3), (rows, float(err))
    if rows > 2:
        assert not out[1].any()  # empty selection -> zero (sink adds no value)


@pytest.mark.parametrize("rows", [1, 2, 7, 33, 100, 300, 1024])
def test_matches_float32_reference(rows):
    _check(rows, seed=rows)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"with_global": False},
        {"short": True},
        {"short": True, "with_global": False},
        {"swa_cap": 192, "glb_cap": 320},
    ],
)
def test_selection_shapes(kwargs):
    _check(40, seed=3, **kwargs)


def test_explicit_splits_agree_with_unsplit():
    import deep_gemm

    q, swa, ss, sl, glb, gs, gl, sink = _inputs(24, 48, 5)
    runs = []
    for splits in (1, 2, 3, 8):
        out = torch.empty_like(q)
        po = pm = None
        if splits > 1:
            po = torch.empty(24, splits, 16, 512, dtype=torch.float32, device="cuda")
            pm = torch.empty(24, splits, 16, 2, dtype=torch.float32, device="cuda")
        deep_gemm.sm90_sparse_mla_decode_h16(
            q,
            out,
            swa,
            ss,
            sl,
            swa.shape[0],
            glb,
            gs,
            gl,
            glb.shape[0],
            sink,
            SCALE,
            po,
            pm,
            splits,
        )
        runs.append(out.float())
    for other in runs[1:]:
        assert (other - runs[0]).abs().amax() <= 0.01 * runs[0].abs().amax()


def test_no_sink_and_all_invalid_rows():
    q, swa, ss, sl, glb, gs, gl, _ = _inputs(12, 32, 9)
    sl[:] = 0
    gl[:] = 0
    out = _h16(q, swa, ss, sl, glb, gs, gl, None, SCALE)
    assert not out.any()
    sl[3] = 5
    out = _h16(q, swa, ss, sl, glb, gs, gl, None, SCALE)
    ref = _reference(q, swa, ss, sl, glb, gs, gl, None)
    assert (out.float() - ref).abs().amax() <= REL_TOL * ref.abs().amax()
    assert not out[0].any() and not out[4].any()


def test_strided_padded_query_view():
    # Decode queries arrive as a 16-head view of 64-head padded rows.
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(20, 32, 11)
    padded = torch.zeros(20, 64, 512, dtype=torch.bfloat16, device="cuda")
    padded[:, :16] = q
    sink64 = torch.cat([sink, torch.full((48,), -float("inf"), device="cuda")])
    ref = _h16(q, swa, ss, sl, glb, gs, gl, sink, SCALE)
    out = _h16(padded[:, :16], swa, ss, sl, glb, gs, gl, sink64, SCALE)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_page_bases_beyond_int32_bytes():
    # Pages at the far end of pools larger than 2**31 bytes: base offsets overflow int32.
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(16, 32, 13)
    (far_swa, far_glb), _ = move_pages_past_int32(
        (
            swa.as_strided((32, PAGE * ROW), (swa.stride(0), 1)),
            glb.as_strided((32, PAGE * ROW), (glb.stride(0), 1)),
        ),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    first = far_swa.shape[0] - 32
    assert first * far_swa.stride(0) > 2**31
    far_swa = far_swa.view(-1).as_strided(
        (far_swa.shape[0], PAGE, ROW), (far_swa.stride(0), ROW, 1)
    )
    far_glb = far_glb.view(-1).as_strided(
        (far_glb.shape[0], PAGE, ROW), (far_glb.stride(0), ROW, 1)
    )
    shift = first * PAGE
    near = _h16(q, swa, ss, sl, glb, gs, gl, sink, SCALE)
    far = _h16(
        q,
        far_swa,
        torch.where(ss >= 0, ss + shift, ss),
        sl,
        far_glb,
        torch.where(gs >= 0, gs + shift, gs),
        gl,
        sink,
        SCALE,
    )
    torch.testing.assert_close(far, near, rtol=0, atol=0)
    del far_swa, far_glb


def _stray_slot_run():
    # Child process: hand the kernel one slot on a page at or past the cache's page count.
    which, value = sys.argv[2], int(sys.argv[3])
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(24, 32, 15)
    sl[:] = ss.shape[1]
    gl[:] = gs.shape[1]
    if which == "swa":
        ss[7, 3] = value
    elif which == "global":
        gs[7, 300] = value
    else:
        # Valid in the parent allocation, but past the page count of the view that is passed.
        swa = swa[:8]
        ss = ss % (8 * PAGE)
        ss[7, 3] = 8 * PAGE + 5
    _h16(q, swa, ss, sl, glb, gs, gl, sink, SCALE)
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "which,value,page,pages",
    [
        ("swa", 32 * PAGE, 32, 32),
        ("swa", 2**31 - 1, 2**25 - 1, 32),
        ("global", 32 * PAGE + 5, 32, 32),
        ("global", 70_000_001, 1_093_750, 32),
        ("view", 0, 8, 8),
    ],
)
def test_slot_past_the_cache_traps_with_a_message(which, value, page, pages):
    # A stray cache slot must fail explicitly: no clamping, no dropped row, no read outside the
    # allocation (which faults the GPU with Xid 31). The child's CUDA context dies with the trap.
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "stray_slot", which, str(value)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode != 0
    output = done.stdout + done.stderr
    kind = "SWA" if which in ("swa", "view") else "global"
    assert f"sm90_sparse_mla_decode_h16: {kind} cache slot" in output, output
    assert f"is on page {page}, out of range [0, {pages})" in output, output
    assert "row 7" in output, output


def _rope_tables(max_positions=4096):
    """The forward and inverse cos/sin tables as the model builds them (FP32 [positions, 64])."""
    freqs = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
    angles = torch.arange(max_positions, device="cuda").float()[:, None] * freqs
    cosine, sine = angles.cos(), angles.sin()
    return (
        torch.cat((cosine, sine), dim=-1).contiguous(),
        torch.cat((cosine, -sine), dim=-1).contiguous(),
    )


@pytest.mark.parametrize("rows", [1, 6, 48, 200])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("which", ["both", "query", "output"])
def test_fused_rope_is_bit_equal_to_separate_rope(rows, position_dtype, which):
    # rows 1 / 6 / 48 / 200 run 8 / 8 / 3 / 1 splits: the combine kernel and the unsplit epilogue.
    forward, inverse = _rope_tables()
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(rows, 32, 21 + rows)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    positions = torch.randint(
        0, forward.shape[0], (rows,), generator=gen, device="cuda"
    ).to(position_dtype)
    positions[::5] = -1  # padding rows use table row 0
    query_table = forward if which in ("both", "query") else None
    output_table = inverse if which in ("both", "output") else None
    rotated = q.clone()
    if query_table is not None:
        dsv41.rope_inplace(rotated, positions, forward, None)
    expected = _h16(rotated, swa, ss, sl, glb, gs, gl, sink, SCALE)
    if output_table is not None:
        dsv41.rope_inplace(expected, positions, inverse, None)
    fused = dsv41.selected_attention_h16(
        q,
        swa,
        ss,
        sl,
        glb,
        gs,
        gl,
        sink,
        SCALE,
        rope=(positions, query_table, output_table),
    )
    torch.testing.assert_close(fused, expected, rtol=0, atol=0)


def test_fused_rope_rejects_wrong_contract():
    forward, inverse = _rope_tables()
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(8, 32, 23)
    positions = torch.zeros(8, dtype=torch.int32, device="cuda")

    def run(rope):
        return dsv41.selected_attention_h16(
            q, swa, ss, sl, glb, gs, gl, sink, SCALE, rope=rope
        )

    with pytest.raises(ValueError, match="RoPE"):
        run((positions, None, None))
    with pytest.raises(ValueError, match="RoPE"):
        run((positions[:4], forward, inverse))
    with pytest.raises(ValueError, match="RoPE"):
        run((positions, forward.double(), None))
    with pytest.raises(ValueError, match="RoPE"):
        run((positions, forward, inverse[:100]))


def _jit_entries():
    root = (os.environ.get("JIT_CACHE_DIR") or os.path.expanduser("~/.dj")).split(":")[
        0
    ]
    if not os.path.isdir(root):
        return set()
    return {
        os.path.join(d, e)
        for d, dirs, _ in os.walk(root)
        for e in dirs
        if "sparse_mla" in os.path.join(d, e)
    }


def test_no_compile_across_batch_sizes():
    sizes = [1, 3, 8, 64, 130, 257, 1000]
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(max(sizes), 32, 17)
    _h16(q[:1], swa, ss[:1], sl[:1], glb, gs[:1], gl[:1], sink, SCALE)
    before = _jit_entries()
    with assert_no_cute_compile():
        for rows in sizes:
            _h16(
                q[:rows],
                swa,
                ss[:rows],
                sl[:rows],
                glb,
                gs[:rows],
                gl[:rows],
                sink,
                SCALE,
            )
        # The page counts are runtime arguments: caches of other sizes reuse the binary.
        for pages in (31, 17, 32):
            _h16(
                q[:20],
                swa[:pages],
                ss[:20] % (pages * PAGE),
                sl[:20],
                glb[:pages],
                gs[:20] % (pages * PAGE),
                gl[:20],
                sink,
                SCALE,
            )
    torch.cuda.synchronize()
    assert _jit_entries() == before


def test_split_heuristic():
    assert h16_num_splits(8, 132) == 8
    assert h16_num_splits(32, 132) == 4
    assert h16_num_splits(64, 132) == 2
    assert h16_num_splits(128, 132) == 1
    assert h16_num_splits(4096, 132) == 1
    assert h16_num_splits(1, 132) == 8


def test_rejects_wrong_contract():
    q, swa, ss, sl, glb, gs, gl, sink = _inputs(4, 8, 19)
    with pytest.raises(ValueError):
        _h16(torch.cat([q, q], dim=1), swa, ss, sl, glb, gs, gl, sink, SCALE)
    with pytest.raises(ValueError):
        _h16(q, swa[..., :528], ss, sl, glb, gs, gl, sink, SCALE)
    with pytest.raises(ValueError):
        _h16(q, swa, ss, sl, glb, None, None, sink, SCALE)


if __name__ == "__main__":
    {"stray_slot": _stray_slot_run}[sys.argv[1]]()

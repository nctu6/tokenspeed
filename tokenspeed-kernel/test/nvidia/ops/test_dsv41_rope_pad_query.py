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
"""rope_pad_query rotates the live heads' interleaved tail and zeroes the padding heads.

The reference repeats the kernel's FP32 arithmetic (no FMA contraction) in
PyTorch, so outputs must match bit for bit.
"""

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import triton as kernels
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA (NVIDIA pads to 64/128 heads)",
)

DEVICE = "cuda"
ROTARY = 64


def _cache(positions, generator):
    angles = (
        torch.rand((positions, ROTARY // 2), device=DEVICE, generator=generator) * 6.0
    )
    return torch.cat((angles.cos(), angles.sin()), dim=1).contiguous()


def _reference(values, positions, cache, padded):
    n, heads, _ = values.shape
    out = torch.zeros((n, padded, 512), dtype=values.dtype, device=DEVICE)
    x = values.float()
    pos = positions.long().clamp_min(0)
    cosine = cache[pos, : ROTARY // 2][:, None, :]
    sine = cache[pos, ROTARY // 2 :][:, None, :]
    even = x[..., 512 - ROTARY :: 2]
    odd = x[..., 512 - ROTARY + 1 :: 2]
    tail = torch.empty_like(x[..., 512 - ROTARY :])
    tail[..., ::2] = even * cosine - odd * sine
    tail[..., 1::2] = odd * cosine + even * sine
    out[:, :heads, : 512 - ROTARY] = values[..., : 512 - ROTARY]
    out[:, :heads, 512 - ROTARY :] = tail.to(values.dtype)
    return out


@pytest.mark.parametrize("heads, padded", [(16, 64), (8, 64), (64, 64), (96, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_pad_query_matches_reference(heads, padded, dtype):
    generator = torch.Generator(device=DEVICE).manual_seed(heads)
    n = 37
    # A head-strided view, as the projection's [tokens, heads * 512] output.
    values = torch.randn(
        (n, heads + 2, 512), dtype=dtype, device=DEVICE, generator=generator
    )[:, 1 : heads + 1]
    positions = torch.randint(
        -2, 300, (n,), dtype=torch.int64, device=DEVICE, generator=generator
    )
    cache = _cache(300, generator)
    got = dsv41.rope_pad_query(values, positions, cache, "triton")
    assert got.shape == (n, padded, 512)
    assert torch.equal(got, _reference(values, positions, cache, padded))


def test_rope_pad_query_does_not_recompile_per_batch():
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    cache = _cache(64, generator)

    def run(n):
        values = torch.randn(
            (n, 16, 512), dtype=torch.bfloat16, device=DEVICE, generator=generator
        )
        positions = torch.arange(n, device=DEVICE) % 64
        return dsv41.rope_pad_query(values, positions, cache, "triton")

    run(16)
    run(17)
    with assert_no_triton_compile(kernels._rope_pad_query):
        for n in (1, 5, 64, 300, 1856):
            run(n)

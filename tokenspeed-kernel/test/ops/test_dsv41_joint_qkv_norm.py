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
"""V4.1's joint Q-latent / SWA-row RMSNorm equals the two separate RMSNorms.

The decode graph used to run ``rmsnorm`` on the 1280-wide Q latent and again on
the 512-wide SWA row, both column slices of the wq_a + wkv output. One
``rmsnorm_fused_parallel`` launch now normalizes both.
"""

import pytest
import torch
from tokenspeed_kernel.ops.layernorm import rmsnorm
from tokenspeed_kernel.ops.layernorm.cuda import rmsnorm_fused_parallel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires an NVIDIA GPU",
)

Q_WIDTH, KV_WIDTH, EPS = 1280, 512, 1e-6


def _fp32_reference(x, weight):
    x = x.float()
    scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return (x * scale * weight.float()).to(torch.bfloat16)


def _joint(qkv, q_weight, kv_weight):
    qr, swa = qkv.split((Q_WIDTH, KV_WIDTH), dim=-1)
    q_out = torch.empty(qr.shape, dtype=qr.dtype, device=qr.device)
    kv_out = torch.empty(swa.shape, dtype=swa.dtype, device=swa.device)
    rmsnorm_fused_parallel(
        input1=qr,
        weight1=q_weight,
        output1=q_out,
        input2=swa,
        weight2=kv_weight,
        output2=kv_out,
        eps=EPS,
    )
    return q_out, kv_out


@pytest.mark.parametrize("rows", [1, 2, 6, 12, 24, 48, 96, 192])
def test_joint_norm_matches_the_separate_norms(rows):
    torch.manual_seed(rows)
    qkv = torch.randn(rows, Q_WIDTH + KV_WIDTH, device="cuda", dtype=torch.bfloat16) * 3
    q_weight = torch.rand(Q_WIDTH, device="cuda", dtype=torch.bfloat16) + 0.5
    kv_weight = torch.rand(KV_WIDTH, device="cuda", dtype=torch.bfloat16) + 0.5
    qr, swa = qkv.split((Q_WIDTH, KV_WIDTH), dim=-1)
    want_q = rmsnorm(qr, q_weight, EPS)
    want_kv = rmsnorm(swa, kv_weight, EPS)
    got_q, got_kv = _joint(qkv, q_weight, kv_weight)
    for got, want, source, weight in (
        (got_q, want_q, qr, q_weight),
        (got_kv, want_kv, swa, kv_weight),
    ):
        # Within one BF16 ulp of the kernel it replaces and of the FP32
        # reference; the two kernels round the same FP32 value, so only rare
        # elements land on the neighbouring BF16 number.
        ulp = want.float().abs().clamp_min(1e-30).log2().floor().exp2() * 2**-7
        assert ((got.float() - want.float()).abs() <= ulp).all()
        assert (got != want).float().mean() < 0.02
        reference = _fp32_reference(source, weight)
        assert ((got.float() - reference.float()).abs() <= ulp).all()


def test_joint_norm_replays_in_a_graph_with_fresh_inputs():
    rows = 48
    qkv = torch.randn(rows, Q_WIDTH + KV_WIDTH, device="cuda", dtype=torch.bfloat16)
    q_weight = torch.rand(Q_WIDTH, device="cuda", dtype=torch.bfloat16) + 0.5
    kv_weight = torch.rand(KV_WIDTH, device="cuda", dtype=torch.bfloat16) + 0.5
    _joint(qkv, q_weight, kv_weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _joint(qkv, q_weight, kv_weight)
    for _ in range(3):
        qkv.normal_()
        graph.replay()
        eager = _joint(qkv, q_weight, kv_weight)
        torch.testing.assert_close(captured[0], eager[0], rtol=0, atol=0)
        torch.testing.assert_close(captured[1], eager[1], rtol=0, atol=0)

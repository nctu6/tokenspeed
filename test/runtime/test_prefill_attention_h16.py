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
"""``--deepseek-v41-prefill-attention-kernel``: server args, spec and the backend prefill branch."""

import sys
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def _args(**kwargs):
    return ServerArgs(model="x", device="cuda", attn_tp_size=4, ep_size=4, **kwargs)


def test_default_is_flashmla():
    assert _args().deepseek_v41_prefill_attention_kernel == "flashmla"


def test_h16_is_accepted_on_its_own():
    assert _args(deepseek_v41_prefill_attention_kernel="h16")


def test_unknown_kernel_is_rejected():
    with pytest.raises(ValueError, match="must be flashmla or h16"):
        _args(deepseek_v41_prefill_attention_kernel="triton")


def test_h16_excludes_query_context_parallelism():
    with pytest.raises(ValueError, match="excludes"):
        _args(
            deepseek_v41_prefill_attention_kernel="h16",
            deepseek_v41_attention_query_parallel_size=2,
        )


def test_h16_prefill_and_decode_kernels_combine():
    args = _args(
        deepseek_v41_prefill_attention_kernel="h16",
        deepseek_v41_decode_attention_kernel="h16",
    )
    assert args.deepseek_v41_prefill_attention_kernel == "h16"


def test_cli_flag_round_trips():
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        ["--model", "x", "--deepseek-v41-prefill-attention-kernel", "h16"]
    )
    assert parsed.deepseek_v41_prefill_attention_kernel == "h16"
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--model", "x", "--deepseek-v41-prefill-attention-kernel", "nope"]
        )


def test_spec_field_defaults_to_flashmla():
    assert (
        DeepseekV41Config.__dataclass_fields__["prefill_attention_kernel"].default
        == "flashmla"
    )


def test_backend_prefill_h16_matches_flashmla():
    """The real backend's batched prefill, h16 branch against the padded FlashMLA branch."""
    from test.runtime.test_deepseek_v41_cache import _backend, _extend, _final, _tables

    from tokenspeed_kernel.ops.attention import dsv41

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    if not torch.cuda.is_available() or not dsv41.is_h16_prefill_available():
        pytest.skip("requires SM90 and the DeepGEMM sm90_sparse_mla_prefill_h16 kernel")
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    meta = _extend(backend, tables, [17, 3], [0, 0], [0, 0], _final([17, 3], [0, 0]))
    torch.manual_seed(21)
    n = meta.positions.numel()
    for owner in (2, 20):
        main = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
        backend.write_global(
            owner,
            main,
            torch.randn(n, 128, device="cuda", dtype=torch.bfloat16),
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            main_rope_cache=None,
        )
    iq = torch.randn(n, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(n, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(16, device="cuda", dtype=torch.float32) * 0.5
    layers = (0, 20)
    q = {
        i: torch.randn(n, 16, 512, device="cuda", dtype=torch.bfloat16) for i in layers
    }
    swa = {i: torch.randn(n, 512, device="cuda", dtype=torch.bfloat16) for i in layers}

    def run(h16):
        backend._prefill_h16 = h16
        backend._prefill_layouts.clear()
        return [
            backend.forward_v41(
                q[layer],
                swa[layer],
                layer_id=layer,
                positions=meta.positions,
                request_indices=meta.request_indices,
                forward_mode=ForwardMode.EXTEND,
                index_q=iq if layer == 20 else None,
                index_weights=iw if layer == 20 else None,
                attn_sink=sink,
                softmax_scale=512**-0.5,
                index_process_group=None,
                swa_rope_cache=None,
                swa_norm_weight=None,
                swa_norm_eps=0.0,
                fused_decode_groups=None,
                key_rows=None,
            )
            for layer in layers
        ]

    want = [x.float() for x in run(False)]
    got = [x.float() for x in run(True)]
    torch.cuda.synchronize()
    for layer, g, w in zip(layers, got, want, strict=True):
        assert g.shape == w.shape
        assert torch.isfinite(g).all()
        # BF16 P rounding differs from FlashMLA's: 1 % of the largest value catches
        # any indexing or masking bug (the observed difference is below 0.5 %).
        assert (g - w).abs().amax() <= 0.01 * w.abs().amax(), layer

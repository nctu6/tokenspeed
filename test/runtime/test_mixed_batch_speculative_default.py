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
"""Mixed prefill+decode batches by default for SUFFIX speculation on the
validated paged-MHA architectures, and the prefill graph request counts
that cover their mixed rounds."""

from __future__ import annotations

import json
from test.ci_system.ci_register import register_cuda_ci

import pytest

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.platform import current_platform  # noqa: E402

from tokenspeed.runtime.utils.server_args import prepare_server_args  # noqa: E402

SUFFIX = ["--speculative-algorithm", "SUFFIX", "--speculative-num-draft-tokens", "9"]


def _model(tmp_path, architecture: str) -> list[str]:
    config = {
        "architectures": [architecture],
        "model_type": "qwen2",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 128,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return ["--model", str(tmp_path), "--max-num-seqs", "64"]


def test_suffix_on_qwen2_mixes_and_captures_every_decode_count(tmp_path):
    args = prepare_server_args(_model(tmp_path, "Qwen2ForCausalLM") + SUFFIX)
    assert args.enable_mixed_batch
    assert args.chunked_prefill_size == 8192
    assert args.prefill_graph_capture_batch_sizes == [4, 16, 64]
    platform = current_platform()
    if platform.is_nvidia and platform.arch_version.major == 12:
        # 64 verify windows of 9 rows beside a 1024-token prompt chunk.
        assert args.prefill_graph_max_tokens == 2048


def test_without_speculation_qwen2_keeps_unmixed_rounds(tmp_path):
    args = prepare_server_args(_model(tmp_path, "Qwen2ForCausalLM"))
    assert not args.enable_mixed_batch
    assert args.prefill_graph_capture_batch_sizes is None


@pytest.mark.parametrize(
    ("architecture", "extra", "mixed"),
    [
        # An architecture not validated with speculative mixed rounds.
        ("LlamaForCausalLM", [], False),
        # An explicit choice wins.
        ("Qwen2ForCausalLM", ["--disable-mixed-batch"], False),
    ],
)
def test_other_cases_keep_the_choice(tmp_path, architecture, extra, mixed):
    args = prepare_server_args(_model(tmp_path, architecture) + SUFFIX + extra)
    assert args.enable_mixed_batch is mixed
    assert args.prefill_graph_capture_batch_sizes is None


def test_configured_request_counts_are_kept(tmp_path):
    args = prepare_server_args(
        _model(tmp_path, "Qwen2ForCausalLM")
        + SUFFIX
        + ["--prefill-graph-capture-batch-sizes", "8", "32"]
    )
    assert args.prefill_graph_capture_batch_sizes == [8, 32]

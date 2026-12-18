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
"""Scheduler defaults that go with mixed batches switched on by default:
short-prefill-first, deferring a partial prefill after a completing one, and a
fixed 4096-token mixed prefill budget. Other deployments keep the old
defaults, and every explicit flag wins."""

from __future__ import annotations

import json
from test.ci_system.ci_register import register_cuda_ci

import pytest

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.utils.server_args import prepare_server_args  # noqa: E402

GEMMA4 = "Gemma4ForConditionalGeneration"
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


def _sched(args) -> tuple:
    return (
        args.enable_mixed_batch,
        args.chunked_prefill_size,
        args.mixed_prefill_token_budget,
        args.enable_short_prefill_first,
        args.defer_partial_prefill_after_complete,
    )


def test_gemma4_defaults_need_no_scheduler_flags(tmp_path):
    args = prepare_server_args(_model(tmp_path, GEMMA4))
    assert _sched(args) == (True, 4096, 4096, True, True)


def test_gemma3_gets_the_same_defaults(tmp_path):
    args = prepare_server_args(_model(tmp_path, "Gemma3ForConditionalGeneration"))
    assert _sched(args) == (True, 4096, 4096, True, True)


def test_budget_is_capped_by_an_explicit_smaller_chunk(tmp_path):
    args = prepare_server_args(
        _model(tmp_path, GEMMA4) + ["--chunked-prefill-size", "2048"]
    )
    assert _sched(args) == (True, 2048, 2048, True, True)


def test_a_larger_explicit_chunk_keeps_the_4096_budget(tmp_path):
    args = prepare_server_args(
        _model(tmp_path, GEMMA4) + ["--chunked-prefill-size", "16384"]
    )
    assert _sched(args) == (True, 16384, 4096, True, True)


def test_explicit_budget_wins_including_zero(tmp_path):
    base = _model(tmp_path, GEMMA4)
    assert (
        prepare_server_args(base + ["--mixed-prefill-token-budget", "2048"])
    ).mixed_prefill_token_budget == 2048
    zero = prepare_server_args(base + ["--mixed-prefill-token-budget", "0"])
    assert zero.mixed_prefill_token_budget == 0


@pytest.mark.parametrize(
    ("extra", "short", "defer"),
    [
        (["--disable-short-prefill-first"], False, False),
        (["--disable-defer-partial-prefill-after-complete"], True, False),
        (
            [
                "--disable-short-prefill-first",
                "--disable-defer-partial-prefill-after-complete",
            ],
            False,
            False,
        ),
        (["--enable-short-prefill-first"], True, True),
    ],
)
def test_opt_outs_and_explicit_flags(tmp_path, extra, short, defer):
    args = prepare_server_args(_model(tmp_path, GEMMA4) + extra)
    assert args.enable_short_prefill_first is short
    assert args.defer_partial_prefill_after_complete is defer


def test_disabling_mixed_batches_keeps_the_old_scheduler_defaults(tmp_path):
    args = prepare_server_args(_model(tmp_path, GEMMA4) + ["--disable-mixed-batch"])
    assert _sched(args) == (False, 8192, 0, False, False)


@pytest.mark.parametrize(
    ("architecture", "extra"),
    [
        # Not validated with mixed rounds.
        ("LlamaForCausalLM", []),
        # An explicit --enable-mixed-batch leaves the scheduler defaults alone.
        ("LlamaForCausalLM", ["--enable-mixed-batch"]),
        # Speculation keeps the 8192 chunk and the decode-count-aware bound.
        ("Qwen2ForCausalLM", SUFFIX),
        # PD disaggregation has no aggregated scheduler rounds to tune.
        (GEMMA4, ["--disaggregation-mode", "prefill"]),
    ],
)
def test_other_deployments_keep_the_old_defaults(tmp_path, architecture, extra):
    args = prepare_server_args(_model(tmp_path, architecture) + extra)
    assert args.mixed_prefill_token_budget == 0
    assert args.enable_short_prefill_first is False
    assert args.defer_partial_prefill_after_complete is False
    assert args.chunked_prefill_size == 8192


def test_explicit_enables_work_where_defaults_are_off(tmp_path):
    args = prepare_server_args(
        _model(tmp_path, "LlamaForCausalLM")
        + ["--enable-short-prefill-first", "--defer-partial-prefill-after-complete"]
    )
    assert args.enable_short_prefill_first is True
    assert args.defer_partial_prefill_after_complete is True

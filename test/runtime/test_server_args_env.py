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

import pytest

from tokenspeed.runtime.utils.env import (
    global_server_args_dict,
    global_server_args_dict_update,
)
from tokenspeed.runtime.utils.server_args import prepare_server_args


def test_head_tp_exchange_max_rows_reaches_model_initialization():
    original = global_server_args_dict.copy()
    try:
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--head-tp-exchange-max-rows",
                "128",
            ]
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["head_tp_exchange_max_rows"] == 128
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize(
    "roles", [("prefill", "decode", "null"), ("decode", "prefill", "null")]
)
def test_resolved_worker_role_reaches_model_initialization(roles):
    original = global_server_args_dict.copy()
    try:
        for role in roles:
            args = prepare_server_args(["--model", "x", "--disaggregation-mode", role])
            global_server_args_dict_update(args)
            assert global_server_args_dict["disaggregation_mode"] == role
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


def test_prefill_kv_limit_reaches_model_initialization_and_can_be_disabled():
    original = global_server_args_dict.copy()
    try:
        for limit in (32768, None, 65536, None):
            argv = ["--model", "x", "--max-model-len", "16384"]
            if limit is not None:
                argv += ["--chunk-prefill-kv-size", str(limit)]
            global_server_args_dict_update(prepare_server_args(argv))
            assert global_server_args_dict["chunk_prefill_kv_size"] == limit
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize("rate", ["0", "1", "100"])
def test_pd_ttft_sampling_percentage(rate):
    args = prepare_server_args(
        ["--model", "x", "--ttft-trace-sampling-percentage", rate]
    )
    assert args.ttft_trace_sampling_percentage == int(rate)


@pytest.mark.parametrize("rate", ["-1", "101"])
def test_invalid_pd_ttft_sampling_percentage(rate):
    with pytest.raises(ValueError, match="ttft-trace-sampling-percentage"):
        prepare_server_args(["--model", "x", "--ttft-trace-sampling-percentage", rate])


def test_request_time_stats_compatibility_flag():
    assert prepare_server_args(
        ["--model", "x", "--enable-request-time-stats-logging"]
    ).enable_log_request_stats


def test_adaptive_dspark_rejects_synthetic_acceptance():
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "greedy",
        "--grammar-backend",
        "none",
        "--disable-prefill-graph",
        "--enable-dsv41-adaptive-dspark",
    ]
    for length in ("4", "4.5"):
        with pytest.raises(ValueError, match="real acceptance"):
            prepare_server_args(argv + ["--synthetic-acceptance-length", length])


def test_dspark_mixed_draft_graph_cli_reaches_runtime_and_needs_mixed_batches():
    original = global_server_args_dict.copy()
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "greedy",
        "--grammar-backend",
        "none",
    ]
    try:
        args = prepare_server_args(
            argv + ["--enable-mixed-batch", "--dsv41-dspark-mixed-draft-graph"]
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["dsv41_dspark_mixed_draft_graph"] is True
        args = prepare_server_args(["--model", "x"])
        global_server_args_dict_update(args)
        assert global_server_args_dict["dsv41_dspark_mixed_draft_graph"] is False
        with pytest.raises(ValueError, match="needs --enable-mixed-batch"):
            prepare_server_args(
                argv + ["--disable-mixed-batch", "--dsv41-dspark-mixed-draft-graph"]
            )
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


def test_mixed_decode_graph_cli_needs_mixed_batches_and_graphs():
    argv = ["--model", "x", "--sampling-backend", "greedy", "--grammar-backend", "none"]
    args = prepare_server_args(
        argv + ["--enable-mixed-batch", "--dsv41-mixed-decode-graph"]
    )
    assert args.dsv41_mixed_decode_graph is True
    assert prepare_server_args(["--model", "x"]).dsv41_mixed_decode_graph is False
    with pytest.raises(ValueError, match="needs --enable-mixed-batch"):
        prepare_server_args(
            argv + ["--disable-mixed-batch", "--dsv41-mixed-decode-graph"]
        )
    with pytest.raises(ValueError, match="needs CUDA graphs"):
        prepare_server_args(
            argv
            + ["--enable-mixed-batch", "--enforce-eager", "--dsv41-mixed-decode-graph"]
        )


def test_adaptive_dspark_cli_reaches_runtime_and_resets():
    original = global_server_args_dict.copy()
    try:
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--sampling-backend",
                "greedy",
                "--grammar-backend",
                "none",
                "--disable-prefill-graph",
                "--enable-dsv41-adaptive-dspark",
                "--dsv41-dspark-min-batch-size",
                "64",
            ]
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["enable_dsv41_adaptive_dspark"] is True
        assert global_server_args_dict["dsv41_dspark_min_batch_size"] == 64
        args = prepare_server_args(["--model", "x"])
        global_server_args_dict_update(args)
        assert global_server_args_dict["enable_dsv41_adaptive_dspark"] is False
        assert global_server_args_dict["dsv41_dspark_min_batch_size"] == 32
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


def _dspark_args(*extra):
    return [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "triton_full",
        "--grammar-backend",
        "none",
        *extra,
    ]


def test_dspark_sampled_draft_flags_reach_runtime_and_reset():
    original = global_server_args_dict.copy()
    try:
        args = prepare_server_args(
            _dspark_args("--dsv41-dspark-coupled-draft", "--dsv41-dspark-block-verify")
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["dsv41_dspark_coupled_draft"] is True
        assert global_server_args_dict["dsv41_dspark_block_verify"] is True
        global_server_args_dict_update(prepare_server_args(["--model", "x"]))
        assert global_server_args_dict["dsv41_dspark_coupled_draft"] is False
        assert global_server_args_dict["dsv41_dspark_block_verify"] is False
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


def test_dspark_sampled_draft_flags_validate_their_prerequisites():
    with pytest.raises(ValueError, match="add --dsv41-dspark-coupled-draft"):
        prepare_server_args(_dspark_args("--dsv41-dspark-block-verify"))
    with pytest.raises(ValueError, match="triton or triton_full"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--sampling-backend",
                "flashinfer",
                "--dsv41-dspark-coupled-draft",
            ]
        )
    with pytest.raises(ValueError, match="needs triton_full"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--sampling-backend",
                "triton",
                "--dsv41-dspark-coupled-draft",
                "--dsv41-dspark-block-verify",
            ]
        )
    # Adaptive DSpark verifies packed rows: the plain triton sampler refuses
    # them, the full one lays them out.
    adaptive = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--grammar-backend",
        "none",
        "--dsv41-dspark-coupled-draft",
        "--enable-dsv41-adaptive-dspark",
        "--disable-prefill-graph",
    ]
    with pytest.raises(ValueError, match="adaptive verification requires"):
        prepare_server_args([*adaptive, "--sampling-backend", "triton"])
    with pytest.raises(ValueError, match="adaptive verification requires"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--grammar-backend",
                "none",
                "--sampling-backend",
                "triton_full",
                "--enable-dsv41-adaptive-dspark",
                "--disable-prefill-graph",
            ]
        )
    args = prepare_server_args(
        [
            *adaptive,
            "--sampling-backend",
            "triton_full",
            "--dsv41-dspark-block-verify",
        ]
    )
    assert args.enable_dsv41_adaptive_dspark and args.dsv41_dspark_block_verify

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
"""``scripts/qwen3.5-122b-a10b.sh`` and ``scripts/qwen3.6-35b-a3b.sh``: which
serve flags the arch defaults and the MTP default select.

CPU-only. The script runs for real; only the ``tokenspeed`` executable in a
throwaway venv is replaced by one that prints its arguments.
"""

import json
import os
import pathlib
import socket
import stat
import struct
import subprocess

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
SCRIPT = SCRIPTS / "qwen3.5-122b-a10b.sh"
SCRIPT_QWEN36 = SCRIPTS / "qwen3.6-35b-a3b.sh"


def _serve_args(
    tmp_path: pathlib.Path, script: pathlib.Path = SCRIPT, **env: str
) -> list[str]:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin" / "activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
    exe = venv / "bin" / "tokenspeed"
    exe.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run_env = {
        "PATH": os.environ["PATH"],
        "VENV_DIR": str(venv),
        "MODEL_PATH": str(tmp_path / "no-such-checkpoint"),
        "HOST_PORT": "1",
        "CUDA_DEVICES": "0,1",
        **env,
    }
    out = subprocess.run(
        ["bash", str(script)],
        env=run_env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"TOKENSPEED_CUDA_ARCH": "sm120"}, True),
        ({"TOKENSPEED_CUDA_ARCH": "sm120", "ENABLE_FP8_ATTN_PROJ": "0"}, False),
        ({"TOKENSPEED_CUDA_ARCH": "sm120", "QUANTIZATION": "nvfp4"}, False),
        ({"TOKENSPEED_CUDA_ARCH": "sm90"}, False),
        ({"TOKENSPEED_CUDA_ARCH": "sm90", "ENABLE_FP8_ATTN_PROJ": "1"}, True),
    ],
)
def test_fp8_attn_proj_follows_arch_and_quantization(tmp_path, env, expected):
    args = _serve_args(tmp_path, **env)
    assert ("--enable-fp8-attn-proj" in args) is expected


def _checkpoint(
    root: pathlib.Path,
    *,
    config_layers: int | None,
    weights: str | None,
    nested_config: bool = False,
) -> pathlib.Path:
    """A checkpoint directory holding only what the MTP check reads.

    ``weights``: ``"index"`` writes ``model.safetensors.index.json`` naming an
    ``mtp.`` tensor, ``"header"`` a lone safetensors file whose header names
    one, ``"none"`` an index without any, ``None`` no weight files at all.
    """
    root.mkdir()
    config: dict = {}
    if config_layers is not None:
        config = {"mtp_num_hidden_layers": config_layers}
        if nested_config:
            config = {"text_config": config}
    (root / "config.json").write_text(json.dumps(config))
    names = ["model.layers.0.mlp.weight"]
    if weights in ("index", "header"):
        names.append("mtp.fc.weight")
    if weights in ("index", "none"):
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {n: "model-00001.safetensors" for n in names}})
        )
    elif weights == "header":
        header = json.dumps(
            {n: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for n in names}
        ).encode()
        (root / "model.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header
        )
    return root


MTP_FLAGS = ["--speculative-algorithm", "MTP"]
SERVE_SCRIPTS = [
    pytest.param(SCRIPT, {"CUDA_DEVICES": "6,7"}, id="qwen3.5-122b"),
    pytest.param(SCRIPT_QWEN36, {"CUDA_DEVICES": "6"}, id="qwen3.6-35b"),
]


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
@pytest.mark.parametrize(
    "layout",
    [
        {"config_layers": 1, "weights": "index"},
        {"config_layers": 1, "weights": "header"},
        {"config_layers": 1, "weights": "index", "nested_config": True},
    ],
)
def test_mtp_default_on_when_checkpoint_ships_mtp_layer(
    tmp_path, script, devices, layout
):
    model = _checkpoint(tmp_path / "model", **layout)
    args = _serve_args(
        tmp_path, script, MODEL_PATH=str(model), MAX_NUM_SEQS="64", **devices
    )
    at = args.index("--speculative-algorithm")
    assert args[at : at + 2] == MTP_FLAGS
    assert args[args.index("--speculative-num-steps") + 1] == "3"
    assert args[args.index("--speculative-draft-model-path") + 1] == str(model)


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
@pytest.mark.parametrize(
    "layout",
    [
        {"config_layers": None, "weights": "index"},
        {"config_layers": 0, "weights": "index"},
        {"config_layers": 1, "weights": "none"},
        {"config_layers": 1, "weights": None},
    ],
)
def test_mtp_default_off_without_mtp_layer_or_weights(
    tmp_path, script, devices, layout
):
    model = _checkpoint(tmp_path / "model", **layout)
    args = _serve_args(tmp_path, script, MODEL_PATH=str(model), **devices)
    assert not any(a.startswith("--speculative") for a in args)


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
def test_mtp_env_controls(tmp_path, script, devices):
    model = _checkpoint(tmp_path / "model", config_layers=1, weights="index")
    run = lambda **env: _serve_args(  # noqa: E731
        tmp_path, script, MODEL_PATH=str(model), **devices, **env
    )
    assert "--speculative-algorithm" not in run(ENABLE_MTP="0")
    steps = run(MTP_NUM_STEPS="2")
    assert steps[steps.index("--speculative-num-steps") + 1] == "2"
    # An explicit --speculative-* in EXTRA_SERVE_ARGS replaces the default.
    explicit = run(EXTRA_SERVE_ARGS="--speculative-algorithm EAGLE3")
    assert explicit.count("--speculative-algorithm") == 1
    assert explicit[explicit.index("--speculative-algorithm") + 1] == "EAGLE3"
    assert "--speculative-num-steps" not in explicit
    # ENABLE_MTP=0 does not remove what the user passed.
    kept = run(ENABLE_MTP="0", EXTRA_SERVE_ARGS="--speculative-algorithm EAGLE3")
    assert kept.count("--speculative-algorithm") == 1


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
def test_mtp_forced_on_requires_mtp_weights(tmp_path, script, devices):
    bare = _checkpoint(tmp_path / "bare", config_layers=1, weights="none")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _serve_args(tmp_path, script, MODEL_PATH=str(bare), ENABLE_MTP="1", **devices)
    assert "has no MTP layer" in exc.value.stderr
    full = _checkpoint(tmp_path / "full", config_layers=1, weights="index")
    args = _serve_args(
        tmp_path, script, MODEL_PATH=str(full), ENABLE_MTP="1", **devices
    )
    assert "--speculative-algorithm" in args
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _serve_args(
            tmp_path, script, MODEL_PATH=str(full), ENABLE_MTP="maybe", **devices
        )
    assert "ENABLE_MTP must be" in exc.value.stderr


@pytest.mark.parametrize(
    "script, devices, max_num_seqs, steps",
    [
        # Both scripts: three draft tokens at every decode batch bound.
        pytest.param(SCRIPT, {"CUDA_DEVICES": "6,7"}, "1", "3", id="122b-1"),
        pytest.param(SCRIPT, {"CUDA_DEVICES": "6,7"}, "512", "3", id="122b-512"),
        pytest.param(SCRIPT_QWEN36, {"CUDA_DEVICES": "6"}, "1", "3", id="35b-1"),
        pytest.param(SCRIPT_QWEN36, {"CUDA_DEVICES": "6"}, "512", "3", id="35b-512"),
    ],
)
def test_mtp_default_draft_length(tmp_path, script, devices, max_num_seqs, steps):
    model = _checkpoint(tmp_path / "model", config_layers=1, weights="index")
    args = _serve_args(
        tmp_path,
        script,
        MODEL_PATH=str(model),
        MAX_NUM_SEQS=max_num_seqs,
        **devices,
    )
    assert args[args.index("--speculative-num-steps") + 1] == steps
    explicit = _serve_args(
        tmp_path,
        script,
        MODEL_PATH=str(model),
        MAX_NUM_SEQS=max_num_seqs,
        MTP_NUM_STEPS="4",
        **devices,
    )
    assert explicit[explicit.index("--speculative-num-steps") + 1] == "4"


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
@pytest.mark.parametrize(
    "env, expected",
    [
        ({"MAX_NUM_SEQS": "32"}, None),
        ({"MAX_NUM_SEQS": "128"}, None),
        ({"MAX_NUM_SEQS": "129"}, "128"),
        ({"MAX_NUM_SEQS": "512"}, "128"),
        ({"MAX_NUM_SEQS": "512", "MAX_CUDAGRAPH_CAPTURE_SIZE": "192"}, "192"),
        ({"MAX_NUM_SEQS": "512", "MAX_CUDAGRAPH_CAPTURE_SIZE": ""}, None),
        ({"MAX_NUM_SEQS": "32", "MAX_CUDAGRAPH_CAPTURE_SIZE": "16"}, "16"),
    ],
)
def test_decode_graph_cap_follows_decode_batch_bound(
    tmp_path, script, devices, env, expected
):
    args = _serve_args(tmp_path, script, **devices, **env)
    if expected is None:
        assert "--max-cudagraph-capture-size" not in args
    else:
        assert args[args.index("--max-cudagraph-capture-size") + 1] == expected


def _mixed_budget(args: list[str]) -> str | None:
    if "--mixed-prefill-token-budget" not in args:
        assert "--enable-mixed-batch" not in args
        return None
    assert "--enable-mixed-batch" in args
    return args[args.index("--mixed-prefill-token-budget") + 1]


@pytest.mark.parametrize("script, devices", SERVE_SCRIPTS)
def test_mixed_rounds_default_on_with_mtp(tmp_path, script, devices):
    model = _checkpoint(tmp_path / "model", config_layers=1, weights="index")
    run = lambda **env: _serve_args(  # noqa: E731
        tmp_path, script, **{"MODEL_PATH": str(model), **devices, **env}
    )
    assert _mixed_budget(run()) == "4096"
    assert _mixed_budget(run(MIXED_PREFILL_TOKEN_BUDGET="2048")) == "2048"
    assert _mixed_budget(run(MIXED_PREFILL_TOKEN_BUDGET="0")) is None
    # Mixed rounds are tied to the MTP default: off without MTP.
    assert _mixed_budget(run(ENABLE_MTP="0")) is None
    bare = _checkpoint(tmp_path / "bare", config_layers=None, weights="index")
    assert _mixed_budget(run(MODEL_PATH=str(bare))) is None
    # An explicit mixed-batch flag replaces the default and is kept once.
    for extra in ("--disable-mixed-batch", "--mixed-prefill-token-budget 1024"):
        args = run(EXTRA_SERVE_ARGS=extra)
        assert args.count("--mixed-prefill-token-budget") == extra.count("budget")
        assert "--enable-mixed-batch" not in args


SCRIPT_V41_FLASH = SCRIPTS / "deepseek-v4.1-flash-1017.sh"


def _v41_flash_argv(
    tmp_path: pathlib.Path, arch: str, gpu_mem_mib: int, **env: str
) -> list[str]:
    """The ``tokenspeed serve`` argv the shared V4.1-Flash script builds.

    The script runs for real. ``tokenspeed`` prints its arguments one per line,
    and ``nvidia-smi`` (the script reads the GPU memory from it) reports
    ``gpu_mem_mib``. ``arch`` goes in through ``TOKENSPEED_CUDA_ARCH``.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "tokenspeed": 'printf "%s\\n" "$@"',
        "nvidia-smi": f"echo {gpu_mem_mib}",
    }.items():
        exe = bin_dir / name
        exe.write_text(f"#!/usr/bin/env bash\n{body}\n")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "VENV_DIR": str(tmp_path / "no-venv"),
        "MODEL_PATH": "ckpt",
        "HOST_PORT": "1",
        "TOKENSPEED_CUDA_ARCH": arch,
        **env,
    }
    out = subprocess.run(
        ["bash", str(SCRIPT_V41_FLASH)],
        env=run_env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def _v41_flash_expected(
    tp: int,
    *,
    cudagraph_cap: str | None,
    engram: bool,
    moe: str | None,
    expert_parallel: bool,
    experts128: bool,
) -> list[str]:
    argv = [
        "serve", "ckpt",
        "--served-model-name", "test",
        "--host", "0.0.0.0",
        "--port", "1",
        "--trust-remote-code",
        "--tensor-parallel-size", str(tp),
        "--dtype", "bfloat16",
        "--max-model-len", "32768",
        "--max-total-tokens", "262144",
        "--max-num-seqs", "32",
        "--chunked-prefill-size", "8192",
        "--enable-prefix-caching",
    ]  # fmt: skip
    if cudagraph_cap:
        argv += ["--max-cudagraph-capture-size", cudagraph_cap]
    argv.append("--disable-kvstore")
    if experts128:
        experts = SCRIPTS / "deepseek-v4.1-flash-1017_experts128.json"
        argv += [
            "--hf-overrides",
            '{"n_routed_experts": 128, "num_checkpoint_experts": 384, '
            f'"routed_expert_ids_file": "{experts.resolve()}"}}',
        ]
    if engram:
        argv += ["--engram-host-table", "--engram-host-table-layout", "sharded"]
    if moe:
        argv += ["--moe-backend", moe]
    if expert_parallel:
        argv.append("--enable-expert-parallel")
    argv += [
        "--speculative-algorithm", "DSPARK",
        "--reasoning-parser", "deepseek_v41",
        "--tool-call-parser", "deepseek_v41",
    ]  # fmt: skip
    return argv


# Baseline of the shared script's argv for every platform except Hopper, which
# has its own launcher: (arch, GPU MiB, env, expected). A TP=2 launch on a
# 96 GiB SM12x card serves 128 of 384 routed experts.
V41_FLASH_CASES = [
    pytest.param(
        "sm120", 97887, {},
        dict(tp=2, cudagraph_cap=None, engram=True, moe=None,
             expert_parallel=False, experts128=True),
        id="sm120-default",
    ),
    pytest.param(
        "sm121", 97887, {},
        dict(tp=2, cudagraph_cap=None, engram=True, moe=None,
             expert_parallel=False, experts128=True),
        id="sm121-default",
    ),
    pytest.param(
        "sm120", 97887, {"CUDA_DEVICES": "0,1,2,3"},
        dict(tp=4, cudagraph_cap=None, engram=True, moe=None,
             expert_parallel=False, experts128=False),
        id="sm120-tp4",
    ),
    pytest.param(
        "sm120", 97887, {"TENSOR_PARALLEL_SIZE": "4", "CUDA_DEVICES": "4,5,6,7"},
        dict(tp=4, cudagraph_cap=None, engram=True, moe=None,
             expert_parallel=False, experts128=False),
        id="sm120-tp4-other-devices",
    ),
    pytest.param(
        "sm100", 183359, {},
        dict(tp=4, cudagraph_cap="32", engram=False, moe="mega_moe",
             expert_parallel=True, experts128=False),
        id="sm100-default",
    ),
    pytest.param(
        "sm103", 183359, {"CUDA_DEVICES": "0,1"},
        dict(tp=2, cudagraph_cap="32", engram=False, moe="mega_moe",
             expert_parallel=True, experts128=False),
        id="sm103-tp2",
    ),
    pytest.param(
        "sm100", 183359, {"MOE_BACKEND": "marlin", "CUDA_DEVICES": "2,3,4,5"},
        dict(tp=4, cudagraph_cap="32", engram=False, moe="marlin",
             expert_parallel=False, experts128=False),
        id="sm100-marlin",
    ),
]  # fmt: skip


@pytest.mark.parametrize("arch, gpu_mem_mib, env, expected", V41_FLASH_CASES)
def test_shared_v41_flash_script_argv_is_unchanged(
    tmp_path, arch, gpu_mem_mib, env, expected
):
    argv = _v41_flash_argv(tmp_path, arch, gpu_mem_mib, **env)
    assert argv == _v41_flash_expected(**expected)


SCRIPT_V41_FLASH_H200 = SCRIPTS / "deepseek-v4.1-flash-1017-h200.sh"


def _v41_flash_h200_run(
    tmp_path: pathlib.Path, compute_cap: str = "9.0", **env: str
) -> subprocess.CompletedProcess:
    """Run the H200 launcher with a ``tokenspeed`` that prints its arguments.

    ``nvidia-smi`` (the script reads the first GPU's compute capability from
    it) reports ``compute_cap``.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin" / "activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
    for path, body in {
        venv
        / "bin"
        / "tokenspeed": 'printf "%s\\n" "$@"\necho "${PYTORCH_ALLOC_CONF-unset}" > "$TMPDIR/alloc_conf"\n'
        'echo "${NCCL_NET_PLUGIN-unset}" > "$TMPDIR/nccl_net_plugin"',
        bin_dir / "nvidia-smi": f"echo {compute_cap}",
    }.items():
        path.write_text(f"#!/usr/bin/env bash\n{body}\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    run_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "VENV_DIR": str(venv),
        "MODEL_PATH": str(ckpt),
        "HOST_PORT": "1",
        "TMPDIR": str(tmp_path),
        **env,
    }
    return subprocess.run(
        ["bash", str(SCRIPT_V41_FLASH_H200)],
        env=run_env,
        capture_output=True,
        text=True,
    )


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_h200_script_defaults_match_the_compared_vllm_limits(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert argv[:2] == ["serve", str(tmp_path / "ckpt")]
    expected = {
        "--tensor-parallel-size": "4",
        "--port": "1",
        "--max-num-seqs": "1024",
        "--chunked-prefill-size": "8192",
        "--max-cudagraph-capture-size": "512",
        "--max-model-len": "262144",
        "--max-total-tokens": "8154069",
        "--moe-backend": "deep_gemm_fp4",
        "--speculative-algorithm": "DSPARK",
        "--engram-host-table-layout": "sharded",
        "--dsv41-dspark-min-batch-size": "32",
        "--prefill-attempt-interval": "2",
        "--prefill-any-attempt-interval": "4",
        "--prefill-open-backlog-tokens": "4096",
        "--prefill-gate-min-decode-requests": "48",
        "--deepseek-v41-decode-attention-kernel": "h16",
        "--deepseek-v41-prefill-attention-kernel": "h16",
    }
    assert {name: _flag(argv, name) for name in expected} == expected
    assert "--prefill-single-round" in argv
    assert "--enable-prefix-caching" in argv
    assert "--engram-host-table" in argv
    assert "--enable-dsv41-adaptive-dspark" in argv
    assert "--enable-short-prefill-first" in argv
    assert "--deepseek-v41-decode-attention-exchange-min-tokens" not in argv


def test_h200_script_defaults_to_the_1214_checkpoint_and_served_name(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--served-model-name") == "DeepSeek-V4.1-Flash-1214"
    # The default checkpoint path must exist as a directory; with MODEL_PATH
    # unset on a host without it the launcher names the default in its error.
    env = {k: v for k, v in os.environ.items() if k != "MODEL_PATH"}
    probe = subprocess.run(
        ["bash", str(SCRIPT_V41_FLASH_H200)],
        env={**env, "VENV_DIR": str(tmp_path / "venv"), "HOST_PORT": "1"},
        capture_output=True,
        text=True,
    )
    if not pathlib.Path(
        "/workspace/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"
    ).is_dir():
        assert probe.returncode != 0
        assert (
            "MODEL_PATH='/workspace/models/deepseek-ai/DeepSeek-V4.1-Flash-1214'"
            in probe.stderr
        )


def test_h200_script_dspark_draft_sampling_modes(tmp_path):
    # Default: coupled draft + block verification with adaptive DSpark.
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--sampling-backend") == "triton_full"
    assert "--dsv41-dspark-coupled-draft" in argv
    assert "--dsv41-dspark-block-verify" in argv
    assert "--enable-dsv41-adaptive-dspark" in argv
    out = _v41_flash_h200_run(tmp_path, DSPARK_DRAFT_SAMPLING="greedy")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert "--sampling-backend" not in argv
    assert "--dsv41-dspark-coupled-draft" not in argv
    assert "--enable-dsv41-adaptive-dspark" in argv
    out = _v41_flash_h200_run(
        tmp_path, DSPARK_DRAFT_SAMPLING="coupled", ADAPTIVE_DSPARK="0"
    )
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--sampling-backend") == "triton"
    assert "--dsv41-dspark-coupled-draft" in argv
    assert "--dsv41-dspark-block-verify" not in argv
    assert "--enable-dsv41-adaptive-dspark" not in argv
    out = _v41_flash_h200_run(
        tmp_path, DSPARK_DRAFT_SAMPLING="block", ADAPTIVE_DSPARK="0"
    )
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--sampling-backend") == "triton_full"
    assert "--dsv41-dspark-coupled-draft" in argv
    assert "--dsv41-dspark-block-verify" in argv
    assert "--enable-dsv41-adaptive-dspark" not in argv
    for env, message in (
        ({"DSPARK_DRAFT_SAMPLING": "coupled"}, "needs ADAPTIVE_DSPARK=0"),
        ({"DSPARK_DRAFT_SAMPLING": "maybe"}, "must be greedy, coupled or block"),
        (
            {
                "DSPARK_DRAFT_SAMPLING": "coupled",
                "ENABLE_DSPARK": "0",
                "ADAPTIVE_DSPARK": "0",
            },
            "needs ENABLE_DSPARK=1",
        ),
    ):
        out = _v41_flash_h200_run(tmp_path, **env)
        assert out.returncode != 0
        assert message in out.stderr


def test_h200_script_lets_graph_captures_reuse_cross_stream_blocks(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    assert (
        tmp_path / "alloc_conf"
    ).read_text().strip() == "graph_capture_record_stream_reuse:True"
    out = _v41_flash_h200_run(tmp_path, PYTORCH_ALLOC_CONF="max_split_size_mb:64")
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "alloc_conf").read_text().strip() == "max_split_size_mb:64"


def test_h200_script_mixed_prefill_budget_is_opt_in(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    for flag in (
        "--enable-mixed-batch",
        "--mixed-prefill-token-budget",
        "--dsv41-dspark-mixed-draft-graph",
    ):
        assert flag not in argv
    out = _v41_flash_h200_run(tmp_path, MIXED_PREFILL_TOKEN_BUDGET="8192")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert "--enable-mixed-batch" in argv
    assert _flag(argv, "--mixed-prefill-token-budget") == "8192"
    assert "--dsv41-dspark-mixed-draft-graph" in argv
    out = _v41_flash_h200_run(
        tmp_path,
        MIXED_PREFILL_TOKEN_BUDGET="4096",
        ENABLE_DSPARK="0",
        ADAPTIVE_DSPARK="0",
        DSPARK_DRAFT_SAMPLING="greedy",
    )
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--mixed-prefill-token-budget") == "4096"
    assert "--dsv41-dspark-mixed-draft-graph" not in argv
    out = _v41_flash_h200_run(tmp_path, MIXED_PREFILL_TOKEN_BUDGET="many")
    assert out.returncode != 0
    assert "MIXED_PREFILL_TOKEN_BUDGET must be a non-negative integer" in out.stderr
    assert "--mixed-min-prefill-tokens" not in argv
    out = _v41_flash_h200_run(
        tmp_path, MIXED_PREFILL_TOKEN_BUDGET="8192", MIXED_MIN_PREFILL_TOKENS="4096"
    )
    assert out.returncode == 0, out.stderr
    assert _flag(out.stdout.splitlines(), "--mixed-min-prefill-tokens") == "4096"
    out = _v41_flash_h200_run(tmp_path, MIXED_MIN_PREFILL_TOKENS="4096")
    assert out.returncode != 0
    assert "MIXED_MIN_PREFILL_TOKENS needs MIXED_PREFILL_TOKEN_BUDGET" in out.stderr
    assert "--prefill-backlog-mixed-decode-rounds" not in argv
    out = _v41_flash_h200_run(
        tmp_path, MIXED_PREFILL_TOKEN_BUDGET="8192", MIXED_BACKLOG_DECODE_ROUNDS="0"
    )
    assert out.returncode == 0, out.stderr
    assert (
        _flag(out.stdout.splitlines(), "--prefill-backlog-mixed-decode-rounds") == "0"
    )
    out = _v41_flash_h200_run(tmp_path, MIXED_BACKLOG_DECODE_ROUNDS="1")
    assert out.returncode != 0
    assert "MIXED_BACKLOG_DECODE_ROUNDS needs MIXED_PREFILL_TOKEN_BUDGET" in out.stderr


def test_h200_script_respects_overrides_and_extra_args(tmp_path):
    out = _v41_flash_h200_run(
        tmp_path,
        MAX_NUM_SEQS="64",
        MAX_CUDAGRAPH_CAPTURE_SIZE="64",
        MAX_MODEL_LEN="32768",
        MOE_BACKEND="triton",
        CUDA_DEVICES="4,5,6,7",
        EXTRA_SERVE_ARGS="--allow-reload-forward",
    )
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--max-num-seqs") == "64"
    assert _flag(argv, "--max-cudagraph-capture-size") == "64"
    assert _flag(argv, "--max-model-len") == "32768"
    assert _flag(argv, "--moe-backend") == "triton"
    assert argv[-1] == "--allow-reload-forward"


def test_h200_script_keeps_the_aws_nccl_plugin_out_unless_overridden(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "nccl_net_plugin").read_text().strip() == "none"
    out = _v41_flash_h200_run(tmp_path, NCCL_NET_PLUGIN="ofi")
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "nccl_net_plugin").read_text().strip() == "ofi"


def test_h200_script_accepts_tp8_on_eight_devices(tmp_path):
    out = _v41_flash_h200_run(
        tmp_path, TENSOR_PARALLEL_SIZE="8", CUDA_DEVICES="0,1,2,3,4,5,6,7"
    )
    assert out.returncode == 0, out.stderr
    assert _flag(out.stdout.splitlines(), "--tensor-parallel-size") == "8"


def test_h200_script_refuses_a_used_port_and_a_missing_checkpoint(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = str(listener.getsockname()[1])
        out = _v41_flash_h200_run(tmp_path, HOST_PORT=port)
    assert out.returncode != 0
    assert out.stdout == ""
    assert f"port {port} is already in use" in out.stderr
    missing = str(tmp_path / "no-such-checkpoint")
    out = _v41_flash_h200_run(tmp_path, MODEL_PATH=missing)
    assert out.returncode != 0
    assert out.stdout == ""
    assert f"MODEL_PATH='{missing}' is not a directory" in out.stderr


def test_h200_script_decode_attention_exchange_needs_flashmla(tmp_path):
    out = _v41_flash_h200_run(
        tmp_path,
        DECODE_ATTN_KERNEL="flashmla",
        DECODE_ATTN_EXCHANGE_MIN_TOKENS="1024",
    )
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--deepseek-v41-decode-attention-exchange-min-tokens") == "1024"
    assert _flag(argv, "--deepseek-v41-decode-attention-kernel") == "flashmla"
    # The default h16 kernel excludes the exchange.
    out = _v41_flash_h200_run(tmp_path, DECODE_ATTN_EXCHANGE_MIN_TOKENS="1024")
    assert out.returncode != 0
    assert "excludes" in out.stderr


def test_h200_script_decode_attention_kernel_flashmla_opt_out(tmp_path):
    out = _v41_flash_h200_run(tmp_path, DECODE_ATTN_KERNEL="flashmla")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--deepseek-v41-decode-attention-kernel") == "flashmla"
    assert "--deepseek-v41-decode-attention-exchange-min-tokens" not in argv


def test_h200_script_prefill_attention_kernel_flashmla_opt_out(tmp_path):
    out = _v41_flash_h200_run(tmp_path, PREFILL_ATTN_KERNEL="flashmla")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--deepseek-v41-prefill-attention-kernel") == "flashmla"


def test_h200_script_prefill_gate_opt_out(tmp_path):
    out = _v41_flash_h200_run(tmp_path, PREFILL_GATE="0")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    for flag in (
        "--prefill-attempt-interval",
        "--prefill-any-attempt-interval",
        "--prefill-single-round",
        "--prefill-open-backlog-tokens",
        "--prefill-gate-min-decode-requests",
    ):
        assert flag not in argv


def test_h200_script_backlog_decode_rounds_default_and_override(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    assert _flag(out.stdout.splitlines(), "--prefill-backlog-decode-rounds") == "2"
    out = _v41_flash_h200_run(tmp_path, PREFILL_BACKLOG_DECODE_ROUNDS="0")
    assert out.returncode == 0, out.stderr
    assert "--prefill-backlog-decode-rounds" not in out.stdout.splitlines()
    out = _v41_flash_h200_run(tmp_path, PREFILL_GATE="0")
    assert out.returncode == 0, out.stderr
    assert "--prefill-backlog-decode-rounds" not in out.stdout.splitlines()
    out = _v41_flash_h200_run(
        tmp_path, PREFILL_BACKLOG_DECODE_ROUNDS="3", PREFILL_GATE="0"
    )
    assert out.returncode != 0
    assert "needs PREFILL_GATE=1" in out.stderr


def test_h200_script_backlog_small_batch_rounds_flags(tmp_path):
    out = _v41_flash_h200_run(tmp_path)
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--prefill-backlog-small-batch-requests") == "24"
    assert _flag(argv, "--prefill-backlog-small-batch-decode-rounds") == "3"
    out = _v41_flash_h200_run(tmp_path, PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="0")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert "--prefill-backlog-small-batch-requests" not in argv
    assert "--prefill-backlog-small-batch-decode-rounds" not in argv
    out = _v41_flash_h200_run(tmp_path, PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="16")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert _flag(argv, "--prefill-backlog-small-batch-requests") == "16"
    assert _flag(argv, "--prefill-backlog-small-batch-decode-rounds") == "3"
    # Without backlog rounds (or the gate) there is nothing to shorten: the default is off.
    for env in ({"PREFILL_BACKLOG_DECODE_ROUNDS": "0"}, {"PREFILL_GATE": "0"}):
        out = _v41_flash_h200_run(tmp_path, **env)
        assert out.returncode == 0, out.stderr
        assert "--prefill-backlog-small-batch-requests" not in out.stdout.splitlines()
    out = _v41_flash_h200_run(
        tmp_path,
        PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="24",
        PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS="4",
    )
    assert (
        _flag(out.stdout.splitlines(), "--prefill-backlog-small-batch-decode-rounds")
        == "4"
    )
    out = _v41_flash_h200_run(
        tmp_path,
        PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="24",
        PREFILL_BACKLOG_DECODE_ROUNDS="0",
    )
    assert out.returncode != 0
    assert "needs PREFILL_BACKLOG_DECODE_ROUNDS >= 1" in out.stderr
    out = _v41_flash_h200_run(
        tmp_path,
        PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="24",
        PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS="0",
    )
    assert out.returncode != 0
    assert "PREFILL_BACKLOG_SMALL_BATCH_DECODE_ROUNDS must be >= 1" in out.stderr
    out = _v41_flash_h200_run(tmp_path, PREFILL_BACKLOG_SMALL_BATCH_REQUESTS="x")
    assert out.returncode != 0
    assert "must be a non-negative integer" in out.stderr


def test_h200_script_adaptive_and_short_first_opt_out(tmp_path):
    out = _v41_flash_h200_run(tmp_path, ADAPTIVE_DSPARK="0", SHORT_PREFILL_FIRST="0")
    assert out.returncode == 0, out.stderr
    argv = out.stdout.splitlines()
    assert "--speculative-algorithm" in argv
    for flag in (
        "--enable-dsv41-adaptive-dspark",
        "--dsv41-dspark-min-batch-size",
    ):
        assert flag not in argv
    assert "--enable-short-prefill-first" not in argv
    assert "--dsv41-dspark-max-step-fraction" not in argv
    # Without DSpark the adaptive and block defaults must be turned off explicitly.
    out = _v41_flash_h200_run(
        tmp_path, ENABLE_DSPARK="0", ADAPTIVE_DSPARK="0", DSPARK_DRAFT_SAMPLING="greedy"
    )
    assert out.returncode == 0, out.stderr
    assert "--speculative-algorithm" not in out.stdout.splitlines()


@pytest.mark.parametrize(
    "compute_cap, env",
    [
        ("12.0", {}),
        ("9.0", {"ENABLE_DSPARK": "0"}),
        ("9.0", {"ADAPTIVE_DSPARK": "2"}),
        ("9.0", {"PREFILL_GATE": "2"}),
        ("9.0", {"DECODE_ATTN_EXCHANGE_MIN_TOKENS": "-1"}),
        ("9.0", {"DECODE_ATTN_KERNEL": "triton"}),
        ("9.0", {"PREFILL_ATTN_KERNEL": "triton"}),
        ("9.0", {"TENSOR_PARALLEL_SIZE": "2", "CUDA_DEVICES": "0,1"}),
        ("9.0", {"CUDA_DEVICES": "0,1"}),
    ],
    ids=[
        "not-sm90",
        "adaptive-without-dspark",
        "adaptive-not-0-or-1",
        "prefill-gate-not-0-or-1",
        "decode-exchange-not-a-count",
        "decode-kernel-unknown",
        "prefill-kernel-unknown",
        "tp2",
        "device-count-mismatch",
    ],
)
def test_h200_script_refuses_unsupported_launches(tmp_path, compute_cap, env):
    out = _v41_flash_h200_run(tmp_path, compute_cap, **env)
    assert out.returncode != 0
    assert out.stdout == ""
    assert "ERROR" in out.stderr

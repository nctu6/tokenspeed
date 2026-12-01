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

"""``scripts/qwen3.8-27b.sh``: which speculative decoding the checkpoints
select and which serve flags each choice passes.

CPU-only. The script runs for real; only the ``tokenspeed`` executable in a
throwaway venv is replaced by one that prints its arguments.
"""

import json
import os
import pathlib
import stat
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "qwen3.8-27b.sh"


def _serve_args(tmp_path: pathlib.Path, **env: str) -> list[str]:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin" / "activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
    exe = venv / "bin" / "tokenspeed"
    exe.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    run_env = {
        "PATH": os.environ["PATH"],
        "VENV_DIR": str(venv),
        "MODEL_PATH": str(tmp_path / "no-such-target"),
        "DRAFT_MODEL_PATH": str(tmp_path / "no-such-draft"),
        "DFLASH_MODEL_PATH": str(tmp_path / "no-such-dflash"),
        "HOST_PORT": "1",
        **env,
    }
    out = subprocess.run(
        ["bash", str(SCRIPT)], env=run_env, capture_output=True, text=True, check=True
    )
    return out.stdout.split()


def _flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


def _eagle4_draft(root: pathlib.Path) -> pathlib.Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLMEagle4"]})
    )
    (root / "model.safetensors").write_bytes(b"")
    return root


def _mtp_target(root: pathlib.Path) -> pathlib.Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"text_config": {"mtp_num_hidden_layers": 1}})
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "model-00001.safetensors"}})
    )
    return root


def _dflash_draft(root: pathlib.Path, block_size: int) -> pathlib.Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"dflash_config": {"block_size": block_size}})
    )
    return root


def test_eagle4_static_chain_by_default(tmp_path):
    draft = _eagle4_draft(tmp_path / "draft")
    target = _mtp_target(tmp_path / "target")
    args = _serve_args(tmp_path, DRAFT_MODEL_PATH=str(draft), MODEL_PATH=str(target))
    assert _flag(args, "--speculative-algorithm") == "EAGLE4"
    assert _flag(args, "--speculative-draft-model-path") == str(draft)
    assert _flag(args, "--speculative-eagle-topk") == "1"
    assert _flag(args, "--speculative-num-steps") == "7"
    assert _flag(args, "--speculative-num-draft-tokens") == "8"
    # A static chain keeps the engine's attention choice; the cache is bf16.
    assert "--attention-backend" not in args
    assert _flag(args, "--kv-cache-dtype") == "auto"
    assert "--speculative-exec-mode" not in args


def test_eagle4_draft_tree_runs_on_the_tree_attention_path(tmp_path):
    draft = _eagle4_draft(tmp_path / "draft")
    args = _serve_args(
        tmp_path,
        DRAFT_MODEL_PATH=str(draft),
        EAGLE4_TOPK="4",
        EAGLE4_NUM_STEPS="4",
        EAGLE4_NUM_DRAFT_TOKENS="16",
    )
    assert _flag(args, "--speculative-eagle-topk") == "4"
    # The draft tree path verifies on mha over a bf16 cache.
    assert _flag(args, "--attention-backend") == "mha"
    assert _flag(args, "--kv-cache-dtype") == "auto"


def test_eagle4_harness_rounds_read_the_measured_cost_data(tmp_path):
    draft = _eagle4_draft(tmp_path / "draft")
    args = _serve_args(
        tmp_path,
        DRAFT_MODEL_PATH=str(draft),
        EAGLE4_NUM_STEPS="15",
        EAGLE4_NUM_DRAFT_TOKENS="16",
        EAGLE4_DATA_PATH="/costs",
    )
    assert _flag(args, "--speculative-exec-mode") == "0"
    assert _flag(args, "--speculative-data-path") == "/costs"
    assert _flag(args, "--speculative-compute-intensity") == "chain_intensity"
    # A harness chain still runs on the draft tree path.
    assert _flag(args, "--attention-backend") == "mha"
    assert _flag(args, "--kv-cache-dtype") == "auto"


def test_mtp_without_an_eagle4_draft_and_off_without_either(tmp_path):
    target = _mtp_target(tmp_path / "target")
    args = _serve_args(tmp_path, MODEL_PATH=str(target))
    assert _flag(args, "--speculative-algorithm") == "MTP"
    assert _flag(args, "--speculative-num-steps") == "3"
    assert _flag(args, "--speculative-draft-model-path") == str(target)
    assert not any(a.startswith("--speculative") for a in _serve_args(tmp_path))


def test_dflash_verify_width_follows_the_checkpoint_block_size(tmp_path):
    dflash = _dflash_draft(tmp_path / "dflash", block_size=8)
    args = _serve_args(tmp_path, SPECULATIVE="dflash", DFLASH_MODEL_PATH=str(dflash))
    assert _flag(args, "--speculative-algorithm") == "DFLASH"
    assert _flag(args, "--speculative-num-steps") == "7"
    assert _flag(args, "--speculative-num-draft-tokens") == "8"


def test_suffix_decoding_needs_no_draft_weights(tmp_path):
    args = _serve_args(tmp_path, SPECULATIVE="suffix", SUFFIX_NUM_DRAFT_TOKENS="6")
    assert _flag(args, "--speculative-algorithm") == "SUFFIX"
    assert _flag(args, "--speculative-num-draft-tokens") == "7"
    assert "--speculative-draft-model-path" not in args


@pytest.mark.parametrize("mode", ["eagle4", "mtp", "dflash"])
def test_forced_mode_requires_its_weights(tmp_path, mode):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _serve_args(tmp_path, SPECULATIVE=mode)
    assert f"SPECULATIVE={mode}" in exc.value.stderr


def test_explicit_speculative_flags_replace_the_default(tmp_path):
    draft = _eagle4_draft(tmp_path / "draft")
    args = _serve_args(
        tmp_path,
        DRAFT_MODEL_PATH=str(draft),
        EXTRA_SERVE_ARGS="--speculative-algorithm MTP",
    )
    assert args.count("--speculative-algorithm") == 1
    assert _flag(args, "--speculative-algorithm") == "MTP"
    with pytest.raises(subprocess.CalledProcessError):
        _serve_args(
            tmp_path,
            SPECULATIVE="eagle4",
            DRAFT_MODEL_PATH=str(draft),
            EXTRA_SERVE_ARGS="--speculative-algorithm MTP",
        )

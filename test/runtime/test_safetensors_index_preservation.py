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
"""Generic safetensors loading: the file-level index filter and the iterator.

Baseline to preserve while the DeepSeek V4.1 overlay checkpoint gets its own
per-tensor index handling. Small synthetic safetensors files stand in for a
checkpoint; nothing here is V4.1 specific.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import pytest  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from tokenspeed.runtime.model_loader.weight_utils import (  # noqa: E402
    filter_duplicate_safetensors_files,
    safetensors_weights_iterator,
)

INDEX = "model.safetensors.index.json"


def _write(root: pathlib.Path, name: str, tensors: dict[str, float]) -> str:
    path = root / name
    save_file({k: torch.full((2,), v) for k, v in tensors.items()}, str(path))
    return str(path)


def _index(root: pathlib.Path, weight_map: dict[str, str]) -> None:
    (root / INDEX).write_text(json.dumps({"weight_map": weight_map}))


def _load(files: list[str]) -> list[tuple[str, float]]:
    weights = safetensors_weights_iterator(
        files,
        local_rank=0,
        local_world_size=1,
        shared_weight_name_filter=None,
    )
    return sorted((name, float(tensor[0])) for name, tensor in weights)


def test_checkpoint_without_an_index_keeps_every_file_and_tensor(tmp_path):
    files = [
        _write(tmp_path, "a.safetensors", {"x": 1.0}),
        _write(tmp_path, "b.safetensors", {"y": 2.0}),
    ]
    assert filter_duplicate_safetensors_files(files, str(tmp_path), INDEX) == files
    assert _load(files) == [("x", 1.0), ("y", 2.0)]


def test_a_consolidated_duplicate_outside_the_index_is_dropped(tmp_path):
    shard = _write(tmp_path, "model-00001.safetensors", {"x": 1.0, "y": 2.0})
    duplicate = _write(tmp_path, "consolidated.safetensors", {"x": 9.0, "y": 9.0})
    _index(tmp_path, {"x": "model-00001.safetensors", "y": "model-00001.safetensors"})
    kept = filter_duplicate_safetensors_files([shard, duplicate], str(tmp_path), INDEX)
    assert kept == [shard]
    assert _load(kept) == [("x", 1.0), ("y", 2.0)]


@pytest.mark.parametrize("index_order", ["a_first", "b_first"])
def test_every_file_named_by_the_index_is_kept_whole(tmp_path, index_order):
    """The filter works per file: a tensor present in two indexed files is read
    from both, whichever file the index names for it."""
    a = _write(tmp_path, "a.safetensors", {"x": 1.0, "only_a": 3.0})
    b = _write(tmp_path, "b.safetensors", {"x": 2.0, "only_b": 4.0})
    weight_map = {"x": "a.safetensors", "only_a": "a.safetensors"}
    weight_map["only_b"] = "b.safetensors"
    if index_order == "b_first":
        weight_map["x"] = "b.safetensors"
    _index(tmp_path, weight_map)
    kept = filter_duplicate_safetensors_files([a, b], str(tmp_path), INDEX)
    assert kept == [a, b]
    assert _load(kept) == [
        ("only_a", 3.0),
        ("only_b", 4.0),
        ("x", 1.0),
        ("x", 2.0),
    ]


def test_modelopt_input_scales_file_outside_the_index_is_kept(tmp_path):
    shard = _write(tmp_path, "model-00001.safetensors", {"x": 1.0})
    scales = _write(tmp_path, "input_scales.safetensors", {"x.input_scale": 0.5})
    _index(tmp_path, {"x": "model-00001.safetensors"})
    kept = filter_duplicate_safetensors_files([shard, scales], str(tmp_path), INDEX)
    assert kept == [shard, scales]

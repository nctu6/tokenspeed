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
"""An overlay checkpoint (BF16 overrides of FP8 tensors) loads by its index.

The fixture mirrors the DeepSeek V4.1 rft1 layout with small safetensors
files: an original shard holding FP8 copies and their ``.scale`` tensors, an
override file holding BF16 copies, and an index that names the override for
the overridden tensors and omits their ``.scale``.
"""

import json
import os
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.loader import DefaultModelLoader

INDEX = "model.safetensors.index.json"


class _IndexedOverlay(torch.nn.Module):
    checkpoint_tensors_from_index = True

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        return not name.startswith("engram.")


class _PlainModel(torch.nn.Module):
    pass


def _write_overlay(root, *, drop_override: str | None = None) -> None:
    """Original shard + BF16 override; ``drop_override`` removes one override
    tensor from its file while the index still names it."""
    save_file(
        {
            "wkv.weight": torch.full((2,), 1.0, dtype=torch.float32),
            "wkv.scale": torch.full((2,), 7.0),  # orphan: not in the index
            "wo_a.weight": torch.full((2,), 2.0),
            "wo_a.scale": torch.full((2,), 3.0),
            "engram.embed": torch.full((2,), 9.0),
        },
        str(root / "model-00001.safetensors"),
    )
    override = {
        "wkv.weight": torch.full((2,), 5.0, dtype=torch.bfloat16),
        "shared.w1.weight": torch.full((2,), 6.0, dtype=torch.bfloat16),
    }
    if drop_override is not None:
        del override[drop_override]
    save_file(override, str(root / "model-rft1-bf16.safetensors"))
    (root / INDEX).write_text(
        json.dumps(
            {
                "weight_map": {
                    "wkv.weight": "model-rft1-bf16.safetensors",
                    "shared.w1.weight": "model-rft1-bf16.safetensors",
                    "wo_a.weight": "model-00001.safetensors",
                    "wo_a.scale": "model-00001.safetensors",
                    "engram.embed": "model-00001.safetensors",
                }
            }
        )
    )


def _load(root, model, *, prefetch: bool = False) -> list[tuple[str, torch.Tensor]]:
    loader = DefaultModelLoader(
        LoadConfig(load_format="auto", weight_loader_prefetch_checkpoints=prefetch)
    )
    return list(
        loader.get_checkpoint_weights(
            str(root), None, model, Mapping(rank=0, world_size=1)
        )
    )


@pytest.mark.parametrize("prefetch", [False, True])
def test_each_tensor_comes_from_the_file_the_index_names(tmp_path, prefetch):
    _write_overlay(tmp_path)
    loaded = _load(tmp_path, _IndexedOverlay(), prefetch=prefetch)
    names = [name for name, _ in loaded]
    assert sorted(names) == [
        "shared.w1.weight",
        "wkv.weight",
        "wo_a.scale",
        "wo_a.weight",
    ]
    tensors = dict(loaded)
    assert tensors["wkv.weight"].dtype == torch.bfloat16
    assert float(tensors["wkv.weight"][0]) == 5.0
    assert float(tensors["wo_a.weight"][0]) == 2.0


def test_an_indexed_tensor_missing_from_its_file_fails_explicitly(tmp_path):
    _write_overlay(tmp_path, drop_override="shared.w1.weight")
    with pytest.raises(ValueError, match="shared.w1.weight"):
        _load(tmp_path, _IndexedOverlay())


def test_an_unindexed_tensor_missing_from_every_file_is_not_expected(tmp_path):
    """Rejected names (here the engram table) are not required to exist."""
    _write_overlay(tmp_path)
    save_file(
        {"wo_a.weight": torch.full((2,), 2.0), "wo_a.scale": torch.full((2,), 3.0)},
        str(tmp_path / "model-00001.safetensors"),
    )
    names = {name for name, _ in _load(tmp_path, _IndexedOverlay())}
    assert "engram.embed" not in names


def test_a_checkpoint_without_an_index_loads_every_tensor(tmp_path):
    save_file({"a": torch.ones(2)}, str(tmp_path / "a.safetensors"))
    save_file({"b": torch.ones(2)}, str(tmp_path / "b.safetensors"))
    loaded = _load(tmp_path, _IndexedOverlay())
    assert sorted(name for name, _ in loaded) == ["a", "b"]


def test_a_model_that_does_not_opt_in_still_reads_whole_files(tmp_path):
    _write_overlay(tmp_path)
    names = sorted(name for name, _ in _load(tmp_path, _PlainModel()))
    assert names.count("wkv.weight") == 2
    assert "wkv.scale" in names

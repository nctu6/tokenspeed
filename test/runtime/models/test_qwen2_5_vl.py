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

"""Qwen2.5-VL: the window order and the vision tower match HuggingFace's."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLVisionConfig,
)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
)

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.model_loader.weight_utils import (  # noqa: E402
    default_weight_loader,
)
from tokenspeed.runtime.models.qwen2_5_vl import (  # noqa: E402
    Qwen2_5_VisionTransformer,
    window_index,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

# Grids [t, h, w] in patches: one window-aligned image, one with partial
# windows on both edges, one two frames deep.
GRIDS = [[1, 16, 16], [1, 12, 20], [2, 8, 4]]


def _vision_config() -> Qwen2_5_VLVisionConfig:
    return Qwen2_5_VLVisionConfig(
        depth=4,
        hidden_size=64,
        intermediate_size=96,
        num_heads=4,
        in_channels=3,
        out_hidden_size=48,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
        window_size=112,
        fullatt_block_indexes=[1, 3],
    )


def test_window_order_matches_huggingface():
    config = _vision_config()
    hf = SimpleNamespace(
        window_size=config.window_size,
        spatial_merge_size=config.spatial_merge_size,
        patch_size=config.patch_size,
        spatial_merge_unit=config.spatial_merge_size**2,
    )
    expected_order, expected_indptr = (
        Qwen2_5_VisionTransformerPretrainedModel.get_window_index(
            hf, torch.tensor(GRIDS)
        )
    )
    order, indptr = window_index(
        GRIDS,
        window_size=config.window_size,
        merge=config.spatial_merge_size,
        patch_size=config.patch_size,
    )
    assert order.tolist() == expected_order.tolist()
    assert (
        indptr.tolist()
        == torch.unique_consecutive(torch.tensor(expected_indptr)).tolist()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the tower runs on CUDA")
def test_vision_tower_matches_huggingface(monkeypatch):
    config = _vision_config()
    torch.manual_seed(0)
    reference = Qwen2_5_VisionTransformerPretrainedModel._from_config(
        config, dtype=torch.bfloat16
    ).cuda()
    for p in reference.parameters():
        torch.nn.init.normal_(p, std=0.05)

    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            tower = Qwen2_5_VisionTransformer(config, mapping, "visual", None)
    finally:
        torch.set_default_dtype(old)
    params = dict(tower.named_parameters())
    for name, tensor in reference.state_dict().items():
        name = name.replace("attn.qkv.", "attn.qkv_proj.").replace(
            "patch_embed.proj.", "patch_embed."
        )
        for single, fused, shard in (
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        ):
            if single in name:
                name = name.replace(single, fused)
                params[name].weight_loader(params[name], tensor, shard)
                break
        else:
            loader = getattr(params[name], "weight_loader", default_weight_loader)
            loader(params[name], tensor)

    patches = sum(t * h * w for t, h, w in GRIDS)
    pixels = torch.randn(patches, 3 * 2 * 14 * 14, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = reference(pixels, grid_thw=torch.tensor(GRIDS, device="cuda"))
        expected = getattr(expected, "pooler_output", expected)
        actual = tower(pixels, GRIDS)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the tower runs on CUDA")
def test_a_repeated_grid_replays_a_graph_with_the_eager_result(monkeypatch):
    config = _vision_config()
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            tower = Qwen2_5_VisionTransformer(config, mapping, "visual", None)
    finally:
        torch.set_default_dtype(old)
    torch.manual_seed(0)
    for p in tower.parameters():
        torch.nn.init.normal_(p, std=0.05)
    grids = [GRIDS[1], GRIDS[0], GRIDS[1]]
    patches = sum(t * h * w for t, h, w in grids)
    pixels = torch.randn(patches, 3 * 2 * 14 * 14, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = tower._run(pixels, tower._metadata(grids))
        # The first call sees GRIDS[1] twice: its second image is captured.
        first = tower(pixels, grids)
        assert set(tower._image_graphs) == {tuple(GRIDS[1])}
        second = tower(pixels, grids)
        assert set(tower._image_graphs) == {tuple(GRIDS[0]), tuple(GRIDS[1])}
        # The replayed output is a copy: a later replay leaves it as it was.
        third = tower(pixels.flip(0), grids)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    assert not torch.equal(third, second)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)


def _image_item(start: int, grid: list[int]):
    from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem

    t, h, w = grid
    tokens = t * (h // 2) * (w // 2)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        model_specific_data={"image_grid_thw": torch.tensor([grid])},
    )
    item.offsets = [(start, start + tokens - 1)]
    return item, tokens


def test_engine_derived_positions_match_huggingface_rope_index():
    from tokenspeed.runtime.layers.rotary_embedding import MRotaryEmbedding
    from tokenspeed.runtime.multimodal.mrope import derive_image_mrope_positions

    vision_start, image = 151652, 151655
    # text, image [1, 8, 12], text, image [1, 4, 4], text
    ids, items = [1, 2, 3, vision_start], []
    for grid in ([1, 8, 12], [1, 4, 4]):
        item, tokens = _image_item(len(ids), grid)
        items.append(item)
        ids += [image] * tokens + [9, 10, vision_start]
    ids += [11, 12, 13]
    expected, expected_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=2,
        image_token_id=image,
        video_token_id=151656,
        vision_start_token_id=vision_start,
        model_type="qwen2_5_vl",
        tokens_per_second=2,
        input_ids=torch.tensor([ids]),
        image_grid_thw=torch.tensor([[1, 8, 12], [1, 4, 4]]),
        video_grid_thw=None,
    )
    expected = expected.squeeze(1)
    positions, delta = derive_image_mrope_positions(items, spatial_merge_size=2)
    last = positions.shape[1]
    assert torch.equal(positions, expected[:, :last])
    # Every later token sits at its index plus the delta.
    tail = torch.arange(last, len(ids)) + delta
    assert torch.equal(expected[:, last:], tail.unsqueeze(0).expand(3, -1))
    assert delta == int(expected_delta.flatten()[0])


def test_engine_derived_models_tell_the_gateway_positions_are_not_owed():
    from tokenspeed.runtime.multimodal.mrope import ENGINE_DERIVED_MROPE_ARCHITECTURES
    from tokenspeed.runtime.multimodal.mrope_facts import (
        _ENGINE_DERIVED_MROPE_ARCHITECTURES,
        mrope_facts,
    )

    assert ENGINE_DERIVED_MROPE_ARCHITECTURES == _ENGINE_DERIVED_MROPE_ARCHITECTURES
    rope = {"rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]}}
    vision = {"spatial_merge_size": 2}
    qwen25 = {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        **rope,
        "vision_config": vision,
    }
    qwen35 = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        **rope,
        "vision_config": vision,
    }
    assert mrope_facts(qwen25)["mrope_positions"] is False
    assert mrope_facts(qwen35)["mrope_positions"] is True

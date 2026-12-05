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

"""LoRA on eager encoder towers: per-adapter encoder calls and deltas."""

from __future__ import annotations

import json
import math

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tokenspeed.runtime.layers.linear import QKVParallelLinear
from tokenspeed.runtime.lora.adapter import load_peft_adapter
from tokenspeed.runtime.lora.layer import EncoderLora, EncoderLoraHost
from tokenspeed.runtime.lora.manager import DEFAULT_STACKED_PARAMS, LoraManager
from tokenspeed.runtime.multimodal.embedder import EncoderSpec, MultimodalEmbedder
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalForwardContext,
    MultimodalInputs,
    bind_lora_adapter,
)


class _AdapterScaledEncoder(nn.Module):
    """Encodes an item as ``feature * (1 + lora_id)`` and records each call."""

    def __init__(self):
        super().__init__()
        self.calls: list[list[int]] = []

    def encode(self, items):
        self.calls.append([item.lora_id for item in items])
        return torch.cat([item.feature * (1 + item.lora_id) for item in items])


def test_embedder_encodes_each_adapter_separately_and_dedups_within_one():
    model = _AdapterScaledEncoder()
    text_embedding = nn.Embedding(8, 4)
    feature = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    # Three requests show the same image; two share adapter 1.
    inputs = []
    for lora_id in (1, 2, 1):
        item = MultimodalDataItem(
            modality=Modality.IMAGE, hash=5, offsets=[(1, 2)], feature=feature.clone()
        )
        mm = MultimodalInputs(mm_items=[item], im_token_id=7)
        bind_lora_adapter(mm, lora_id)
        inputs.append(mm)
    context = MultimodalForwardContext(
        mm_inputs=inputs,
        request_ids=["r0", "r1", "r2"],
        request_pool_indices=[0, 1, 2],
        extend_prefix_lens=[0, 0, 0],
        extend_seq_lens=[3, 3, 3],
        max_encoder_tokens=8192,
    )
    embeds, _ = MultimodalEmbedder().apply(
        torch.tensor([1, 7, 7] * 3),
        text_embedding,
        context,
        {Modality.IMAGE: EncoderSpec(model.encode)},
        model,
    )

    assert sorted(model.calls) == [[1], [2]]
    for request, lora_id in enumerate((1, 2, 1)):
        rows = embeds[3 * request + 1 : 3 * request + 3]
        torch.testing.assert_close(rows, feature * (1 + lora_id))


HIDDEN, VISION, VISION_FFN = 64, 32, 48


class _VisionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(VISION, VISION)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(VISION, VISION_FFN)


class _VisionLanguageModel(EncoderLoraHost, nn.Module):
    """A LoRA-able LM layer plus an HF-style vision tower (plain nn.Linear)."""

    lora_encoder_prefixes = ("vision_tower.",)

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].self_attn = nn.Module()
        self.model.layers[0].self_attn.qkv_proj = QKVParallelLinear(
            HIDDEN,
            16,
            4,
            2,
            bias=False,
            params_dtype=torch.float32,
            prefix="model.layers.0.self_attn.qkv_proj",
            tp_rank=0,
            tp_size=1,
        )
        self.vision_tower = nn.Module()
        self.vision_tower.encoder = nn.Module()
        self.vision_tower.encoder.layers = nn.ModuleList(
            [_VisionLayer(), _VisionLayer()]
        )
        self.encoder_lora: EncoderLora | None = None


def _write(path, modules, *, rank, alpha, seed):
    """PEFT adapter with Gemma 3 style names; returns {module: (A, B * scaling)}."""
    g = torch.Generator().manual_seed(seed)
    tensors, truth = {}, {}
    for name, (n_in, n_out) in modules.items():
        a = torch.randn(rank, n_in, generator=g) / math.sqrt(n_in)
        b = torch.randn(n_out, rank, generator=g) / 4
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        truth[name] = (a, b * (alpha / rank))
    path.mkdir()
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "target_modules": []}
        )
    )
    return truth


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_vision_tower_lora_applies_the_active_adapter_only(tmp_path):
    torch.manual_seed(0)
    model = _VisionLanguageModel().cuda()
    vision = {
        f"vision_tower.vision_model.encoder.layers.{i}.{leaf}": shape
        for i in range(2)
        for leaf, shape in (
            ("self_attn.q_proj", (VISION, VISION)),
            ("mlp.fc1", (VISION, VISION_FFN)),
        )
    }
    lm = {"language_model.model.layers.0.self_attn.q_proj": (HIDDEN, 64)}
    truth = _write(tmp_path / "v", {**vision, **lm}, rank=4, alpha=8, seed=1)
    _write(tmp_path / "t", lm, rank=4, alpha=4, seed=2)
    manager = LoraManager(
        model=model,
        module_path=str,
        adapters=[
            load_peft_adapter("v", str(tmp_path / "v")),
            load_peft_adapter("t", str(tmp_path / "t")),
        ],
        num_slots=2,
        max_rank=8,
        max_num_tokens=16,
        stacked_params=DEFAULT_STACKED_PARAMS,
        device=torch.device("cuda"),
    )
    assert model.encoder_lora is manager.encoder
    assert len(manager.encoder.linears) == 4
    assert list(manager.linears) == ["model.layers.0.self_attn.qkv_proj"]

    layer = model.vision_tower.encoder.layers[1]
    x = torch.randn(5, VISION, device="cuda")
    with torch.no_grad():
        base_q, base_fc1 = layer.self_attn.q_proj(x), layer.mlp.fc1(x)

        def outputs(lora_id):
            with model.encoder_lora.active(lora_id):
                return layer.self_attn.q_proj(x), layer.mlp.fc1(x)

        q, fc1 = outputs(1)
        for out, base, leaf in (
            (q, base_q, "self_attn.q_proj"),
            (fc1, base_fc1, "mlp.fc1"),
        ):
            a, b = truth[f"vision_tower.vision_model.encoder.layers.1.{leaf}"]
            expected = base + (x @ a.cuda().T) @ b.cuda().T
            torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        # Adapter "t" does not adapt the tower; id 0 is the base model.
        for lora_id in (2, 0):
            q, fc1 = outputs(lora_id)
            assert torch.equal(q, base_q) and torch.equal(fc1, base_fc1)
        # Outside an encoder call the tower is the base model.
        assert torch.equal(layer.self_attn.q_proj(x), base_q)
    with pytest.raises(KeyError):
        with model.encoder_lora.active(3):
            pass


class _EncoderLoraModel(EncoderLoraHost, nn.Module):
    lora_encoder_prefixes = ("vision_tower.",)

    def __init__(self):
        super().__init__()
        self.encoder_lora: EncoderLora | None = EncoderLora({1: 0})


def test_embeddings_from_an_encode_worker_are_refused_for_encoder_lora():
    model = _EncoderLoraModel()
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=5,
        offsets=[(1, 2)],
        encoded=torch.zeros(2, 4),
        encode_handshake={"bootstrap_room": 1},
    )
    inputs = MultimodalInputs(mm_items=[item], im_token_id=7)
    bind_lora_adapter(inputs, 1)
    context = MultimodalForwardContext(
        mm_inputs=[inputs],
        request_ids=["r0"],
        request_pool_indices=[0],
        extend_prefix_lens=[0],
        extend_seq_lens=[3],
        max_encoder_tokens=8192,
    )
    with pytest.raises(NotImplementedError, match="encode worker"):
        MultimodalEmbedder().apply(
            torch.tensor([1, 7, 7]), nn.Embedding(8, 4), context, {}, model
        )

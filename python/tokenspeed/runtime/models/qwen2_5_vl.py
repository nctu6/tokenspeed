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

"""Inference-only Qwen2.5-VL (images) compatible with HuggingFace weights.

The language model is Qwen2 with M-RoPE over (temporal, height, width)
positions. The vision tower embeds 14x14 patches (two frames deep), runs
blocks of RMSNorm, attention with 2D rotary embeddings and a gated SiLU MLP,
and merges each 2x2 patch group into one language token. Most blocks attend
within windows of ``window_size`` pixels; the ``fullatt_block_indexes``
blocks attend over the whole image. Patches are reordered window by window
before the blocks and restored after the merger. Images only: the gateway
preprocesses Qwen2.5-VL images, not videos.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from tokenspeed.runtime.configs.utils import get_rope_parameters, get_rope_theta
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.attention.mm_encoder_attention import VisionAttention
from tokenspeed.runtime.layers.conv import Conv3dLayer
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.qwen2 import (
    Qwen2Attention,
    Qwen2DecoderLayer,
    Qwen2Model,
)
from tokenspeed.runtime.models.qwen3_vision import _rot_pos_ids
from tokenspeed.runtime.multimodal.embedder import EncoderSpec, VisionEmbedder
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem
from tokenspeed.runtime.utils import add_prefix


class Qwen2_5_VLTextAttention(Qwen2Attention):
    def resolve_rotary_emb(self, config) -> nn.Module:
        # The text config carries the M-RoPE sections in its rope parameters.
        return get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=get_rope_theta(config),
            rope_scaling=get_rope_parameters(config),
        )


class Qwen2_5_VLTextDecoderLayer(Qwen2DecoderLayer):
    attention_cls = Qwen2_5_VLTextAttention


class Qwen2_5_VLTextModel(Qwen2Model):
    layer_cls = Qwen2_5_VLTextDecoderLayer


class Qwen2_5_VisionMLP(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int, mapping: Mapping, prefix: str
    ) -> None:
        super().__init__()
        vision = mapping.vision
        self.gate_up_proj = MergedColumnParallelLinear(
            dim,
            [hidden_dim, hidden_dim],
            bias=True,
            tp_rank=vision.tp_rank,
            tp_size=vision.tp_size,
            tp_group=vision.tp_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            hidden_dim,
            dim,
            bias=True,
            tp_rank=vision.tp_rank,
            tp_size=vision.tp_size,
            tp_group=vision.tp_group,
            reduce_results=True,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act(gate_up))
        return out


class Qwen2_5_VisionBlock(nn.Module):
    def __init__(
        self,
        config,
        mapping: Mapping,
        prefix: str,
        mm_attention_backend: str | None,
    ) -> None:
        super().__init__()
        dim = config.hidden_size
        self.norm1 = RMSNorm(dim, eps=1e-6)
        self.norm2 = RMSNorm(dim, eps=1e-6)
        self.attn = VisionAttention(
            embed_dim=dim,
            num_heads=config.num_heads,
            head_size=dim // config.num_heads,
            proj_bias=True,
            qkv_bias=True,
            prefix=add_prefix("attn", prefix),
            mapping=mapping,
            mm_attention_backend=mm_attention_backend,
        )
        self.mlp = Qwen2_5_VisionMLP(
            dim, config.intermediate_size, mapping, add_prefix("mlp", prefix)
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x: [patches, dim]; the attention treats the patches as one batch row
        # split into sequences by cu_seqlens.
        attn = self.attn(
            self.norm1(x),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb_cos=cos,
            rotary_pos_emb_sin=sin,
            max_seqlen=max_seqlen,
        ).squeeze(0)
        x = x + attn
        return x + self.mlp(self.norm2(x))


class Qwen2_5_VisionPatchMerger(nn.Module):
    def __init__(self, config, mapping: Mapping, prefix: str) -> None:
        super().__init__()
        vision = mapping.vision
        self.hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.ln_q = RMSNorm(config.hidden_size, eps=1e-6)
        # Checkpoint names: mlp.0 (Linear), mlp.1 (GELU), mlp.2 (Linear).
        self.mlp = nn.ModuleList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.hidden_size,
                    bias=True,
                    tp_rank=vision.tp_rank,
                    tp_size=vision.tp_size,
                    tp_group=vision.tp_group,
                    prefix=add_prefix("mlp.0", prefix),
                ),
                nn.GELU(),
                RowParallelLinear(
                    self.hidden_size,
                    config.out_hidden_size,
                    bias=True,
                    tp_rank=vision.tp_rank,
                    tp_size=vision.tp_size,
                    tp_group=vision.tp_group,
                    reduce_results=True,
                    prefix=add_prefix("mlp.2", prefix),
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_q(x).view(-1, self.hidden_size)
        x, _ = self.mlp[0](x)
        x, _ = self.mlp[2](self.mlp[1](x))
        return x


def window_index(
    grid_thw: list[list[int]], *, window_size: int, merge: int, patch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Merged-token order grouped by window, and the windows' patch indptr.

    Follows Qwen2.5-VL's ``get_window_index``: each image's merged-token grid
    is cut into ``window_size // merge // patch_size`` square windows (the
    last row and column of windows may be partial), read window by window.

    Returns:
        ``order`` (merged-token indices in window order, over all images)
        and ``indptr`` (patch offsets of the windows, empty windows dropped).
    """
    side = window_size // merge // patch_size
    order, indptr, base = [], [0], 0
    for t, h, w in grid_thw:
        gh, gw = h // merge, w // merge
        index = np.arange(t * gh * gw).reshape(t, gh, gw)
        pad_h, pad_w = -gh % side, -gw % side
        padded = np.pad(index, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=-1)
        nh, nw = (gh + pad_h) // side, (gw + pad_w) // side
        windows = padded.reshape(t, nh, side, nw, side).transpose(0, 1, 3, 2, 4)
        windows = windows.reshape(t * nh * nw, side * side)
        for window in windows:
            live = window[window >= 0]
            if live.size:
                order.append(live + base)
                indptr.append(indptr[-1] + live.size * merge * merge)
        base += t * gh * gw
    return np.concatenate(order), np.asarray(indptr, dtype=np.int32)


class Qwen2_5_VisionTransformer(nn.Module):
    def __init__(
        self,
        config,
        mapping: Mapping,
        prefix: str,
        mm_attention_backend: str | None,
    ) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.hidden_size = config.hidden_size
        self.spatial_merge_size = config.spatial_merge_size
        self.window_size = config.window_size
        self.fullatt_block_indexes = set(config.fullatt_block_indexes)
        kernel = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.patch_embed = Conv3dLayer(
            self.in_channels,
            self.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=False,
        )
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            rotary_dim=head_dim // 2,
            max_position=8192,
            base=10000.0,
            is_neox_style=True,
        )
        self.blocks = nn.ModuleList(
            [
                Qwen2_5_VisionBlock(
                    config,
                    mapping,
                    add_prefix(f"blocks.{i}", prefix),
                    mm_attention_backend,
                )
                for i in range(config.depth)
            ]
        )
        self.merger = Qwen2_5_VisionPatchMerger(
            config, mapping, add_prefix("merger", prefix)
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.weight.device

    def make_image_warmup_items(self) -> list[MultimodalDataItem]:
        side = 2 * self.spatial_merge_size * (self.window_size // self.patch_size)
        width = self.in_channels * self.temporal_patch_size * self.patch_size**2
        return [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros(side * side, width, dtype=self.dtype),
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, side, side]], dtype=torch.long)
                },
            )
        ]

    def forward(self, pixel_values: torch.Tensor, grid_thw: list[list[int]]):
        """Image features ``[merged tokens, out_hidden_size]`` in input order."""
        merge_unit = self.spatial_merge_size**2
        x = pixel_values.to(device=self.device, dtype=self.dtype).view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        x = self.patch_embed(x).view(-1, self.hidden_size)

        pos_ids = torch.cat(
            [
                _rot_pos_ids(h, w, self.spatial_merge_size).repeat(t, 1)
                for t, h, w in grid_thw
            ]
        ).to(self.device)
        cache = self.rotary_pos_emb.cos_sin_cache[
            : max(max(h, w) for _, h, w in grid_thw)
        ].to(self.device)
        cos, sin = cache.chunk(2, dim=-1)
        cos, sin = cos[pos_ids].flatten(1), sin[pos_ids].flatten(1)
        # NeoX halves at full head width, once for every block.
        cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)

        order, window_indptr = window_index(
            grid_thw,
            window_size=self.window_size,
            merge=self.spatial_merge_size,
            patch_size=self.patch_size,
        )
        order_t = torch.from_numpy(order).to(self.device)
        seq = x.shape[0]

        def by_window(t: torch.Tensor) -> torch.Tensor:
            return t.view(seq // merge_unit, merge_unit, -1)[order_t].view(seq, -1)

        x, cos, sin = by_window(x), by_window(cos), by_window(sin)
        frames = np.repeat([h * w for _, h, w in grid_thw], [t for t, _, _ in grid_thw])
        full_indptr = np.concatenate([[0], np.cumsum(frames)]).astype(np.int32)
        full = (torch.from_numpy(full_indptr).to(self.device), int(frames.max()))
        windowed = (
            torch.from_numpy(window_indptr).to(self.device),
            int(np.diff(window_indptr).max()),
        )
        for i, block in enumerate(self.blocks):
            cu_seqlens, max_seqlen = (
                full if i in self.fullatt_block_indexes else windowed
            )
            x = block(x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, cos=cos, sin=sin)
        x = self.merger(x)
        return x[torch.argsort(order_t)]


class Qwen2_5_VLForConditionalGeneration(BaseCausalLM):
    model_cls = Qwen2_5_VLTextModel
    # Every language-model sequence mixer is a PagedAttention, which honors
    # ctx.packed_decode; the vision tower runs in prefill only.
    supports_packed_decode = True

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
    ) -> None:
        text_config = config.text_config
        # Composite checkpoints keep the tie flag on the top-level config.
        text_config.tie_word_embeddings = config.tie_word_embeddings
        if getattr(text_config, "use_sliding_window", False):
            raise NotImplementedError(
                "Qwen2.5-VL checkpoints with use_sliding_window are not supported"
            )
        super().__init__(
            config=text_config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.is_multimodal_active = is_multimodal_active
        self.visual = (
            Qwen2_5_VisionTransformer(
                config.vision_config,
                mapping,
                "visual",
                mm_attention_backend,
            )
            if is_multimodal_active
            else None
        )
        self.vision_embedder = (
            VisionEmbedder(encoder_mapping=mapping.vision)
            if is_multimodal_active
            else None
        )

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        grid = torch.cat([item.image_grid_thw for item in items], dim=0)
        return self.visual(pixel_values, grid.tolist())

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        if self.visual is None:
            return {}
        return {
            Modality.IMAGE: EncoderSpec(
                self.get_image_feature,
                make_warmup_items=self.visual.make_image_warmup_items,
            )
        }

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @torch.no_grad()
    def multimodal_input_embeds(
        self,
        input_ids: torch.Tensor,
        ctx: ForwardContext,
        multimodal_context,
    ) -> torch.Tensor | None:
        """The prefill's merged text and image embeddings, or None without
        images: the seam a prefill graph replays from (``prefill_graph.py``)."""
        if (
            multimodal_context is None
            or self.vision_embedder is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
        ):
            return None
        input_embeds, model_kwargs = self.vision_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.model.embed_tokens,
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        if model_kwargs:
            raise RuntimeError("Qwen2.5-VL images must merge into the embeddings only")
        return input_embeds

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        input_embeds = self.multimodal_input_embeds(
            input_ids, ctx, kwargs.pop("multimodal_context", None)
        )
        if input_embeds is not None:
            if kwargs.get("input_embeds") is not None:
                raise RuntimeError(
                    "a prefill with images computes its own input embeddings"
                )
            kwargs["input_embeds"] = input_embeds
        # The base forward keeps only the kwargs the text model takes.
        return super().forward(ctx, input_ids, positions, **kwargs)

    def get_stacked_params_mapping(self) -> list[tuple[str, str, int | str]]:
        # Dots keep the vision tower's qkv_proj from matching v_proj.
        return [
            (".qkv_proj.", ".q_proj.", "q"),
            (".qkv_proj.", ".k_proj.", "k"),
            (".qkv_proj.", ".v_proj.", "v"),
            (".gate_up_proj.", ".gate_proj.", 0),
            (".gate_up_proj.", ".up_proj.", 1),
        ]

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs: Any
    ) -> set[str]:
        def renamed():
            for name, tensor in weights:
                if name.startswith("model.language_model."):
                    name = "model." + name[len("model.language_model.") :]
                elif name.startswith("model.visual."):
                    name = name[len("model.") :]
                if name.startswith("visual."):
                    if self.visual is None:
                        continue
                    name = name.replace(".attn.qkv.", ".attn.qkv_proj.")
                    name = name.replace("patch_embed.proj.", "patch_embed.")
                if name.startswith("lm_head.") and self.config.tie_word_embeddings:
                    continue
                yield name, tensor

        return super().load_weights(renamed(), **kwargs)


EntryClass = Qwen2_5_VLForConditionalGeneration

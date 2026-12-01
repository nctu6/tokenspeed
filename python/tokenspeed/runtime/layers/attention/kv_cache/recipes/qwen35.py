"""Qwen3.5 GDN cache recipe: attention KV and recurrent state."""

from __future__ import annotations

import math
from functools import cached_property

import torch
from typing_extensions import override

from tokenspeed.runtime.layers.attention.configs.base import (
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import (
    LinearAttnConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    cache_dtype_bytes,
    cache_dtype_name,
    mxfp8_kv_scale_fields,
    scatter_stored_dtype_name,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    STATE_LAYER_TYPES,
)

_QWEN_GDN_PREFIX_GRANULARITY = 128


class QwenGDNRecipe(CacheRecipe):
    """Qwen3.5 full attention interleaved with GDN state, sharing one cache arena.

    Every group's page spans the whole parent block, so a parent is only fully
    used when all groups fill the same segments. Segment ``unit.i`` holds one
    SSM state or one K or V field of an attention layer. The attention layers
    form one or more KV groups (``_num_kv_groups``); the first is the
    full-history group drafters write through, so it holds every draft layer.
    A KV group of ``n`` layers spans ``2 * n`` segments, K and V of one layer
    adjacent. The
    state layers are dealt round-robin into as few groups as hold them at that
    many SSM states each, so a state block carries no attention planes. Their
    conv windows pack into the segments the states leave free, so a KV page
    carries no state planes either; only when the states fill every segment
    does each conv window take a plane of its own, which the KV group skips.

    Draft layers are attention layers of the one big model. One whose fields
    are a target attention layer's K and V byte for byte takes segments the
    state layers fill too; any other (wider, another dtype, MXFP8 scales)
    pads the state groups by its own planes.
    """

    family = "qwen_gdn"
    uses_paged_state_verify = True

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.attn_config.kv_cache_mxfp8:
            raise RuntimeError(
                "Qwen cache buffer does not yet support the MXFP8 interleaved "
                "scale layout"
            )
        linear_attn = self.attn_config.component(LinearAttnConfig)
        if linear_attn is None:
            if any(label in STATE_LAYER_TYPES for label in self.target_layer_types):
                raise ValueError("Qwen GDN cache requires a linear-attention component")
            return
        # The GDN backend reads the same decision, so publish it once here
        # rather than as a side effect of sizing the workspace.
        linear_attn.replay_ssm = self.replay_ssm
        linear_attn.draft_tree = self.draft_tree

    # ---- layer vocabulary ----

    @cached_property
    def target_layer_types(self) -> tuple[str, ...]:
        return tuple(self.attn_config.component(SoftmaxAttnConfig).cache_layer_types)

    @cached_property
    def layer_types(self) -> tuple[str, ...]:
        return self.target_layer_types + (FULL_ATTENTION,) * self.num_draft_layers

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        group_ids = []
        state_index = attention_index = 0
        kv_groups = self._attention_kv_groups
        for label in self.layer_types:
            if label in STATE_LAYER_TYPES:
                group_ids.append(f"{label}_{state_index % self._num_state_groups}")
                state_index += 1
            elif self._num_kv_groups == 1:
                group_ids.append(label)
            else:
                group_ids.append(f"{label}_{kv_groups[attention_index]}")
                attention_index += 1
        return tuple(group_ids)

    def _kv_group_capacity(self, num_kv_groups: int) -> int:
        """Attention layers one of ``num_kv_groups`` KV groups holds at most."""
        return math.ceil(self._num_kv_layers / num_kv_groups)

    @cached_property
    def _attention_kv_groups(self) -> tuple[int, ...]:
        """The KV group of each attention layer, in layer order, targets then drafts.

        The drafters write every draft layer at the slots of one table, the
        full-history group's (the first KV group, which the first target
        attention layer opens), so the draft layers all go there. The target
        layers are dealt round-robin over the groups with room left; without a
        draft, or with a single draft layer that round-robin would place there
        anyway, this is the plain round-robin.
        """
        num_groups = self._num_kv_groups
        num_drafts = (
            self.num_draft_layers
            if self.num_draft_layers and self._draft_shares_segments
            else 0
        )
        num_targets = self._num_kv_layers - num_drafts
        room = [self._kv_group_capacity(num_groups)] * num_groups
        room[0] -= num_drafts
        groups, cursor = [], 0
        for _ in range(num_targets):
            while room[cursor % num_groups] == 0:
                cursor += 1
            groups.append(cursor % num_groups)
            room[cursor % num_groups] -= 1
            cursor += 1
        return tuple(groups) + (0,) * num_drafts

    @cached_property
    def _num_state_layers(self) -> int:
        return sum(label in STATE_LAYER_TYPES for label in self.target_layer_types)

    @cached_property
    def _num_kv_layers(self) -> int:
        """Attention layers the KV groups hold, a draft layer's included when it shares segments."""
        num_kv = len(self.target_layer_types) - self._num_state_layers
        if num_kv == 0:
            raise ValueError("Qwen3.5 cache requires at least one full-attention layer")
        if self.num_draft_layers and self._draft_shares_segments:
            num_kv += self.num_draft_layers
        return num_kv

    def _state_layout(self, num_kv_groups: int) -> tuple[int, int, bool]:
        """State groups, segments per parent and conv-in-free-segments for ``num_kv_groups`` KV groups.

        A KV group of ``n`` layers spans ``2 * n`` segments and sets the parent's
        segment count; the state layers fill as many state groups of at most that
        many SSM states as they need.
        """
        segments = 2 * math.ceil(self._num_kv_layers / num_kv_groups)
        state_groups = max(math.ceil(self._num_state_layers / segments), 1)
        states = math.ceil(self._num_state_layers / state_groups)
        conv_shape, conv_dtype, ssm_shape, ssm_dtype = self._state_shapes
        per_segment = (math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)) // (
            math.prod(conv_shape) * cache_dtype_bytes(conv_dtype)
        )
        return state_groups, segments, per_segment * (segments - states) >= states

    @property
    def _max_kv_groups(self) -> int:
        """Most KV groups the family accepts: one per attention layer.

        A family whose side groups or kernels address the one ``full_attention``
        group by name pins this to 1.
        """
        return self._num_kv_layers

    @cached_property
    def _num_kv_groups(self) -> int:
        """KV groups that minimize the bytes of the state parents one request holds.

        Every request holds one parent per state group, so the parent's bytes
        times the state-group count is the fixed cost per request, while KV
        pages share parents among requests. One KV group of ``n`` layers sets
        the parent to ``2 * n`` segments, and the state layers then fill it only
        in whole state groups: 36 states against 24 segments take two groups of
        18 and leave six segments of each parent empty. Splitting the attention
        layers into more KV groups shrinks the parent until the state groups
        fill it. The first count with the fewest bytes wins, so a layout that
        needs no split keeps one KV group. A draft layer of other K/V bytes pads
        every state group by its own planes, which this count does not model, so
        that layout keeps one KV group.
        """
        if self._num_state_layers == 0:
            return 1
        if self.num_draft_layers and not self._draft_shares_segments:
            return 1
        _, _, ssm_shape, ssm_dtype = self._state_shapes
        segment_bytes = math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)
        conv_shape, conv_dtype, _, _ = self._state_shapes
        conv_bytes = math.prod(conv_shape) * cache_dtype_bytes(conv_dtype)

        def state_bytes(num_kv_groups: int) -> int:
            state_groups, segments, conv_fits = self._state_layout(num_kv_groups)
            states = math.ceil(self._num_state_layers / state_groups)
            conv = 0 if conv_fits else states * conv_bytes
            return state_groups * (segments * segment_bytes + conv)

        # Every draft layer sits in the full-history group beside at least
        # one target layer (_attention_kv_groups).
        num_drafts = self.num_draft_layers
        counts = [
            num_kv_groups
            for num_kv_groups in range(1, self._max_kv_groups + 1)
            if self._kv_group_capacity(num_kv_groups) > num_drafts
        ]
        return min(
            counts,
            key=lambda num_kv_groups: (state_bytes(num_kv_groups), num_kv_groups),
        )

    @cached_property
    def _num_segments(self) -> int:
        """K/V segments of one KV group, a draft layer's included when it shares them."""
        return self._state_layout(self._num_kv_groups)[1]

    @cached_property
    def _num_state_groups(self) -> int:
        """State groups of at most as many SSM states as a KV group has K/V segments."""
        return self._state_layout(self._num_kv_groups)[0]

    @cached_property
    def _conv_planes(self) -> tuple[str, ...]:
        """Each state occurrence's conv plane: the last segments when the states leave room, else its own."""
        conv_shape, conv_dtype, ssm_shape, ssm_dtype = self._state_shapes
        states = math.ceil(self._num_state_layers / self._num_state_groups)
        per_segment = (math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)) // (
            math.prod(conv_shape) * cache_dtype_bytes(conv_dtype)
        )
        if not self._state_layout(self._num_kv_groups)[2]:
            return tuple(f"conv.{occurrence}" for occurrence in range(states))
        return tuple(
            f"unit.{self._num_segments - 1 - occurrence // per_segment}"
            for occurrence in range(states)
        )

    @cached_property
    def _draft_shares_segments(self) -> bool:
        """Whether a draft layer's fields are a target attention layer's K and V, byte for byte."""
        target, draft = (
            [
                field.payload_bytes
                for field in self.fields_for_layer(layer_id, FULL_ATTENTION, 0)
            ]
            for layer_id in (
                self.target_layer_types.index(FULL_ATTENTION),
                len(self.target_layer_types),
            )
        )
        return target == draft

    # ---- model geometry ----

    @property
    @override
    def prefix_granularity(self) -> int:
        return _QWEN_GDN_PREFIX_GRANULARITY

    @property
    @override
    def max_padding_fraction(self) -> float:
        """Allow the extra full-attention planes used by Qwen MTP drafts."""
        num_full_attention = sum(
            layer_type == FULL_ATTENTION for layer_type in self.target_layer_types
        )
        if num_full_attention == 0:
            raise ValueError("Qwen3.5 cache requires at least one full-attention layer")
        # A draft layer whose K/V bytes exceed a target attention layer's counts as several.
        width = 1.0
        if self.num_draft_layers:
            target_bytes, draft_bytes = (
                sum(
                    field.payload_bytes
                    for field in self.fields_for_layer(layer_id, FULL_ATTENTION, 0)
                )
                for layer_id in (
                    self.target_layer_types.index(FULL_ATTENTION),
                    len(self.target_layer_types),
                )
            )
            width = draft_bytes / target_bytes
        return 1.0 + 2.0 * self.num_draft_layers * max(width, 1.0) / num_full_attention

    # ---- decoder-layer fields ----

    @cached_property
    def _state_shapes(self):
        """Per-rank GDN state shapes from the linear component.

        Dtypes are the recipe's contract: conv bf16, SSM per ``--mamba-ssm-dtype``.
        """
        linear_attn = self.attn_config.component(LinearAttnConfig)
        ssm_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[self.server_args.mamba_ssm_dtype]
        return (
            linear_attn.conv_state_shape,
            cache_dtype_name(torch.bfloat16),
            linear_attn.temporal_state_shape,
            cache_dtype_name(ssm_dtype),
        )

    @cached_property
    def _kv_shape(self) -> tuple[int, ...]:
        spec = self.attn_config.component(SoftmaxAttnConfig)
        return (
            self.prefix_granularity,
            max(spec.num_kv_heads // spec.attn_tp_size, 1),
            spec.head_dim,
        )

    @cached_property
    def _draft_kv_shape(self) -> tuple[int, ...]:
        spec = self.draft_attn_config.component(SoftmaxAttnConfig)
        return (
            self.prefix_granularity,
            max(spec.num_kv_heads // spec.attn_tp_size, 1),
            spec.head_dim,
        )

    @override
    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        if layer_id >= len(self.target_layer_types):
            return self._draft_fields(layer_id, occurrence)
        if self.layer_types[layer_id] == LINEAR_ATTENTION:
            conv_shape, conv_dtype, ssm_shape, ssm_dtype = self._state_shapes
            return (
                CacheFieldSpec(
                    f"layer.{layer_id}.ssm",
                    f"unit.{occurrence}",
                    ssm_shape,
                    ssm_dtype,
                ),
                CacheFieldSpec(
                    f"layer.{layer_id}.conv",
                    self._conv_planes[occurrence],
                    conv_shape,
                    conv_dtype,
                    exact_page_stride=False,
                ),
            )
        kv_dtype = scatter_stored_dtype_name(self.attn_config.kv_cache_dtype)
        return (
            CacheFieldSpec(
                f"layer.{layer_id}.k",
                f"unit.{2 * occurrence}",
                self._kv_shape,
                kv_dtype,
            ),
            CacheFieldSpec(
                f"layer.{layer_id}.v",
                f"unit.{2 * occurrence + 1}",
                self._kv_shape,
                kv_dtype,
            ),
        )

    def _draft_fields(
        self, layer_id: int, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        """One MTP draft layer's full-attention KV, mxfp8 scales included."""
        config = self.draft_attn_config
        mxfp8 = bool(config.kv_cache_mxfp8)
        kv_dtype = (
            cache_dtype_name(torch.float8_e4m3fn)
            if mxfp8
            else scatter_stored_dtype_name(config.kv_cache_dtype)
        )
        fields = (
            CacheFieldSpec(
                f"layer.{layer_id}.k",
                f"unit.{2 * occurrence}",
                self._draft_kv_shape,
                kv_dtype,
            ),
            CacheFieldSpec(
                f"layer.{layer_id}.v",
                f"unit.{2 * occurrence + 1}",
                self._draft_kv_shape,
                kv_dtype,
            ),
        )
        if not mxfp8:
            return fields
        return fields + mxfp8_kv_scale_fields(
            layer_id=layer_id,
            occurrence=occurrence,
            kv_heads=self._draft_kv_shape[1],
            head_dim=config.component(SoftmaxAttnConfig).head_dim,
            prefix_granularity=self.prefix_granularity,
        )

    # ---- speculative verify workspace ----

    @cached_property
    def draft_tree(self) -> bool:
        """Whether verify windows are draft trees (``speculative_draft_tree``)."""
        return bool(self.num_draft_layers) and self.server_args.speculative_draft_tree

    @property
    def _verifies_windows(self) -> bool:
        """Whether target forwards verify multi-token windows. A model-free
        drafter (SUFFIX, DUMMY) has no draft layers but verifies all the same."""
        return (
            bool(self.num_draft_layers)
            or self.attn_config.speculative_num_draft_tokens > 1
        )

    @cached_property
    def replay_ssm(self) -> bool:
        """Whether the GDN backend replays the SSM state instead of staging it."""
        if (
            self.attn_config.component(LinearAttnConfig) is None
            or not self._verifies_windows
        ):
            return False
        if not (
            self.server_args.enable_replay_ssm
            and int(self.server_args.speculative_num_draft_tokens) > 1
            and torch.device(self.attn_config.device).type == "cuda"
        ):
            return False
        return self._replay_commit_supported(self.attn_config.dtype)

    def _replay_commit_supported(self, dtype: torch.dtype) -> bool:
        """Whether this family's replay kernel runs here for ``dtype`` payloads."""
        from tokenspeed_kernel.ops.attention.gdn import gdn_replay_commit_supported

        return bool(gdn_replay_commit_supported(dtype))

    @override
    def workspace_bytes(self) -> int:
        """Return bytes needed to stage the GDN verify window."""
        if not self._verifies_windows:
            return 0
        verify_rows = self.attn_config.max_bs * (
            int(self.server_args.speculative_num_draft_tokens) + 1
        )
        # Replay reconstructs the ssm state, so only the conv checkpoint is
        # staged; the backend reads the same decision off the linear component.
        staged = verify_rows * sum(
            field.payload_bytes
            for _, fields in self.groups()
            for field in fields
            if field.field_id.endswith(self._verify_workspace_field_suffixes())
        )
        if self.replay_ssm:
            return staged + self._replay_payload_bytes() + self._tree_state_bytes()
        return staged

    def _verify_workspace_field_suffixes(self) -> tuple[str, ...]:
        """Return cache-field suffixes staged during target verification."""
        return (".conv",) if self.replay_ssm else (".conv", ".ssm")

    def _tree_state_bytes(self) -> int:
        """A ReplaySSM tree verify's node states: one layer's worth per draft
        position, shared by every layer (``MambaAttnBackend._tree_node_states``)."""
        linear_attn = self.attn_config.component(LinearAttnConfig)
        from tokenspeed_kernel.ops.attention.gdn import (
            gdn_tree_verify_needs_node_states,
        )

        nodes = int(self.server_args.speculative_num_draft_tokens)
        if (
            not self.draft_tree
            or not linear_attn.tree_node_state_workspace
            or not gdn_tree_verify_needs_node_states(nodes)
        ):
            return 0
        _, _, ssm_shape, ssm_dtype = self._state_shapes
        rows = self.attn_config.max_bs * nodes
        return rows * math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)

    def _replay_payload_bytes(self) -> int:
        """Captured verify projections, stacked per GDN layer.

        Mirrors ``_GDNReplayWorkspace``: one key/value/a/b payload row per
        draft position in the model dtype, plus the per-layer fp32
        ``A_log``/``dt_bias`` pair.
        """
        conv_shape, _, ssm_shape, _ = self._state_shapes
        num_v_heads, head_v_dim, _ = ssm_shape
        key_width = (conv_shape[0] - num_v_heads * head_v_dim) // 2
        row_width = key_width + num_v_heads * head_v_dim + 2 * num_v_heads
        num_layers = sum(
            layer_type == LINEAR_ATTENTION for layer_type in self.target_layer_types
        )
        rows = self.attn_config.max_bs * int(
            self.server_args.speculative_num_draft_tokens
        )
        payload = num_layers * rows * row_width * self.attn_config.dtype.itemsize
        parameters = num_layers * 2 * num_v_heads * torch.float32.itemsize
        return payload + parameters

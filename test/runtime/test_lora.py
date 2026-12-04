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

"""LoRA adapters on real linear layers against PEFT's formula."""

from __future__ import annotations

import json
import math

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tokenspeed.runtime.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.lora.adapter import load_peft_adapter
from tokenspeed.runtime.lora.layer import NO_LORA_SLOT, LoraRowsHost
from tokenspeed.runtime.lora.manager import DEFAULT_STACKED_PARAMS, LoraManager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTER = 256, 4, 2, 64, 640
DTYPE = torch.bfloat16


class _Attn(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.qkv_proj = QKVParallelLinear(
            HIDDEN,
            HEAD_DIM,
            HEADS,
            KV_HEADS,
            bias=True,
            params_dtype=DTYPE,
            prefix=f"{prefix}.qkv_proj",
            tp_rank=0,
            tp_size=1,
        )
        self.o_proj = RowParallelLinear(
            HEADS * HEAD_DIM,
            HIDDEN,
            bias=False,
            params_dtype=DTYPE,
            reduce_results=False,
            prefix=f"{prefix}.o_proj",
        )


class _Mlp(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            HIDDEN,
            [INTER, INTER],
            bias=False,
            params_dtype=DTYPE,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            INTER,
            HIDDEN,
            bias=False,
            params_dtype=DTYPE,
            reduce_results=False,
            prefix=f"{prefix}.down_proj",
        )


class _Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.self_attn = _Attn(f"model.layers.{i}.self_attn")
        self.mlp = _Mlp(f"model.layers.{i}.mlp")


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(0), _Layer(1)])


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Body()


def _model():
    torch.manual_seed(0)
    model = _Model().cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    return model


# HF module -> (in, out) of the unfused projection.
_SHAPES = {
    "self_attn.q_proj": (HIDDEN, HEADS * HEAD_DIM),
    "self_attn.k_proj": (HIDDEN, KV_HEADS * HEAD_DIM),
    "self_attn.v_proj": (HIDDEN, KV_HEADS * HEAD_DIM),
    "self_attn.o_proj": (HEADS * HEAD_DIM, HIDDEN),
    "mlp.gate_proj": (HIDDEN, INTER),
    "mlp.up_proj": (HIDDEN, INTER),
    "mlp.down_proj": (INTER, HIDDEN),
}


def _write_adapter(
    path, *, rank, alpha, modules, prefix="model.layers", config=None, seed
):
    """A PEFT adapter directory; returns {hf module: (A, B, scaling)}."""
    g = torch.Generator().manual_seed(seed)
    tensors, truth = {}, {}
    rank_pattern = (config or {}).get("rank_pattern", {})
    for layer in range(2):
        for m in modules:
            r = rank_pattern.get(m.split(".")[-1], rank)
            n_in, n_out = _SHAPES[m]
            a = torch.randn(r, n_in, generator=g) / math.sqrt(n_in)
            b = torch.randn(n_out, r, generator=g) / 4
            name = f"{prefix}.{layer}.{m}"
            tensors[f"base_model.model.{name}.lora_A.weight"] = a.to(DTYPE)
            tensors[f"base_model.model.{name}.lora_B.weight"] = b.to(DTYPE)
            truth[f"model.layers.{layer}.{m}"] = (
                a.to(DTYPE).float().cuda(),
                b.to(DTYPE).float().cuda(),
                alpha / r,
            )
    path.mkdir()
    save_file(tensors, str(path / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "target_modules": []}
    cfg.update(config or {})
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    return truth


@pytest.fixture
def adapters(tmp_path):
    every = list(_SHAPES)
    a1 = _write_adapter(tmp_path / "a1", rank=8, alpha=16, modules=every, seed=1)
    # Only q and v, through a multimodal-style checkpoint namespace.
    a2 = _write_adapter(
        tmp_path / "a2",
        rank=4,
        alpha=4,
        modules=["self_attn.q_proj", "self_attn.v_proj"],
        prefix="model.language_model.layers",
        seed=2,
    )
    # A smaller rank on down_proj only.
    a3 = _write_adapter(
        tmp_path / "a3",
        rank=16,
        alpha=8,
        modules=every,
        config={"rank_pattern": {"down_proj": 4}},
        seed=3,
    )
    return [
        (load_peft_adapter("a1", str(tmp_path / "a1")), a1),
        (load_peft_adapter("a2", str(tmp_path / "a2")), a2),
        (load_peft_adapter("a3", str(tmp_path / "a3")), a3),
    ]


def _manager(model, adapters, num_slots=4):
    return LoraManager(
        model=model,
        module_path=str,
        adapters=[a for a, _ in adapters],
        num_slots=num_slots,
        max_rank=16,
        max_num_tokens=64,
        stacked_params=DEFAULT_STACKED_PARAMS,
        device=torch.device("cuda"),
    )


def _forward(model, x):
    """Every adapted linear on the same input slice; outputs concatenated."""
    outs = []
    for layer in model.model.layers:
        outs.append(layer.self_attn.qkv_proj(x)[0])
        outs.append(layer.self_attn.o_proj(x)[0])
        outs.append(layer.mlp.gate_up_proj(x)[0])
        outs.append(layer.mlp.down_proj(torch.cat([x, x, x[:, :128]], dim=1))[0])
    return outs


def _delta(truth, module, x):
    if module not in truth:
        return None
    a, b, scaling = truth[module]
    return (x.float() @ a.T @ b.T) * scaling


def _expected(base, truths, rows, x):
    """PEFT: y = W x + scaling * B (A x), per row's adapter (None = base)."""
    exp = [o.float().clone() for o in base]
    xd = torch.cat([x, x, x[:, :128]], dim=1)
    for t, adapter in enumerate(rows):
        if adapter is None:
            continue
        truth = truths[adapter]
        k = 0
        for layer in range(2):
            p = f"model.layers.{layer}"
            parts = [
                [
                    f"{p}.self_attn.q_proj",
                    f"{p}.self_attn.k_proj",
                    f"{p}.self_attn.v_proj",
                ],
                [f"{p}.self_attn.o_proj"],
                [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"],
                [f"{p}.mlp.down_proj"],
            ]
            for j, names in enumerate(parts):
                inp = xd[t : t + 1] if j == 3 else x[t : t + 1]
                col = 0
                for name in names:
                    width = _SHAPES[name.split(".", 3)[3]][1]
                    d = _delta(truth, name, inp)
                    if d is not None:
                        exp[k][t, col : col + width] += d[0]
                    col += width
                k += 1
    return exp


def _run(model, manager, ids, lengths, x):
    manager.prepare(ids, lengths)
    return _forward(model, x)


def test_mixed_batch_matches_peft(adapters):
    model = _model()
    torch.manual_seed(5)
    x = torch.randn(13, HIDDEN, device="cuda").to(DTYPE)
    base = _forward(model, x)
    manager = _manager(model, adapters)
    names = [a.name for a, _ in adapters]
    # Requests: a1 x3, base x2, a2 x4, a3 x1, a1 x3.
    order = ["a1", None, "a2", "a3", "a1"]
    lengths = [3, 2, 4, 1, 3]
    ids = [0 if n is None else manager.adapter_id(n) for n in order]
    rows = [n for n, k in zip(order, lengths) for _ in range(k)]
    out = _run(model, manager, ids, lengths, x)
    exp = _expected(base, {n: t for n, (_, t) in zip(names, adapters)}, rows, x)
    for o, e, b in zip(out, exp, base):
        for t, adapter in enumerate(rows):
            if adapter is None:
                # A base-model row is bit-identical to the model without LoRA.
                assert torch.equal(o[t], b[t])
        torch.testing.assert_close(o.float(), e, atol=3e-2, rtol=2e-2)


class _RowDropper(nn.Module, LoraRowsHost):
    """A module that drops rows mid-forward, as DeepSeek V4.1's CED layers do."""

    def __init__(self):
        super().__init__()
        self.lora_segments = None


def test_narrowed_rows_keep_their_adapters(adapters):
    """After narrow_lora_rows(keep), row i of every LoRA call is row keep[i]
    of the forward, with its adapter; the next prepare restores the layout."""
    model = _model()
    model.dropper = _RowDropper()
    torch.manual_seed(6)
    x = torch.randn(13, HIDDEN, device="cuda").to(DTYPE)
    manager = _manager(model, adapters)
    assert model.dropper.lora_segments is manager.segments
    order = ["a1", None, "a2", "a3", "a1"]
    lengths = [3, 2, 4, 1, 3]
    ids = [0 if n is None else manager.adapter_id(n) for n in order]
    full = _run(model, manager, ids, lengths, x)
    slots = manager.row_slots[:13].clone()

    # Each request's tail, out of row order, and a base row.
    keep = torch.tensor([12, 2, 8, 9, 4], device="cuda")
    model.dropper.narrow_lora_rows(keep)
    assert torch.equal(manager.row_slots[:5], slots[keep])
    assert (manager.row_slots[5:] == NO_LORA_SLOT).all()
    narrowed = _forward(model, x[keep])
    for n, f in zip(narrowed, full):
        torch.testing.assert_close(n, f[keep], atol=1e-2, rtol=1e-2)

    manager.prepare(ids, lengths)
    for again, f in zip(_forward(model, x), full):
        assert torch.equal(again, f)


def test_base_only_batch_is_bit_identical(adapters):
    model = _model()
    x = torch.randn(6, HIDDEN, device="cuda").to(DTYPE)
    base = _forward(model, x)
    manager = _manager(model, adapters)
    _run(model, manager, [1, 2], [3, 3], x)
    out = _run(model, manager, [0, 0], [3, 3], x)
    for o, b in zip(out, base):
        assert torch.equal(o, b)


def test_graph_replay_follows_refilled_segments(adapters):
    # Captured as one base-model request; replayed with other request counts
    # and adapter mixes: the launch grid must not depend on either.
    model = _model()
    manager = _manager(model, adapters)
    names = [a.name for a, _ in adapters]
    truths = {n: t for n, (_, t) in zip(names, adapters)}
    rows = 8
    x = torch.zeros(rows, HIDDEN, device="cuda", dtype=DTYPE)
    manager.clear()
    _forward(model, x)  # compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _forward(model, x)
    batches = [
        (["a3", None, "a1", "a2"], [2, 2, 3, 1]),
        (["a1"] * 8, [1] * 8),
        (["a2", "a1"], [7, 1]),
        ([None, "a3"], [5, 3]),
        ([None], [8]),
    ]
    for order, lengths in batches:
        x.copy_(torch.randn(rows, HIDDEN, device="cuda").to(DTYPE))
        ids = [0 if n is None else manager.adapter_id(n) for n in order]
        manager.prepare(ids, lengths)
        graph.replay()
        torch.cuda.synchronize()
        replayed = [c.clone() for c in captured]
        eager = _forward(model, x)
        for r, e in zip(replayed, eager):
            assert torch.equal(r, e)
        per_row = [n for n, k in zip(order, lengths) for _ in range(k)]
        exp = _expected(_base_of(model, x), truths, per_row, x)
        for r, e in zip(replayed, exp):
            torch.testing.assert_close(r.float(), e, atol=3e-2, rtol=2e-2)


def _base_of(model, x):
    """The outputs with every adapter detached."""
    linears = [m for m in model.modules() if isinstance(m, LinearBase)]
    saved = [m.lora for m in linears]
    for m in linears:
        m.lora = None
    try:
        return _forward(model, x)
    finally:
        for m, lora in zip(linears, saved):
            m.lora = lora


def test_unknown_module_and_unsupported_adapters_fail(tmp_path, adapters):
    bad = tmp_path / "bad"
    bad.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.rope.lora_A.weight": torch.zeros(
                4, 8
            ),
            "base_model.model.model.layers.0.self_attn.rope.lora_B.weight": torch.zeros(
                8, 4
            ),
        },
        str(bad / "adapter_model.safetensors"),
    )
    (bad / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}))
    with pytest.raises(ValueError, match="matches no linear layer"):
        _manager(_model(), [(load_peft_adapter("bad", str(bad)), None)])
    dora = tmp_path / "dora"
    dora.mkdir()
    (dora / "adapter_config.json").write_text(json.dumps({"r": 4, "use_dora": True}))
    with pytest.raises(ValueError, match="DoRA"):
        load_peft_adapter("dora", str(dora))
    manager = _manager(_model(), adapters)
    with pytest.raises(KeyError, match="not loaded"):
        manager.prepare([7], [1])


class _Gdn(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.in_proj_qkvz = MergedColumnParallelLinear(
            HIDDEN,
            [64, 64, 128, 128],
            bias=False,
            params_dtype=DTYPE,
            prefix=f"{prefix}.in_proj_qkvz",
        )


class _GdnModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].linear_attn = _Gdn("model.layers.0.linear_attn")


def test_a_module_spanning_several_slices_shares_its_a(tmp_path):
    # Qwen3.5's stacked table: in_proj_qkv covers slices 0-2 of in_proj_qkvz.
    stacked = [
        ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
        ("in_proj_qkvz.", "in_proj_z.", 3),
    ]
    torch.manual_seed(0)
    model = _GdnModel().cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    g = torch.Generator().manual_seed(7)
    rank, alpha = 4, 8
    prefix = "model.language_model.layers.0.linear_attn"
    a_qkv = (torch.randn(rank, HIDDEN, generator=g) / 16).to(DTYPE)
    b_qkv = (torch.randn(256, rank, generator=g) / 4).to(DTYPE)
    a_z = (torch.randn(rank, HIDDEN, generator=g) / 16).to(DTYPE)
    b_z = (torch.randn(128, rank, generator=g) / 4).to(DTYPE)
    path = tmp_path / "gdn"
    path.mkdir()
    save_file(
        {
            f"base_model.model.{prefix}.in_proj_qkv.lora_A.weight": a_qkv,
            f"base_model.model.{prefix}.in_proj_qkv.lora_B.weight": b_qkv,
            f"base_model.model.{prefix}.in_proj_z.lora_A.weight": a_z,
            f"base_model.model.{prefix}.in_proj_z.lora_B.weight": b_z,
        },
        str(path / "adapter_model.safetensors"),
    )
    (path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha})
    )
    linear = model.model.layers[0].linear_attn.in_proj_qkvz
    x = torch.randn(5, HIDDEN, device="cuda").to(DTYPE)
    base = linear(x)[0]
    manager = LoraManager(
        model=model,
        module_path=str,
        adapters=[load_peft_adapter("gdn", str(path))],
        num_slots=1,
        max_rank=rank,
        max_num_tokens=16,
        stacked_params=stacked,
        device=torch.device("cuda"),
    )
    manager.prepare([1, 0], [3, 2])
    out = linear(x)[0]
    scaling = alpha / rank
    delta = torch.cat(
        [
            x[:3].float() @ a_qkv.float().cuda().T @ b_qkv.float().cuda().T,
            x[:3].float() @ a_z.float().cuda().T @ b_z.float().cuda().T,
        ],
        dim=1,
    )
    torch.testing.assert_close(
        out[:3].float(), base[:3].float() + scaling * delta, atol=3e-2, rtol=2e-2
    )
    assert torch.equal(out[3:], base[3:])


@pytest.mark.parametrize(
    "ours, hf, matches",
    [
        # Qwen3.5 keeps o_proj on the decoder layer, without self_attn.
        ("model.layers.11", "model.language_model.layers.11.self_attn", True),
        ("model.layers.3.self_attn", "layers.3.self_attn", True),
        ("language_model.model.layers.3.self_attn", "model.layers.3.self_attn", True),
        ("model.decoder.layers.3.self_attn", "model.encoder.layers.3.self_attn", False),
        # A shared-expert adapter never lands on a dense MLP.
        ("model.layers.3.mlp", "model.layers.3.mlp.shared_expert", False),
        ("model.layers.4.self_attn", "model.layers.3.self_attn", False),
        ("vision_tower.encoder.layers.3.self_attn", "model.layers.3.self_attn", False),
    ],
)
def test_module_path_alignment(ours, hf, matches):
    from tokenspeed.runtime.lora.manager import _align

    assert (_align(ours.split("."), hf.split(".")) is not None) == matches


def _lora_server_args(**overrides):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    kwargs = dict(
        model="x",
        enable_lora=True,
        lora_modules=["code=/adapters/code"],
        enable_prefix_caching=False,
        disable_kvstore=True,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def test_lora_server_args_accept_a_supported_configuration():
    args = _lora_server_args()
    assert args.lora_module_paths() == [("code", "/adapters/code")]
    # Prompts hash under their adapter's namespace, so prefix caching stays on.
    assert _lora_server_args(enable_prefix_caching=True, disable_kvstore=False)


def test_adapter_prefix_namespace_follows_the_adapter_content(tmp_path):
    from tokenspeed.runtime.lora.adapter import adapter_prefix_namespace

    def adapter(name, weights):
        path = tmp_path / name
        path.mkdir()
        (path / "adapter_config.json").write_text('{"r": 4}')
        (path / "adapter_model.safetensors").write_bytes(weights)
        return str(path)

    first = adapter("a", b"weights")
    assert adapter_prefix_namespace(first).startswith("lora:")
    # A copy under another name shares the namespace; other weights do not.
    assert adapter_prefix_namespace(
        adapter("b", b"weights")
    ) == adapter_prefix_namespace(first)
    assert adapter_prefix_namespace(adapter("c", b"other")) != adapter_prefix_namespace(
        first
    )


def test_lora_prefix_namespaces_follow_the_module_order(tmp_path):
    from tokenspeed.runtime.lora.adapter import (
        adapter_prefix_namespace,
        lora_prefix_namespaces,
    )

    paths = []
    for name, weights in (("a", b"one"), ("b", b"two")):
        path = tmp_path / name
        path.mkdir()
        (path / "adapter_model.safetensors").write_bytes(weights)
        paths.append(str(path))
    modules = [f"a={paths[0]}", f"b={paths[1]}"]

    cached = _lora_server_args(
        lora_modules=modules, enable_prefix_caching=True, disable_kvstore=False
    )
    assert lora_prefix_namespaces(cached) == tuple(
        adapter_prefix_namespace(path) for path in paths
    )
    # Without prefix caching nothing is matched, so no adapter is hashed.
    assert lora_prefix_namespaces(_lora_server_args(lora_modules=modules)) == ("", "")


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"enable_lora": False}, "require --enable-lora"),
        ({"lora_modules": None}, "requires --lora-modules"),
        ({"lora_modules": ["a=/x", "a=/y"]}, "must be unique"),
        ({"decode_monokernel": True}, "--decode-monokernel"),
        ({"disaggregation_mode": "encode"}, "--disaggregation-mode encode"),
    ],
)
def test_lora_server_args_refuse_unsupported_configurations(overrides, message):
    with pytest.raises(ValueError, match=message):
        _lora_server_args(**overrides)


def test_fused_expert_patterns_follow_the_wrapped_parameter(tmp_path):
    """``rank_pattern`` keys name parameters; ``experts.base_layer`` wraps the
    first target parameter (gate/up) and ``experts`` the last (down)."""
    experts, hidden, inter = 4, 8, 6
    g = torch.Generator().manual_seed(7)
    layer = "model.language_model.layers.0.mlp.experts"
    shapes = {
        f"{layer}.base_layer": (4, hidden, 2 * inter),  # gate_up: rank 4
        layer: (2, inter, hidden),  # down: rank 2
    }
    tensors = {}
    for module, (rank, n_in, n_out) in shapes.items():
        tensors[f"base_model.model.{module}.lora_A.weight"] = torch.randn(
            experts * rank, n_in, generator=g
        )
        tensors[f"base_model.model.{module}.lora_B.weight"] = torch.randn(
            n_out, rank * experts, generator=g
        )
    path = tmp_path / "experts"
    path.mkdir()
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 64,
                "lora_alpha": 32,
                "target_modules": [],
                "target_parameters": [f"{layer}.gate_up_proj", f"{layer}.down_proj"],
                "rank_pattern": {
                    r"mlp\.experts\.gate_up_proj": 4,
                    r"mlp\.experts\.down_proj": 2,
                },
                "alpha_pattern": {
                    r"mlp\.experts\.gate_up_proj": 8,
                    r"mlp\.experts\.down_proj": 1,
                },
            }
        )
    )
    adapter = load_peft_adapter("e", str(path))

    for module, (rank, alpha) in ((f"{layer}.base_layer", (4, 8)), (layer, (2, 1))):
        weights = adapter.experts[module]
        a = tensors[f"base_model.model.{module}.lora_A.weight"]
        b = tensors[f"base_model.model.{module}.lora_B.weight"]
        assert weights.a.shape == (experts, rank, a.shape[1])
        # PEFT's per-expert delta: einsum("o r e, e r i -> e o i") * alpha / r.
        delta = torch.einsum(
            "ore,eri->eoi",
            b.reshape(b.shape[0], rank, experts),
            a.reshape(experts, rank, a.shape[1]),
        ) * (alpha / rank)
        torch.testing.assert_close(weights.b @ weights.a, delta, atol=1e-5, rtol=1e-5)


def test_expert_lora_keeps_each_tensor_parallel_rank_partition():
    """Rank t holds intermediate rows [t * P, min((t + 1) * P, I)) of gate/up B
    (gate at [0, n), up at [P, P + n)) and the same columns of down A."""
    from tokenspeed.runtime.lora.layer import LoraExperts

    experts, hidden, inter, padded, rank = 3, 16, 40, 32, 4  # I = 40 over 2 x 32
    g = torch.Generator().manual_seed(11)
    gate_up = (
        torch.randn(experts, rank, hidden, generator=g),
        torch.randn(experts, 2 * inter, rank, generator=g),
    )
    down = (
        torch.randn(experts, rank, inter, generator=g),
        torch.randn(experts, hidden, rank, generator=g),
    )
    for tp_rank, (start, stop) in enumerate(((0, 32), (32, 40))):
        lora = LoraExperts(
            row_slots=torch.full((8,), -1, dtype=torch.int32, device="cuda"),
            num_slots=1,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=padded,
            tp_rank=tp_rank,
            tp_size=2,
            max_rank=rank,
            dtype=torch.float32,
            device=torch.device("cuda"),
        )
        lora.write_slot(0, gate_up, down)
        n = stop - start
        b13 = lora.routed.gate_up_b.cpu()
        torch.testing.assert_close(b13[:, :n, :rank], gate_up[1][:, start:stop])
        torch.testing.assert_close(
            b13[:, padded : padded + n, :rank],
            gate_up[1][:, inter + start : inter + stop],
        )
        assert not b13[:, n:padded].any() and not b13[:, padded + n :].any()
        a2 = lora.routed.down_a.cpu()
        torch.testing.assert_close(a2[:, :rank, :n], down[0][:, :, start:stop])
        assert not a2[:, :, n:].any()
        torch.testing.assert_close(lora.routed.gate_up_a.cpu()[:, :rank], gate_up[0])
        torch.testing.assert_close(lora.routed.down_b.cpu()[:, :, :rank], down[1])


def test_deepseek_v41_adapter_names_resolve_onto_its_fused_projections():
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM

    ours = [
        f"model.layers.3.attn.{leaf}"
        for leaf in ("wq_a_wkv", "wq_b", "wo_b", "compressor.wkv", "indexer.wq_b")
    ] + ["model.layers.3.ffn.shared_experts.down_proj"]
    linears = dict.fromkeys(ours)
    stacked = DeepseekV41ForCausalLM._LORA_STACKED_PARAMS
    rename = DeepseekV41ForCausalLM.lora_module_path
    expected = {
        "layers.3.attn.wq_a": ("model.layers.3.attn.wq_a_wkv", (0,)),
        "layers.3.attn.wkv": ("model.layers.3.attn.wq_a_wkv", (1,)),
        "layers.3.attn.wq_b": ("model.layers.3.attn.wq_b", (0,)),
        "layers.3.attn.wo_b": ("model.layers.3.attn.wo_b", (0,)),
        "layers.3.mlp.shared_experts.down_proj": (
            "model.layers.3.ffn.shared_experts.down_proj",
            (0,),
        ),
    }
    for hf, (name, slices) in expected.items():
        target = LoraManager._resolve(rename(None, hf), linears, stacked)
        assert (target.module_name, target.slice_indices) == (name, slices), hf


def test_lora_refuses_a_linear_whose_forward_a_fused_kernel_replaces(
    tmp_path, adapters
):
    model = _model()
    model.model.layers[0].self_attn.o_proj.lora_bypassed_by = "a fused kernel"
    with pytest.raises(NotImplementedError, match="a fused kernel"):
        _manager(model, adapters)


def test_pre_quantized_input_takes_the_lora_activation_from_lora_input(adapters):
    model = _model()
    _manager(model, adapters)
    linear = model.model.layers[0].self_attn.o_proj
    x, bf16 = torch.zeros(2, 4), torch.ones(2, 4)
    assert linear._lora_activation(x, False, bf16) is x
    assert linear._lora_activation(x, True, bf16) is bf16
    with pytest.raises(NotImplementedError, match="pre-quantized"):
        linear._lora_activation(x, True, None)

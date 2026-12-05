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

import json

import pytest
import torch
import torch.nn.functional as F

from tokenspeed.runtime.layers.quantization.mxfp4 import dequantize_mxfp4_to_bf16
from tokenspeed.runtime.models.deepseek_v41_expert_calibration import (
    HostRoutedExperts,
    RoutingStatistics,
    load_routed_expert_ids,
    main,
    select_routed_experts,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="pinned host experts run on a GPU"
)

HIDDEN, INTER, EXPERTS, LIMIT = 64, 128, 5, 0.75


def _checkpoint_expert(generator):
    """Random packed E2M1 codes and E8M0 scales near 2^0, as a checkpoint holds."""

    def tensor(n, k):
        codes = torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, generator=generator
        )
        scales = torch.randint(
            124, 128, (n, k // 32), dtype=torch.uint8, generator=generator
        )
        return codes, scales

    return {
        "w1": tensor(INTER, HIDDEN),
        "w3": tensor(INTER, HIDDEN),
        "w2": tensor(HIDDEN, INTER),
    }


def _reference(x, experts, ids, weights):
    """The checkpoint's MoE (inference/model.py Expert) on dequantized weights."""
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
    for row in range(x.shape[0]):
        for slot in range(len(ids[row])):
            w = {
                k: dequantize_mxfp4_to_bf16(*(t.to(x.device) for t in v))
                for k, v in experts[ids[row][slot]].items()
            }
            gate = (x[row] @ w["w1"].t()).float().clamp(max=LIMIT)
            up = (x[row] @ w["w3"].t()).float().clamp(-LIMIT, LIMIT)
            act = (F.silu(gate) * up * weights[row, slot]).to(x.dtype)
            out[row] += (act @ w["w2"].t()).float()
    return out


def _host_experts(experts, tp_rank, tp_size, statistics, layer=0, last_layer=True):
    host = HostRoutedExperts(
        layer=layer,
        num_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        tp_rank=tp_rank,
        tp_size=tp_size,
        swiglu_limit=LIMIT,
        statistics=statistics,
        last_layer=last_layer,
        dumps=tp_rank == 0,
    )
    for expert, tensors in enumerate(experts):
        for projection, (codes, scales) in tensors.items():
            host.store(expert, projection, "weight", codes)
            host.store(expert, projection, "scale", scales.view(torch.float8_e8m0fnu))
    return host


def test_tensor_parallel_partials_sum_to_the_checkpoint_moe(tmp_path):
    generator = torch.Generator().manual_seed(0)
    experts = [_checkpoint_expert(generator) for _ in range(EXPERTS)]
    x = torch.randn(7, HIDDEN, generator=generator).to("cuda", torch.bfloat16)
    # Expert 4 is never routed; expert 0 twice by one token is not possible.
    ids = torch.tensor(
        [[0, 1], [1, 2], [3, 0], [2, 3], [0, 2], [1, 3], [3, 1]], device="cuda"
    )
    weights = torch.rand(7, 2, generator=generator).to("cuda")
    expected = _reference(x, experts, ids.tolist(), weights)

    statistics = RoutingStatistics(str(tmp_path / "stats.json"), 1, EXPERTS, "cuda")
    partials = [
        _host_experts(experts, rank, 2, statistics).forward(x, ids, weights)
        for rank in range(2)
    ]
    torch.testing.assert_close(
        partials[0] + partials[1], expected, rtol=2e-2, atol=2e-2
    )
    # Unsharded, the same experts give the whole output.
    whole = _host_experts(experts, 0, 1, statistics).forward(x, ids, weights)
    torch.testing.assert_close(whole, expected, rtol=2e-2, atol=2e-2)


def test_statistics_sum_tokens_and_weights_and_rank_zero_dumps(tmp_path):
    path = tmp_path / "stats.json"
    generator = torch.Generator().manual_seed(1)
    experts = [_checkpoint_expert(generator) for _ in range(EXPERTS)]
    statistics = RoutingStatistics(str(path), 2, EXPERTS, "cuda")
    first = _host_experts(experts, 0, 1, statistics, layer=0, last_layer=False)
    last = _host_experts(experts, 0, 1, statistics, layer=1, last_layer=True)
    x = torch.randn(3, HIDDEN, generator=generator).to("cuda", torch.bfloat16)
    ids = torch.tensor([[0, 1], [0, 4], [4, 2]], device="cuda")
    weights = torch.tensor([[0.5, 0.25], [1.0, 2.0], [0.125, 4.0]], device="cuda")
    first.forward(x, ids, weights)
    assert not path.exists()
    last.forward(x[:1], ids[:1], weights[:1])
    data = json.loads(path.read_text())
    assert data["rows"] == 3
    assert data["tokens"] == [[2, 1, 1, 0, 2], [1, 1, 0, 0, 0]]
    assert data["weights"][0] == [1.5, 0.25, 4.0, 0.0, 2.125]
    assert data["weights"][1] == [0.5, 0.25, 0.0, 0.0, 0.0]


def test_host_experts_stay_on_the_host_under_a_device_context(tmp_path):
    """The model builds its layers under a device context."""
    statistics = RoutingStatistics(str(tmp_path / "s.json"), 1, 1, "cuda")
    with torch.device("meta"):
        host = HostRoutedExperts(
            layer=0,
            num_experts=1,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            tp_rank=0,
            tp_size=1,
            swiglu_limit=None,
            statistics=statistics,
            last_layer=False,
            dumps=False,
        )
    assert host.w13.is_pinned() and host.w2_scale.is_pinned()
    assert host.loaded.device.type == "cpu"


def test_store_refuses_a_slice_without_whole_scale_groups():
    with pytest.raises(ValueError, match="scale groups"):
        HostRoutedExperts(
            layer=0,
            num_experts=1,
            hidden_size=HIDDEN,
            intermediate_size=96,
            tp_rank=0,
            tp_size=2,
            swiglu_limit=None,
            statistics=None,
            last_layer=False,
            dumps=False,
        )


def test_missing_names_every_unstored_tensor(tmp_path):
    statistics = RoutingStatistics(str(tmp_path / "s.json"), 1, EXPERTS, "cuda")
    host = HostRoutedExperts(
        layer=3,
        num_experts=2,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        tp_rank=0,
        tp_size=1,
        swiglu_limit=None,
        statistics=statistics,
        last_layer=False,
        dumps=False,
    )
    codes = torch.zeros(INTER, HIDDEN // 2, dtype=torch.uint8)
    host.store(1, "w1", "weight", codes)
    missing = host.missing()
    assert "layers.3.ffn.experts.1.w1.weight" not in missing
    assert "layers.3.ffn.experts.1.w1.scale" in missing
    assert "layers.3.ffn.experts.0.w2.weight" in missing
    assert "layers.3.ffn.gate.weight/bias" in missing
    assert len(missing) == 2 * 3 * 2 - 1 + 1


def _stats(weights, rows=10):
    return {
        "num_checkpoint_experts": len(weights[0]),
        "rows": rows,
        "tokens": [[1] * len(w) for w in weights],
        "weights": weights,
    }


def test_select_keeps_the_most_routing_weight_per_layer(tmp_path):
    stats = _stats([[1.0, 0.5, 3.0, 1.0], [0.0, 2.0, 1.0, 1.0]])
    result = select_routed_experts([stats], 2)
    # Ties go to the lower id.
    assert result["routed_expert_ids"] == [[0, 2], [1, 2]]
    assert result["weight_kept"] == [[4.0 / 5.5, 3.0 / 4.0]]
    with pytest.raises(ValueError, match="num_experts"):
        select_routed_experts([stats], 5)

    stats_path, out = tmp_path / "stats.json", tmp_path / "ids.json"
    stats_path.write_text(json.dumps(stats))
    main(["select", "2", str(out), str(stats_path)])
    ids = load_routed_expert_ids(
        str(out), num_layers=2, num_experts=2, num_checkpoint_experts=4
    )
    assert ids == [[0, 2], [1, 2]]


def test_select_counts_each_source_equally():
    """A source with far fewer tokens (arithmetic next to chat) still keeps
    the experts it relies on: each source's weights are normalized first."""
    chat = _stats([[900.0, 800.0, 10.0, 0.0]], rows=10000)
    math = _stats([[0.0, 1.0, 0.0, 9.0]], rows=100)
    # Summed raw, chat outvotes math entirely.
    raw = {
        **chat,
        "weights": [[a + b for a, b in zip(chat["weights"][0], math["weights"][0])]],
    }
    assert select_routed_experts([raw], 2)["routed_expert_ids"] == [[0, 1]]
    result = select_routed_experts([chat, math], 2)
    # Normalized: chat 0.53 0.47 0.01 0, math 0 0.1 0 0.9.
    assert result["routed_expert_ids"] == [[1, 3]]
    assert result["weight_kept"][1] == [1.0]
    with pytest.raises(ValueError, match="different models"):
        select_routed_experts([chat, _stats([[1.0] * 5])], 2)
    with pytest.raises(ValueError, match="routed nothing"):
        select_routed_experts([chat, _stats([[0.0] * 4])], 2)


@pytest.mark.parametrize(
    "body,error",
    [
        ({"num_checkpoint_experts": 8, "routed_expert_ids": [[0, 1]]}, "written for 8"),
        ({"num_checkpoint_experts": 4, "routed_expert_ids": [[0, 1]]}, "1 layers"),
        (
            {"num_checkpoint_experts": 4, "routed_expert_ids": [[0, 1], [2]]},
            "layer 1 lists 1",
        ),
        (
            {"num_checkpoint_experts": 4, "routed_expert_ids": [[0, 1], [2, 2]]},
            "1 distinct",
        ),
        (
            {"num_checkpoint_experts": 4, "routed_expert_ids": [[0, 1], [2, 4]]},
            "outside 0..3",
        ),
    ],
)
def test_expert_ids_file_is_validated(tmp_path, body, error):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match=error):
        load_routed_expert_ids(
            str(path), num_layers=2, num_experts=2, num_checkpoint_experts=4
        )


def test_expert_ids_file_keeps_ids_ascending(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(
        json.dumps({"num_checkpoint_experts": 4, "routed_expert_ids": [[3, 0]]})
    )
    assert load_routed_expert_ids(
        str(path), num_layers=1, num_experts=2, num_checkpoint_experts=4
    ) == [[0, 3]]

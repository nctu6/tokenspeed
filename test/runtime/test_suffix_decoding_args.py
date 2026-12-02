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

"""``--speculative-algorithm SUFFIX`` resolution."""

import json

import pytest

from tokenspeed.runtime.execution.drafter.suffix import SuffixDecodingConfig
from tokenspeed.runtime.utils.server_args import ServerArgs


def test_vllm_speculative_config_spelling_resolves_to_suffix():
    args = ServerArgs(
        model="x",
        speculative_config=json.dumps(
            {
                "method": "suffix",
                "num_speculative_tokens": 8,
                "suffix_decoding_max_tree_depth": 16,
            }
        ),
    )
    assert args.speculative_algorithm == "SUFFIX"
    assert args.speculative_num_draft_tokens == 9
    assert args.speculative_draft_model_path is None
    assert SuffixDecodingConfig.from_server_args(args) == SuffixDecodingConfig(
        max_depth=16, corpus_tokens=1 << 20, adaptive_verification=False
    )


def test_other_algorithms_have_no_suffix_config():
    assert SuffixDecodingConfig.from_server_args(ServerArgs(model="x")) is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(speculative_draft_model_path="draft"), "draft model path"),
        (dict(speculative_num_draft_tokens=1), "num-draft-tokens > 1"),
        (dict(speculative_eagle_topk=2), "chain"),
        (dict(suffix_decoding_max_tree_depth=0), "max-tree-depth"),
        (dict(suffix_decoding_corpus_tokens=3000), "corpus-tokens"),
        (dict(suffix_decoding_corpus_tokens=512), "corpus-tokens"),
        (
            dict(suffix_decoding_adaptive_verification=True, enforce_eager=True),
            "enforce-eager",
        ),
        (
            dict(
                suffix_decoding_adaptive_verification=True,
                sampling_backend="flashinfer",
            ),
            "requires --sampling-backend triton",
        ),
        (
            dict(
                suffix_decoding_adaptive_verification=True,
                sampling_backend="triton",
                enable_output_logprobs=True,
            ),
            "logprobs",
        ),
    ],
)
def test_refusals(overrides, message):
    kwargs = dict(
        model="x", speculative_algorithm="SUFFIX", speculative_num_draft_tokens=5
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=message):
        ServerArgs(**kwargs)


def test_an_own_history_only_launch_resolves():
    args = ServerArgs(
        model="x",
        speculative_algorithm="SUFFIX",
        speculative_num_draft_tokens=5,
        suffix_decoding_corpus_tokens=0,
    )
    assert SuffixDecodingConfig.from_server_args(args).corpus_tokens == 0


def test_adaptive_verification_reads_the_vllm_key_and_needs_suffix():
    args = ServerArgs(
        model="x",
        speculative_config=json.dumps(
            {"method": "suffix", "enable_adaptive_verification": True}
        ),
        sampling_backend="triton",
    )
    assert SuffixDecodingConfig.from_server_args(args).adaptive_verification
    with pytest.raises(ValueError, match="requires --speculative-algorithm SUFFIX"):
        ServerArgs(model="x", suffix_decoding_adaptive_verification=True)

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
"""Which platforms admit the DeepGEMM SM90 FP8 x FP4 MoE leaf (``--moe-backend deep_gemm_fp4``)."""

from __future__ import annotations

import pytest
from tokenspeed_kernel.ops.moe.deep_gemm_fp4 import CAPABILITY
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo, _get_cuda_sm_features

AMD_FEATURES = frozenset({"tensor_core:f16", "tensor_core:f8", "tensor_core:f4"})


def _platform(vendor: str, major: int, minor: int) -> PlatformInfo:
    version = ArchVersion(major, minor)
    return PlatformInfo(
        vendor=vendor,
        arch_version=version,
        device_name=f"{vendor}-{major}.{minor}",
        device_count=4,
        total_memory=1 << 37,
        memory_bandwidth=1.0,
        sm_count=132,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=1 << 16,
        sm_features=(
            _get_cuda_sm_features(version) if vendor == "nvidia" else AMD_FEATURES
        ),
    )


@pytest.mark.parametrize(
    "vendor,major,minor,admitted",
    [
        ("nvidia", 8, 0, False),
        ("nvidia", 9, 0, True),
        ("nvidia", 10, 0, False),
        ("nvidia", 10, 3, False),
        ("nvidia", 12, 0, False),
        ("amd", 9, 5, False),
    ],
)
def test_only_hopper_admits_the_leaf(vendor, major, minor, admitted):
    assert CAPABILITY.satisfied_by(_platform(vendor, major, minor)) is admitted

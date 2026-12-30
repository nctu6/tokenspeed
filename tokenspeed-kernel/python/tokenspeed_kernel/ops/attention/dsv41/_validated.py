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

"""Validate-once plans for the per-call argument checks of the dsv41 launchers.

A dsv41 attention break launches about ten small operators per layer, and each
one used to re-run its dtype, shape, stride and device checks on every call
(about 20 us of Python of the 50 us a call costs on the host). Those checks read
only the tensors' dtype, device, shape and strides plus a few non-tensor
arguments, so their outcome is a function of that signature. ``PlanCache``
keeps the *result* of a successful validation (the checked values and the
constants derived from them) under the signature, and a repeated call pays one
dict lookup.

A signature that fails validation raises, is never stored, and raises again on
the next call, so a new bad signature still fails explicitly; nothing is skipped.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Generic, TypeVar

import torch

Plan = TypeVar("Plan")

# Signatures held per operator before the cache is emptied. A signature holds
# the token count, so a long-running server meets many; emptying only costs a
# revalidation.
_PLAN_LIMIT = 8192


def tensor_signature(tensor: torch.Tensor | None) -> Hashable:
    """Everything a launcher's checks can read off ``tensor``.

    Dtype, device, shape and strides determine ``is_cuda``, contiguity and every
    shape or dtype predicate. The base pointer, storage offset and values are not
    part of it: no check reads them.
    """
    if tensor is None:
        return None
    return (tensor.dtype, tensor.device, tensor.shape, tensor.stride())


class PlanCache(Generic[Plan]):
    """Validated plans of one operator, keyed by the call's argument signature."""

    __slots__ = ("plans",)

    def __init__(self) -> None:
        self.plans: dict[Hashable, Plan] = {}

    def store(self, key: Hashable, plan: Plan) -> Plan:
        """Remember ``plan`` for a signature that passed validation; returns it."""
        if len(self.plans) >= _PLAN_LIMIT:
            self.plans.clear()
        self.plans[key] = plan
        return plan

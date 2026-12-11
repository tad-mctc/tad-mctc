# This file is part of tad-mctc.
#
# SPDX-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Autograd Utility: Unwrapping
============================

Removal of the wrappers that ``torch.func`` transforms put around tensors.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

import torch

from ..tools.compile import is_compiling
from ..typing import Tensor

__all__ = ["unwrap_gradtracking", "unwrap_primal"]

# `pop_dynamic_layer_stack` / `push_dynamic_layer_stack` are private
# functorch bindings; probe once so callers outside transforms pay nothing.
try:
    _ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    _peek_interpreter_stack = _ft.peek_interpreter_stack
    _pop_dynamic_layer_stack = _ft.pop_dynamic_layer_stack
    _push_dynamic_layer_stack = _ft.push_dynamic_layer_stack
    _CAN_POP_LAYERS = True
except AttributeError:  # pragma: no cover
    _CAN_POP_LAYERS = False


@contextlib.contextmanager
def _pop_transform_layers() -> Generator[None]:
    """
    Run the body with every active ``torch.func`` layer set aside.

    ``torch._functorch.pyfunctorch.temporarily_pop_interpreter_stack``
    pops one layer only, so under nested transforms (e.g.
    ``jacrev(jacrev(f))``) tensors made in the body would still be wrapped
    by the outer layer.
    """
    if not _CAN_POP_LAYERS:  # pragma: no cover
        raise RuntimeError(
            "Temporarily suspending `torch.func` transforms needs "
            "`torch._C._functorch.pop_dynamic_layer_stack`, which this "
            f"PyTorch ({torch.__version__}) does not provide."
        )

    popped: list[Any] = []
    try:
        while _peek_interpreter_stack() is not None:
            popped.append(_pop_dynamic_layer_stack())

        yield
    finally:
        for layer in reversed(popped):
            _push_dynamic_layer_stack(layer)


def unwrap_gradtracking(x: Tensor) -> Tensor:
    """
    Remove the grad-tracking wrappers a ``torch.func.jacrev``/``grad`` adds to
    a tensor created while it is active.

    Only the grad-tracking layers on the outside are removed; the unwrapping
    stops at a ``vmap`` layer. Use this for tensors that do not depend on a
    differentiated input, e.g. a constant built inside a transform that is
    kept beyond it (a cache): kept as is, it escapes the transform's level,
    and a later call under a different transform stack (e.g.
    ``jacrev(jacrev(...))``) fails with ``INTERNAL ASSERT FAILED ...
    escaped?``. For such a tensor, the plain tensor underneath carries the
    same values and no lost gradient.

    While ``torch.compile`` traces, the tensor is returned unchanged: the
    ``torch._C._functorch`` bindings cannot be traced.

    Parameters
    ----------
    x : Tensor
        The tensor to unwrap.

    Returns
    -------
    Tensor
        The tensor without its outer grad-tracking wrappers.
    """
    if is_compiling():
        return x

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    while ft.is_gradtrackingtensor(x):
        x = ft.get_unwrapped(x)
    return x


def unwrap_primal(x: Tensor) -> Tensor:
    """
    Detach ``x`` and strip outer grad-tracking and forward-mode dual wrappers.

    Like :func:`unwrap_gradtracking`, unwrapping stops at a ``vmap``
    ``BatchedTensor`` layer (returning a detached batched tensor). Outside
    ``vmap``, any outer ``torch.func`` grad-tracking wrappers and any active
    ``torch.autograd.forward_ad`` dual wrapper are removed, returning a plain
    detached primal tensor safe for host reads and caching on PyTorch 2.7+.

    While ``torch.compile`` traces, ``x.detach()`` is returned without
    touching ``torch._C._functorch`` bindings.

    Parameters
    ----------
    x : Tensor
        The tensor to unwrap.

    Returns
    -------
    Tensor
        Detached primal tensor without outer grad-tracking or dual wrappers.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.autograd import unwrap_primal
    >>> x = torch.tensor([1.0, 2.0], requires_grad=True)
    >>> u = unwrap_primal(x)
    >>> u.requires_grad
    False
    """
    if is_compiling():
        return x.detach()

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    cur = x
    while ft.is_gradtrackingtensor(cur):
        cur = ft.get_unwrapped(cur)

    if ft.is_batchedtensor(cur):
        return cur.detach()

    # Non-differentiable dtypes cannot carry forward-AD duals or require grad;
    # return without `.detach()`, which would re-wrap inside active `jacrev`.
    if not (cur.is_floating_point() or cur.is_complex()):
        return cur

    # Pop active functorch layers so eager forward-AD duals are unpacked
    # cleanly without dispatching `aten::_unpack_dual` through `vmap`.
    with _pop_transform_layers():
        return torch.autograd.forward_ad.unpack_dual(cur).primal.detach()

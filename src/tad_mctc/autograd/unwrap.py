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

from types import TracebackType
from typing import Any

import torch

from ..tools.compile import is_compiling
from ..typing import Tensor

__all__ = ["unwrap_all", "unwrap_primal", "without_transforms"]


class without_transforms:
    """
    Context manager that temporarily sets aside every active ``torch.func``
    transform layer.

    ``torch._functorch.pyfunctorch.temporarily_pop_interpreter_stack`` pops
    one layer only, so under nested transforms (e.g. ``jacrev(jacrev(f))``)
    tensors made in the body would still be wrapped by the outer layer.
    Outside any transform, entering and exiting is a single pointer check
    with no allocations.
    """

    __slots__ = ("_popped",)

    def __init__(self) -> None:
        self._popped: list[Any] | None = None

    def __enter__(self) -> None:
        ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
        if ft.peek_interpreter_stack() is None:
            return

        popped: list[Any] = []
        while ft.peek_interpreter_stack() is not None:
            popped.append(ft.pop_dynamic_layer_stack())

        self._popped = popped

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._popped is None:
            return

        ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
        for layer in reversed(self._popped):
            ft.push_dynamic_layer_stack(layer)

        self._popped = None


def unwrap_all(x: Tensor) -> Tensor:
    """
    Remove every ``torch.func`` wrapper around ``x``, including ``vmap``
    ``BatchedTensor`` layers.

    Intended for host-side reads over all lanes of a batch (such as early
    convergence checks in iterative solvers) inside :class:`without_transforms`.
    While ``torch.compile`` traces, returns ``x`` unchanged.

    Parameters
    ----------
    x : Tensor
        The tensor to unwrap.

    Returns
    -------
    Tensor
        The underlying plain tensor with all functorch wrappers removed.
    """
    if is_compiling():
        return x

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    while ft.is_functorch_wrapped_tensor(x):
        x = ft.get_unwrapped(x)

    return x


def unwrap_primal(x: Tensor) -> Tensor:
    """
    Detach ``x`` and strip outer grad-tracking and forward-mode dual wrappers.

    Unwrapping stops at a ``vmap`` ``BatchedTensor`` layer (returning a
    detached batched tensor). Outside ``vmap``, any outer ``torch.func``
    grad-tracking wrappers and any active ``torch.autograd.forward_ad`` dual
    wrapper are removed, returning a plain detached primal tensor safe for
    host reads and caching on PyTorch 2.7+.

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
        # Pop transform layers above `cur`'s `vmap` level so `.detach()` runs
        # at `cur`'s own `vmap` level instead of being re-wrapped by an inner
        # `jacrev`/`jacfwd` layer.
        lvl = ft.maybe_get_level(cur)
        popped: list[Any] = []
        while (top := ft.peek_interpreter_stack()) is not None and (
            top.level() > lvl
        ):
            popped.append(ft.pop_dynamic_layer_stack())

        try:
            # If the stack is empty (e.g. inside `without_transforms`), a
            # `BatchedTensor` cannot run ops; return it as-is.
            if ft.peek_interpreter_stack() is None:
                return cur

            return cur.detach()
        finally:
            for layer in reversed(popped):
                ft.push_dynamic_layer_stack(layer)

    # Non-differentiable dtypes cannot carry forward-AD duals or require grad;
    # return without `.detach()`, which would re-wrap inside active `jacrev`.
    if not (cur.is_floating_point() or cur.is_complex()):
        return cur

    # Pop active functorch layers so eager forward-AD duals are unpacked
    # cleanly without dispatching `aten::_unpack_dual` through `vmap`.
    with without_transforms():
        primal, tangent = torch.autograd.forward_ad.unpack_dual(cur)
        if tangent is None and not primal.requires_grad:
            return primal

        return primal.detach()

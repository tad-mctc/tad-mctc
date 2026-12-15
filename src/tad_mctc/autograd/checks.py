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
Autograd Utility: Checks
========================

Utility functions for checking properties of tensors in the context of
automatic differentiation, such as whether a tensor is ``vmap``-batched,
carries any functorch wrapper, or participates in an active transform.

:func:`is_functorch_tensor` reports any functorch wrapper, including inactive
grad-tracking wrappers on non-differentiated inputs.
:func:`is_active_transform` returns ``True`` only for active transforms
(``torch.compile``, ``vmap``, differentiated ``jacrev``/``jacfwd``, or eager
forward-AD duals).

All checks return ``True`` while ``torch.compile`` is tracing: the underlying
``torch._C._functorch`` bindings cannot be traced, and the values of a traced
tensor are not concrete either, so callers that skip data-dependent checks
(``if not is_functorch_tensor(x): ...``) or pick a ``vmap``-safe code path
(``if is_vmapped(x): ...``) get the safe answer without a graph break.
"""

from __future__ import annotations

from typing import Any

import torch

from ..tools.compile import is_compiling
from ..typing import Tensor

__all__ = [
    "in_transform",
    "is_active_transform",
    "is_functorch_tensor",
    "is_vmapped",
]


def in_transform() -> bool:
    """
    Check if execution is inside ``torch.compile`` tracing, any
    ``torch.func`` transform, or an eager ``torch.autograd.forward_ad``
    dual level.

    Intended as an O(1) guard for eager-only in-place buffer reuse and
    host-side reads, without scanning individual tensor operands.

    Returns
    -------
    bool
        ``True`` if a compile trace, ``torch.func`` layer, or forward-AD
        dual level is active, ``False`` otherwise.
    """
    if is_compiling():
        return True

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    return (
        ft.peek_interpreter_stack() is not None
        or torch.autograd.forward_ad._current_level >= 0
    )


def is_vmapped(x: Tensor) -> bool:
    """
    Check if the input tensor is wrapped by a ``torch.func.vmap`` at any layer
    of the functorch wrapper stack.

    This is about ``vmap`` only, not about a leading batch dimension (e.g.
    from :func:`tad_mctc.batch.pack`), which is an ordinary dimension of the
    tensor. Only a ``vmap`` layer makes data-dependent output shapes (e.g.
    ``torch.unique``) illegal; ``torch.func.jacrev``/``grad`` wrap *all*
    arguments in a grad-tracking layer, which :func:`is_functorch_tensor`
    also reports, but this check does not.

    The ``vmap`` layer is found even below such grad-tracking layers, e.g.
    under ``vmap(jacrev(jacrev(f)))`` for batched Hessians, where the
    outermost wrapper is a grad-tracking one.

    Note
    ----
    Always ``True`` while ``torch.compile`` is tracing (see module docstring).

    Parameters
    ----------
    x : Tensor
        The tensor to check.

    Returns
    -------
    bool
        ``True`` if a ``vmap`` is active on the tensor, ``False`` otherwise.
    """
    if is_compiling():
        return True

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    while ft.is_functorch_wrapped_tensor(x):
        if ft.is_batchedtensor(x):
            return True

        x = ft.get_unwrapped(x)

    return False


def is_functorch_tensor(x: Tensor) -> bool:
    """
    Check if the input tensor carries any ``torch.func`` wrapper.

    Note
    ----
    Always ``True`` while ``torch.compile`` is tracing (see module docstring).

    Parameters
    ----------
    x : Tensor
        The tensor to check.

    Returns
    -------
    bool
        ``True`` if the tensor is a functorch tensor, ``False`` otherwise.
    """
    if is_compiling():
        return True

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    return ft.is_functorch_wrapped_tensor(x)


def is_active_transform(x: Tensor) -> bool:
    """
    Check if the input tensor carries an active transform.

    Active transforms are ``torch.compile`` tracing, ``torch.func.vmap``,
    reverse-mode ``torch.func.jacrev``/``grad`` on a differentiated tensor,
    and forward-mode ``torch.func.jacfwd``/``jvp`` or
    ``torch.autograd.forward_ad`` with a dual tangent.

    Unlike :func:`is_functorch_tensor`, inactive grad-tracking wrappers
    created by ``jacrev``/``jacfwd`` for non-differentiated arguments or
    indexed frozen tables return ``False``, as do plain tensors (even with
    ``requires_grad=True`` outside a ``torch.func`` transform).

    Parameters
    ----------
    x : Tensor
        The tensor to check.

    Returns
    -------
    bool
        ``True`` if an active transform is attached to ``x``, ``False``
        otherwise.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.autograd import is_active_transform
    >>> x = torch.tensor([1.0, 2.0])
    >>> is_active_transform(x)
    False
    """
    if is_compiling():
        return True

    ft = torch._C._functorch  # pyright: ignore[reportAttributeAccessIssue]
    cur = x
    popped: list[Any] = []
    try:
        while ft.is_functorch_wrapped_tensor(cur):
            # Non-grad-tracking wrappers (e.g. `vmap` `BatchedTensor` or
            # `functionalize`) are treated as active transforms.
            if not ft.is_gradtrackingtensor(cur):
                return True

            # Pop higher dynamic layers down to `level` so outer transforms
            # do not intercept `requires_grad` or `unpack_dual` on `cur`.
            level = ft.maybe_get_level(cur)
            top = ft.peek_interpreter_stack()
            while top is not None and top.level() > level:
                popped.append(ft.pop_dynamic_layer_stack())
                top = ft.peek_interpreter_stack()

            if cur.requires_grad:
                return True

            if (
                top is not None
                and top.key() == ft.TransformType.Jvp
                and torch.autograd.forward_ad.unpack_dual(cur).tangent
                is not None
            ):
                return True

            cur = ft.get_unwrapped(cur)

        if not (cur.is_floating_point() or cur.is_complex()):
            return False

        # Pop remaining functorch layers so eager forward-mode duals are read
        # cleanly without dispatching `aten::_unpack_dual` through `vmap`.
        while ft.peek_interpreter_stack() is not None:
            popped.append(ft.pop_dynamic_layer_stack())

        return torch.autograd.forward_ad.unpack_dual(cur).tangent is not None
    finally:
        for layer in reversed(popped):
            ft.push_dynamic_layer_stack(layer)

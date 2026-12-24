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
from torch.utils import _pytree as pytree

from ..tools.compile import is_compiling
from ..typing import Tensor
from . import _runtime

__all__ = [
    "in_transform",
    "inputs_track_derivatives",
    "is_active_transform",
    "is_functorch_tensor",
    "is_vmapped",
    "is_zerotensor",
    "tracks_derivatives",
]


def in_transform() -> bool:
    """
    Check if execution is inside ``torch.compile`` tracing, any
    ``torch.func`` transform, an eager ``torch.autograd.forward_ad`` dual
    level, or legacy ``VmapMode`` (e.g. ``vectorize=True`` /
    ``is_grads_batched=True``).

    Intended as an O(1) guard for eager-only in-place buffer reuse and
    host-side reads, without scanning individual tensor operands.

    Returns
    -------
    bool
        ``True`` if a compile trace, ``torch.func`` layer, forward-AD
        dual level, or legacy ``VmapMode`` is active, ``False`` otherwise.
    """
    if is_compiling():
        return True

    return (
        _runtime.has_functorch_stack()
        or _runtime.has_eager_forward_ad()
        or _runtime.has_legacy_vmap()
    )


def is_vmapped(x: Tensor) -> bool:
    """
    Check if the input tensor is batched by ``torch.func.vmap`` (at any level
    of the functorch stack) or carries the legacy ``Batched`` dispatch key
    (from ``torch.autograd.functional.jacobian(..., vectorize=True)``).

    This is about batching transforms only, not about an ordinary leading
    batch dimension (e.g. from :func:`tad_mctc.batch.pack`). Only a batching
    transform makes data-dependent output shapes (e.g. ``torch.unique``) or
    host reads illegal; ``torch.func.jacrev``/``grad`` wrap *all* arguments
    in a grad-tracking level, which :func:`is_functorch_tensor` also reports,
    but this check does not.

    The ``vmap`` level is found even below such grad-tracking levels, e.g.
    under ``vmap(jacrev(jacrev(f)))`` for batched Hessians, where the
    outermost level is a grad-tracking one.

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
        ``True`` if ``vmap`` or legacy ``Batched`` batching is active on the
        tensor, ``False`` otherwise.
    """
    if is_compiling():
        return True

    while _runtime.is_wrapped(x):
        if _runtime.is_batched(x):
            return True

        x = _runtime.unwrap_one(x)

    return _runtime.is_legacy_batched(x)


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

    return _runtime.is_wrapped(x)


def _any_active_wrapper(
    x: Tensor, *, batched: bool, reverse: bool, eager: bool
) -> bool:
    """
    Walk through the wrappers of ``x``, from the outermost one to the plain
    tensor, until one of them is active.

    A live forward-mode tangent always counts, both of ``torch.func`` and of
    eager ``torch.autograd.forward_ad``.

    Parameters
    ----------
    x : Tensor
        The tensor to check.
    batched : bool
        Whether a ``vmap`` wrapper counts, also the legacy one.
    reverse : bool
        Whether a tensor that ``torch.func`` differentiates in reverse mode
        counts.
    eager : bool
        Whether ``requires_grad`` of the plain tensor counts.

    Returns
    -------
    bool
        ``True`` if an active wrapper was found.
    """
    cur = x
    with _runtime.TransformStackGuard(pop_on_enter=False) as stack:
        while _runtime.is_wrapped(cur):
            cur = _runtime.unwrap_if_dead(cur)
            if not _runtime.is_wrapped(cur):
                break

            if not _runtime.is_grad_tracking(cur):
                # A `vmap` wrapper, or another transform (`functionalize`),
                # which is always active.
                if batched or not _runtime.is_batched(cur):
                    return True

                cur = _runtime.unwrap_one(cur)
                continue

            # Skip any remaining dead wrapper (negative level) before popping
            # live layers; otherwise `pop_above` would leave outer JVP layers
            # mismatched or discarded.
            level = _runtime.wrapper_level(cur)
            if level < 0:
                cur = _runtime.unwrap_one(cur)
                continue

            # Pop higher dynamic layers down to `level` so outer transforms
            # do not intercept `requires_grad` or `unpack_dual` on `cur`.
            top = stack.pop_above(level)

            if reverse and cur.requires_grad:
                return True

            if _runtime.is_jvp_interpreter(
                top
            ) and _runtime.has_forward_dual_tangent(cur):
                return True

            cur = _runtime.unwrap_one(cur)

        if batched and _runtime.is_legacy_batched(cur):
            return True

        if not (cur.is_floating_point() or cur.is_complex()):
            return False

        # Pop remaining functorch layers so eager forward-mode duals are read
        # cleanly without dispatching `aten::_unpack_dual` through `vmap`.
        stack.pop_above(None)
        if eager and cur.requires_grad:
            return True

        return _runtime.has_forward_dual_tangent(cur)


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

    return _any_active_wrapper(x, batched=True, reverse=True, eager=False)


def tracks_derivatives(x: Tensor) -> bool:
    """
    Check if ``x`` tracks derivatives under any active AD mode.

    Returns ``True`` for:

    - ``torch.compile`` tracing (conservative, without touching functorch),
    - eager reverse-mode autograd (``x.requires_grad`` while
      ``torch.is_grad_enabled()`` is ``True``, including an outer eager
      ``requires_grad=True`` tensor masked inside an inner ``torch.func``
      layer),
    - eager forward-mode duals (``torch.autograd.forward_ad``),
    - differentiated ``torch.func.grad`` / ``jacrev`` / ``vjp`` tensors, and
    - ``torch.func.jacfwd`` / ``jvp`` tensors with a live tangent at any
      enclosing transform level (including below inner ``Grad``, ``Vmap``,
      or dead ``vjp`` wrappers).

    Unlike :func:`is_active_transform`, pure ``vmap`` batching without
    derivatives returns ``False``, while eager ``requires_grad=True`` (when
    grad is enabled) returns ``True``.

    Parameters
    ----------
    x : Tensor
        The tensor to check.

    Returns
    -------
    bool
        ``True`` if derivatives are tracked through ``x``, ``False`` otherwise.
    """
    if not (x.is_floating_point() or x.is_complex()):
        return False

    if is_compiling():
        return True

    grad_enabled = torch.is_grad_enabled()
    return _any_active_wrapper(
        x, batched=False, reverse=grad_enabled, eager=grad_enabled
    )


def inputs_track_derivatives(*inputs: Any) -> bool:
    """
    Check if any tensor leaf in ``inputs`` tracks derivatives (see
    :func:`tracks_derivatives`).

    Accepts one or more tensors or arbitrary pytrees (tuples, lists, dicts,
    :class:`~tad_mctc.tree.Node` instances).

    Parameters
    ----------
    *inputs : Any
        One or more tensors or pytrees to inspect.

    Returns
    -------
    bool
        ``True`` if any tensor leaf tracks derivatives, ``False`` otherwise.
    """
    return any(
        isinstance(leaf, Tensor) and tracks_derivatives(leaf)
        for leaf in pytree.tree_leaves(inputs)
    )


def is_zerotensor(x: Tensor) -> bool:
    """
    Check if ``x`` is a PyTorch symbolic ``ZeroTensor`` (for example, a zero
    cotangent passed by ``jacrev(jacfwd(...))`` on PyTorch 2.13+).

    Returns ``False`` while ``torch.compile`` is tracing so compiled code does
    not take a symbolic-zero shortcut that Dynamo cannot guard on.

    Parameters
    ----------
    x : Tensor
        The tensor to check.

    Returns
    -------
    bool
        ``True`` if ``x`` is a symbolic ``ZeroTensor``, ``False`` otherwise.
    """
    if is_compiling():
        return False

    return _runtime.is_zerotensor(x)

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
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

from torch.utils import _pytree as pytree

from ..tools.compile import is_compiling
from ..typing import Tensor
from . import _runtime
from .checks import is_vmapped

__all__ = [
    "host_all",
    "host_any",
    "outside_transforms",
    "unwrap_all",
    "unwrap_primal",
    "without_transforms",
]

_T = TypeVar("_T")


class without_transforms(_runtime.TransformStackGuard):
    """
    Context manager that temporarily sets aside every active ``torch.func``
    transform layer.

    ``torch._functorch.pyfunctorch.temporarily_pop_interpreter_stack`` pops
    one layer only, so under nested transforms (e.g. ``jacrev(jacrev(f))``)
    tensors made in the body would still be wrapped by the outer layer.
    Outside any transform, entering and exiting is a single pointer check
    with no allocations.
    """

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(pop_on_enter=True, above_level=None)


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

    while _runtime.is_wrapped(x):
        x = _runtime.unwrap_one(x)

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

    cur = _runtime.unwrap_if_dead(x)
    while _runtime.is_grad_tracking(cur):
        cur = _runtime.unwrap_one(cur)

    if _runtime.is_batched(cur):
        # Pop transform layers above `cur`'s `vmap` level so `.detach()` runs
        # at `cur`'s own `vmap` level instead of being re-wrapped by an inner
        # `jacrev`/`jacfwd` layer.
        with _runtime.TransformStackGuard(
            above_level=_runtime.wrapper_level(cur)
        ):
            # If the stack is empty (e.g. inside `without_transforms`), a
            # `BatchedTensor` cannot run ops; return it as-is.
            if not _runtime.has_functorch_stack():
                return cur

            return cur.detach()

    # Non-differentiable dtypes cannot carry forward-AD duals or require grad;
    # return without `.detach()`, which would re-wrap inside active `jacrev`.
    if not (cur.is_floating_point() or cur.is_complex()):
        return cur

    # Pop active functorch layers so eager forward-AD duals are unpacked
    # cleanly without dispatching `aten::_unpack_dual` through `vmap`.
    with without_transforms():
        primal, tangent = _runtime.unpack_dual(cur)
        if tangent is None and not primal.requires_grad:
            return primal

        return primal.detach()


_DEFAULT_VMAP_ERROR = (
    "Cannot step outside transforms on a `vmap`-batched tensor; pass "
    "`all_layers=True` for whole-batch host reads."
)


def _check_not_vmapped(leaves: Iterable[Any], message: str | None) -> None:
    """
    Raise ``RuntimeError(message)`` if ``message`` is set and any tensor
    leaf is ``vmap``-batched outside ``torch.compile`` tracing.
    """
    if message is None or is_compiling():
        return
    for leaf in leaves:
        if isinstance(leaf, Tensor) and is_vmapped(leaf):
            raise RuntimeError(message)


@contextlib.contextmanager
def outside_transforms(
    value: _T,
    *,
    all_layers: bool = False,
    vmap_error: str | None = None,
) -> Iterator[_T]:
    """
    Temporarily step outside active ``torch.func`` transform layers and yield
    ``value`` with its tensor leaves unwrapped.

    Accepts a single :class:`~torch.Tensor` or any registered pytree (e.g. a
    tuple of tensors, or a :class:`~tad_mctc.tree.Node` such as
    :class:`~tad_mctc.io.structure.Structure`). When no leaf changes (such as
    in plain eager mode on detached tensors), the original object is yielded
    without rebuilding the container.

    Parameters
    ----------
    value : _T
        Tensor or pytree to unwrap.
    all_layers : bool, optional
        If ``True``, unwrap every wrapper via :func:`unwrap_all` (including
        ``vmap`` ``BatchedTensor`` layers) for whole-batch host reads. If
        ``False`` (default), unwrap primals via :func:`unwrap_primal` and
        reject any ``vmap``-batched tensor leaf.
    vmap_error : str | None, optional
        Custom error message raised when ``all_layers`` is ``False`` and any
        tensor leaf is ``vmap``-batched. Mutually exclusive with
        ``all_layers=True``.

    Yields
    ------
    _T
        ``value`` with its tensor leaves unwrapped.

    Raises
    ------
    ValueError
        If both ``all_layers=True`` and ``vmap_error`` are given.
    RuntimeError
        If ``all_layers`` is ``False`` and any tensor leaf is ``vmap``-batched.
    """
    if all_layers and vmap_error is not None:
        raise ValueError(
            "`all_layers=True` and `vmap_error` are mutually exclusive."
        )

    unwrap_fn = unwrap_all if all_layers else unwrap_primal
    err = None if all_layers else (vmap_error or _DEFAULT_VMAP_ERROR)

    if isinstance(value, Tensor):
        _check_not_vmapped((value,), err)
        with without_transforms():
            yield unwrap_fn(value)  # type: ignore[misc]
        return

    if (
        isinstance(value, tuple)
        and type(value) is tuple
        and all(item is None or isinstance(item, Tensor) for item in value)
    ):
        _check_not_vmapped(value, err)
        with without_transforms():
            unwrapped_tuple = tuple(
                unwrap_fn(item) if isinstance(item, Tensor) else None
                for item in value
            )
            if all(new is old for new, old in zip(unwrapped_tuple, value)):
                yield value
            else:
                yield unwrapped_tuple  # type: ignore[misc]
        return

    leaves, spec = pytree.tree_flatten(value)
    _check_not_vmapped(leaves, err)

    with without_transforms():
        unwrapped = [
            unwrap_fn(leaf) if isinstance(leaf, Tensor) else leaf
            for leaf in leaves
        ]
        if all(new is old for new, old in zip(unwrapped, leaves)):
            yield value
        else:
            yield pytree.tree_unflatten(unwrapped, spec)


def host_any(mask: Tensor) -> bool:
    """
    Whether any element of ``mask`` is set, read on the host across all
    ``torch.func`` transform layers (including ``vmap``).

    Parameters
    ----------
    mask : Tensor
        Boolean mask.

    Returns
    -------
    bool
        ``True`` if any element, in any lane of a ``vmap``, is set.
    """
    with without_transforms():
        return bool(unwrap_all(mask).any())


def host_all(mask: Tensor) -> bool:
    """
    Whether all elements of ``mask`` are set, read on the host across all
    ``torch.func`` transform layers (including ``vmap``).

    Parameters
    ----------
    mask : Tensor
        Boolean mask.

    Returns
    -------
    bool
        ``True`` if all elements, in every lane of a ``vmap``, are set.
    """
    with without_transforms():
        return bool(unwrap_all(mask).all())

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
Autograd Runtime Adapter (internal)
===================================

Sole adapter in ``tad_mctc`` for private PyTorch transform internals
(``torch._C._functorch``, ``torch._C._dispatch_keys``,
``torch._functorch.pyfunctorch``, and private ``torch.autograd.forward_ad``
controls).

All higher-level predicates (:mod:`.checks`), unwrapping utilities
(:mod:`.unwrap`), nested forward-mode lowering (:mod:`.nested`), custom
autograd dispatch (:mod:`._function`), and gradcheck helpers
(:mod:`.gradcheck`) go through this module so PyTorch upgrades touch one file.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from types import TracebackType
from typing import Any

import torch
from torch._C import _functorch as _ft  # pylint: disable=no-name-in-module
from torch._functorch.pyfunctorch import (
    retrieve_current_functorch_interpreter as _retrieve_interpreter,
)
from torch.autograd.forward_ad import (
    _set_fwd_grad_enabled,  # pylint: disable=protected-access
)

from ..tools.compile import is_compiling
from ..typing import Tensor

# pylint: disable=protected-access
_VMAP_MODE_KEY = torch._C._parse_dispatch_key("VmapMode") or "VmapMode"
# pylint: enable=protected-access

__all__: list[str] = []


class TransformStackGuard:
    """
    Context manager that temporarily pops active ``torch.func`` dynamic layers
    and restores them in reverse order on exit.

    * ``pop_on_enter=True, above_level=None`` (default): pops every active
      layer on entry (backing :class:`.unwrap.without_transforms`).
    * ``pop_on_enter=True, above_level=<int>``: pops only layers strictly above
      ``above_level`` on entry.
    * ``pop_on_enter=False``: enters without popping; the caller pops
      incrementally via :meth:`pop_above`.

    Outside any transform, entering and exiting is a single pointer check with
    no allocations.
    """

    __slots__ = ("_above_level", "_pop_on_enter", "_popped")

    def __init__(
        self,
        *,
        pop_on_enter: bool = True,
        above_level: int | None = None,
    ) -> None:
        self._pop_on_enter = pop_on_enter
        self._above_level = above_level
        self._popped: list[Any] | None = None

    def pop_above(self, level: int | None = None) -> Any:
        """Pop layers strictly above ``level`` (all layers if ``None``) and
        return the new top interpreter, or ``None`` if the stack is empty.

        Negative levels (``-1`` for unwrapped tensors, ``-2`` for dead
        wrappers) do not correspond to an active dynamic layer and leave the
        stack untouched.
        """
        top = _ft.peek_interpreter_stack()
        if level is not None and level < 0:
            return top
        while top is not None and (level is None or top.level() > level):
            if self._popped is None:
                self._popped = []
            self._popped.append(_ft.pop_dynamic_layer_stack())
            top = _ft.peek_interpreter_stack()
        return top

    def __enter__(self) -> TransformStackGuard:
        if self._pop_on_enter:
            self.pop_above(self._above_level)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._popped is None:
            return
        for layer in reversed(self._popped):
            _ft.push_dynamic_layer_stack(layer)
        self._popped = None


def has_functorch_stack() -> bool:
    """Whether any ``torch.func`` interpreter layer is currently active."""
    return _ft.peek_interpreter_stack() is not None


def has_eager_forward_ad() -> bool:
    """Whether an eager ``torch.autograd.forward_ad`` dual level is open."""
    # pylint: disable=protected-access
    return bool(torch.autograd.forward_ad._current_level >= 0)


def has_legacy_vmap() -> bool:
    """Whether legacy ``VmapMode`` is active in dispatch TLS (used by
    ``torch.autograd.functional.jacobian(..., vectorize=True)`` and
    ``torch.autograd.grad(..., is_grads_batched=True)``)."""
    # pylint: disable=protected-access
    return bool(torch._C._dispatch_tls_is_dispatch_key_included(_VMAP_MODE_KEY))


def in_eager_forward_ad() -> bool:
    """Whether an eager ``torch.autograd.forward_ad`` level is active outside
    ``torch.compile`` tracing and outside any ``torch.func`` transform
    (which ``torch.func.jvp`` cannot nest)."""
    return (
        not is_compiling()
        and has_eager_forward_ad()
        and not has_functorch_stack()
    )


def is_wrapped(x: Tensor) -> bool:
    """Whether ``x`` carries any ``torch.func`` wrapper."""
    return bool(_ft.is_functorch_wrapped_tensor(x))


def is_batched(x: Tensor) -> bool:
    """Whether ``x``'s outermost wrapper is a ``vmap`` ``BatchedTensor``."""
    return bool(_ft.is_batchedtensor(x))


def is_legacy_batched(x: Tensor) -> bool:
    """Whether ``x`` carries the legacy ``Batched`` dispatch key (used by
    ``torch.autograd.functional.jacobian(..., vectorize=True)``)."""
    # pylint: disable=protected-access
    return bool(torch._C._dispatch_keys(x).has("Batched"))


def is_grad_tracking(x: Tensor) -> bool:
    """Whether ``x``'s outermost wrapper is a grad-tracking tensor."""
    return bool(_ft.is_gradtrackingtensor(x))


def is_zerotensor(x: Tensor) -> bool:
    """Whether ``x`` is a PyTorch symbolic ``ZeroTensor``."""
    return bool(x._is_zerotensor())  # pylint: disable=protected-access


def unwrap_one(x: Tensor) -> Tensor:
    """Peel one ``torch.func`` wrapper layer off ``x``."""
    return _ft.get_unwrapped(x)


def unwrap_if_dead(x: Tensor) -> Tensor:
    """Strip outermost dead ``torch.func`` wrappers (e.g. from an exited
    ``vjp`` whose pullback runs under an enclosing transform)."""
    return _ft.unwrap_if_dead(x)


def wrapper_level(x: Tensor) -> int:
    """Return the dynamic transform level of ``x``'s outermost wrapper."""
    return int(_ft.maybe_get_level(x))


def is_jvp_interpreter(interpreter: Any) -> bool:
    """Whether ``interpreter`` is a ``torch.func`` forward-mode JVP layer."""
    return (
        interpreter is not None and interpreter.key() == _ft.TransformType.Jvp
    )


def unpack_dual(x: Tensor) -> tuple[Tensor, Tensor | None]:
    """Return ``(primal, tangent)`` from eager ``torch.autograd.forward_ad``."""
    dual = torch.autograd.forward_ad.unpack_dual(x)
    return dual.primal, dual.tangent


def has_forward_dual_tangent(x: Tensor) -> bool:
    """Whether ``x`` carries a non-``None`` forward-AD tangent at the current
    level."""
    return torch.autograd.forward_ad.unpack_dual(x).tangent is not None


def current_jvp_interpreter() -> tuple[Any | None, bool]:
    """Return ``(interpreter, blocked)`` for nested JVP lowering.

    ``interpreter`` is the active top-of-stack JVP interpreter when the current
    functorch interpreter is a ``TransformType.Jvp`` layer, else ``None``.
    When ``interpreter`` is ``None``, ``blocked`` is ``True`` if more than one
    JVP layer sits on the stack (meaning an outer JVP cannot see through a
    generated ``vmap`` layer).
    """
    stack = _ft.get_interpreter_stack()
    if not stack:
        return None, False

    interpreter = _retrieve_interpreter()
    if is_jvp_interpreter(interpreter):
        return interpreter, False

    blocked = sum(1 for item in stack if is_jvp_interpreter(item)) > 1
    return None, blocked


@contextlib.contextmanager
def lowered_jvp(interpreter: Any) -> Generator[int, None, None]:
    """Run one level below ``interpreter`` with forward-mode AD enabled,
    yielding ``interpreter.level()``."""
    with interpreter.lower(), _set_fwd_grad_enabled(True):
        yield int(interpreter.level())


def unwrap_for_grad(value: Tensor, level: int) -> Tensor:
    """Unwrap ``value`` from the functorch grad/jvp layer at ``level``."""
    return _ft._unwrap_for_grad(
        _ft.unwrap_if_dead(value), level
    )  # pylint: disable=protected-access


def wrap_for_grad(value: Tensor, level: int) -> Tensor:
    """Re-wrap ``value`` into the functorch grad/jvp layer at ``level``."""
    return _ft._wrap_for_grad(value, level)  # pylint: disable=protected-access


@contextlib.contextmanager
def disable_vmap_fallback() -> Generator[None, None, None]:
    """Temporarily disable PyTorch's silent ``vmap`` loop fallback."""
    # pylint: disable=protected-access
    previous = _ft._is_vmap_fallback_enabled()  # type: ignore[attr-defined]
    _ft._set_vmap_fallback_enabled(False)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        _ft._set_vmap_fallback_enabled(previous)  # type: ignore[attr-defined]

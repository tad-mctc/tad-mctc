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
(``torch._C._functorch``, ``torch._C._dispatch_keys``, ``torch._C._dynamo``,
``torch._functorch.pyfunctorch``, and private ``torch.autograd.forward_ad``
controls).

All higher-level predicates (:mod:`.checks`), unwrapping utilities
(:mod:`.unwrap`), nested forward-mode lowering (:mod:`.nested`), custom
autograd dispatch (:mod:`._function`), and gradcheck helpers
(:mod:`.gradcheck`) go through this module so PyTorch upgrades touch one file.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable, Generator
from types import TracebackType
from typing import Any, NamedTuple, TypeVar

import torch
from torch._C import _functorch as _ft  # pylint: disable=no-name-in-module
from torch._C._dynamo.eval_frame import (  # pylint: disable=import-error
    _FrameAction,
    _FrameExecStrategy,
    set_code_exec_strategy,
    set_eval_frame,
)
from torch._functorch.pyfunctorch import (
    retrieve_current_functorch_interpreter as _retrieve_interpreter,
)
from torch.autograd.forward_ad import (
    _set_fwd_grad_enabled,  # pylint: disable=protected-access
)

from .._version import __tversion__
from ..tools.compile import is_compiling
from ..typing import Tensor

# pylint: disable=protected-access
_VMAP_MODE_KEY = torch._C._parse_dispatch_key("VmapMode") or "VmapMode"
# pylint: enable=protected-access

__all__: list[str] = []

_T = TypeVar("_T")

# `torch.compile` of `vjp` or `jacrev` can return zeros if it cannot compile the
# whole function.
_SPLIT_VJP_BUG = __tversion__ < "2.12.0"

# Functions of PyTorch 2.9 to 2.11 that run the transforms (`jacrev` uses `vjp`).
_TRANSFORMS = (
    "_vjp_with_argnums",
    "_jvp_with_argnums",
    "grad_and_value_impl",
    "vmap_impl",
)


def _in_compiled_vjp() -> bool:
    """
    Whether ``vjp`` is the outermost transform inside of a compiled function,
    also if that function calls other compiled functions.

    Only for code that runs in eager mode, i.e., if Dynamo could not compile the
    function as a whole. Transforms do not count where Dynamo compiles nothing:
    inside of a function with ``torch.compiler.disable``, and with
    ``torch.compiler.set_stance("force_eager")``.
    """
    outermost = None
    frame = inspect.currentframe()
    while frame is not None:
        name = frame.f_code.co_name
        if name in _TRANSFORMS:
            outermost = name
        elif frame.f_globals.get("__name__") == "torch._dynamo.eval_frame":
            if name == "_fn":  # from `torch.compiler.disable`
                outermost = None
            elif name == "compile_wrapper":
                if frame.f_globals["_stance"].stance == "force_eager":
                    return False
                if outermost == "_vjp_with_argnums":
                    return True
        frame = frame.f_back
    return False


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

    While layers are popped, Dynamo does not compile the functions that are
    called. For ``vmap`` or ``jacrev`` of a compiled function, it would compile
    them one by one, and fail because of the missing layers. Popping a layer
    raises an error where PyTorch before 2.12 can return zeros: in a compiled
    ``vjp`` or ``jacrev`` whose function Dynamo cannot compile as a whole.

    Outside any transform, entering and exiting is a single pointer check with
    no allocations.
    """

    __slots__ = ("_above_level", "_compiler", "_pop_on_enter", "_popped")

    def __init__(
        self,
        *,
        pop_on_enter: bool = True,
        above_level: int | None = None,
    ) -> None:
        self._pop_on_enter = pop_on_enter
        self._above_level = above_level
        self._popped: list[Any] | None = None
        self._compiler: Any = None

    def pop_above(self, level: int | None = None) -> Any:
        """
        Pop all layers of the transform stack above a level.

        Negative levels (``-1`` for unwrapped tensors, ``-2`` for dead wrappers)
        do not correspond to an active dynamic layer and leave the stack
        untouched.

        Parameters
        ----------
        level : int | None, optional
            Level to stop at: only layers strictly above it are popped. Defaults
            to ``None``, which pops all layers.

        Returns
        -------
        Any
            The new top interpreter, or ``None`` if the stack is empty.

        Raises
        ------
        RuntimeError
            In a compiled ``vjp`` or ``jacrev`` that can return zeros (before
            PyTorch 2.12).
        """
        top = _ft.peek_interpreter_stack()
        if level is not None and level < 0:
            return top
        while top is not None and (level is None or top.level() > level):
            if self._popped is None:
                compiler = set_eval_frame(None)
                if _SPLIT_VJP_BUG and _in_compiled_vjp():
                    set_eval_frame(compiler)
                    raise RuntimeError(
                        "PyTorch before 2.12 can return zeros for a `vjp` or "
                        "`jacrev` inside of a compiled function that it cannot "
                        "compile as a whole, as here. Use `grad` or `jacfwd`, "
                        "run it without `torch.compile`, or use PyTorch 2.12 "
                        "or later."
                    )
                self._popped, self._compiler = [], compiler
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
        set_eval_frame(self._compiler)


def has_functorch_stack() -> bool:
    """
    Whether any ``torch.func`` interpreter layer is currently active.

    Returns
    -------
    bool
        ``True`` inside at least one ``torch.func`` transform.
    """
    return _ft.peek_interpreter_stack() is not None


def has_eager_forward_ad() -> bool:
    """
    Whether an eager ``torch.autograd.forward_ad`` dual level is open.

    Returns
    -------
    bool
        ``True`` inside a ``torch.autograd.forward_ad`` level.
    """
    # pylint: disable=protected-access
    return bool(torch.autograd.forward_ad._current_level >= 0)


def has_legacy_vmap() -> bool:
    """
    Whether legacy ``VmapMode`` is active in the dispatch TLS.

    It is used by ``torch.autograd.functional.jacobian(..., vectorize=True)``
    and ``torch.autograd.grad(..., is_grads_batched=True)``.

    Returns
    -------
    bool
        ``True`` inside the legacy ``vmap``.
    """
    # pylint: disable=protected-access
    return bool(torch._C._dispatch_tls_is_dispatch_key_included(_VMAP_MODE_KEY))


def in_eager_forward_ad() -> bool:
    """
    Whether an eager ``torch.autograd.forward_ad`` level is open in which
    ``torch.func.jvp`` cannot be nested.

    A forward-mode layer of ``torch.func`` opens a level as well, in which it
    can. Layers of other transforms (``grad``, ``vmap``) make no difference.

    Returns
    -------
    bool
        ``True`` in an eager forward-mode level outside of tracing and of
        forward-mode transforms.
    """
    if is_compiling() or not has_eager_forward_ad():
        return False

    stack = _ft.get_interpreter_stack() or ()
    return not any(is_jvp_interpreter(item) for item in stack)


def is_wrapped(x: Tensor) -> bool:
    """
    Whether ``x`` carries any ``torch.func`` wrapper.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` for a tensor of an active or exited transform.
    """
    return bool(_ft.is_functorch_wrapped_tensor(x))


def is_batched(x: Tensor) -> bool:
    """
    Whether ``x``'s outermost wrapper is a ``vmap`` ``BatchedTensor``.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` if the outermost wrapper is a batched one.
    """
    return bool(_ft.is_batchedtensor(x))


def is_legacy_batched(x: Tensor) -> bool:
    """
    Whether ``x`` carries the legacy ``Batched`` dispatch key.

    The key is used by ``torch.autograd.functional.jacobian(...,
    vectorize=True)``.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` for a tensor batched by the legacy ``vmap``.
    """
    # Such a tensor only exists inside of its `vmap`, which is much faster to
    # check than the keys of the tensor.
    if not has_legacy_vmap():
        return False

    # pylint: disable=protected-access
    return bool(torch._C._dispatch_keys(x).has("Batched"))


def unwrap_legacy(x: Tensor) -> Tensor:
    """
    Remove all wrappers of the legacy ``vmap`` around ``x``.

    Parameters
    ----------
    x : Tensor
        Tensor to unwrap.

    Returns
    -------
    Tensor
        The tensor below, with the mapped dimensions in front (of size one for
        an inner ``vmap`` that does not map ``x``), or ``x`` itself without
        such a wrapper.
    """
    if not is_legacy_batched(x):
        return x

    # pylint: disable=protected-access
    # Only starting a new level tells the current one.
    level = torch._C._vmapmode_increment_nesting() - 1
    torch._C._vmapmode_decrement_nesting()

    while level > 0 and is_legacy_batched(x):
        x = torch._remove_batch_dim(x, level, 1, 0)
        level -= 1

    return x


def is_grad_tracking(x: Tensor) -> bool:
    """
    Whether ``x``'s outermost wrapper is a grad-tracking tensor.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` if the outermost wrapper tracks gradients or tangents.
    """
    return bool(_ft.is_gradtrackingtensor(x))


def is_zerotensor(x: Tensor) -> bool:
    """
    Whether ``x`` is a PyTorch symbolic ``ZeroTensor``.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` for a symbolic zero without storage.
    """
    return bool(x._is_zerotensor())  # pylint: disable=protected-access


def unwrap_one(x: Tensor) -> Tensor:
    """
    Peel one ``torch.func`` wrapper layer off ``x``.

    Parameters
    ----------
    x : Tensor
        Wrapped tensor.

    Returns
    -------
    Tensor
        The tensor one level below.
    """
    return _ft.get_unwrapped(x)


def unwrap_if_dead(x: Tensor) -> Tensor:
    """
    Strip the outermost dead ``torch.func`` wrappers.

    A wrapper is dead once its transform has exited, e.g. that of a ``vjp``
    whose pullback runs under an enclosing transform.

    Parameters
    ----------
    x : Tensor
        Tensor, wrapped or not.

    Returns
    -------
    Tensor
        The tensor without dead wrappers.
    """
    return _ft.unwrap_if_dead(x)


def wrapper_level(x: Tensor) -> int:
    """
    Dynamic transform level of the outermost wrapper of ``x``.

    Parameters
    ----------
    x : Tensor
        Tensor, wrapped or not.

    Returns
    -------
    int
        The level; ``-1`` for an unwrapped tensor and ``-2`` for a dead wrapper.
    """
    return int(_ft.maybe_get_level(x))


def is_jvp_interpreter(interpreter: Any) -> bool:
    """
    Whether ``interpreter`` is a ``torch.func`` forward-mode JVP layer.

    Parameters
    ----------
    interpreter : Any
        Interpreter of a transform layer, or ``None``.

    Returns
    -------
    bool
        ``True`` for a forward-mode layer.
    """
    return (
        interpreter is not None and interpreter.key() == _ft.TransformType.Jvp
    )


def unpack_dual(x: Tensor) -> tuple[Tensor, Tensor | None]:
    """
    Split a dual tensor of eager ``torch.autograd.forward_ad``.

    Parameters
    ----------
    x : Tensor
        Tensor, dual or not.

    Returns
    -------
    tuple[Tensor, Tensor | None]
        The primal and the tangent, which is ``None`` for a tensor that is not
        dual.
    """
    dual = torch.autograd.forward_ad.unpack_dual(x)
    return dual.primal, dual.tangent


def has_forward_dual_tangent(x: Tensor) -> bool:
    """
    Whether ``x`` carries a forward-mode tangent at the current level.

    Parameters
    ----------
    x : Tensor
        Tensor to check.

    Returns
    -------
    bool
        ``True`` if the tangent is not ``None``.
    """
    return torch.autograd.forward_ad.unpack_dual(x).tangent is not None


def _traced_layers() -> tuple[tuple[str, int, bool], ...]:
    """
    Kind and level of the active ``torch.func`` layers, outermost first, and
    whether gradients were enabled outside of each reverse-mode layer.

    Dynamo cannot trace the query of the layers, but keeps the layers of the
    traced code active, so they are constants of the trace.
    """
    layers = []
    for layer in _ft.get_interpreter_stack() or ():
        kind = layer.key()
        outside = (
            _ft.CGradInterpreterPtr(layer).prevGradMode()
            if kind == _ft.TransformType.Grad
            else True
        )
        layers.append((kind.name, layer.level(), outside))
    return tuple(layers)


def _maps_single_jvp() -> bool:
    """
    Whether a forward-mode layer is inside of ``vmap`` layers that have a single
    lane in total. A constant of the trace, like :func:`_traced_layers`.
    """
    lanes = 0
    for layer in _ft.get_interpreter_stack() or ():
        kind = layer.key()
        if kind == _ft.TransformType.Vmap:
            lanes = max(lanes, 1) * _ft.CVmapInterpreterPtr(layer).batchSize()
        elif kind == _ft.TransformType.Jvp and lanes == 1:
            return True
    return False


def _traces_autograd() -> bool:
    """Whether Dynamo traces ``torch.autograd.grad`` in compiled code (opt-in)."""
    config = torch._dynamo.config  # pylint: disable=protected-access
    return bool(getattr(config, "trace_autograd_ops", False))


def _backend_name() -> str:
    """
    Name of the backend that compiles the traced code. Empty for unknown
    backends and other tracers, such as ``torch.export``.
    """
    # pylint: disable-next=import-outside-toplevel
    from torch._dynamo.symbolic_convert import InstructionTranslator

    try:
        backend = InstructionTranslator.current_tx().output.compiler_fn
    except AttributeError:
        return ""

    return str(getattr(backend, "__name__", ""))


def _is_open_ended() -> bool:
    """
    Whether the backend may run the traced graph as it is, like ``"eager"``, and
    not a graph of its first derivatives (AOTAutograd). Assumed for unknown
    backends and other tracers.
    """
    name = _backend_name()
    return name != "inductor" and not name.startswith("aot_")


def raise_while_tracing(message: str) -> None:
    """
    Raise a ``RuntimeError`` from code that ``torch.compile`` traces.

    With a plain ``raise`` in traced code, users do not see the message on all
    versions of PyTorch and only with ``fullgraph=True``.

    Parameters
    ----------
    message : str
        The error message.

    Raises
    ------
    RuntimeError
        Always. Dynamo reports it as an ``InternalTorchDynamoError``.
    """
    raise RuntimeError(message)


# The mark of `torch.compiler.assume_constant_result`, which would import Dynamo.
for _constant in (
    _traced_layers,
    _maps_single_jvp,
    _traces_autograd,
    _backend_name,
    _is_open_ended,
    raise_while_tracing,
):
    setattr(_constant, "_dynamo_marked_constant", True)


def compiles_natively() -> bool:
    """
    Whether code is traced by ``torch.compile`` with its default backend, which
    generates native code.

    Returns
    -------
    bool
        ``True`` while tracing for the backend ``"inductor"``.
    """
    return is_compiling() and _backend_name() == "inductor"


def compiles_single_jvp() -> bool:
    """
    Whether ``torch.compile`` generates native code for a forward-mode derivative
    inside of ``vmap`` with a single lane, as in ``jacfwd`` by one number.

    A missing tangent is zero there, and native code keeps it as a constant of
    one element. Sums by an index that start from it are wrong before PyTorch
    2.16, which raises an error instead. Several lanes and ``jvp`` alone are not
    affected.

    Returns
    -------
    bool
        ``True`` while tracing such a derivative for the backend ``"inductor"``.
    """
    return compiles_natively() and _maps_single_jvp()


class TracedDerivatives(NamedTuple):
    """Derivatives of a call that ``torch.compile`` traces."""

    tracked: bool
    """Whether a reverse-mode derivative is taken by one of the inputs."""

    nested: int
    """
    Number of reverse-mode derivatives around the call: every ``torch.func``
    layer that records, and plain autograd if an input requires a gradient
    below all layers. A layer counts even if no input depends on it, since the
    cotangents may.
    """

    order: int
    """
    Highest visible order of a derivative by the inputs: ``nested`` and the
    forward-mode layers.
    """

    layers: tuple[str, ...]
    """
    Kinds of the active ``torch.func`` layers, outermost first. An open level of
    ``torch.autograd.forward_ad`` is reported as the outermost ``"Jvp"``.
    """

    autograd_ops: bool
    """Whether compiled code can itself call ``torch.autograd.grad``."""

    open_ended: bool
    """
    Whether derivatives outside of compiled code differentiate the traced graph,
    as with the backend ``"eager"``. They are not all visible: the graph can be
    differentiated repeatedly, and inputs that are wrapped by outer transforms
    do not tell whether they require a gradient below them.
    """


def traced_derivatives(*tensors: Tensor) -> TracedDerivatives:
    """
    Find the derivatives of a call that ``torch.compile`` traces.

    Parameters
    ----------
    *tensors : Tensor
        Differentiable inputs of the call.

    Returns
    -------
    TracedDerivatives
        The derivatives by ``tensors`` and the transforms around the call.
    """
    layers = _traced_layers()

    # Forward-mode layers open a level of `forward_ad`, too. The position of any
    # other level among the layers is unknown. Dynamo only recompiles for another
    # level if it traces this check, so it cannot be a part of the constant above.
    if has_eager_forward_ad() and "Jvp" not in [kind for kind, *_ in layers]:
        layers = (("Jvp", 0, True), *layers)

    # Dynamo does not report that a differentiated input is tracked if it is
    # passed on as it is, but only for tensors computed from it.
    tensors = tuple(x.view_as(x) for x in tensors)
    recording = torch.is_grad_enabled()
    tracked = False
    nested = 0
    tangents = 0

    # pylint: disable=protected-access
    for kind, level, enabled_outside in reversed(layers):
        if kind == "Vmap":
            tensors = tuple(_ft._unwrap_batched(x, level)[0] for x in tensors)
            continue

        if kind == "Jvp":
            tangents += 1

        if kind == "Grad" and recording:
            nested += 1
            tracked = tracked or any(x.requires_grad for x in tensors)

        recording = recording and enabled_outside
        tensors = tuple(_ft._unwrap_for_grad(x, level) for x in tensors)
    # pylint: enable=protected-access

    if recording and any(x.requires_grad for x in tensors):
        nested += 1
        tracked = True

    return TracedDerivatives(
        tracked,
        nested,
        nested + tangents,
        tuple(kind for kind, *_ in layers),
        _traces_autograd(),
        _is_open_ended(),
    )


def current_jvp_interpreter() -> tuple[Any | None, bool]:
    """
    Find the JVP layer that a nested JVP must be lowered to.

    Returns
    -------
    tuple[Any | None, bool]
        ``(interpreter, blocked)``. ``interpreter`` is the active interpreter if
        it is a JVP layer, else ``None``. In the latter case, ``blocked`` is
        ``True`` if more than one JVP layer sits on the stack, meaning an outer
        JVP cannot see through a generated ``vmap`` layer.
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
    """
    Run one level below ``interpreter`` with forward-mode AD enabled.

    Parameters
    ----------
    interpreter : Any
        Interpreter of the JVP layer to leave.

    Yields
    ------
    int
        The level of ``interpreter``.
    """
    with interpreter.lower(), _set_fwd_grad_enabled(True):
        yield int(interpreter.level())


def unwrap_for_grad(value: Tensor, level: int) -> Tensor:
    """
    Unwrap ``value`` from the functorch grad/jvp layer at ``level``.

    Parameters
    ----------
    value : Tensor
        Tensor of the layer.
    level : int
        Level of the grad/jvp layer.

    Returns
    -------
    Tensor
        The tensor below the layer.
    """
    return _ft._unwrap_for_grad(
        _ft.unwrap_if_dead(value), level
    )  # pylint: disable=protected-access


def wrap_for_grad(value: Tensor, level: int) -> Tensor:
    """
    Re-wrap ``value`` into the functorch grad/jvp layer at ``level``.

    Parameters
    ----------
    value : Tensor
        Tensor below the layer.
    level : int
        Level of the grad/jvp layer.

    Returns
    -------
    Tensor
        The tensor of the layer.
    """
    return _ft._wrap_for_grad(value, level)  # pylint: disable=protected-access


@contextlib.contextmanager
def dynamo_disabled() -> Generator[None, None, None]:
    """
    Keep Dynamo from compiling the functions that are called, like
    ``torch.compiler.disable``, but without importing Dynamo.

    Yields
    ------
    None
        Nothing; the previous setting is restored on exit.
    """
    compiler = set_eval_frame(None)
    try:
        yield
    finally:
        set_eval_frame(compiler)


def never_compiled_alone(fn: Callable[..., _T]) -> Callable[..., _T]:
    """
    Keep Dynamo from compiling ``fn`` on its own, with everything it calls.

    Dynamo still traces ``fn`` as a part of other functions, unlike with
    ``torch.compiler.disable``.

    Parameters
    ----------
    fn : Callable[..., _T]
        Python function, whose code object is marked in place.

    Returns
    -------
    Callable[..., _T]
        The same function.
    """
    strategy = _FrameExecStrategy(_FrameAction.SKIP, _FrameAction.SKIP)
    set_code_exec_strategy(fn.__code__, strategy)
    return fn


@contextlib.contextmanager
def disable_vmap_fallback() -> Generator[None, None, None]:
    """
    Temporarily disable PyTorch's silent ``vmap`` loop fallback.

    Yields
    ------
    None
        Nothing; the previous setting is restored on exit.
    """
    # pylint: disable=protected-access
    previous = _ft._is_vmap_fallback_enabled()  # type: ignore[attr-defined]
    _ft._set_vmap_fallback_enabled(False)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        _ft._set_vmap_fallback_enabled(previous)  # type: ignore[attr-defined]

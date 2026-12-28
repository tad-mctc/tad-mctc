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
Autograd Utility: Custom Function Base & Helpers
================================================

Internal :class:`CustomFunction` base and shared differentiation helpers for
custom autograd rules that compose with ``torch.compile``, ``vmap``,
``jacrev``, ``jacfwd``, and ``torch.autograd.forward_ad``.

PyTorch (up to 2.16) requires several workarounds around
``torch.autograd.Function``:

- Dynamo cannot trace a ``Function`` with a custom ``jvp`` while gradients are
  recorded ("Unsupported custom jvp"). :class:`CustomFunction` synthesizes a
  reverse-only twin (without ``jvp``) for ``torch.compile`` and a full class
  (with ``jvp`` automatically wrapped in :func:`.nested.nested_jvp`) for eager
  execution.
- Under ``torch.compile``, Dynamo inlines ``forward`` during forward-mode AD
  and ignores ``jvp`` (PyTorch 2.16 raises if there is one). For Functions
  whose ``forward`` does not express their true derivatives
  (``differentiable_forward = False``, the default) and that have no
  ``series``, :meth:`CustomFunction.apply` rejects compiled forward mode via
  :func:`reject_forward_mode` and aliases differentiable tensor inputs with
  ``.view_as(...)`` so compiled ``jacrev`` preserves gradients for inputs
  unused by ``forward``.
- Under ``torch.compile``, the ``backward`` of a Function sees its saved
  tensors and cotangents without their dependence on an enclosing derivative,
  and is ignored under ``vmap``. Nested derivatives and derivatives of a
  ``vmap`` are therefore silently wrong. :meth:`CustomFunction.apply` traces a
  differentiable ``forward`` itself inside transforms, or a ``series`` with the
  same derivatives, and rejects these derivatives of the others via
  :func:`reject_nested_derivatives`, which lists what it cannot see.
- With most backends, Dynamo does not compile a function that is called under
  transforms, but tries again for every Python function that it calls. This
  includes the ``vmap`` of a Function, which PyTorch evaluates outside of the
  transforms. Compiled, it has no second derivatives, which PyTorch does not
  always detect. :meth:`CustomFunction.apply` keeps Dynamo out of the rules.
  The same goes for a ``backward`` that runs after the end of
  ``torch.func.vjp``: compiled, it loses the gradients of variables outside of
  the compiled function. :func:`.never_compiled_alone` prevents this.
- Without gradients, Dynamo prepends a :class:`~torch.autograd.function.FunctionCtx`
  as ``args[0]`` to a ``forward`` whose signature uses ``*args`` or default
  parameter values. :class:`CustomFunction` strips that leading context
  automatically when the signature requires it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, ClassVar, NoReturn, TypeGuard, TypeVar

import torch
from torch.autograd.function import FunctionCtx
from torch.utils import _pytree as pytree

from ..tools.compile import is_compiling
from ..typing import Tensor
from ._runtime import (
    dynamo_disabled,
    has_forward_dual_tangent,
    hides_forward_tangents,
    in_eager_forward_ad,
    never_compiled_alone,
    traced_derivatives,
)
from .nested import nested_jvp

__all__ = [
    "CustomFunction",
    "is_differentiable",
    "jvp_tangent",
    "reject_forward_mode",
    "reject_nested_derivatives",
    "vmap_to_front",
]

_T = TypeVar("_T")

_TENSOR = object()
"""Placeholder for a tensor leaf saved by :meth:`CustomFunction.save`."""

_UNSEEN_ORDER = 3
"""
Order of the derivatives assumed if they are not visible while tracing: calls of
``torch.autograd.grad`` inside of compiled code, and derivatives outside of it.
"""


def _noop_setup_context(  # pylint: disable=unused-argument
    ctx: Any, inputs: tuple[Any, ...], output: Any
) -> None:
    """Default ``setup_context`` so PyTorch always uses modern ``forward``."""


def _needs_ctx_strip(fn: Callable[..., Any]) -> bool:
    """Whether Dynamo may prepend ``FunctionCtx`` to ``fn`` under no-grad."""
    for param in inspect.signature(fn).parameters.values():
        if (
            param.kind is inspect.Parameter.VAR_POSITIONAL
            or param.default is not inspect.Parameter.empty
        ):
            return True
    return False


def _wrap_forward(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Strip Dynamo's prepended ``FunctionCtx`` on variadic/default forwards."""
    if not _needs_ctx_strip(fn):
        return fn

    def forward(*args: Any) -> Any:
        if args and isinstance(args[0], FunctionCtx):
            args = args[1:]
        return fn(*args)

    return forward


def _build_functions(
    cls: type[CustomFunction],
) -> tuple[type[torch.autograd.Function], type[torch.autograd.Function]]:
    """
    Synthesize ``(full, reverse)`` :class:`torch.autograd.Function` classes
    for a concrete :class:`CustomFunction` subclass.
    """
    forward = getattr(cls, "forward")
    setup_context = getattr(cls, "setup_context", None) or _noop_setup_context
    backward = getattr(cls, "backward", None)
    jvp = getattr(cls, "jvp", None)
    vmap = getattr(cls, "vmap", None)

    if cls.generate_vmap_rule and vmap is not None:
        raise ValueError(
            f"{cls.__qualname__} sets both `generate_vmap_rule = True` and a "
            "custom `vmap` method; choose one."
        )

    reverse_ns: dict[str, Any] = {
        "__module__": cls.__module__,
        "__qualname__": f"{cls.__qualname__}._Reverse",
        "generate_vmap_rule": cls.generate_vmap_rule,
        "forward": staticmethod(_wrap_forward(forward)),
        "setup_context": staticmethod(setup_context),
    }
    if backward is not None:
        reverse_ns["backward"] = staticmethod(never_compiled_alone(backward))
    if vmap is not None:
        reverse_ns["vmap"] = staticmethod(vmap)

    reverse_cls: type[torch.autograd.Function] = type(
        f"{cls.__name__}Reverse", (torch.autograd.Function,), reverse_ns
    )
    if jvp is None:
        return reverse_cls, reverse_cls

    full_ns: dict[str, Any] = {
        "__module__": cls.__module__,
        "__qualname__": f"{cls.__qualname__}._Full",
        "jvp": staticmethod(nested_jvp(jvp)),
    }
    full_cls: type[torch.autograd.Function] = type(
        cls.__name__, (reverse_cls,), full_ns
    )
    return full_cls, reverse_cls


class CustomFunction:
    """
    Base class for custom autograd rules that compose with ``torch.compile``,
    ``vmap``, ``jacrev``, ``jacfwd``, and ``torch.autograd.forward_ad``.

    Subclasses define ``forward`` and optional ``setup_context``, ``backward``,
    ``jvp``, and ``vmap`` as ``@staticmethod`` methods (using PyTorch 2.0's
    context-free ``forward`` convention) and invoke the rule via ``cls.apply``.

    This class intentionally does not subclass ``torch.autograd.Function``:
    Dynamo intercepts ``.apply`` directly on ``torch.autograd.Function``
    subclasses and bypasses any Python override. Dispatching through a plain
    base class lets Dynamo trace ``apply`` cleanly into the reverse-only twin.
    """

    differentiable_forward: ClassVar[bool] = False
    """
    Whether ``forward`` is plain differentiable PyTorch expressing the
    exact derivatives. Defaults to ``False`` (fail-closed): under
    ``torch.compile``, forward-mode transforms, nested derivatives, and
    derivatives of a ``vmap`` raise ``NotImplementedError``, and
    differentiable tensor inputs are aliased with ``.view_as(...)``. If
    ``True``, compiled transforms differentiate ``forward`` itself, to any
    order; ``backward`` is only used for the backward pass of a compiled
    function (its memory is that of the custom rule), unless the backend, such
    as ``"eager"``, supports derivatives of this pass.
    """

    series: ClassVar[Callable[..., Any] | None] = None
    """
    Optional ``series(order, *args)`` for a ``forward`` that does not express
    the derivatives: plain differentiable PyTorch with the value of ``forward``
    and its exact derivatives up to the total order ``order``, usually a
    perturbation series. Compiled transforms differentiate it, with the number
    of enclosing derivatives as ``order``, instead of raising. Some derivatives
    are not visible, but exact through third order: calls of
    ``torch.autograd.grad`` in compiled code (with the Dynamo option
    ``trace_autograd_ops``), and repeated derivatives outside of compiled code,
    which only backends like ``"eager"`` support.
    """

    generate_vmap_rule: ClassVar[bool] = False
    """Let PyTorch generate the ``vmap`` rule (as ``torch.autograd.Function``)."""

    compile_name: ClassVar[str | None] = None
    """Name reported in errors under compilation; defaults to ``__name__``."""

    # Pure ClassVar annotations so concrete subclasses define narrowed
    # @staticmethod signatures without override diagnostics.
    forward: ClassVar[Callable[..., Any]]
    setup_context: ClassVar[Callable[..., Any]]
    backward: ClassVar[Callable[..., Any]]
    jvp: ClassVar[Callable[..., Any]]
    vmap: ClassVar[Callable[..., Any]]

    _full: ClassVar[type[torch.autograd.Function]]
    _reverse: ClassVar[type[torch.autograd.Function]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "forward", None) is None:
            return
        cls._full, cls._reverse = _build_functions(cls)

    @classmethod
    def apply(cls, *args: Any) -> Any:
        """
        Evaluate the custom autograd function, adapting for ``torch.compile``.

        Parameters
        ----------
        *args : Any
            Arguments of ``forward``.

        Returns
        -------
        Any
            Output of ``forward``, with the custom derivatives attached.

        Raises
        ------
        NotImplementedError
            The class does not define ``forward``, or a compiled call without
            :attr:`differentiable_forward` and :attr:`series` is differentiated
            in forward mode, more than once, or under ``vmap``.
        """
        if not hasattr(cls, "_full"):
            raise NotImplementedError(
                f"{cls.__qualname__} must define `forward`."
            )
        if not is_compiling():
            # Dynamo must not compile the rules (see module docstring).
            with dynamo_disabled():
                return cls._full.apply(*args)

        if cls.differentiable_forward or cls.series is not None:
            # The custom rule only for a single backward pass through compiled
            # code, not for transforms inside of it.
            traced = traced_derivatives(*filter(is_differentiable, args))
            nested = (
                traced.layers
                or traced.autograd_ops
                or (traced.tracked and traced.open_ended)
            )

            # A value also traces `forward`: transforms may reuse its graph.
            if cls.differentiable_forward and (nested or not traced.tracked):
                return cls.forward(*args)

            if cls.series is not None and nested:
                order = traced.order
                if traced.autograd_ops:
                    order += _UNSEEN_ORDER
                elif traced.open_ended:
                    order = max(order, _UNSEEN_ORDER)
                return cls.series(order, *args)

        if not cls.differentiable_forward:
            name = cls.compile_name or cls.__name__
            reject_forward_mode(name, *args)
            reject_nested_derivatives(name, *args)

            # Without a view, Dynamo loses the gradients of inputs that are not
            # used in `forward` (before PyTorch 2.15). It also rejects a tensor
            # that is passed twice.
            # In a `backward`, which records no gradients, views are useless.
            if torch.is_grad_enabled():
                args = tuple(
                    a.view_as(a) if isinstance(a, Tensor) else a for a in args
                )

        return cls._reverse.apply(*args)

    @staticmethod
    def save(ctx: Any, *objects: Any) -> None:
        """
        Save tensors, ``None``, static values, or nested pytrees on ``ctx``
        for both ``backward`` and ``jvp``.

        Tensor leaves are saved via both ``save_for_backward`` and
        ``save_for_forward`` so higher-order derivatives preserve graph
        dependencies. Reconstruct with :meth:`saved`.

        Parameters
        ----------
        ctx : Any
            Context of the autograd function.
        *objects : Any
            Objects to save.
        """
        if all(isinstance(x, Tensor) for x in objects):
            ctx.save_for_backward(*objects)
            ctx.save_for_forward(*objects)
            ctx._tad_saved = None  # pylint: disable=protected-access
            return

        leaves, spec = pytree.tree_flatten(objects)
        tensors = [leaf for leaf in leaves if isinstance(leaf, Tensor)]
        ctx.save_for_backward(*tensors)
        ctx.save_for_forward(*tensors)
        others = [_TENSOR if isinstance(x, Tensor) else x for x in leaves]
        ctx._tad_saved = (others, spec)  # pylint: disable=protected-access

    @staticmethod
    def saved(ctx: Any) -> tuple[Any, ...]:
        """
        Reconstruct the objects saved by :meth:`save`.

        Parameters
        ----------
        ctx : Any
            Context of the autograd function.

        Returns
        -------
        tuple[Any, ...]
            The objects in the order in which they were passed to :meth:`save`.
        """
        meta = ctx._tad_saved  # pylint: disable=protected-access
        if meta is None:
            return tuple(ctx.saved_tensors)

        others, spec = meta
        tensors = iter(ctx.saved_tensors)
        leaves = [next(tensors) if x is _TENSOR else x for x in others]
        return pytree.tree_unflatten(leaves, spec)


def vmap_to_front(tensor: Tensor, dim: int | None, size: int) -> Tensor:
    """
    Move a ``vmap`` batch dimension to axis 0, expanding unmapped tensors.

    Parameters
    ----------
    tensor : Tensor
        Tensor to rearrange.
    dim : int | None
        Position of the batch dimension, ``None`` for an unmapped tensor.
    size : int
        Size of the batch dimension.

    Returns
    -------
    Tensor
        Tensor of shape ``(size, ...)``.
    """
    if dim is None:
        return tensor.expand(size, *tensor.shape)

    return tensor.movedim(dim, 0)


def is_differentiable(value: Any) -> TypeGuard[Tensor]:
    """
    Whether ``value`` is a floating-point or complex tensor.

    Parameters
    ----------
    value : Any
        Object to check.

    Returns
    -------
    TypeGuard[Tensor]
        ``True`` if ``value`` can carry a derivative.
    """
    return isinstance(value, Tensor) and (
        value.is_floating_point() or value.is_complex()
    )


def reject_forward_mode(name: str, *values: Any) -> None:
    """
    Raise if a tensor in ``values`` carries a forward-mode tangent.

    Inside ``torch.compile``, Dynamo inlines the ``forward`` of a
    ``torch.autograd.Function`` under forward-mode transforms (``jacfwd``,
    ``jvp``) and ignores its ``jvp`` rule, so the tangents are those of the
    plain forward computation and silently wrong for Functions whose
    ``forward`` does not express the dependence on their inputs (up to
    PyTorch 2.16, which raises for a Function with a ``jvp`` rule). Call this
    in the ``torch.compile`` branch of such Functions.

    Without ``fullgraph=True``, Dynamo can fall back to the (correct) eager
    derivatives instead of raising, except with the debugging backend
    ``"eager"``.

    Before PyTorch 2.14, traced code does not see tangents that
    ``torch.autograd.forward_ad`` attaches outside of the compiled function, so
    all calls inside of such a level raise, with or without a tangent. Newer
    versions do not trace code with such inputs. Not visible, and therefore still
    silently wrong, are transforms outside of a function that is compiled with
    the backend ``"eager"``, as in ``jacfwd(torch.compile(f, backend="eager"))``.

    Parameters
    ----------
    name : str
        Name of the function, for the error message.
    *values : Any
        Inputs of the Function; values that are not differentiable tensors
        are ignored.

    Raises
    ------
    NotImplementedError
        A tensor carries a forward-mode tangent, or may carry a hidden one.
    """
    hidden = hides_forward_tangents()
    for value in values:
        if is_differentiable(value) and (
            hidden or has_forward_dual_tangent(value)
        ):
            message = (
                "Forward-mode derivatives (jacfwd, jvp, or a level of "
                f"torch.autograd.forward_ad) of '{name}' inside torch.compile "
                "are not supported. Use reverse mode (jacrev) inside compiled "
                "code, or differentiate outside of it."
            )
            # With the backend "eager", a graph break loses the tangent.
            if traced_derivatives(value).open_ended:
                _raise_while_tracing(message)
            raise NotImplementedError(message)


def _raise_while_tracing(message: str) -> NoReturn:
    """Raise ``NotImplementedError`` while Dynamo traces the caller."""
    raise NotImplementedError(message)


# Dynamo turns a traced `raise` into a graph break (without `fullgraph=True`). It
# calls a function with this mark instead of tracing it, so the error reaches the
# user.
setattr(_raise_while_tracing, "_dynamo_marked_constant", True)


def reject_nested_derivatives(name: str, *values: Any) -> None:
    """
    Raise if a traced call takes part in more than a first derivative.

    Inside ``torch.compile``, the ``backward`` of a
    ``torch.autograd.Function`` sees its saved tensors and cotangents without
    their dependence on an enclosing derivative, so nested derivatives (e.g.
    compiled ``jacrev(jacrev(f))``, or a backward pass through a compiled
    ``grad(f)``) miss terms and are silently wrong (up to PyTorch 2.16). Under
    ``vmap``, Dynamo ignores the rules of the Function, so already first
    derivatives are wrong. Call this in the ``torch.compile`` branch of such
    Functions, together with :func:`reject_forward_mode`.

    The check knows the active transforms, but not which derivatives are used.
    It therefore also rejects some calls without a wrong result:

    - a gradient inside of an unrelated outer one;
    - ``jacrev`` of an input that requires a gradient, even without a backward
      pass through the result (detach the input);
    - calls inside of ``jvp`` or ``jacfwd`` over another transform, even if they
      do not depend on the variables, since the tangents of outer transforms
      are not visible.

    Without ``fullgraph=True``, Dynamo can fall back to the (correct) eager
    derivatives instead of raising, except with the debugging backend
    ``"eager"``.

    Not visible while tracing, and therefore still silently wrong, are

    - a backward pass through a compiled gradient by a variable that only
      enters the cotangent, e.g. ``s`` in ``torch.compile(grad(s * f(x)))``;
    - derivatives of a pullback by its cotangent, if ``torch.func.vjp`` has
      already returned: ``_, pull = vjp(f, x); jacrev(pull)(v)``;
    - a second backward pass through compiled code, as for a loss on forces
      from ``torch.autograd.grad(energy, x, create_graph=True)``. PyTorch does
      not support it, but raises an error only if the first pass uses a variable
      of the second as it is, and not a value computed from it. Otherwise, the
      result is wrong, also for functions such as ``exp(x)``: with
      ``torch.autograd.grad`` up to PyTorch 2.16, with ``Tensor.backward``
      before 2.13. ``torch.func.grad`` inside of the compiled function is right;
    - ``torch.autograd.grad(..., create_graph=True)`` inside of compiled code
      with the Dynamo option ``trace_autograd_ops`` (see
      :attr:`CustomFunction.series` for Functions that provide one).

    Parameters
    ----------
    name : str
        Name of the function, for the error message.
    *values : Any
        Inputs of the Function; values that are not differentiable tensors
        are ignored.

    Raises
    ------
    NotImplementedError
        The values are differentiated more than once or under ``vmap``, or
        forward mode encloses another transform.
    """
    traced = traced_derivatives(*filter(is_differentiable, values))
    outer_tangents = "Jvp" in traced.layers[:-1]
    transformed = "Jvp" in traced.layers or "Vmap" in traced.layers
    if outer_tangents or (
        traced.tracked and (traced.nested > 1 or transformed)
    ):
        message = (
            f"Nested derivatives (e.g. a Hessian) of '{name}' and derivatives "
            "under vmap are not supported inside torch.compile. Compile only "
            "a first derivative of inputs that do not require a gradient "
            "themselves, and use vmap and higher derivatives outside of "
            "compiled code."
        )
        # With the backend "eager", a graph break loses the gradient.
        if traced.open_ended:
            _raise_while_tracing(message)
        raise NotImplementedError(message)


def jvp_tangent(
    fn: Callable[..., _T],
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> _T:
    """
    Directional derivative of ``fn(*primals)`` along ``tangents``.

    Supports flat tuples of tensors as well as arbitrary pytrees of primals,
    tangents, and outputs. Works inside both ``torch.func`` forward-mode
    transforms and eager ``torch.autograd.forward_ad``: inside an eager
    forward-AD level (which ``torch.func.jvp`` cannot nest), the JVP is
    evaluated as the pullback of the pullback without detaching so outer
    dual levels remain intact.

    Parameters
    ----------
    fn : Callable[..., _T]
        Function to differentiate.
    primals : tuple[Any, ...]
        Arguments of ``fn``.
    tangents : tuple[Any, ...]
        Direction of the derivative, with the structure of ``primals``.

    Returns
    -------
    _T
        Tangent of the output, with the structure of the output.
    """
    if not in_eager_forward_ad():
        return torch.func.jvp(fn, primals, tangents)[1]

    with torch.enable_grad():
        recorded = torch.func.vjp(fn, *primals)
        out, pullback = recorded[0], recorded[1]
        zeros = pytree.tree_map_only(Tensor, torch.zeros_like, out)
        double = torch.func.vjp(pullback, zeros)[1]
        return double(tangents)[0]

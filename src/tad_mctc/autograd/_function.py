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

PyTorch 2.7–2.14 require several workarounds around ``torch.autograd.Function``:

- Dynamo cannot trace a ``Function`` with a custom ``jvp`` while gradients are
  recorded ("Unsupported custom jvp"). :class:`CustomFunction` synthesizes a
  reverse-only twin (without ``jvp``) for ``torch.compile`` and a full class
  (with ``jvp`` automatically wrapped in :func:`.nested.nested_jvp`) for eager
  execution.
- Under ``torch.compile``, Dynamo inlines ``forward`` during forward-mode AD
  and ignores ``jvp``. For Functions whose ``forward`` does not express their
  true derivatives (``differentiable_forward = False``, the default),
  :meth:`CustomFunction.apply` rejects compiled forward mode via
  :func:`~tad_mctc.tools.compile.reject_forward_mode` and aliases
  differentiable tensor inputs with ``.view_as(...)`` so compiled ``jacrev``
  preserves gradients for inputs unused by ``forward``.
- Without gradients, Dynamo prepends a :class:`~torch.autograd.function.FunctionCtx`
  as ``args[0]`` to a ``forward`` whose signature uses ``*args`` or default
  parameter values. :class:`CustomFunction` strips that leading context
  automatically when the signature requires it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, TypeGuard, TypeVar

import torch
from torch.autograd.function import FunctionCtx
from torch.utils import _pytree as pytree

from ..tools.compile import is_compiling, reject_forward_mode
from ..typing import Tensor
from ._runtime import in_eager_forward_ad
from .nested import nested_jvp

__all__ = [
    "CustomFunction",
    "differentiable_grad_indices",
    "is_differentiable",
    "jvp_tangent",
    "param_jvp",
    "param_vjp",
    "replace_at",
    "vmap_to_front",
]

_T = TypeVar("_T")

_TENSOR = object()
"""Placeholder for a tensor leaf saved by :meth:`CustomFunction.save`."""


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
        reverse_ns["backward"] = staticmethod(backward)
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
    """Whether ``forward`` is plain differentiable PyTorch expressing the
    exact forward-mode derivative. Defaults to ``False`` (fail-closed): under
    ``torch.compile``, forward-mode transforms raise ``NotImplementedError``
    and differentiable tensor inputs are aliased with ``.view_as(...)``."""

    generate_vmap_rule: ClassVar[bool] = False
    """Let PyTorch generate the ``vmap`` rule (as ``torch.autograd.Function``)."""

    compile_name: ClassVar[str | None] = None
    """Name reported in compiled forward-mode errors; defaults to ``__name__``."""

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
        """Evaluate the custom autograd function, adapting for ``torch.compile``."""
        if not hasattr(cls, "_full"):
            raise NotImplementedError(
                f"{cls.__qualname__} must define `forward`."
            )
        if is_compiling():
            if not cls.differentiable_forward:
                reject_forward_mode(cls.compile_name or cls.__name__, *args)
                args = tuple(
                    a.view_as(a) if is_differentiable(a) else a for a in args
                )
            return cls._reverse.apply(*args)
        return cls._full.apply(*args)

    @staticmethod
    def save(ctx: Any, *objects: Any) -> None:
        """
        Save tensors, ``None``, static values, or nested pytrees on ``ctx``
        for both ``backward`` and ``jvp``.

        Tensor leaves are saved via both ``save_for_backward`` and
        ``save_for_forward`` so higher-order derivatives preserve graph
        dependencies. Reconstruct with :meth:`saved`.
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
        """Reconstruct the objects saved by :meth:`save`."""
        meta = ctx._tad_saved  # pylint: disable=protected-access
        if meta is None:
            return tuple(ctx.saved_tensors)

        others, spec = meta
        tensors = iter(ctx.saved_tensors)
        leaves = [next(tensors) if x is _TENSOR else x for x in others]
        return pytree.tree_unflatten(leaves, spec)


def vmap_to_front(tensor: Tensor, dim: int | None, size: int) -> Tensor:
    """Move a ``vmap`` batch dimension to axis 0, expanding unmapped tensors."""
    if dim is None:
        return tensor.expand(size, *tensor.shape)

    return tensor.movedim(dim, 0)


def is_differentiable(value: Any) -> TypeGuard[Tensor]:
    """Whether ``value`` is a floating-point or complex tensor."""
    return isinstance(value, Tensor) and (
        value.is_floating_point() or value.is_complex()
    )


def replace_at(
    params: Sequence[Any], index: Sequence[int], values: Sequence[Tensor]
) -> tuple[Any, ...]:
    """Return ``params`` with entries at ``index`` replaced by ``values``."""
    full = list(params)
    for i, value in zip(index, values):
        full[i] = value

    return tuple(full)


def differentiable_grad_indices(
    params: Sequence[Any], needs_input_grad: Sequence[bool], offset: int
) -> list[int]:
    """
    Return indices of differentiable parameter tensors that need gradients.
    """
    return [
        i
        for i, p in enumerate(params)
        if is_differentiable(p) and needs_input_grad[offset + i]
    ]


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
    """
    if not in_eager_forward_ad():
        return torch.func.jvp(fn, primals, tangents)[1]

    with torch.enable_grad():
        recorded = torch.func.vjp(fn, *primals)
        out, pullback = recorded[0], recorded[1]
        zeros = pytree.tree_map_only(Tensor, torch.zeros_like, out)
        double = torch.func.vjp(pullback, zeros)[1]
        return double(tangents)[0]


def param_vjp(
    fn: Callable[..., Tensor],
    fixed: Tensor,
    params: tuple[Any, ...],
    index: Sequence[int],
    cotangent: Tensor,
    *,
    negate: bool = False,
) -> list[Tensor | None]:
    """
    Pull ``cotangent`` back through ``fn(fixed, *params)`` into ``params`` at
    ``index``, returning a parameter-aligned list (negated when ``negate`` is
    set).
    """
    grads: list[Tensor | None] = [None] * len(params)
    if len(index) == 0:
        return grads

    def fn_params(*values: Tensor) -> Tensor:
        return fn(fixed, *replace_at(params, index, values))

    pullback = torch.func.vjp(fn_params, *(params[i] for i in index))[1]
    for i, grad in zip(index, pullback(cotangent)):
        grads[i] = -grad if negate else grad

    return grads


def param_jvp(
    fn: Callable[..., Tensor],
    fixed: Tensor,
    params: tuple[Any, ...],
    params_dot: tuple[Tensor | None, ...],
) -> Tensor | None:
    """
    Directional derivative of ``fn(fixed, *params)`` along ``params_dot``, or
    ``None`` when no differentiable parameter carries a tangent.
    """
    active = [
        (i, p, t)
        for i, (p, t) in enumerate(zip(params, params_dot))
        if is_differentiable(p) and t is not None
    ]
    if len(active) == 0:
        return None

    index = [i for i, _, _ in active]
    primals = tuple(p for _, p, _ in active)
    tangents = tuple(t for _, _, t in active)

    def fn_params(*values: Tensor) -> Tensor:
        return fn(fixed, *replace_at(params, index, values))

    return jvp_tangent(fn_params, primals, tangents)

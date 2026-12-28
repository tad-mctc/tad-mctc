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
Tree: NodeFunction
==================

Custom autograd functions whose arguments may contain :class:`Node` objects.

``torch.autograd.Function.apply`` only tracks tensors that are passed to it
directly. A tensor inside a :class:`Node` (or a list or dict) is invisible to
it, so its gradient is silently lost. A :class:`NodeFunction` is written like
a ``torch.autograd.Function``, with the static methods ``forward``,
``setup_context``, ``backward`` and optionally ``jvp`` and ``vmap``, but
``apply`` hands torch the tensor leaves of the arguments, and the methods see
the arguments structured as they were passed:

- ``forward(*args)`` and ``setup_context(ctx, inputs, output)`` get the
  arguments of ``apply``. The output must be a tensor or a tuple of tensors.
- ``backward(ctx, *grad_outputs)`` returns one gradient per argument:
  ``None``, a tensor for a tensor, or for a Node (or a list, tuple or dict)
  a dict of the gradients of its fields, nested like the fields. Fields that
  are left out have no gradient. ``ctx.needs_input_grad`` holds the flags in
  the same structure, e.g. ``ctx.needs_input_grad[0].positions``.
- ``jvp(ctx, *tangents)`` gets the tangents structured like the arguments,
  with ``None`` for leaves without a tangent, and returns the tangents of the
  outputs.
- ``vmap(info, in_dims, *args)`` gets ``in_dims`` structured like the
  arguments. Alternatively, set ``generate_vmap_rule = True``.

:meth:`NodeFunction.save` and :meth:`NodeFunction.saved` keep Nodes (and other
pytrees) from ``setup_context`` for ``backward`` and ``jvp``.

Example
-------
>>> import torch
>>> from tad_mctc.tree import Node, NodeFunction, child
>>> class Pair(Node):
...     x: torch.Tensor = child()
...     y: torch.Tensor = child()
>>> class Product(NodeFunction):
...     @staticmethod
...     def forward(pair):
...         return pair.x * pair.y
...
...     @staticmethod
...     def setup_context(ctx, inputs, output):
...         NodeFunction.save(ctx, inputs[0])
...
...     @staticmethod
...     def backward(ctx, grad):
...         (pair,) = NodeFunction.saved(ctx)
...         return {"x": grad * pair.y, "y": grad * pair.x}
>>> x = torch.tensor(2.0, requires_grad=True)
>>> Product.apply(Pair(x=x, y=torch.tensor(3.0))).backward()
>>> x.grad
tensor(3.)

Under ``torch.compile``, a :class:`NodeFunction` traces as one graph
(``fullgraph=True``) for both inference and first-order reverse-mode
differentiation, even when it defines a custom ``jvp``. By default
(``differentiable_forward = False``), compiled forward-mode transforms and
nested derivatives fail closed; set ``differentiable_forward = True`` on
subclasses whose ``forward`` is plain differentiable PyTorch expressing their
exact derivatives, which compiled transforms then differentiate directly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from torch import Tensor
from torch.utils import _pytree as pytree

from ..autograd._function import CustomFunction

__all__ = ["NodeFunction"]


class NodeFunction:
    """
    Base class for custom autograd functions with :class:`Node` arguments
    (see module docstring).

    Subclasses define the static methods of a ``torch.autograd.Function``;
    the ones they leave out keep torch's defaults.
    """

    generate_vmap_rule: ClassVar[bool] = False
    """Let torch generate the ``vmap`` rule (as ``torch.autograd.Function``)."""

    differentiable_forward: ClassVar[bool] = False
    """
    Whether ``forward`` is plain differentiable PyTorch expressing the
    exact derivatives under ``torch.compile``. Defaults to ``False``
    (fail-closed, matching :class:`CustomFunction`): set to ``True`` only
    when differentiating ``forward`` gives the derivatives of the rules.
    """

    compile_name: ClassVar[str | None] = None
    """
    Name reported in errors under compilation when
    ``differentiable_forward = False``; defaults to ``cls.__qualname__``.
    """

    _function: ClassVar[type[CustomFunction]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._function = _flat_function(cls)

    @classmethod
    def apply(cls, *args: Any) -> Any:
        """
        Evaluate the function, recording it for differentiation.

        Parameters
        ----------
        *args : Any
            Arguments of ``forward``: tensors, Nodes, containers of them and
            any other values.

        Returns
        -------
        Any
            The output of ``forward``.
        """
        leaves, spec = pytree.tree_flatten(args)
        return cls._function.apply(spec, *leaves)

    # -- the methods of torch.autograd.Function ---------------------------

    @staticmethod
    def forward(*args: Any) -> Any:
        """
        Evaluate the function (see ``torch.autograd.Function``).

        Parameters
        ----------
        *args : Any
            Arguments of the function.

        Returns
        -------
        Any
            Output of the function.

        Raises
        ------
        NotImplementedError
            The subclass does not define ``forward``.
        """
        raise NotImplementedError("A NodeFunction must define `forward`.")

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """
        Save what the derivatives need (see ``torch.autograd.Function``).

        Parameters
        ----------
        ctx : Any
            Context of the autograd function.
        inputs : tuple[Any, ...]
            Arguments of ``forward``.
        output : Any
            Output of ``forward``.
        """

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        """
        Gradients of the arguments (see module docstring).

        Parameters
        ----------
        ctx : Any
            Context of the autograd function.
        *grad_outputs : Any
            Cotangents of the outputs.

        Returns
        -------
        Any
            One gradient per argument of ``forward``.

        Raises
        ------
        NotImplementedError
            The subclass does not define ``backward``.
        """
        raise NotImplementedError

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> Any:
        """
        Tangents of the outputs (see module docstring).

        Parameters
        ----------
        ctx : Any
            Context of the autograd function.
        *tangents : Any
            Tangent of each argument of ``forward``.

        Returns
        -------
        Any
            Tangents of the outputs.

        Raises
        ------
        NotImplementedError
            The subclass does not define ``jvp``.
        """
        raise NotImplementedError

    @staticmethod
    def vmap(info: Any, in_dims: tuple[Any, ...], *args: Any) -> Any:
        """
        Batching rule (see module docstring).

        Parameters
        ----------
        info : Any
            Size and randomness of the ``vmap``.
        in_dims : tuple[Any, ...]
            Batch dimension of each argument, ``None`` for unmapped ones.
        *args : Any
            Arguments of ``forward``.

        Returns
        -------
        Any
            The batched output and its batch dimension.

        Raises
        ------
        NotImplementedError
            The subclass does not define ``vmap``.
        """
        raise NotImplementedError

    # -- saving structured inputs -----------------------------------------

    @staticmethod
    def save(ctx: Any, *objects: Any) -> None:
        """
        Save tensors, Nodes, containers of them and other values in
        ``setup_context``, for ``backward`` and ``jvp``.

        Parameters
        ----------
        ctx : Any
            The context of ``setup_context``.
        *objects : Any
            The objects to save.
        """
        CustomFunction.save(ctx, *objects)

    @staticmethod
    def saved(ctx: Any) -> tuple[Any, ...]:
        """
        The objects of :meth:`save`, in ``backward`` or ``jvp``.

        Parameters
        ----------
        ctx : Any
            The context of ``backward`` or ``jvp``.

        Returns
        -------
        tuple[Any, ...]
            The saved objects.
        """
        return CustomFunction.saved(ctx)


class _BackwardContext:
    """
    Read-through view of an autograd ``ctx`` with structured
    ``needs_input_grad``.

    PyTorch 2.13's Dynamo ``AutogradFunctionContextVariable`` reads
    ``ctx.needs_input_grad`` from an internal slot rather than mutated
    attributes, ignoring ``ctx.needs_input_grad = ...``. Wrapping ``ctx``
    exposes the structured flags while forwarding ``saved_tensors``,
    ``_tad_saved``, and arbitrary user attributes.
    """

    def __init__(self, ctx: Any, needs_input_grad: Any) -> None:
        self._ctx = ctx
        self.needs_input_grad = needs_input_grad

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)


def _defines(cls: type[NodeFunction], name: str) -> bool:
    """Whether a subclass overrides the method `name`."""
    return getattr(cls, name) is not getattr(NodeFunction, name)


def _flat_function(cls: type[NodeFunction]) -> type[CustomFunction]:
    """
    The :class:`CustomFunction` of a NodeFunction: its inputs are the
    pytree spec of the arguments and their leaves.
    """

    def forward(spec: pytree.TreeSpec, *leaves: Any) -> Any:
        output = cls.forward(*pytree.tree_unflatten(leaves, spec))
        if not isinstance(output, Tensor) and not (
            isinstance(output, tuple)
            and all(isinstance(out, Tensor) for out in output)
        ):
            raise TypeError(
                f"{cls.__qualname__}.forward must return a tensor or a tuple "
                f"of tensors, not {type(output).__name__}."
            )
        return output

    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        spec, *leaves = inputs
        ctx.node_function_spec = spec
        cls.setup_context(ctx, pytree.tree_unflatten(leaves, spec), output)

    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        spec = ctx.node_function_spec
        flags = list(ctx.needs_input_grad[1:])
        needs_input_grad = pytree.tree_unflatten(flags, spec)
        grads = cls.backward(
            _BackwardContext(ctx, needs_input_grad), *grad_outputs
        )
        if not isinstance(grads, tuple):
            grads = (grads,)
        return (None, *_leaf_gradients(cls, grads, spec))

    def jvp(ctx: Any, *tangents: Any) -> Any:
        spec = ctx.node_function_spec
        return cls.jvp(ctx, *pytree.tree_unflatten(list(tangents[1:]), spec))

    jvp.__qualname__ = f"{cls.__qualname__}.jvp"

    def vmap(info: Any, in_dims: tuple[Any, ...], *args: Any) -> Any:
        spec, *leaves = args
        dims = pytree.tree_unflatten(list(in_dims[1:]), spec)
        return cls.vmap(info, dims, *pytree.tree_unflatten(leaves, spec))

    namespace: dict[str, Any] = {
        "__module__": cls.__module__,
        "__qualname__": f"{cls.__qualname__}.Function",
        "generate_vmap_rule": cls.generate_vmap_rule,
        "differentiable_forward": cls.differentiable_forward,
        "compile_name": cls.compile_name or cls.__qualname__,
        "forward": staticmethod(forward),
        "setup_context": staticmethod(setup_context),
    }
    # only what the subclass defines, so that torch keeps its defaults
    optional: dict[str, Callable[..., Any]] = {
        "backward": backward,
        "jvp": jvp,
        "vmap": vmap,
    }
    for name, method in optional.items():
        if _defines(cls, name):
            namespace[name] = staticmethod(method)

    return type(cls.__name__, (CustomFunction,), namespace)


def _leaf_gradients(
    cls: type[NodeFunction], grads: tuple[Any, ...], spec: pytree.TreeSpec
) -> list[Any]:
    """
    The gradients of `backward` (one per argument, structured as described
    in the module docstring) as one gradient per leaf of the arguments.
    """
    # position of each leaf in the arguments, keyed by its path
    numbered = pytree.tree_unflatten(list(range(spec.num_leaves)), spec)
    if len(grads) < len(numbered):
        raise TypeError(
            f"{cls.__qualname__}.backward returned {len(grads)} gradient(s) "
            f"for {len(numbered)} arguments. Return one gradient per "
            "argument, None for those without a derivative."
        )

    leaf_of = {
        _path(path): leaf
        for path, leaf in pytree.tree_flatten_with_path(numbered)[0]
    }

    out: list[Any] = [None] * spec.num_leaves
    for path, grad in pytree.tree_flatten_with_path(grads)[0]:
        if grad is None:
            continue
        key = _path(path)
        if key not in leaf_of:
            raise TypeError(
                f"{cls.__qualname__}.backward returned a gradient at "
                f"{key}, which is no tensor of the arguments. Return one "
                "gradient per argument: None, a tensor, or a dict of the "
                "gradients of a Node's fields."
            )
        out[leaf_of[key]] = grad
    return out


def _path(path: tuple[Any, ...]) -> tuple[Any, ...]:
    """A key path with Node fields and dict keys alike."""
    parts: list[Any] = []
    for key in path:
        if isinstance(key, pytree.GetAttrKey):
            parts.append(key.name)
        elif isinstance(key, pytree.MappingKey):
            parts.append(key.key)
        elif isinstance(key, pytree.SequenceKey):
            parts.append(key.idx)
        else:
            parts.append(key)
    return tuple(parts)

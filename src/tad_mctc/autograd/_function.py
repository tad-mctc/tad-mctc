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
Autograd Utility: Custom Function Helpers
=========================================

Internal helpers shared by custom :class:`torch.autograd.Function` rules that
compose with ``vmap``, ``jacrev``, ``jacfwd``, and ``torch.autograd.forward_ad``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeGuard

import torch
from torch._C._functorch import (  # pylint: disable=no-name-in-module
    peek_interpreter_stack,
)

from ..typing import Tensor

__all__ = [
    "differentiable_grad_indices",
    "is_differentiable",
    "jvp_tangent",
    "param_jvp",
    "param_vjp",
    "replace_at",
    "save_function_params",
    "unpack_function_params",
    "vmap_to_front",
]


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


def save_function_params(
    ctx: Any, output: Tensor, params: list[Any] | tuple[Any, ...]
) -> None:
    """
    Save ``output`` and mixed tensor/static ``params`` on a Function context.

    Tensors are saved via ``save_for_backward`` and ``save_for_forward``
    (preserving higher-order dependencies on ``output``), while non-tensor
    arguments stay on ``ctx``. Reconstruct with :func:`unpack_function_params`.
    """
    ctx.tensor_index = [
        i for i, p in enumerate(params) if isinstance(p, Tensor)
    ]
    ctx.static_params = [None if isinstance(p, Tensor) else p for p in params]
    tensors = [params[i] for i in ctx.tensor_index]
    ctx.save_for_backward(output, *tensors)
    ctx.save_for_forward(output, *tensors)


def unpack_function_params(ctx: Any) -> tuple[Tensor, tuple[Any, ...]]:
    """Reconstruct ``(output, params)`` saved by :func:`save_function_params`."""
    output, *tensors = ctx.saved_tensors
    return output, replace_at(ctx.static_params, ctx.tensor_index, tensors)


def jvp_tangent(
    fn: Callable[..., Tensor],
    primals: tuple[Tensor, ...],
    tangents: tuple[Tensor, ...],
) -> Tensor:
    """
    Directional derivative of ``fn`` at ``primals`` along ``tangents``.

    Works inside both ``torch.func`` forward-mode transforms and eager
    ``torch.autograd.forward_ad``: in eager forward mode, ``torch.func.jvp``
    would nest a second forward-mode level, so the JVP is evaluated as the
    pullback of the pullback instead.
    """
    if peek_interpreter_stack() is not None:
        return torch.func.jvp(fn, primals, tangents)[1]

    recorded = torch.func.vjp(fn, *primals)
    out, pullback = recorded[0], recorded[1]
    double = torch.func.vjp(pullback, torch.zeros_like(out))[1]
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

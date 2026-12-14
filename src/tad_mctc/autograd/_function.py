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

from collections.abc import Callable
from typing import Any, TypeGuard, overload

import torch
from torch._C._functorch import (  # pylint: disable=no-name-in-module
    peek_interpreter_stack,
)

from ..typing import Tensor

__all__ = [
    "is_differentiable",
    "jvp_tangent",
    "replace_at",
    "save_function_params",
    "unpack_function_params",
    "vmap_to_front",
]


@overload
def vmap_to_front(tensor: Tensor, dim: int | None, size: int) -> Tensor: ...


@overload
def vmap_to_front(tensor: None, dim: int | None, size: int) -> None: ...


def vmap_to_front(
    tensor: Tensor | None, dim: int | None, size: int
) -> Tensor | None:
    """
    Move a ``vmap`` batch dimension to axis 0, expanding unmapped tensors.

    Passes ``None`` through unchanged so optional tensor inputs (such as LU
    pivots) can share the same helper.
    """
    if tensor is None:
        return None

    if dim is None:
        return tensor.expand(size, *tensor.shape)

    return tensor.movedim(dim, 0)


def is_differentiable(value: Any) -> TypeGuard[Tensor]:
    """Whether ``value`` is a floating-point or complex tensor."""
    return isinstance(value, Tensor) and (
        value.is_floating_point() or value.is_complex()
    )


def replace_at(
    params: tuple[Any, ...], index: list[int], values: tuple[Tensor, ...]
) -> tuple[Any, ...]:
    """Return ``params`` with entries at ``index`` replaced by ``values``."""
    full = list(params)
    for i, value in zip(index, values):
        full[i] = value

    return tuple(full)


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
    params = list(ctx.static_params)
    for i, tensor in zip(ctx.tensor_index, tensors):
        params[i] = tensor

    return output, tuple(params)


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

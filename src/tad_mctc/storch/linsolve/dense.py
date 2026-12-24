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
SafeOps: Dense Linear Solve
===========================

Dense LU or Cholesky solve whose derivatives of every order are again
solves with the same factorization.

``torch.linalg.solve`` returns wrong second and higher derivatives taken
over its forward-mode rule (``jacfwd(jacfwd(f))``, ``jvp`` of ``jvp``) and
wrong nested derivatives under ``vmap``; ``lu_solve`` is wrong under
``vmap`` as well (PyTorch 2.7 to 2.14). An explicit inverse has correct
derivatives, but its products round differently from a solve.

:func:`dense_solve` factorizes once with ``torch.linalg.lu_factor`` (or
``torch.linalg.cholesky`` for symmetric positive definite matrices). The
solution and the solutions of all derivative systems,

- reverse: ``A^T lambda = x_bar``, ``A_bar = -lambda x^T``, ``B_bar = lambda``
- forward: ``A x_dot = B_dot - A_dot x``

come from ``torch.linalg.lu_solve`` (``torch.cholesky_solve``) with these
(detached) factors, inside one ``torch.autograd.Function`` that applies
itself recursively. PyTorch never differentiates the factorization or the
triangular solves. For Cholesky, this replaces PyTorch's Cholesky backward,
which dominates the cost of derivatives of large SPD solves.

On the CPU, matrices with more than 128 rows are factorized one by one: with
several threads, PyTorch returns wrong LU factors for a batch of them. This
does not cover ``vmap`` inside ``torch.compile``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from ...autograd._function import CustomFunction, vmap_to_front
from ...typing import Tensor
from ._common import require_real

__all__ = ["dense_solve"]


Method = Literal["lu", "cholesky"]
"""Factorization used by :func:`dense_solve`."""


_MAX_BATCHED_LU = 128
"""Largest matrices of which the CPU factorizes a batch at once."""


class _LUFactor(CustomFunction):
    """
    LU factors and pivots of ``(..., n, n)``, one matrix at a time.

    With several threads, the CPU returns wrong pivots or hangs for a batch of
    matrices with 150 or more rows (pytorch/pytorch#142815, PyTorch 2.7 to
    2.14). The ``vmap`` rule is needed because a dimension that ``vmap`` hides
    belongs to the batch, too. Compiled code does not use the rule, i.e., it
    still has the problem in a ``vmap`` over the matrices.
    """

    compile_name = "dense_solve"

    @staticmethod
    def forward(a: Tensor) -> tuple[Tensor, Tensor]:
        batch = a.shape[:-2]
        if math.prod(batch) < 2:
            factor, pivots = torch.linalg.lu_factor(a)
            return factor, pivots

        factors, pivots = zip(*map(torch.linalg.lu_factor, a.flatten(0, -3)))
        return (
            torch.stack(factors).unflatten(0, batch),
            torch.stack(pivots).unflatten(0, batch),
        )

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int], a: Tensor
    ) -> tuple[tuple[Tensor, Tensor], tuple[int, int]]:
        del info
        return _LUFactor.apply(a.movedim(in_dims[0], 0)), (0, 0)


def _lu_factor(a: Tensor) -> tuple[Tensor, Tensor]:
    """LU factors and pivots of ``(..., n, n)``."""
    if a.device.type == "cpu" and a.shape[-1] > _MAX_BATCHED_LU:
        return _LUFactor.apply(a)
    return torch.linalg.lu_factor(a)


def _solve(
    factor: Tensor, pivots: Tensor | None, b: Tensor, transpose: bool
) -> Tensor:
    # The factors must be contiguous: `lu_solve` is wrong for factors with a
    # non-standard stride on a size-1 batch dimension, which `vmap` produces
    # (PyTorch 2.7-2.14).
    if pivots is None:
        return torch.cholesky_solve(b, factor.contiguous())
    return torch.linalg.lu_solve(
        factor.contiguous(), pivots.contiguous(), b, adjoint=transpose
    )


def _solve_columns(
    a: Tensor,
    b: Tensor,
    factor: Tensor,
    pivots: Tensor | None,
    transpose: bool,
) -> Tensor:
    """
    Solve for right-hand sides ``(size, *batch, n, k)`` that share the matrices
    ``(*batch, n, n)``.

    They become columns, ``(*batch, n, k * size)``, so that the factors are not
    copied for each of them.
    """
    size, k = b.shape[0], b.shape[-1]
    columns = b.movedim(0, -1).flatten(-2)
    x = _DenseSolve.apply(a, columns, factor, pivots, transpose)
    return x.unflatten(-1, (k, size)).movedim(-1, 0)


def _sym(a: Tensor) -> Tensor:
    return 0.5 * (a + a.mT)


class _DenseSolve(CustomFunction):
    """
    ``A X = B`` (or ``A^T X = B``) from the LU or Cholesky factors of ``A``
    (``pivots`` is ``None`` for Cholesky). The matrix ``A`` is an input for
    the derivatives only.
    """

    compile_name = "dense_solve"

    @staticmethod
    def forward(
        a: Tensor,
        b: Tensor,
        factor: Tensor,
        pivots: Tensor | None,
        transpose: bool,
    ) -> Tensor:
        return _solve(factor, pivots, b, transpose)

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Tensor) -> None:
        a, _, factor, pivots, transpose = inputs
        ctx.set_materialize_grads(False)
        ctx.transpose = transpose
        # The output, not a recomputed solution, so that higher derivatives
        # see its dependence on the inputs.
        CustomFunction.save(ctx, a, output, factor, pivots)

    @staticmethod
    def backward(ctx: Any, grad: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad is None:
            return None, None, None, None, None

        a, x, factor, pivots = CustomFunction.saved(ctx)
        adjoint = _DenseSolve.apply(a, grad, factor, pivots, not ctx.transpose)
        grad_a = None
        if ctx.needs_input_grad[0]:
            grad_a = -(x @ adjoint.mT if ctx.transpose else adjoint @ x.mT)
            if pivots is None:
                # symmetric matrix: only symmetric perturbations
                grad_a = _sym(grad_a)
        return grad_a, adjoint, None, None, None

    @staticmethod
    def jvp(
        ctx: Any,
        a_dot: Tensor | None,
        b_dot: Tensor | None,
        factor_dot: None,
        pivots_dot: None,
        transpose_dot: None,
    ) -> Tensor:
        del factor_dot, pivots_dot, transpose_dot
        a, x, factor, pivots = CustomFunction.saved(ctx)
        if a_dot is None and b_dot is None:
            return torch.zeros_like(x)

        rhs: Tensor | None = None if b_dot is None else b_dot.expand_as(x)
        if a_dot is not None:
            if pivots is None:
                a_dot = _sym(a_dot)
            term = (a_dot.mT if ctx.transpose else a_dot) @ x
            rhs = -term if rhs is None else rhs - term

        assert rhs is not None
        return _DenseSolve.apply(a, rhs, factor, pivots, ctx.transpose)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        a: Tensor,
        b: Tensor,
        factor: Tensor,
        pivots: Tensor | None,
        transpose: bool,
    ) -> tuple[Tensor, int]:
        size = info.batch_size
        b = vmap_to_front(b, in_dims[1], size)

        # Only the right-hand sides are mapped, e.g., by the cotangents of
        # `jacrev`.
        if all(dim is None for dim in (in_dims[0], *in_dims[2:])):
            return _solve_columns(a, b, factor, pivots, transpose), 0

        a = vmap_to_front(a, in_dims[0], size)
        factor = vmap_to_front(factor, in_dims[2], size)
        if pivots is not None:
            pivots = vmap_to_front(pivots, in_dims[3], size)

        return _DenseSolve.apply(a, b, factor, pivots, transpose), 0


def dense_solve(a: Tensor, b: Tensor, method: Method = "lu") -> Tensor:
    """
    Solve ``A X = B`` by LU or Cholesky with exact derivatives of every order.

    Drop-in replacement for ``torch.linalg.solve`` (same shape rules) for
    code that is differentiated more than once in forward mode or under
    ``vmap``. The matrix is factorized once; all derivatives reuse the
    factors. Like ``torch.linalg.solve`` and ``torch.linalg.cholesky``, it
    raises for exactly singular (LU) or not positive definite (Cholesky)
    matrices in eager mode. Only real floating point tensors are supported.

    Under ``torch.compile``, only first derivatives in reverse mode are
    supported (see :func:`~tad_mctc.storch.linsolve.implicit_solve`).

    Parameters
    ----------
    a : Tensor
        Square matrices of shape ``(..., n, n)``.
    b : Tensor
        Right-hand sides, ``(..., n, k)``, or vectors if ``b`` is 1D or
        ``b.shape == a.shape[:-1]`` (as in ``torch.linalg.solve``). Batch
        dimensions broadcast.
    method : {"lu", "cholesky"}, optional
        Factorization. ``"cholesky"`` requires symmetric positive definite
        matrices, reads only their lower triangle and is about twice as fast.
        Its derivatives treat ``A`` as symmetric, i.e., only the symmetric
        part of a perturbation of ``A`` contributes, as for
        ``torch.linalg.cholesky``. Defaults to ``"lu"``.

    Returns
    -------
    Tensor
        Solution with the shape of ``b`` (broadcast with ``a``).

    Raises
    ------
    ValueError
        Unknown method.
    DtypeError
        ``a`` or ``b`` is not real floating point.
    NotImplementedError
        Forward-mode or nested derivatives, or derivatives of a ``vmap``,
        inside ``torch.compile``.

    Example
    -------
    >>> import torch
    >>> from torch.func import jacfwd
    >>> from tad_mctc.storch.linsolve import dense_solve
    >>> a = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.double)
    >>> b = torch.tensor([1.0, 2.0], dtype=torch.double)
    >>> f = lambda t: dense_solve(a + t * torch.eye(2, dtype=a.dtype), b).sum()
    >>> t = torch.tensor(0.0, dtype=torch.double)
    >>> round(jacfwd(jacfwd(f))(t).item(), 4)  # 2 sum(A^-3 b)
    0.1097
    """
    if method not in ("lu", "cholesky"):
        raise ValueError(
            f"Unknown method '{method}'. Choose from 'lu' or 'cholesky'."
        )

    require_real("matrix", a)
    require_real("right-hand side", b)

    # the rule of `torch.linalg.solve`
    vector = b.ndim == 1 or (b.ndim == a.ndim - 1 and b.shape == a.shape[:-1])
    if vector:
        b = b.unsqueeze(-1)

    # Factorize before the batch dimensions are expanded, i.e., only once for
    # all right-hand sides of a matrix.
    pivots: Tensor | None = None
    with torch.no_grad():
        if method == "lu":
            factor, pivots = _lu_factor(a.detach())
        else:
            factor = torch.linalg.cholesky(a.detach())

    # Leading dimensions that only the right-hand sides have
    lead = b.shape[: max(b.ndim - a.ndim, 0)]

    # Equal batch shapes: under `vmap`, `torch.linalg.solve` mixes the
    # `vmap` dimension into a broadcast batch dimension (PyTorch 2.14).
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[len(lead) : -2])
    a = a.expand(*batch, *a.shape[-2:])
    b = b.expand(*lead, *batch, *b.shape[-2:])
    factor = factor.expand_as(a)
    if pivots is not None:
        pivots = pivots.expand(*batch, pivots.shape[-1])

    if len(lead) > 0:
        b = b.flatten(0, len(lead) - 1)
        x = _solve_columns(a, b, factor, pivots, False).unflatten(0, lead)
    else:
        x = _DenseSolve.apply(a, b, factor, pivots, False)

    return x.squeeze(-1) if vector else x

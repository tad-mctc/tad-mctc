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

Before PyTorch 2.15, ``torch.linalg.solve`` returns wrong second and higher
derivatives taken over its forward-mode rule (``jacfwd(jacfwd(f))``, ``jvp`` of
``jvp``) and wrong nested derivatives under ``vmap``. Up to PyTorch 2.16, its
values are wrong if ``vmap`` maps over right-hand sides without the batch
dimension of the matrices, and derivatives of ``lu_solve`` are wrong under
``vmap``. An explicit inverse has correct derivatives, but its products round
differently from a solve.

:func:`dense_solve` factorizes once with ``torch.linalg.lu_factor`` (or
``torch.linalg.cholesky`` for symmetric positive definite matrices). The
solution and the solutions of all derivative systems,

- reverse: ``A^T lambda = x_bar``, ``A_bar = -lambda x^T``, ``B_bar = lambda``
- forward: ``A x_dot = B_dot - A_dot x``

come from ``torch.linalg.lu_solve`` (two ``torch.linalg.solve_triangular`` for
Cholesky) with these (detached) factors, inside one ``torch.autograd.Function``
that applies itself recursively. PyTorch never differentiates the factorization.
For Cholesky, this replaces PyTorch's Cholesky backward, which dominates the
cost of derivatives of large SPD solves.

Transforms inside ``torch.compile`` ignore the rules of such a Function. They
differentiate the Neumann series of the solution instead, which consists of the
same solves.

On the CPU, matrices with more than 128 rows are factorized one by one: with
several threads, PyTorch returns wrong LU factors for a batch of them.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from ...autograd._function import CustomFunction, vmap_to_front
from ...tools.compile import is_compiling
from ...typing import Tensor
from ._common import require_real

__all__ = ["dense_solve"]


Method = Literal["lu", "cholesky"]
"""Factorization used by :func:`dense_solve`."""


_MAX_BATCHED_LU = 128
"""Largest matrices of which the CPU factorizes a batch at once."""


def _is_large(a: Tensor) -> bool:
    """Whether the CPU cannot factorize a batch of these matrices at once."""
    return a.device.type == "cpu" and a.shape[-1] > _MAX_BATCHED_LU


def _lu_factor_batch(a: Tensor, check_errors: bool) -> tuple[Tensor, Tensor]:
    """LU factors and pivots of ``(..., n, n)``, the whole batch at once."""
    if check_errors:
        factor, pivots = torch.linalg.lu_factor(a)
    else:
        factor, pivots, _ = torch.linalg.lu_factor_ex(a)
    return factor, pivots


# Compiled code ignores the `vmap` rule of a `torch.autograd.Function`, but not
# the one of an operator.
@torch.library.custom_op(
    "tad_mctc::lu_factor",
    mutates_args=(),
    schema="(Tensor a, bool check_errors) -> (Tensor, Tensor)",
)
def _lu_factor_op(a: Tensor, check_errors: bool) -> tuple[Tensor, Tensor]:
    """
    Row-major LU factors and pivots of ``(..., n, n)``, for large matrices on
    the CPU one matrix at a time.

    With several threads, the CPU returns wrong pivots or hangs for a batch of
    matrices with 150 or more rows (pytorch/pytorch#142815, up to PyTorch
    2.16). The ``vmap`` rule is needed because a dimension that ``vmap`` hides
    belongs to the batch, too.
    """
    batch = a.shape[:-2]
    if math.prod(batch) < 2 or not _is_large(a):
        factor, pivots = _lu_factor_batch(a, check_errors)
    else:
        single = [
            _lu_factor_batch(mat, check_errors) for mat in a.flatten(0, -3)
        ]
        factor, pivots = (
            torch.stack(tensors).unflatten(0, batch) for tensors in zip(*single)
        )

    # Compiled code relies on the memory layout of the fake tensors below.
    return factor.contiguous(), pivots


@_lu_factor_op.register_fake
def _(a: Tensor, check_errors: bool) -> tuple[Tensor, Tensor]:
    del check_errors
    return a.new_empty(a.shape), a.new_empty(a.shape[:-1], dtype=torch.int32)


@_lu_factor_op.register_vmap
def _(
    info: Any, in_dims: tuple[int, None], a: Tensor, check_errors: bool
) -> tuple[tuple[Tensor, Tensor], tuple[int, int]]:
    del info
    return _lu_factor_op(a.movedim(in_dims[0], 0), check_errors), (0, 0)


def _lu_factor(a: Tensor, check_errors: bool) -> tuple[Tensor, Tensor]:
    """LU factors and pivots of ``(..., n, n)``."""
    # Native code would keep the column-major factors of PyTorch (see `_solve`),
    # but not change the memory layout of those from the operator.
    if is_compiling() or _is_large(a):
        return _lu_factor_op(a, check_errors)
    return _lu_factor_batch(a, check_errors)


def _cholesky(a: Tensor, check_errors: bool) -> Tensor:
    """Cholesky factors of ``(..., n, n)``."""
    if check_errors:
        return torch.linalg.cholesky(a)

    factor, info = torch.linalg.cholesky_ex(a)
    return torch.where(info[..., None, None] == 0, factor, torch.nan)


def _solve(
    factor: Tensor, pivots: Tensor | None, b: Tensor, transpose: bool
) -> Tensor:
    # LU factors must be row-major, so that `lu_solve` copies them. Otherwise,
    # it finds the matrices of a batch by the stride of the last batch dimension,
    # which is not the size of a matrix if `vmap` adds a dimension of size 1
    # (up to PyTorch 2.16).
    factor = factor.contiguous()
    if pivots is None:
        # `cholesky_solve` is slower for a single right-hand side, and PyTorch
        # cannot compile its forward mode under `vmap`.
        y = torch.linalg.solve_triangular(factor, b, upper=False)
        return torch.linalg.solve_triangular(factor.mT, y, upper=True)

    return torch.linalg.lu_solve(
        factor, pivots.contiguous(), b, adjoint=transpose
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
    def series(
        order: int,
        a: Tensor,
        b: Tensor,
        factor: Tensor,
        pivots: Tensor | None,
        transpose: bool,
    ) -> Tensor:
        # `A + dA` with the constant `A` of the factors and a tracked `dA` that
        # is zero: `X = A^-1 (B - dA X)`, where every step adds one order.
        delta = a - a.detach()
        if pivots is None:
            # Symmetric matrix: only symmetric perturbations. This is `_sym`
            # without the scalar factor, which PyTorch cannot compile in
            # forward mode under `vmap`.
            delta = torch.stack((delta, delta.mT)).mean(0)
        elif transpose:
            delta = delta.mT

        x = _solve(factor, pivots, b, transpose)
        for _ in range(order):
            x = _solve(factor, pivots, b - delta @ x, transpose)
        return x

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


def dense_solve(
    a: Tensor, b: Tensor, method: Method = "lu", check_errors: bool = True
) -> Tensor:
    """
    Solve ``A X = B`` by LU or Cholesky with exact derivatives of every order.

    Drop-in replacement for ``torch.linalg.solve`` (same shape rules) for
    code that is differentiated more than once in forward mode or under
    ``vmap``. The matrix is factorized once; all derivatives reuse the
    factors. Only real floating point tensors are supported.

    The derivatives are also exact inside of ``torch.compile``, for every
    nesting that PyTorch can compile. A second backward pass through compiled
    code (``create_graph=True``) can be wrong without an error, as for
    ``torch.linalg.solve``, except with the debugging backend ``"eager"``: with
    it, derivatives outside of compiled code are exact through third order.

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
    check_errors : bool, optional
        Raise for exactly singular (LU) or not positive definite (Cholesky)
        matrices in eager mode, like ``torch.linalg.solve`` and
        ``torch.linalg.cholesky``. Otherwise, only the solutions for these
        matrices of a batch contain values that are not finite. Defaults to
        ``True``.

    Returns
    -------
    Tensor
        Solution with the shape of ``b`` (broadcast with ``a``).

    Raises
    ------
    RuntimeError
        A matrix is singular or not positive definite (with ``check_errors``).
    ValueError
        Unknown method.
    DtypeError
        ``a`` or ``b`` is not real floating point.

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
            factor, pivots = _lu_factor(a.detach(), check_errors)
        else:
            factor = _cholesky(a.detach(), check_errors)

    # Leading dimensions that only the right-hand sides have
    lead = b.shape[: max(b.ndim - a.ndim, 0)]

    # Equal batch shapes: under `vmap`, `torch.linalg.solve` mixes the
    # `vmap` dimension into a broadcast batch dimension (up to PyTorch 2.16).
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

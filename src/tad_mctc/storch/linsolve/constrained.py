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
r"""
Linear Solve: Equality Constraints
==================================

Minimizer of a quadratic form under linear equality constraints,

.. math::

    \min_x \tfrac12 x^\mathsf{T} A x - b^\mathsf{T} x
    \quad \text{subject to} \quad C x = d,

with implicit derivatives of every order. The solution and the Lagrange
multipliers :math:`\mu` solve the bordered (KKT) system

.. math::

    \begin{pmatrix} A & C^\mathsf{T} \\ C & 0 \end{pmatrix}
    \begin{pmatrix} x \\ \mu \end{pmatrix} =
    \begin{pmatrix} b \\ d \end{pmatrix},

which is symmetric but indefinite, so plain CG does not apply. It is solved
by projected CG (:func:`~tad_mctc.storch.linsolve.krylov.projected_cg`),
which needs :math:`A` to be symmetric positive definite only on the null
space of :math:`C`. The derivatives are those of the bordered system
(:func:`~tad_mctc.storch.linsolve.implicit_solve`), so they hold with
respect to :math:`A`, :math:`b`, :math:`C` and :math:`d`, and their
solves use the same method and preconditioner.

A typical use is a charge equilibration with a fixed total charge: one
constraint, ``C = 1^T`` and ``d = Q``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch

from ...typing import Tensor
from .implicit import (
    _build_derivative_options,
    _LinearSystem,
    _pack_options,
    _vmapped,
    _vmapped_optional,
)
from .krylov import Operator, projected_cg
from .result import (
    ConstrainedSolveResult,
    LinearSolveResult,
    require_real,
    require_real_params,
)

__all__ = ["constrained_solve"]


def _align_constraint(b: Tensor, c: Tensor) -> Tensor:
    """Broadcast constraint matrix ``c`` to the batch shape of ``b``."""
    return c.expand(*b.shape[:-1], *c.shape[-2:])


@dataclass(frozen=True)
class _ProjectedCGSolver:
    """Projected CG numerical solver strategy for :func:`constrained_solve`."""

    matvec: Operator
    preconditioner: Operator | None
    residual_scale: Operator | None
    m: int
    align_c: Callable[[Tensor, Tensor], Tensor]

    def solve(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: dict[str, Any],
    ) -> LinearSolveResult:
        c, *user_params = params
        n = rhs.shape[-1] - self.m
        b, d = rhs[..., :n], rhs[..., n:]
        return projected_cg(
            self.matvec,
            b,
            self.align_c(b, c),
            d,
            *user_params,
            x0=x0,
            preconditioner=self.preconditioner,
            residual_scale=self.residual_scale,
            rtol=options["rtol"],
            atol=options["atol"],
            maxiter=options["maxiter"],
            early_exit=options["early_exit"],
        )

    def batched(self, dims: tuple[Any, ...]) -> _ProjectedCGSolver:
        """
        Return a solver whose operators are ``vmap``-ped over ``dims``.

        ``dims`` follows the bordered-system parameter order
        ``(c, *user_params)``: ``dims[0]`` maps the constraint matrix ``c``
        and ``dims[1:]`` map the user operator parameters.
        """
        c_dim = dims[0]
        param_dims = dims[1:]

        # Map each length-`n` operator over its vector input and user params.
        matvec = _vmapped(self.matvec, param_dims)
        preconditioner = _vmapped_optional(self.preconditioner, param_dims)
        residual_scale = _vmapped_optional(self.residual_scale, param_dims)

        # Broadcast each mapped slice's constraint matrix `c` against `b`.
        align_c = torch.vmap(self.align_c, in_dims=(0, c_dim))
        return replace(
            self,
            matvec=matvec,
            preconditioner=preconditioner,
            residual_scale=residual_scale,
            align_c=align_c,
        )


def constrained_solve(
    matvec: Operator,
    rhs: Tensor,
    constraint: Tensor,
    value: Tensor,
    *params: Any,
    preconditioner: Operator | None = None,
    residual_scale: Operator | None = None,
    x0: Tensor | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    derivative_rtol: float | None = None,
    derivative_atol: float | None = None,
    derivative_maxiter: int | None = None,
    early_exit: bool | None = None,
) -> ConstrainedSolveResult:
    r"""
    Solve :math:`\min_x \frac12 x^\mathsf{T} A x - b^\mathsf{T} x` subject
    to :math:`C x = d`, with implicit derivatives.

    Batched over the leading dimensions, which broadcast between the
    arguments. Works under ``torch.func`` transforms, like
    :func:`~tad_mctc.storch.linsolve.implicit_solve`.

    Parameters
    ----------
    matvec : Callable[..., Tensor]
        Operator ``matvec(x, *params) -> A x`` for ``x`` of shape
        ``(..., n)``. :math:`A` must be symmetric, and positive definite on
        the null space of :math:`C`.
    rhs : Tensor
        Right-hand side :math:`b`, shape ``(..., n)``.
    constraint : Tensor
        Constraint matrix :math:`C` of full rank, shape ``(..., m, n)``.
    value : Tensor
        Constraint values :math:`d`, shape ``(..., m)``.
    *params : Any
        Additional arguments of ``matvec`` and ``preconditioner``; the
        derivatives with respect to their floating point tensors are
        exact.
    preconditioner : Callable[..., Tensor] | None, optional
        Symmetric positive definite approximation of :math:`A^{-1}`,
        ``preconditioner(r, *params)`` for ``r`` of shape ``(..., n)``.
        Defaults to none.
    residual_scale : Callable[..., Tensor] | None, optional
        Optional operator ``residual_scale(abs_x, *params)`` for ``abs_x`` of
        shape ``(..., n)`` bounding the pre-cancellation magnitude of
        :math:`A x`, e.g. ``|diag(A)| * abs_x`` or ``|A| @ abs_x``. When
        given, the stationarity roundoff floor of projected CG uses
        ``max(||A x||, ||residual_scale(|x|, *params)||)`` instead of
        ``||A x||`` alone, for both primal and derivative solves. Defaults to
        none.
    x0 : Tensor | None, optional
        Initial guess for :math:`x`, moved onto the constraints. Defaults
        to zero.
    rtol : float, optional
        Relative tolerance of the bordered primal system (and of derivative
        solves unless overridden by ``derivative_rtol``). Defaults to
        ``1e-10``.
    atol : float, optional
        Absolute tolerance of the bordered primal system (and of derivative
        solves unless overridden by ``derivative_atol``). Defaults to
        ``1e-12``.
    maxiter : int | None, optional
        Iteration limit of the primal solve (and of derivative solves unless
        overridden by ``derivative_maxiter``), counting the checks of the true
        residual. Defaults to twice the size of the bordered system.
    derivative_rtol : float | None, optional
        Relative tolerance for reverse-mode adjoint and forward-mode tangent
        solves (at every derivative order). ``None`` (default) inherits
        ``rtol``.
    derivative_atol : float | None, optional
        Absolute tolerance for derivative solves. ``None`` (default) inherits
        ``atol``.
    derivative_maxiter : int | None, optional
        Iteration limit for derivative solves. ``None`` (default) inherits
        ``maxiter``.
    early_exit : bool | None, optional
        Whether to stop once all systems are inactive. ``None`` (default)
        stops early unless ``torch.compile`` is tracing or on the meta
        device.

    Returns
    -------
    ConstrainedSolveResult
        Solution :math:`x`, multipliers :math:`\mu`, the diagnostics of the
        bordered system, and the violation of the constraints,
        :math:`\lVert C x - d \rVert`. The iterates of projected CG are
        feasible, so the violation is that of rounding, independent of the
        tolerances. Convergence is not enforced: use
        :func:`~tad_mctc.storch.linsolve.require_convergence`. Derivative
        solves that do not converge give NaN.

    Raises
    ------
    ValueError
        The shapes of ``rhs``, ``constraint`` and ``value`` do not match.
    DtypeError
        A tensor is not real floating point (see
        :func:`~tad_mctc.storch.linsolve.implicit_solve`).

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.linsolve import constrained_solve
    >>> a = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.double)
    >>> b = torch.zeros(2, dtype=torch.double)
    >>> total = torch.tensor([1.0], dtype=torch.double, requires_grad=True)
    >>> result = constrained_solve(
    ...     lambda x, a: a @ x, b, torch.ones(1, 2, dtype=torch.double),
    ...     total, a,
    ... )
    >>> [round(v, 4) for v in result.solution.tolist()]
    [0.3333, 0.6667]
    >>> result.solution[1].backward()
    >>> round(total.grad.item(), 4)
    0.6667
    """
    require_real("right-hand side", rhs)
    require_real("constraint matrix", constraint)
    require_real("constraint value", value)
    require_real("initial guess", x0)
    require_real_params(params)
    if constraint.ndim < 2 or constraint.shape[-1] != rhs.shape[-1]:
        raise ValueError(
            f"The constraint matrix must have shape (..., m, n) with the "
            f"size n = {rhs.shape[-1]} of the right-hand side, not "
            f"{tuple(constraint.shape)}."
        )

    m, n = constraint.shape[-2], constraint.shape[-1]
    if m < 1 or n < 1:
        raise ValueError(
            f"The constraint matrix shape (..., {m}, {n}) must have at least "
            f"one constraint and one variable."
        )

    if value.ndim < 1 or value.shape[-1] != m:
        raise ValueError(
            f"The constraint values must have shape (..., {m}), not "
            f"{tuple(value.shape)}."
        )

    if x0 is not None and x0.shape[-1] != n:
        raise ValueError(
            f"The initial guess must have the size n = {n} of the "
            f"right-hand side, not {x0.shape[-1]}."
        )

    if maxiter is not None and maxiter < 0:
        raise ValueError(f"The iteration limit ({maxiter}) is negative.")

    if derivative_maxiter is not None and derivative_maxiter < 0:
        raise ValueError(
            f"The derivative iteration limit ({derivative_maxiter}) is "
            "negative."
        )

    batch = torch.broadcast_shapes(
        rhs.shape[:-1], value.shape[:-1], constraint.shape[:-2]
    )
    bordered = torch.cat(
        (rhs.expand(*batch, n), value.expand(*batch, m)), dim=-1
    )
    if x0 is not None:
        x0 = x0.expand(*batch, n)

    def kkt(v: Tensor, c: Tensor, *args: Any) -> Tensor:
        x, mu = v[..., :n], v[..., n:]
        ax = matvec(x, *args) + torch.einsum("...kn,...k->...n", c, mu)
        return torch.cat((ax, torch.einsum("...kn,...n->...k", c, x)), -1)

    solver = _ProjectedCGSolver(
        matvec, preconditioner, residual_scale, m, _align_constraint
    )
    system = _LinearSystem(
        matvec=kkt,
        rmatvec=kkt,
        solver=solver,
        transpose_solver=solver,
        options=_pack_options(rtol, atol, maxiter, 1, early_exit),
        derivative_options=_build_derivative_options(
            rtol,
            atol,
            maxiter,
            derivative_rtol,
            derivative_atol,
            derivative_maxiter,
            1,
            early_exit,
        ),
    )
    result = system.solve(bordered, (constraint, *params), x0=x0)
    solution = result.solution[..., :n]
    with torch.no_grad():
        violation = (
            torch.einsum(
                "...kn,...n->...k", constraint.detach(), solution.detach()
            )
            - value.detach()
        )
        constraint_residual = torch.linalg.vector_norm(violation, dim=-1)

    return ConstrainedSolveResult(
        solution=solution,
        multiplier=result.solution[..., n:],
        residual=result.residual,
        target=result.target,
        iterations=result.iterations,
        status=result.status,
        constraint_residual=constraint_residual,
    )

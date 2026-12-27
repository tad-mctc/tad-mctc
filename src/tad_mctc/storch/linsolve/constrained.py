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
by projected CG, which needs :math:`A` to be symmetric positive definite
only on the null space of :math:`C`. The derivatives are those of the
bordered system
(:func:`~tad_mctc.storch.linsolve.implicit_solve`), so they hold with
respect to :math:`A`, :math:`b`, :math:`C` and :math:`d`, and their
solves use the same method and preconditioner.

A typical use is a charge equilibration with a fixed total charge: one
constraint, ``C = 1^T`` and ``d = Q``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch

from ...autograd.unwrap import host_any
from ...typing import Tensor
from ._common import (
    EPS_MULTIPLIER,
    Operator,
    any2_host,
    check_image,
    convergence_target,
    exit_early,
    finalize,
    flatten_params,
    guarded_divide,
    require_real,
    require_real_params,
    unit_scale,
    vdot,
    vnorm,
    within_target,
)
from .implicit import (
    LinearSystem,
    SolveOptions,
    vmapped,
    vmapped_optional,
)
from .result import ConstrainedSolveResult, LinearSolveResult

__all__ = ["constrained_solve"]


def _validate_constrained_inputs(
    rhs: Tensor,
    constraint: Tensor,
    value: Tensor,
    x0: Tensor | None,
    params: tuple[Any, ...],
) -> tuple[int, int]:
    """Validate constrained-solve arguments and return ``(m, n)``."""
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

    return m, n


def _constraint_factors(
    c: Tensor,
    precondition: Callable[[Tensor], Tensor] | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Build ``(singular, mc, gram_factor, schur_factor)`` for ``c`` of shape
    ``(..., m, n)``.

    For ``m == 1``, exact scalar reciprocals avoid 1x1 LAPACK Cholesky
    overhead and matrix products in the CG loop; for ``m > 1``, inverting the
    small triangular Cholesky factors once keeps the unrolled loop on plain
    matrix-vector products. When ``precondition`` is ``None``, ``M = I`` so
    ``mc`` and ``schur_factor`` alias ``c`` and ``gram_factor``.
    """
    m = c.shape[-2]
    mc = (
        c
        if precondition is None
        else torch.stack([precondition(c[..., k, :]) for k in range(m)], dim=-2)
    )
    if m == 1:
        tiny = torch.finfo(c.dtype).tiny
        c_vec = c.squeeze(-2)
        gram = vdot(c_vec, c_vec, 1)
        bad_gram = ~(gram > tiny)
        gram_inv = torch.reciprocal(torch.where(bad_gram, 1.0, gram))
        if precondition is None:
            return bad_gram, mc, gram_inv, gram_inv

        schur = vdot(c_vec, mc.squeeze(-2), 1)
        bad_schur = ~(schur > tiny)
        schur_inv = torch.reciprocal(torch.where(bad_schur, 1.0, schur))
        return bad_gram | bad_schur, mc, gram_inv, schur_inv

    eye = torch.eye(m, dtype=c.dtype, device=c.device)

    def invert_lower(factor: Tensor, bad: Tensor) -> Tensor:
        safe = torch.where(bad.unsqueeze(-1), eye, factor)
        return torch.linalg.solve_triangular(
            safe, eye.expand_as(safe), upper=False
        )

    gram, info_gram = torch.linalg.cholesky_ex(c @ c.mT)
    bad_gram = (info_gram != 0).unsqueeze(-1)
    if precondition is None:
        gram_l_inv = invert_lower(gram, bad_gram)
        return bad_gram, mc, gram_l_inv, gram_l_inv

    schur, info_schur = torch.linalg.cholesky_ex(c @ mc.mT)
    singular = bad_gram | (info_schur != 0).unsqueeze(-1)
    return (
        singular,
        mc,
        invert_lower(gram, singular),
        invert_lower(schur, singular),
    )


def _dot(row: Tensor, vec: Tensor) -> Tensor:
    """Product of a single row and a vector, of shape ``(..., 1)``."""
    return vdot(row, vec, 1)


def _product(matrix: Tensor, vec: Tensor) -> Tensor:
    """Matrix-vector product."""
    return (matrix @ vec.unsqueeze(-1)).squeeze(-1)


def _transposed_product(matrix: Tensor, vec: Tensor) -> Tensor:
    """Product of the transposed matrix and a vector."""
    return (matrix.mT @ vec.unsqueeze(-1)).squeeze(-1)


def _solve_factor(factor: Tensor, vec: Tensor) -> Tensor:
    """Solve ``(L L^T) u = v`` using the precomputed ``L^{-1}``."""
    return _transposed_product(factor, _product(factor, vec))


def _projected_cg_core(
    matvec: Operator,
    rhs: Tensor,
    constraint: Tensor,
    value: Tensor,
    params: tuple[Any, ...],
    *,
    x0: Tensor | None = None,
    preconditioner: Operator | None = None,
    residual_scale: Operator | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    early_exit: bool | None = None,
) -> tuple[LinearSolveResult, Tensor]:
    """
    Core projected preconditioned CG loop on pre-validated, batch-aligned
    tensors. Returns ``(result, constraint_residual)`` so
    :func:`constrained_solve` does not recompute ``||C x - d||``.

    The method is that of Gould, Hribar and Nocedal (SIAM J. Sci. Comput. 23,
    1376 (2001)), with their residual update. The iterates stay feasible, and
    each iteration applies the operator once.
    """
    m, n = constraint.shape[-2], constraint.shape[-1]
    if maxiter is None:
        maxiter = 2 * (n + m)

    b, c, d = rhs, constraint, value

    precondition: Callable[[Tensor], Tensor] | None = None
    if preconditioner is not None:

        def precondition(r: Tensor) -> Tensor:
            return preconditioner(r, *params)

    singular, mc, gram_factor, schur_factor = _constraint_factors(
        c, precondition
    )
    c_abs = c.abs()

    # `times(c, x)` is `C x`, `times_t(c, mu)` is `C^T mu`.
    times: Callable[[Tensor, Tensor], Tensor] = _product
    times_t: Callable[[Tensor, Tensor], Tensor] = _transposed_product
    solve_factor: Callable[[Tensor, Tensor], Tensor] = _solve_factor
    if m == 1:
        # A single constraint, such as a total charge, needs no matrix
        # products, which would make up a fifth of the time of a small system.
        c, c_abs, mc = c.squeeze(-2), c_abs.squeeze(-2), mc.squeeze(-2)
        times, times_t, solve_factor = _dot, torch.mul, torch.mul

    # Feasible start: the minimum-norm correction onto C x = d.
    x = torch.zeros_like(b) if x0 is None else x0
    x = x + times_t(c, solve_factor(gram_factor, d - times(c, x)))
    ax0 = matvec(x, *params)
    check_image(ax0, b)

    # The residual of the start can be exactly zero. The size of `x` then limits
    # the factor, because squares of the scaled `x` must not overflow.
    x_floor = x.abs().sum(-1, True) * torch.finfo(x.dtype).max ** -0.4
    scale = unit_scale(b, ax0 - b, atol + x_floor, 1)
    b, d, x, ax0 = b * scale, d * scale, x * scale, ax0 * scale

    roundoff_factor = EPS_MULTIPLIER * torch.finfo(b.dtype).eps
    stat_base = convergence_target(b, rtol, atol * scale, 1)
    cons_base = convergence_target(d, rtol, atol * scale, 1)

    def x_scale_and_cons_target(x_vec: Tensor) -> tuple[Tensor | None, Tensor]:
        x_abs = x_vec.abs()
        scale_norm = (
            None
            if residual_scale is None
            else vnorm(residual_scale(x_abs, *params), 1)
        )
        cons_t = cons_base + roundoff_factor * vnorm(times(c_abs, x_abs), 1)
        return scale_norm, cons_t

    def stat_target_for(
        ax_vec: Tensor, ctmu_n: Tensor, scale_norm: Tensor | None
    ) -> Tensor:
        # Backward-error roundoff floor of evaluating `A x + C^T mu - b` on
        # its own units, without mixing in constraint-block `|C| |x|` terms.
        ax_norm = vnorm(ax_vec, 1)
        if scale_norm is not None:
            ax_norm = torch.maximum(ax_norm, scale_norm)

        return stat_base + roundoff_factor * (ax_norm + ctmu_n)

    def project_step(
        r_vec: Tensor, mu_vec: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Reuse `z = M r` across the multiplier update and re-orthogonalized
        # projection so each iteration applies `preconditioner` only once.
        z = r_vec if precondition is None else precondition(r_vec)
        lam = solve_factor(schur_factor, times(c, z))
        r_new = r_vec - times_t(c, lam)
        mu_new = mu_vec - lam
        if mask is not None:
            r_new = torch.where(mask, r_new, r_vec)
            mu_new = torch.where(mask, mu_new, mu_vec)

        if precondition is None:
            z_new = r_new
        else:
            z_new = z - times_t(mc, lam)
            if mask is not None:
                z_new = torch.where(mask, z_new, z)

        lam_new = solve_factor(schur_factor, times(c, z_new))
        return r_new, mu_new, z_new - times_t(mc, lam_new)

    r, mu, g = project_step(ax0 - b, torch.zeros_like(d))

    ctmu = times_t(c, mu)
    ctmu_norm = vnorm(ctmu, 1)
    last_scale, cons_target = x_scale_and_cons_target(x)
    stat_target = stat_target_for(ax0, ctmu_norm, last_scale)
    p = -g
    rg = vdot(r, g, 1)

    stat_norm = vnorm(r, 1)
    cons_norm = vnorm(times(c, x) - d, 1)
    initial_ok = within_target(stat_norm, stat_target) & within_target(
        cons_norm, cons_target
    )
    breakdown = singular & ~initial_ok
    active = ~initial_ok & ~breakdown
    checking = torch.zeros_like(active)

    # Start at inf so the first failed check restarts rather than flagging
    # stagnation.
    checked_stat = torch.full_like(stat_norm, math.inf)
    checked_cons = torch.full_like(cons_norm, math.inf)
    stagnation = torch.zeros_like(active)
    iterations = torch.zeros_like(active, dtype=torch.int64)

    should_exit_early = exit_early(active, early_exit)
    stopped = False
    for _ in range(maxiter):
        if should_exit_early:
            any_active, any_checking = any2_host(active, checking)
            if not any_active and not any_checking:
                stopped = True
                break
        else:
            any_active = any_checking = True

        # One product per trip: of the search direction, or of the solution
        # of a system whose recursive residual met both block targets.
        if not any_checking:
            vec = p
        elif not any_active:
            vec = x
        else:
            vec = torch.where(checking, x, p)

        avec = matvec(vec, *params)

        if any_active:
            pap = vdot(p, avec, 1)

            # Non-positive curvature on the constraints: A is not positive
            # definite on the null space of C.
            bad = ~((pap > 0) & (rg > 0))
            breakdown = breakdown | (active & bad)
            update = active & ~bad

            alpha = guarded_divide(rg, pap)
            x = torch.where(update, x + alpha * p, x)
            r = torch.where(update, r + alpha * avec, r)
            iterations = iterations + update.to(torch.int64)

            # `x` does not change for the rest of the trip, so compute its
            # `residual_scale` norm, constraint residual, and target once.
            last_scale, cons_target = x_scale_and_cons_target(x)
            cons_norm = vnorm(times(c, x) - d, 1)

        cons_ok = within_target(cons_norm, cons_target)

        if any_checking:
            # Check the true residual of checking lanes (`avec == A x`);
            # restart if it regressed, or mark stagnated if it stopped
            # shrinking.
            check_stat_target = stat_target_for(avec, ctmu_norm, last_scale)
            true_stat = avec + ctmu - b
            true_stat_norm = vnorm(true_stat, 1)
            stat_ok = within_target(true_stat_norm, check_stat_target)
            failed = checking & ~(stat_ok & cons_ok)
            stagnated = failed & (
                (~stat_ok & ~(true_stat_norm < checked_stat))
                | (~cons_ok & ~(cons_norm < checked_cons))
            )
            restart = failed & ~stagnated
            stagnation = stagnation | stagnated
            stat_norm = torch.where(checking, true_stat_norm, stat_norm)
            stat_target = torch.where(checking, check_stat_target, stat_target)
            checked_stat = torch.where(checking, true_stat_norm, checked_stat)
            checked_cons = torch.where(checking, cons_norm, checked_cons)
            r = torch.where(restart, true_stat, r)

            if not any_active and not host_any(restart):
                stopped = True
                break

        moved = (
            update | restart
            if any_active and any_checking
            else (update if any_active else restart)
        )
        r, mu, g = project_step(r, mu, moved)

        rg_new = vdot(r, g, 1)
        ctmu = times_t(c, mu)
        ctmu_norm = vnorm(ctmu, 1)
        if any_active:
            beta = guarded_divide(rg_new, rg)
            if any_checking:
                p = torch.where(
                    update, -g + beta * p, torch.where(restart, -g, p)
                )
            else:
                p = torch.where(update, -g + beta * p, p)

            rg = torch.where(moved, rg_new, rg)

            # Recover A x from r = A x + C^T mu - b without an extra matvec.
            step_stat_target = stat_target_for(
                r + b - ctmu, ctmu_norm, last_scale
            )
            met = within_target(vnorm(r, 1), step_stat_target) & cons_ok
            checking = update & met
            active = (
                (update & ~met) | restart if any_checking else update & ~met
            )
        else:
            p = torch.where(restart, -g, p)
            rg = torch.where(restart, rg_new, rg)
            checking = torch.zeros_like(active)
            active = restart

    solution = torch.cat((x, mu), dim=-1)
    if maxiter > 0 and (not stopped or host_any(breakdown)):
        ax_final = matvec(x, *params)
        stat_norm = vnorm(ax_final + ctmu - b, 1)
        stat_target = stat_target_for(ax_final, ctmu_norm, last_scale)

    residual = torch.hypot(stat_norm, cons_norm)
    target = torch.hypot(stat_target, cons_target)
    finite = (
        torch.isfinite(stat_norm)
        & torch.isfinite(cons_norm)
        & torch.isfinite(stat_target)
        & torch.isfinite(cons_target)
    )
    converged = finite & (stat_norm <= stat_target) & (cons_norm <= cons_target)
    result = finalize(
        solution,
        residual,
        target,
        iterations,
        breakdown,
        1,
        stagnation,
        scale=scale,
        converged=converged,
        finite=finite,
    )
    return result, (cons_norm / scale).squeeze(-1)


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

    def solve_with_residual(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: SolveOptions,
    ) -> tuple[LinearSolveResult, Tensor]:
        """Run projected CG and return ``(result, constraint_residual)``."""
        c, *user_params = params
        n = rhs.shape[-1] - self.m
        b, d = rhs[..., :n], rhs[..., n:]
        return _projected_cg_core(
            self.matvec,
            b,
            self.align_c(b, c),
            d,
            tuple(user_params),
            x0=x0,
            preconditioner=self.preconditioner,
            residual_scale=self.residual_scale,
            rtol=options.rtol,
            atol=options.atol,
            maxiter=options.maxiter,
            early_exit=options.early_exit,
        )

    def solve(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: SolveOptions,
    ) -> LinearSolveResult:
        return self.solve_with_residual(rhs, params, x0, options)[0]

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
        matvec = vmapped(self.matvec, param_dims)
        preconditioner = vmapped_optional(self.preconditioner, param_dims)
        residual_scale = vmapped_optional(self.residual_scale, param_dims)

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
        exact (also in containers, see
        :func:`~tad_mctc.storch.linsolve.implicit_solve`).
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
        Relative tolerance applied separately to the stationarity and
        constraint blocks of the primal system (and of derivative solves
        unless overridden by ``derivative_rtol``). Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance applied separately to the stationarity and
        constraint blocks of the primal system (and of derivative solves
        unless overridden by ``derivative_atol``). Defaults to ``1e-12``.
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
    m, n = _validate_constrained_inputs(rhs, constraint, value, x0, params)
    leaves, unflatten = flatten_params((constraint, *params))

    options = SolveOptions(rtol, atol, maxiter, vdims=1, early_exit=early_exit)
    derivative_options = options.for_derivative(
        derivative_rtol, derivative_atol, derivative_maxiter
    )

    batch = torch.broadcast_shapes(
        rhs.shape[:-1], value.shape[:-1], constraint.shape[:-2]
    )
    rhs_b = rhs.expand(*batch, n)
    value_b = value.expand(*batch, m)
    bordered = torch.cat((rhs_b, value_b), dim=-1)
    if x0 is not None:
        x0 = x0.expand(*batch, n)

    def kkt(v: Tensor, c: Tensor, *args: Any) -> Tensor:
        x, mu = v[..., :n], v[..., n:]
        ax = matvec(x, *args) + _transposed_product(c, mu)
        return torch.cat((ax, _product(c, x)), -1)

    solver = _ProjectedCGSolver(
        matvec, preconditioner, residual_scale, m, _align_constraint
    )
    system = LinearSystem(
        matvec=kkt,
        rmatvec=kkt,
        solver=solver,
        transpose_solver=solver,
        options=options,
        derivative_options=derivative_options,
        compile_name="constrained_solve",
        unflatten=unflatten,
    )
    result, constraint_residual = system.solve_with(
        solver.solve_with_residual, bordered, leaves, x0=x0
    )

    return ConstrainedSolveResult(
        solution=result.solution[..., :n],
        multiplier=result.solution[..., n:],
        residual=result.residual,
        target=result.target,
        iterations=result.iterations,
        status=result.status,
        constraint_residual=constraint_residual,
    )

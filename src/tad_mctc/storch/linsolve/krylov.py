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
Linear Solve: Krylov Methods
============================

Batched, matrix-free Krylov solvers for ``A x = b``.

The operator is a function ``matvec(x, *params)`` returning ``A x`` for a
tensor ``x`` of the shape of the right-hand side. The trailing ``vdims``
dimensions of ``x`` form the vector; all leading dimensions are independent
systems (a batch), each with its own convergence state. A dense, batched
matrix ``a`` is used as ``matvec = lambda x, a: (a @ x.unsqueeze(-1)).squeeze(-1)``.

Every system iterates under a tensor mask. Converged, failed or padding
systems are frozen, so the solvers are usable under ``torch.func.vmap`` and
``torch.compile(fullgraph=True)``. The loop exits as soon as all systems are
inactive, also under ``vmap``, where the mask is read through the batching
wrappers. While compiling, and on the meta device, it runs for
the full ``maxiter`` trips, each with a product of the operator for all
systems. The default ``maxiter`` (twice the vector size) is a safety limit;
under ``torch.compile``, and for large systems, set it to the iteration
count the (preconditioned) problem actually needs, plus one per check of
the true residual (see below).

A system converges when its true residual ``b - A x`` satisfies the
tolerance. When the recursive residual of CG does, the next operator
application checks the true one, which drifts from it by roundoff (mostly
in single precision); a failed check restarts the recurrence from the true
residual. If that does not decrease from one check (or, for GMRES, one
restart cycle) to the next, the tolerance is below the attainable accuracy,
about :math:`\epsilon \|A\| \|x\|`, and the system stops as
:data:`~tad_mctc.storch.linsolve.STATUS_STAGNATED`. A true residual that
keeps decreasing slowly is not stagnation and runs until ``maxiter``.

Only real floating point tensors are supported.

The solvers are ordinary PyTorch code: differentiating through them
differentiates the iterations ("unrolling"). For derivatives of the
mathematical solution, which do not depend on the iterations, use
:func:`~tad_mctc.storch.linsolve.implicit_solve`.

The conjugate gradient iteration follows
`TorchOpt <https://github.com/metaopt/torchopt>`__ (``torchopt.linalg.cg``,
Apache-2.0) and the tolerance handling follows
`dxtb <https://github.com/grimme-lab/dxtb>`__ (Apache-2.0), with breakdown
detection and batching added. GMRES is the restarted method of Saad and
Schultz (SIAM J. Sci. Stat. Comput. 7, 856 (1986)) with Givens rotations,
as in ``jax.scipy.sparse.linalg.gmres`` (``solve_method="incremental"``).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ...autograd.unwrap import host_any
from ...typing import Tensor
from ._common import (
    Operator,
    any2_host,
    check_image,
    convergence_target,
    exit_early,
    finalize,
    guarded_divide,
    require_real,
    require_real_params,
    unit_scale,
    vdot,
    vnorm,
)
from .result import LinearSolveResult

__all__ = ["cg", "gmres"]


def _check_arguments(
    rhs: Tensor,
    params: tuple[Any, ...],
    x0: Tensor | None,
    maxiter: int | None,
    vdims: int,
) -> int:
    """Validate the arguments, and return the number of iterations."""
    require_real("right-hand side", rhs)
    require_real("initial guess", x0)
    require_real_params(params)
    if vdims < 1 or vdims > rhs.ndim:
        raise ValueError(
            f"The number of vector dimensions ({vdims}) must be between 1 "
            f"and the number of dimensions of the right-hand side "
            f"({rhs.ndim})."
        )

    if maxiter is None:
        maxiter = 2 * math.prod(rhs.shape[-vdims:])
    if maxiter < 0:
        raise ValueError(f"The iteration limit ({maxiter}) is negative.")

    if x0 is not None and x0.shape != rhs.shape:
        raise ValueError(
            f"Shape of the initial guess {tuple(x0.shape)} does not match "
            f"the right-hand side {tuple(rhs.shape)}."
        )
    return maxiter


def _setup(
    matvec: Operator,
    rhs: Tensor,
    params: tuple[Any, ...],
    x0: Tensor | None,
    rtol: float,
    atol: float,
    maxiter: int | None,
    vdims: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """
    Validate the arguments, and return the factor of all vectors (see
    :func:`unit_scale`), the scaled right-hand side, initial guess, its
    residual and target, and the number of iterations.
    """
    maxiter = _check_arguments(rhs, params, x0, maxiter, vdims)
    if x0 is None:
        x0 = torch.zeros_like(rhs)

    image = matvec(x0, *params)
    check_image(image, rhs)
    residual = rhs - image

    scale = unit_scale(rhs, residual, atol, vdims)
    rhs = rhs * scale
    target = convergence_target(rhs, rtol, atol * scale, vdims)
    return scale, rhs, x0 * scale, residual * scale, target, maxiter


def cg(
    matvec: Operator,
    rhs: Tensor,
    *params: Any,
    x0: Tensor | None = None,
    preconditioner: Operator | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    vdims: int = 1,
    early_exit: bool | None = None,
) -> LinearSolveResult:
    r"""
    Preconditioned conjugate gradient method.

    The operator must be symmetric positive definite. A direction of
    non-positive curvature stops the system and is reported as
    :data:`~tad_mctc.storch.linsolve.STATUS_BREAKDOWN`, unless the true
    residual already satisfies the tolerance. Convergence is decided by the
    true residual (see the module documentation).

    Parameters
    ----------
    matvec : Callable[..., Tensor]
        Linear operator, ``matvec(x, *params) -> A x``.
    rhs : Tensor
        Right-hand side ``b``. The trailing ``vdims`` dimensions form the
        vector, leading dimensions are batch dimensions.
    *params : Any
        Additional arguments of ``matvec`` and ``preconditioner``.
    x0 : Tensor | None, optional
        Initial guess. Defaults to zero.
    preconditioner : Callable[..., Tensor] | None, optional
        Symmetric positive definite approximation of :math:`A^{-1}`,
        ``preconditioner(r, *params) -> M r``, e.g. ``r / diag(A)`` for the
        Jacobi preconditioner. Defaults to none.
    rtol : float, optional
        Relative tolerance. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance. Defaults to ``1e-12``. A system converged if
        :math:`\|b - Ax\| \leq \mathrm{atol} + \max(\mathrm{rtol},
        10\epsilon) \|b\|`.
    maxiter : int | None, optional
        Iteration limit, counting the checks of the true residual. Defaults
        to twice the vector size.
    vdims : int, optional
        Number of trailing dimensions forming the vector. Defaults to ``1``.
    early_exit : bool | None, optional
        Whether to stop once all systems are inactive, which needs a
        host-device synchronization per iteration. ``None`` (default) stops
        early unless compiling or on the meta device.

    Returns
    -------
    LinearSolveResult
        Solution and diagnostics.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.linsolve import cg
    >>> a = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.double)
    >>> b = torch.tensor([1.0, 2.0], dtype=torch.double)
    >>> result = cg(lambda x, a: a @ x, b, a)
    >>> [round(v, 4) for v in result.solution.tolist()]
    [0.0909, 0.6364]
    >>> result.converged.item(), result.iterations.item()
    (True, 2)
    """
    scale, rhs, x, r, target, maxiter = _setup(
        matvec, rhs, params, x0, rtol, atol, maxiter, vdims
    )

    def precondition(v: Tensor) -> Tensor:
        return v if preconditioner is None else preconditioner(v, *params)

    z = precondition(r)
    p = z
    rz = vdot(r, z, vdims)

    # Only systems with a finite target iterate. Hence, a norm that satisfies
    # `norm <= target` in the loop is finite, too.
    norm = vnorm(r, vdims)
    active = torch.isfinite(norm) & torch.isfinite(target) & (norm > target)
    checking = torch.zeros_like(active)
    checked = torch.full_like(norm, math.inf)
    breakdown = torch.zeros_like(active)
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
        # of a system whose recursive residual met the target.
        if not any_checking:
            vec = p
        elif not any_active:
            vec = x
        else:
            vec = torch.where(checking, x, p)

        ap = matvec(vec, *params)

        if any_active:
            pap = vdot(p, ap, vdims)

            # Non-positive curvature: the operator (or the preconditioner) is
            # not positive definite, and the step would be meaningless.
            bad = ~((pap > 0) & (rz > 0))
            breakdown = breakdown | (active & bad)
            update = active & ~bad

            alpha = guarded_divide(rz, pap)
            x = torch.where(update, x + alpha * p, x)
            r = torch.where(update, r - alpha * ap, r)
            iterations = iterations + update.to(torch.int64)

        if any_checking:
            # Check the true residual of systems whose recursive residual met
            # the target; restart if it still decreases, else mark stagnated.
            true_residual = rhs - ap
            true_norm = vnorm(true_residual, vdims)
            failed = checking & ~(true_norm <= target)
            stagnated = failed & ~(true_norm < checked)
            restart = failed & ~stagnated
            norm = torch.where(checking, true_norm, norm)
            checked = torch.where(checking, true_norm, checked)
            stagnation = stagnation | stagnated
            r = torch.where(restart, true_residual, r)

            if not any_active and not host_any(restart):
                stopped = True
                break

        z = precondition(r)
        rz_new = vdot(r, z, vdims)
        if any_active:
            beta = guarded_divide(rz_new, rz)
            if any_checking:
                p = torch.where(
                    update, z + beta * p, torch.where(restart, z, p)
                )
                rz = torch.where(update | restart, rz_new, rz)
            else:
                p = torch.where(update, z + beta * p, p)
                rz = torch.where(update, rz_new, rz)

            # Norm of the recursive residual, which the next trip replaces by
            # that of the true one if it met the target.
            r_norm = vnorm(r, vdims)
            norm = torch.where(update, r_norm, norm)
            met = r_norm <= target
            checking = update & met

            # A system with a NaN or infinite residual stops.
            still_active = update & ~met & (r_norm < math.inf)
            active = still_active | restart if any_checking else still_active
        else:
            p = torch.where(restart, z, p)
            rz = torch.where(restart, rz_new, rz)
            checking = torch.zeros_like(active)
            active = restart

    residual = (
        norm
        if maxiter == 0 or (stopped and not host_any(breakdown))
        else vnorm(rhs - matvec(x, *params), vdims)
    )
    return finalize(
        x,
        residual,
        target,
        iterations,
        breakdown,
        vdims,
        stagnation,
        scale=scale,
    )


def _orthogonalize(
    w: Tensor, basis: list[Tensor], vdims: int
) -> tuple[Tensor, list[Tensor]]:
    """
    Remove the components of ``w`` along the vectors of an orthonormal basis.

    Classical Gram-Schmidt with one reorthogonalization, which only needs
    matrix products with all basis vectors at once.

    Parameters
    ----------
    w : Tensor
        Vectors to orthogonalize.
    basis : list[Tensor]
        Orthonormal vectors, each of the shape of ``w``.
    vdims : int
        Number of trailing dimensions forming the vector.

    Returns
    -------
    tuple[Tensor, list[Tensor]]
        The remainder of ``w``, and its inner products with the basis vectors
        (with the vector dimensions of size one).
    """
    batch, k, n = w.shape[:-vdims], len(basis), math.prod(w.shape[-vdims:])

    # The basis vectors are the rows of `q`. The legacy `vmap` of
    # `torch.autograd` has a rule for `reshape`, but not for `flatten`.
    q = torch.stack(basis, dim=-vdims - 1).reshape(*batch, k, n)
    v = w.reshape(*batch, n, 1)

    first = q @ v
    v = v - q.mT @ first

    # Reorthogonalize (second pass).
    second = q @ v
    v = v - q.mT @ second

    projections = (first + second).reshape(*batch, k, *(1,) * vdims)
    return v.reshape(w.shape), list(projections.unbind(-vdims - 1))


def gmres(
    matvec: Operator,
    rhs: Tensor,
    *params: Any,
    x0: Tensor | None = None,
    preconditioner: Operator | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    vdims: int = 1,
    early_exit: bool | None = None,
    restart: int = 20,
) -> LinearSolveResult:
    r"""
    Restarted, right-preconditioned generalized minimal residual method.

    The operator may be nonsymmetric or indefinite. Each iteration applies
    the operator once and orthogonalizes against the current Krylov basis
    (Gram-Schmidt with one reorthogonalization), so the cost and memory grow
    with ``restart``. The residual norm never increases. A
    system whose true residual does not decrease over a full restart cycle
    stops and is reported as :data:`~tad_mctc.storch.linsolve.STATUS_STAGNATED`
    (e.g. a singular operator, or a tolerance below the attainable
    accuracy), unless it already satisfies the tolerance.

    Parameters
    ----------
    matvec : Callable[..., Tensor]
        Linear operator, ``matvec(x, *params) -> A x``.
    rhs : Tensor
        Right-hand side ``b``. The trailing ``vdims`` dimensions form the
        vector, leading dimensions are batch dimensions.
    *params : Any
        Additional arguments of ``matvec`` and ``preconditioner``.
    x0 : Tensor | None, optional
        Initial guess. Defaults to zero.
    preconditioner : Callable[..., Tensor] | None, optional
        Approximation of :math:`A^{-1}`, ``preconditioner(r, *params)``.
        Defaults to none.
    rtol : float, optional
        Relative tolerance. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance. Defaults to ``1e-12``. A system converged if
        :math:`\|b - Ax\| \leq \mathrm{atol} + \max(\mathrm{rtol},
        10\epsilon) \|b\|`.
    maxiter : int | None, optional
        Limit of the total number of iterations (operator applications in
        the Arnoldi process). Defaults to twice the vector size.
    vdims : int, optional
        Number of trailing dimensions forming the vector. Defaults to ``1``.
    early_exit : bool | None, optional
        Whether to stop once all systems are inactive. ``None`` (default)
        stops early unless compiling or on the meta device.
    restart : int, optional
        Dimension of the Krylov subspace before a restart. Defaults to
        ``20``, capped at the vector size.

    Returns
    -------
    LinearSolveResult
        Solution and diagnostics.

    Raises
    ------
    ValueError
        ``restart`` is not positive, or another option or shape is invalid.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.linsolve import gmres
    >>> a = torch.tensor([[1.0, 2.0], [2.0, -1.0]], dtype=torch.double)
    >>> b = torch.tensor([3.0, 1.0], dtype=torch.double)
    >>> result = gmres(lambda x, a: a @ x, b, a)  # symmetric indefinite
    >>> [round(v, 8) for v in result.solution.tolist()]
    [1.0, 1.0]
    >>> result.converged.item(), result.iterations.item()
    (True, 2)
    """
    scale, rhs, x, residual, target, maxiter = _setup(
        matvec, rhs, params, x0, rtol, atol, maxiter, vdims
    )
    if restart < 1:
        raise ValueError(f"The restart length ({restart}) must be positive.")
    size = math.prod(rhs.shape[-vdims:])
    restart = min(restart, size, max(maxiter, 1))

    def precondition(v: Tensor) -> Tensor:
        return v if preconditioner is None else preconditioner(v, *params)

    norm = vnorm(residual, vdims)
    tiny = torch.finfo(rhs.dtype).tiny

    active = torch.isfinite(norm) & torch.isfinite(target) & (norm > target)
    stagnation = torch.zeros_like(active)
    iterations = torch.zeros_like(active, dtype=torch.int64)

    should_exit_early = exit_early(active, early_exit)

    # An empty vector has no Krylov space.
    remaining = maxiter if size > 0 else 0
    while remaining > 0:
        if should_exit_early and not host_any(active):
            break

        steps = min(restart, remaining)
        remaining -= steps

        # Arnoldi process on A M with Givens rotations; `g` holds the
        # rotated right-hand side, whose last entry is the residual norm.
        basis = [guarded_divide(residual, norm)]
        columns: list[list[Tensor]] = []
        cosines: list[Tensor] = []
        sines: list[Tensor] = []
        g = [norm]
        count = torch.zeros_like(iterations)
        stepping = active

        for j in range(steps):
            if j > 0 and should_exit_early and not host_any(stepping):
                break

            w = matvec(precondition(basis[j]), *params)
            w, h = _orthogonalize(w, basis, vdims)
            h.append(vnorm(w, vdims))
            if j + 1 < steps:
                basis.append(guarded_divide(w, h[j + 1]))

            for i in range(j):
                h[i], h[i + 1] = (
                    cosines[i] * h[i] + sines[i] * h[i + 1],
                    -sines[i] * h[i] + cosines[i] * h[i + 1],
                )
            radius = torch.sqrt(h[j] ** 2 + h[j + 1] ** 2)
            cosine = torch.where(
                radius > tiny, guarded_divide(h[j], radius), 1.0
            )
            sine = guarded_divide(h[j + 1], radius)
            cosines.append(cosine)
            sines.append(sine)
            h[j] = radius
            g.append(-sine * g[j])
            g[j] = cosine * g[j]
            columns.append(h[: j + 1])

            count = count + stepping.to(torch.int64)
            # The rotated residual norm; a vanishing new basis vector ("lucky
            # breakdown") makes it zero, since the Krylov space then
            # contains the solution.
            stepping = stepping & (g[j + 1].abs() > target)

        # Least-squares solution of the triangular system for the first
        # `count` columns of each system; the others are set to zero.
        k = len(columns)
        zero = torch.zeros_like(norm)
        r = torch.stack(
            [
                torch.stack(column + [zero] * (k - len(column)), dim=-1)
                for column in columns
            ],
            dim=-1,
        )
        index = torch.arange(k, device=rhs.device)
        used = index < count.unsqueeze(-1)
        diagonal = torch.where(used, r.diagonal(dim1=-2, dim2=-1), 1.0)
        diagonal = torch.where(diagonal.abs() > tiny, diagonal, 1.0)
        r = r * used.unsqueeze(-2) * used.unsqueeze(-1)
        r = r + torch.diag_embed(diagonal - r.diagonal(dim1=-2, dim2=-1))
        rhs_small = torch.where(used, torch.stack(g[:k], dim=-1), 0.0)
        y = torch.linalg.solve_triangular(
            r, rhs_small.unsqueeze(-1), upper=True
        ).squeeze(-1)

        correction = torch.zeros_like(rhs)
        for j in range(k):
            correction = correction + y[..., j] * basis[j]
        updated = torch.where(active, x + precondition(correction), x)

        # restart from the true residual
        residual = rhs - matvec(updated, *params)
        new_norm = vnorm(residual, vdims)
        stagnated = active & ~(new_norm < norm) & (new_norm > target)
        stagnation = stagnation | stagnated
        iterations = iterations + torch.where(active, count, 0)
        active = active & ~stagnated & (new_norm > target)

        # A cycle that did not decrease the residual is discarded.
        x = torch.where(stagnated, x, updated)
        norm = torch.where(stagnated, norm, new_norm)

    # GMRES has no breakdown other than the lucky one.
    breakdown = torch.zeros_like(stagnation)
    return finalize(
        x,
        norm,
        target,
        iterations,
        breakdown,
        vdims,
        stagnation,
        scale=scale,
    )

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
from collections.abc import Callable
from typing import Any

import torch

from ...autograd.unwrap import unwrap_all, without_transforms
from ...tools.compile import is_compiling
from ...typing import Tensor
from .result import (
    _EPS_MULTIPLIER,
    LinearSolveResult,
    convergence_target,
    finalize,
    require_like,
    require_real,
    require_real_params,
    safe_divide,
    vdot,
    vnorm,
)

__all__ = ["cg", "gmres"]


Operator = Callable[..., Tensor]
"""Linear operator ``matvec(x, *params) -> A x``."""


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


def _check_image(image: Tensor, rhs: Tensor) -> None:
    """Validate the first product of the operator."""
    require_like("operator output", image, "right-hand side", rhs)
    if image.shape != rhs.shape:
        raise ValueError(
            f"The operator maps the right-hand side shape {tuple(rhs.shape)} "
            f"to {tuple(image.shape)}; it must preserve the shape."
        )


def _setup(
    matvec: Operator,
    rhs: Tensor,
    params: tuple[Any, ...],
    x0: Tensor | None,
    maxiter: int | None,
    vdims: int,
) -> tuple[Tensor, Tensor, int]:
    """
    Validate the arguments, and return the initial guess, its residual and
    the number of iterations.
    """
    maxiter = _check_arguments(rhs, params, x0, maxiter, vdims)
    if x0 is None:
        x0 = torch.zeros_like(rhs)

    image = matvec(x0, *params)
    _check_image(image, rhs)
    return x0, rhs - image, maxiter


def _exit_early(active: Tensor, early_exit: bool | None) -> bool:
    """
    Whether the loop may stop once all systems are inactive.

    Stopping requires inspecting a tensor in Python, which breaks the graph
    under ``torch.compile``. Under ``vmap``, the values are read through the
    batching wrappers (see :func:`_any_host`).
    """
    if early_exit is None:
        return not (is_compiling() or active.device.type == "meta")

    return early_exit


def _any_host(mask: Tensor) -> bool:
    """
    Whether any element of ``mask`` is set, read on the host.

    The ``torch.func`` wrappers (``vmap``, ``grad``) are peeled off, so that
    under ``vmap`` the read covers all systems of the batch.
    """
    with without_transforms():
        return bool(unwrap_all(mask).any())


def _any2_host(first: Tensor, second: Tensor) -> tuple[bool, bool]:
    """
    Whether each boolean mask has any element set, read in one host sync.
    """
    with without_transforms():
        flags = torch.stack(
            (unwrap_all(first).any(), unwrap_all(second).any())
        ).tolist()
        return bool(flags[0]), bool(flags[1])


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
    x, r, maxiter = _setup(matvec, rhs, params, x0, maxiter, vdims)

    def precondition(v: Tensor) -> Tensor:
        return v if preconditioner is None else preconditioner(v, *params)

    target = convergence_target(rhs, rtol, atol, vdims)
    z = precondition(r)
    p = z
    rz = vdot(r, z, vdims)

    norm = vnorm(r, vdims)
    active = norm > target
    checking = torch.zeros_like(active)
    checked = torch.full_like(norm, math.inf)
    breakdown = torch.zeros_like(active)
    stagnation = torch.zeros_like(active)
    iterations = torch.zeros_like(active, dtype=torch.int64)

    exit_early = _exit_early(active, early_exit)
    stopped = False
    for _ in range(maxiter):
        if exit_early:
            any_active, any_checking = _any2_host(active, checking)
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

            alpha = safe_divide(rz, pap)
            x = torch.where(update, x + alpha * p, x)
            r = torch.where(update, r - alpha * ap, r)
            iterations = iterations + update.to(torch.int64)

        if any_checking:
            # Check the true residual of systems whose recursive residual met
            # the target; restart if it still decreases, else mark stagnated.
            true_residual = rhs - ap
            true_norm = vnorm(true_residual, vdims)
            failed = checking & (true_norm > target)
            stagnated = failed & ~(true_norm < checked)
            restart = failed & ~stagnated
            norm = torch.where(checking, true_norm, norm)
            checked = torch.where(checking, true_norm, checked)
            stagnation = stagnation | stagnated
            r = torch.where(restart, true_residual, r)

            if not any_active and not _any_host(restart):
                stopped = True
                break

        z = precondition(r)
        rz_new = vdot(r, z, vdims)
        if any_active:
            beta = safe_divide(rz_new, rz)
            if any_checking:
                p = torch.where(
                    update, z + beta * p, torch.where(restart, z, p)
                )
                rz = torch.where(update | restart, rz_new, rz)
            else:
                p = torch.where(update, z + beta * p, p)
                rz = torch.where(update, rz_new, rz)

            met = vnorm(r, vdims) <= target
            checking = update & met
            active = (
                (update & ~met) | restart if any_checking else update & ~met
            )
        else:
            p = torch.where(restart, z, p)
            rz = torch.where(restart, rz_new, rz)
            checking = torch.zeros_like(active)
            active = restart

    residual = (
        norm
        if stopped and not _any_host(breakdown)
        else vnorm(rhs - matvec(x, *params), vdims)
    )
    return finalize(
        x, residual, target, iterations, breakdown, vdims, stagnation
    )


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
    (modified Gram-Schmidt with one reorthogonalization), so the cost and
    memory grow with ``restart``. The residual norm never increases. A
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
    x, residual, maxiter = _setup(matvec, rhs, params, x0, maxiter, vdims)
    if restart < 1:
        raise ValueError(f"The restart length ({restart}) must be positive.")
    size = math.prod(rhs.shape[-vdims:])
    restart = min(restart, size, max(maxiter, 1))

    def precondition(v: Tensor) -> Tensor:
        return v if preconditioner is None else preconditioner(v, *params)

    target = convergence_target(rhs, rtol, atol, vdims)
    norm = vnorm(residual, vdims)
    tiny = torch.finfo(rhs.dtype).tiny

    active = norm > target
    breakdown = torch.zeros_like(active)
    stagnation = torch.zeros_like(active)
    iterations = torch.zeros_like(active, dtype=torch.int64)

    exit_early = _exit_early(active, early_exit)
    remaining = maxiter
    while remaining > 0:
        if exit_early and not _any_host(active):
            break

        steps = min(restart, remaining)
        remaining -= steps

        # Arnoldi process on A M with Givens rotations; `g` holds the
        # rotated right-hand side, whose last entry is the residual norm.
        basis = [safe_divide(residual, norm)]
        columns: list[list[Tensor]] = []
        cosines: list[Tensor] = []
        sines: list[Tensor] = []
        g = [norm]
        count = torch.zeros_like(iterations)
        stepping = active

        for j in range(steps):
            if j > 0 and exit_early and not _any_host(stepping):
                break

            w = matvec(precondition(basis[j]), *params)
            h: list[Tensor] = []
            for i in range(j + 1):
                projection = vdot(w, basis[i], vdims)
                h.append(projection)
                w = w - projection * basis[i]

            # Reorthogonalize (second modified Gram-Schmidt pass).
            for i in range(j + 1):
                projection = vdot(w, basis[i], vdims)
                h[i] = h[i] + projection
                w = w - projection * basis[i]

            h.append(vnorm(w, vdims))
            if j + 1 < steps:
                basis.append(safe_divide(w, h[j + 1]))

            for i in range(j):
                h[i], h[i + 1] = (
                    cosines[i] * h[i] + sines[i] * h[i + 1],
                    -sines[i] * h[i] + cosines[i] * h[i + 1],
                )
            radius = torch.sqrt(h[j] ** 2 + h[j + 1] ** 2)
            cosine = torch.where(radius > tiny, safe_divide(h[j], radius), 1.0)
            sine = safe_divide(h[j + 1], radius)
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
        x = torch.where(active, x + precondition(correction), x)

        # restart from the true residual
        residual = rhs - matvec(x, *params)
        new_norm = vnorm(residual, vdims)
        stagnated = active & ~(new_norm < norm) & (new_norm > target)
        stagnation = stagnation | stagnated
        iterations = iterations + torch.where(active, count, 0)
        active = active & ~stagnated & (new_norm > target)
        norm = new_norm

    return finalize(x, norm, target, iterations, breakdown, vdims, stagnation)


def _constraint_factors(
    c: Tensor,
    precondition: Callable[[Tensor], Tensor] | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Build ``(singular, mc, gram_factor, schur_factor)`` for ``c`` of shape
    ``(..., m, n)``.

    For ``m == 1``, exact scalar reciprocals avoid 1x1 LAPACK Cholesky
    overhead, PyTorch 2.7 Inductor miscompilations, and ``einsum`` dispatch in
    the CG loop; for ``m > 1``, inverting the small triangular Cholesky
    factors once keeps the unrolled loop on plain ``einsum`` matvecs. When
    ``precondition`` is ``None``, ``M = I`` so ``mc`` and ``schur_factor``
    alias ``c`` and ``gram_factor``.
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


def projected_cg(
    matvec: Operator,
    rhs: Tensor,
    constraint: Tensor,
    value: Tensor,
    *params: Any,
    x0: Tensor | None = None,
    preconditioner: Operator | None = None,
    residual_scale: Operator | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    early_exit: bool | None = None,
) -> LinearSolveResult:
    r"""
    Projected preconditioned conjugate gradient method for a system with
    linear equality constraints,

    .. math::

        \begin{pmatrix} A & C^\mathsf{T} \\ C & 0 \end{pmatrix}
        \begin{pmatrix} x \\ \mu \end{pmatrix} =
        \begin{pmatrix} b \\ d \end{pmatrix},

    i.e. the minimizer of :math:`\frac12 x^\mathsf{T} A x - b^\mathsf{T} x`
    subject to :math:`C x = d` and its Lagrange multipliers :math:`\mu`
    (Gould, Hribar and Nocedal, SIAM J. Sci. Comput. 23, 1376 (2001), with
    their residual update). :math:`A` must be symmetric and positive
    definite on the null space of the ``m x n`` matrix :math:`C`, which
    must have full rank; :math:`A` itself may be indefinite. The iterates
    stay feasible, and each iteration applies the operator once.

    ``matvec``, ``preconditioner`` and ``residual_scale`` act directly on
    length-``n`` vectors. Convergence is decided by the true residuals of
    the stationarity and constraint blocks separately, each on its own
    units.

    Parameters
    ----------
    matvec : Callable[..., Tensor]
        Unbordered linear operator ``matvec(x, *params) -> A x``.
    rhs : Tensor
        Stationarity right-hand side ``b``, shape ``(..., n)``.
    constraint : Tensor
        Constraint matrix ``C``, shape ``(..., m, n)``.
    value : Tensor
        Constraint right-hand side ``d``, shape ``(..., m)``.
    *params : Any
        Additional arguments of ``matvec``, ``preconditioner`` and
        ``residual_scale``.
    x0 : Tensor | None, optional
        Initial guess for ``x``, shape ``(..., n)``, moved onto the
        constraints (minimum-norm correction). Defaults to zero.
    preconditioner : Callable[..., Tensor] | None, optional
        Symmetric positive definite approximation of :math:`A^{-1}` acting on
        length-``n`` vectors. Defaults to none.
    residual_scale : Callable[..., Tensor] | None, optional
        Scale operator acting on length-``n`` vectors for the stationarity
        roundoff floor, e.g. ``|diag(A)| |x|`` or ``|A| |x|``. When given,
        the stationarity roundoff scale uses
        ``max(||A x||, ||residual_scale(|x|)||)`` instead of ``||A x||``
        alone. Defaults to none.
    rtol : float, optional
        Relative tolerance. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance. Defaults to ``1e-12``.
    maxiter : int | None, optional
        Iteration limit, counting the checks of the true residual. Defaults
        to twice the bordered vector size ``n + m``.
    early_exit : bool | None, optional
        Whether to stop once all systems are inactive. ``None`` (default)
        stops early unless compiling or on the meta device.

    Returns
    -------
    LinearSolveResult
        Bordered solution ``(x, mu)`` and diagnostics. A rank-deficient
        constraint matrix or a preconditioner that is not positive definite
        on it is reported as :data:`~tad_mctc.storch.linsolve.STATUS_BREAKDOWN`.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.linsolve.krylov import projected_cg
    >>> a = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.double)
    >>> b = torch.zeros(2, dtype=torch.double)
    >>> c = torch.ones(1, 2, dtype=torch.double)
    >>> d = torch.ones(1, dtype=torch.double)
    >>> result = projected_cg(lambda x, a: a @ x, b, c, d, a)
    >>> [round(v, 4) for v in result.solution.tolist()]
    [0.3333, 0.6667, -0.6667]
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

    if m == 1:
        c_vec = c.squeeze(-2)
        c_abs_vec = c_abs.squeeze(-2)
        mc_vec = mc.squeeze(-2)

        def times_c(x_vec: Tensor) -> Tensor:
            return vdot(c_vec, x_vec, 1)

        def times_c_abs(x_vec: Tensor) -> Tensor:
            return vdot(c_abs_vec, x_vec, 1)

        def times_ct(mu_vec: Tensor) -> Tensor:
            return c_vec * mu_vec

        def times_mct(mu_vec: Tensor) -> Tensor:
            return mc_vec * mu_vec

        def solve_factor(factor: Tensor, v: Tensor) -> Tensor:
            return factor * v

    else:

        def times_c(x_vec: Tensor) -> Tensor:
            return torch.einsum("...kn,...n->...k", c, x_vec)

        def times_c_abs(x_vec: Tensor) -> Tensor:
            return torch.einsum("...kn,...n->...k", c_abs, x_vec)

        def times_ct(mu_vec: Tensor) -> Tensor:
            return torch.einsum("...kn,...k->...n", c, mu_vec)

        def times_mct(mu_vec: Tensor) -> Tensor:
            return torch.einsum("...kn,...k->...n", mc, mu_vec)

        def solve_factor(factor: Tensor, v: Tensor) -> Tensor:
            """Solve ``(L L^T) u = v`` using precomputed ``L^{-1}``."""
            y = torch.einsum("...ij,...j->...i", factor, v)
            return torch.einsum("...ji,...j->...i", factor, y)

    roundoff_factor = _EPS_MULTIPLIER * torch.finfo(b.dtype).eps
    stat_base = convergence_target(b, rtol, atol, 1)
    cons_base = convergence_target(d, rtol, atol, 1)

    def x_scale_and_cons_target(x_vec: Tensor) -> tuple[Tensor | None, Tensor]:
        x_abs = x_vec.abs()
        scale_norm = (
            None
            if residual_scale is None
            else vnorm(residual_scale(x_abs, *params), 1)
        )
        cons_t = cons_base + roundoff_factor * vnorm(times_c_abs(x_abs), 1)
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

    def block_ok(res_norm: Tensor, target_val: Tensor) -> Tensor:
        return (
            torch.isfinite(res_norm)
            & torch.isfinite(target_val)
            & (res_norm <= target_val)
        )

    def project_step(
        r_vec: Tensor, mu_vec: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Reuse `z = M r` across the multiplier update and re-orthogonalized
        # projection so each iteration applies `preconditioner` only once.
        z = r_vec if precondition is None else precondition(r_vec)
        lam = solve_factor(schur_factor, times_c(z))
        r_new = r_vec - times_ct(lam)
        mu_new = mu_vec - lam
        if mask is not None:
            r_new = torch.where(mask, r_new, r_vec)
            mu_new = torch.where(mask, mu_new, mu_vec)

        if precondition is None:
            z_new = r_new
        else:
            z_new = z - times_mct(lam)
            if mask is not None:
                z_new = torch.where(mask, z_new, z)

        g_vec = z_new - times_mct(solve_factor(schur_factor, times_c(z_new)))
        return r_new, mu_new, g_vec

    # Feasible start: the minimum-norm correction onto C x = d.
    x = torch.zeros_like(b) if x0 is None else x0
    mu = torch.zeros_like(d)
    x = x + times_ct(solve_factor(gram_factor, d - times_c(x)))

    ax0 = matvec(x, *params)
    _check_image(ax0, b)
    r = ax0 - b
    r, mu, g = project_step(r, mu)

    ctmu = times_ct(mu)
    ctmu_norm = vnorm(ctmu, 1)
    last_scale, cons_target = x_scale_and_cons_target(x)
    stat_target = stat_target_for(ax0, ctmu_norm, last_scale)
    p = -g
    rg = vdot(r, g, 1)

    stat_norm = vnorm(r, 1)
    cons_norm = vnorm(times_c(x) - d, 1)
    initial_ok = block_ok(stat_norm, stat_target) & block_ok(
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

    exit_early = _exit_early(active, early_exit)
    stopped = False
    for _ in range(maxiter):
        if exit_early:
            any_active, any_checking = _any2_host(active, checking)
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

            alpha = safe_divide(rg, pap)
            x = torch.where(update, x + alpha * p, x)
            r = torch.where(update, r + alpha * avec, r)
            iterations = iterations + update.to(torch.int64)

            # `x` does not change for the rest of the trip, so compute its
            # `residual_scale` norm, constraint residual, and target once.
            last_scale, cons_target = x_scale_and_cons_target(x)
            cons_norm = vnorm(times_c(x) - d, 1)

        cons_ok = block_ok(cons_norm, cons_target)

        if any_checking:
            # Check the true residual of checking lanes (`avec == A x`);
            # restart if it regressed, or mark stagnated if it stopped
            # shrinking.
            check_stat_target = stat_target_for(avec, ctmu_norm, last_scale)
            true_stat = avec + ctmu - b
            true_stat_norm = vnorm(true_stat, 1)
            stat_ok = block_ok(true_stat_norm, check_stat_target)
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

            if not any_active and not _any_host(restart):
                stopped = True
                break

        moved = (
            update | restart
            if any_active and any_checking
            else (update if any_active else restart)
        )
        r, mu, g = project_step(r, mu, moved)

        rg_new = vdot(r, g, 1)
        ctmu = times_ct(mu)
        ctmu_norm = vnorm(ctmu, 1)
        if any_active:
            beta = safe_divide(rg_new, rg)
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
            met = block_ok(vnorm(r, 1), step_stat_target) & cons_ok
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
    if maxiter > 0 and (not stopped or _any_host(breakdown)):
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
    return finalize(
        solution,
        residual,
        target,
        iterations,
        breakdown,
        1,
        stagnation,
        converged=converged,
        finite=finite,
    )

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
Test the equality-constrained solve and its implicit derivatives.

The reference is the dense bordered (KKT) system solved by `dense_solve`
with LU, whose derivatives of every order are exact (unlike those of
`torch.linalg.solve`, see `test_linsolve_implicit.py`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
import torch
from torch.func import jacfwd, jacrev, jvp, vmap

from tad_mctc._version import __tversion__
from tad_mctc.exceptions import DtypeError
from tad_mctc.storch.linsolve import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    STATUS_NONFINITE,
    STATUS_NOT_CONVERGED,
    STATUS_STAGNATED,
    ConstrainedSolveResult,
    constrained_solve,
    dense_solve,
    require_convergence,
)
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    TRACE_BACKEND,
    assert_compiled_matches_eager,
    compile_fullgraph,
    nest_jac,
)


def _dd() -> DD:
    """Default double-precision tensor kwargs on the test device."""
    return {"dtype": torch.double, "device": DEVICE}


def matvec(x: Tensor, a: Tensor) -> Tensor:
    """Dense matrix-vector product ``A x`` batched over leading dimensions."""
    return torch.einsum("...ij,...j->...i", a, x)


def jacobi(r: Tensor, a: Tensor) -> Tensor:
    """Diagonal (Jacobi) preconditioner ``diag(A)^{-1} r``."""
    return r / a.diagonal(dim1=-2, dim2=-1)


def diag_scale(x: Tensor, a: Tensor) -> Tensor:
    """Diagonal magnitude bound ``|diag(A)| |x|`` for ``residual_scale``."""
    return a.diagonal(dim1=-2, dim2=-1).abs() * x


def _dct_spd(n: int, scale: float, condition: float) -> Tensor:
    """Scaled SPD matrix in the orthonormal DCT-II basis."""
    idx = torch.arange(n, **_dd())
    basis = torch.cos(math.pi * (idx[:, None] + 0.5) * idx / n)
    basis[:, 0] /= 2**0.5
    basis *= (2 / n) ** 0.5
    eigs = torch.logspace(0, math.log10(condition), 4, **_dd()).repeat(n // 4)
    return scale * (basis * eigs) @ basis.mT


def _scaled_dct_problem(
    n: int, scale: float, condition: float = 1e2
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Build a scaled DCT-II SPD problem ``(A, b, C, d)`` with ``C = 1^T``.

    Small ``scale`` (e.g. ``1e-4``) separates stationarity and constraint
    units (``||A|| << ||C||``); large ``scale`` (e.g. ``1e4``) produces
    strong cancellation (``||A x|| << |||A| |x|||``) in ``A x``.
    """
    idx = torch.arange(n, **_dd())
    a = _dct_spd(n, scale, condition)
    b = torch.sin(idx + 0.5)
    c = torch.ones(1, n, **_dd())
    d = b.new_tensor([2.0])
    return a, b, c, d


def _randn(*shape: int, seed: int) -> Tensor:
    """Deterministic Gaussian double tensor generated on CPU and moved."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        *shape, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)


def spd(n: int, batch: tuple[int, ...] = (), seed: int = 0) -> Tensor:
    """Well-conditioned symmetric positive definite matrix of size ``n``."""
    s = _randn(*batch, n, n, seed=seed)
    return s @ s.mT + n * torch.eye(n, dtype=torch.double, device=DEVICE)


def kkt_matrix(a: Tensor, c: Tensor) -> Tensor:
    """Assemble the dense bordered KKT matrix ``[[A, C^T], [C, 0]]``."""
    m = c.shape[-2]
    batch = torch.broadcast_shapes(a.shape[:-2], c.shape[:-2])
    a, c = a.expand(*batch, *a.shape[-2:]), c.expand(*batch, *c.shape[-2:])
    zeros = torch.zeros(*batch, m, m, dtype=a.dtype, device=a.device)
    return torch.cat(
        (torch.cat((a, c.mT), -1), torch.cat((c, zeros), -1)), dim=-2
    )


def reference(
    a: Tensor, b: Tensor, c: Tensor, d: Tensor
) -> tuple[Tensor, Tensor]:
    """Dense KKT solve returning exact ``(solution, multipliers)``."""
    n = b.shape[-1]
    k = kkt_matrix(a, c)
    batch = k.shape[:-2]
    rhs = torch.cat((b.expand(*batch, n), d.expand(*batch, d.shape[-1])), -1)
    v = dense_solve(k, rhs, "lu")
    return v[..., :n], v[..., n:]


def assert_close(x: Tensor, y: Tensor, tol: float = 1e-8) -> None:
    """Assert matching shapes and elementwise closeness within ``tol``."""
    assert x.shape == y.shape
    torch.testing.assert_close(x, y, atol=tol, rtol=tol)


########################################################################
# Primal solve and convergence


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("batch", [(), (3,)], ids=["single", "batch"])
def test_solution(m: int, batch: tuple[int, ...]) -> None:
    """Solution and multipliers match the dense KKT solve across shapes."""
    n = 8
    a, b = spd(n, batch), _randn(*batch, n, seed=1)
    c, d = _randn(*batch, m, n, seed=2), _randn(*batch, m, seed=3)

    result = constrained_solve(matvec, b, c, d, a)
    x, mu = reference(a, b, c, d)

    assert isinstance(result, ConstrainedSolveResult)
    assert result.converged.all()
    assert result.residual.shape == batch
    assert_close(result.solution, x)
    assert_close(result.multiplier, mu)
    assert_close(
        matvec(result.solution, a) + (c.mT @ mu.unsqueeze(-1)).squeeze(-1), b
    )


def test_broadcasting() -> None:
    """One constraint shared by a batch, a batch of values."""
    n = 6
    a, b = spd(n, (4,)), _randn(4, n, seed=1)
    c = torch.ones(1, n, dtype=torch.double, device=DEVICE)
    d = _randn(4, 1, seed=3)

    result = constrained_solve(matvec, b, c, d, a)
    x, _ = reference(a, b, c, d)

    assert_close(result.solution, x)
    assert_close(result.solution.sum(-1, keepdim=True), d)


def test_indefinite_operator() -> None:
    """A is indefinite, but positive definite on the null space of C."""
    n = 10
    c = torch.ones(1, n, dtype=torch.double, device=DEVICE)
    proj = torch.eye(n, dtype=torch.double, device=DEVICE) - c.mT @ c / n
    a = proj @ spd(n) @ proj - 5.0 * c.mT @ c / n
    assert torch.linalg.eigvalsh(a)[0] < 0

    b, d = _randn(n, seed=1), _randn(1, seed=3)
    result = constrained_solve(matvec, b, c, d, a)
    x, _ = reference(a, b, c, d)

    assert result.converged.item()
    assert_close(result.solution, x)


def test_breakdown() -> None:
    """Negative null-space curvature and rank-deficient `C` report breakdown."""
    n = 6
    a, b = -spd(n), _randn(n, seed=1)
    c, d = torch.ones(1, n, dtype=torch.double, device=DEVICE), _randn(
        1, seed=3
    )
    result = constrained_solve(matvec, b, c, d, a)
    assert result.status.item() == STATUS_BREAKDOWN

    a = spd(n)
    c = torch.ones(2, n, dtype=torch.double, device=DEVICE)
    result = constrained_solve(matvec, b, c, torch.ones(2, **_dd()), a)
    assert result.status.item() == STATUS_BREAKDOWN


def test_constraint_residual() -> None:
    """
    The constraints hold to rounding, independent of the tolerance of the
    bordered system: here a loose one, with a large right-hand side, in a
    padded batch with two constraints.
    """
    n, real = 200, 150
    a, b = spd(n, (2,)), 1e3 * _randn(2, n, seed=1)
    a[1, real:, :] = 0.0
    a[1, :, real:] = 0.0
    a[1, real:, real:] = torch.eye(n - real, **_dd())
    b[1, real:] = 0.0
    c = _randn(2, 2, n, seed=2)
    c[1, :, real:] = 0.0
    d = _randn(2, 2, seed=3)

    result = constrained_solve(matvec, b, c, d, a, rtol=1e-6)
    assert result.converged.all()
    violation = (c @ result.solution.unsqueeze(-1)).squeeze(-1) - d
    assert_close(result.constraint_residual, violation.norm(dim=-1), 1e-15)

    # Rounding: far below the tolerance of the bordered system.
    eps = torch.finfo(torch.double).eps
    scale = (c.abs() * result.solution.abs().unsqueeze(-2)).sum(-1).amax(-1)
    assert (result.constraint_residual <= 100 * eps * scale).all()
    assert (result.constraint_residual < 1e-6 * result.target).all()
    assert (result.solution[1, real:] == 0).all()


def test_total_charge_derivatives() -> None:
    """The total is fixed: its derivative is zero for the operator and the
    right-hand side, and one for the value."""
    n = 12
    a, b = spd(n), _randn(n, seed=1)
    c, d = torch.ones(1, n, **_dd()), torch.tensor([0.5], **_dd())

    def total(a: Tensor, b: Tensor, d: Tensor) -> Tensor:
        return constrained_solve(matvec, b, c, d, a, rtol=1e-12).solution.sum()

    da, db, dd = jacrev(total, argnums=(0, 1, 2))(a, b, d)
    assert da.abs().max() < 1e-13 and db.abs().max() < 1e-13
    assert_close(dd, torch.ones(1, **_dd()), 1e-12)


def test_constraint_operator() -> None:
    """`constrained_solve` uses `C` directly without probing `matvec`."""
    a, b = spd(10), _randn(10, seed=1)
    c, d = _randn(3, 10, seed=2), _randn(3, seed=3)
    calls: list[int] = []

    def counted(x: Tensor, mat: Tensor) -> Tensor:
        calls.append(1)
        return matvec(x, mat)

    res = constrained_solve(counted, b, c, d, a)
    assert res.converged.item()

    # Initial `A x0`, iterations, and final true-residual check (no `C` probes).
    assert len(calls) == int(res.iterations.item()) + 2
    assert_close(res.solution, reference(a, b, c, d)[0])


def test_padding() -> None:
    """
    Padding as in a charge model: unit diagonal, no coupling, and a zero
    constraint coefficient leave the padded entries at their right-hand
    side, here zero.
    """
    n, real = 8, 5
    a = spd(n)
    a[real:, :] = 0.0
    a[:, real:] = 0.0
    a[real:, real:] = torch.eye(n - real, **_dd())
    b = _randn(n, seed=1)
    b[real:] = 0.0
    c = torch.zeros(1, n, **_dd())
    c[0, :real] = 1.0
    d = torch.tensor([-1.0], **_dd())

    result = constrained_solve(matvec, b, c, d, a)
    x, _ = reference(a[:real, :real], b[:real], c[:, :real], d)

    assert_close(result.solution[:real], x)
    assert (result.solution[real:] == 0).all()


def test_preconditioner_and_x0() -> None:
    """Badly scaled A: Jacobi cuts the iterations; a guess is corrected."""
    n = 30
    scale = torch.logspace(0, 3, n, **_dd())
    a = spd(n) * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    b, c, d = _randn(n, seed=1), _randn(1, n, seed=2), _randn(1, seed=3)
    x, _ = reference(a, b, c, d)

    plain = constrained_solve(matvec, b, c, d, a, maxiter=1000)
    prec = constrained_solve(matvec, b, c, d, a, preconditioner=jacobi)
    assert prec.converged.item()
    assert prec.iterations < plain.iterations
    assert_close(prec.solution, x, 1e-6)

    # an infeasible guess is moved onto the constraint first
    guess = constrained_solve(
        matvec, b, c, d, a, preconditioner=jacobi, x0=x + 1.0
    )
    assert guess.converged.item()
    assert_close(guess.solution, x, 1e-6)


def test_early_exit() -> None:
    """Early exit produces the exact same result as a full fixed-budget loop."""
    n = 6
    a, b = spd(n, (3,)), _randn(3, n, seed=1)
    c, d = _randn(3, 1, n, seed=2), _randn(3, 1, seed=3)

    early = constrained_solve(matvec, b, c, d, a, early_exit=True)
    full = constrained_solve(matvec, b, c, d, a, early_exit=False, maxiter=40)
    for x, y in zip(early, full):
        assert (x == y).all()


def test_require_convergence() -> None:
    """`require_convergence` raises eagerly and masks failed vmap lanes."""
    n = 6
    a = torch.stack((spd(n), -spd(n)))
    b, c = _randn(2, n, seed=1), torch.ones(1, n, **_dd())
    d = _randn(2, 1, seed=3)

    with pytest.raises(Exception, match="1 of 2 system"):
        require_convergence(constrained_solve(matvec, b, c, d, a))

    def f(a: Tensor, b: Tensor, d: Tensor) -> Tensor:
        return require_convergence(constrained_solve(matvec, b, c, d, a))

    out = vmap(f)(a, b, d)
    assert_close(out[0], reference(a[0], b[0], c, d[0])[0])
    assert torch.isnan(out[1]).all()


########################################################################
# derivatives

N, M = 6, 2


def _inputs() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        spd(N),
        _randn(N, seed=1),
        _randn(M, N, seed=2),
        _randn(M, seed=3),
    )


def _weights() -> tuple[Tensor, Tensor]:
    return _randn(N, seed=4), _randn(M, seed=5)


def loss(
    fn: Callable[..., tuple[Tensor, Tensor]],
) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
    """A scalar of the solution and the multipliers (a symmetric A)."""
    w, v = _weights()

    def f(s: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
        a = 0.5 * (s + s.mT)
        x, mu = fn(a, b, c, d)
        return (w * x).sum() + (v * mu).sum() + (x * x).sum()

    return f


def _solver(
    a: Tensor, b: Tensor, c: Tensor, d: Tensor
) -> tuple[Tensor, Tensor]:
    result = constrained_solve(matvec, b, c, d, a, rtol=1e-13)
    return result.solution, result.multiplier


@pytest.mark.parametrize("modes", ["r", "f", "rr", "fr", "rf", "ff"])
@pytest.mark.parametrize("argnum", [0, 1, 2, 3], ids=["A", "b", "C", "d"])
def test_derivatives(modes: str, argnum: int) -> None:
    """First and second implicit derivatives match the dense KKT reference."""
    inputs = _inputs()
    out = nest_jac(loss(_solver), modes, argnum)(*inputs)
    ref = nest_jac(loss(reference), modes, argnum)(*inputs)
    assert_close(out, ref, 1e-7)


def test_vmap_result_and_gradient() -> None:
    """`vmap` preserves `ConstrainedSolveResult` diagnostics and gradients."""
    a = spd(N, (3,))
    b, c, d = (
        _randn(3, N, seed=1),
        _randn(3, M, N, seed=2),
        _randn(3, M, seed=3),
    )

    def full_solve(
        mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor
    ) -> ConstrainedSolveResult:
        return constrained_solve(matvec, rhs, con, val, mat, rtol=1e-13)

    vmapped = vmap(full_solve)(a, b, c, d)
    batched = full_solve(a, b, c, d)
    assert isinstance(vmapped, ConstrainedSolveResult)
    assert torch.equal(vmapped.status, batched.status)
    assert_close(
        vmapped.constraint_residual, batched.constraint_residual, 1e-12
    )

    grad = jacrev(loss(_solver), argnums=(2, 3))
    ref = jacrev(loss(reference), argnums=(2, 3))
    for x, y in zip(vmap(grad)(a, b, c, d), vmap(ref)(a, b, c, d)):
        assert_close(x, y, 1e-7)


def test_preconditioned_derivatives() -> None:
    """
    The derivative solves use the preconditioner as well, here with the matrix
    inside of a container.
    """
    inputs = _inputs()

    def product(x: Tensor, params: tuple[Tensor]) -> Tensor:
        return matvec(x, params[0])

    def precondition(r: Tensor, params: tuple[Tensor]) -> Tensor:
        return jacobi(r, params[0])

    def solver(
        a: Tensor, b: Tensor, c: Tensor, d: Tensor
    ) -> tuple[Tensor, Tensor]:
        result = constrained_solve(
            product, b, c, d, (a,), preconditioner=precondition, rtol=1e-13
        )
        return result.solution, result.multiplier

    out = jacfwd(jacrev(loss(solver)))(*inputs)
    ref = jacfwd(jacrev(loss(reference)))(*inputs)
    assert_close(out, ref, 1e-7)


########################################################################
# arguments


def test_invalid_shapes() -> None:
    """Reject invalid shapes, dtypes, and negative iteration limits."""
    a, b, c, d = _inputs()
    cases: list[
        tuple[type[Exception], str | None, tuple[Any, ...], dict[str, Any]]
    ] = [
        (ValueError, "constraint matrix", (b, c[..., :-1], d, a), {}),
        (ValueError, "constraint matrix", (b, c[0], d, a), {}),
        (ValueError, "at least one constraint", (b, c[:0], d[:0], a), {}),
        (ValueError, "constraint values", (b, c, d[:1], a), {}),
        (ValueError, "initial guess", (b, c, d, a), {"x0": b[:-1]}),
        (ValueError, "iteration limit", (b, c, d, a), {"maxiter": -1}),
        (
            ValueError,
            "derivative iteration limit",
            (b, c, d, a),
            {"derivative_maxiter": -1},
        ),
        (DtypeError, None, (b, c.to(torch.int64), d, a), {}),
    ]
    for exc, match, args, kwargs in cases:
        with pytest.raises(exc, match=match):
            constrained_solve(matvec, *args, **kwargs)


########################################################################
# Scaling, block targets, residual_scale, and compilation


def _solve_with_extra_inv_diag(
    mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor, maxiter: int = 6
) -> Tensor:
    """
    Solve with a detached inverse diagonal passed as an extra operator param.

    Mirrors matrix-free charge equilibration where ``matvec`` ignores the
    precomputed diagonal while ``preconditioner`` consumes it, also exercising
    ``residual_scale`` and ``x0``.
    """

    def mv_extra(x: Tensor, a: Tensor, inv_diag: Tensor) -> Tensor:
        del inv_diag
        return matvec(x, a)

    def prec_extra(r: Tensor, a: Tensor, inv_diag: Tensor) -> Tensor:
        del a
        return r * inv_diag

    def scale_extra(x: Tensor, a: Tensor, inv_diag: Tensor) -> Tensor:
        del inv_diag
        return diag_scale(x, a)

    inv_diag = 1.0 / mat.diagonal(dim1=-2, dim2=-1).detach()
    res = constrained_solve(
        mv_extra,
        rhs,
        con,
        val,
        mat,
        inv_diag,
        preconditioner=prec_extra,
        residual_scale=scale_extra,
        x0=torch.zeros_like(rhs),
        maxiter=maxiter,
    )
    return (res.solution**2).sum()


def test_vmap_jacrev_extra_preconditioner_param() -> None:
    """Extra detached preconditioner params compose with `vmap(jacrev)`."""
    n = 4
    a = spd(n, (2,))
    b = _randn(2, n, seed=1)
    c = torch.ones(2, 1, n, **_dd())
    d = _randn(2, 1, seed=3)

    def ref_one(mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor) -> Tensor:
        return (reference(mat, rhs, con, val)[0] ** 2).sum()

    got = vmap(jacrev(_solve_with_extra_inv_diag, argnums=(0, 1)))(a, b, c, d)
    ref = vmap(jacrev(ref_one, argnums=(0, 1)))(a, b, c, d)
    for x, y in zip(got, ref):
        assert_close(x, y, 1e-7)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("m", [1, 2])
def test_compile_constrained_solve(m: int) -> None:
    """`constrained_solve` compiles fullgraph (preserving `constraint_residual`)
    for fwd/bwd/jacrev and rejects compiled `jacfwd`. The system is small
    and the solve truncated, in both modes, to limit the unrolled loop. With
    two constraints, only the solution and the residual are compared."""
    n = 3
    a, b = spd(n), _randn(n, seed=1)
    c, d = _randn(m, n, seed=2), _randn(m, seed=3)

    def fn(mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor) -> Tensor:
        res = constrained_solve(matvec, rhs, con, val, mat, maxiter=2)
        return (res.solution**2).sum()

    def solve_diag(
        mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor
    ) -> tuple[Tensor, Tensor]:
        res = constrained_solve(matvec, rhs, con, val, mat, maxiter=2)
        return res.solution, res.constraint_residual

    compiled = compile_fullgraph(solve_diag, backend=TRACE_BACKEND)
    c_sol, c_res = compiled(a, b, c, d)
    e_sol, e_res = solve_diag(a, b, c, d)
    assert_close(c_sol, e_sol)
    assert_close(c_res, e_res, 1e-12)

    if m == 1:
        assert_compiled_matches_eager(fn, a, b, c, d, backend="aot_eager")

        pattern = (
            "Forward-mode derivatives.*'constrained_solve'"
            if __tversion__ >= "2.10.0"
            else "Forward-mode derivatives|NotImplementedError"
        )
        with pytest.raises(Exception, match=pattern):
            compile_fullgraph(jacfwd(fn, argnums=1), backend="aot_eager")(
                a, b, c, d
            )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_preconditioned_and_residual_scale() -> None:
    """Preconditioned `constrained_solve` with `residual_scale` & `x0` compiles."""
    a, b = spd(3), _randn(3, seed=1)
    c, d = torch.ones(1, 3, **_dd()), _randn(1, seed=3)
    assert_compiled_matches_eager(
        partial(_solve_with_extra_inv_diag, maxiter=2),
        a,
        b,
        c,
        d,
        backend="aot_eager",
        check_jacrev=False,
    )


def test_ill_conditioned_diagonal_with_jacobi() -> None:
    """Jacobi preconditioning solves `diag(1..1e-7)` with `atol=0.0`."""
    _, b, c, d = _scaled_dct_problem(16, 1.0)
    a_diag = torch.diag(torch.logspace(0, -7, 16, **_dd()))
    res = constrained_solve(
        matvec, b, c, d, a_diag, preconditioner=jacobi, rtol=1e-12, atol=0.0
    )
    assert res.status.item() == STATUS_CONVERGED
    assert_close(res.solution, reference(a_diag, b, c, d)[0], 1e-7)


def test_zero_tiny_rhs_and_zero_constraint_status() -> None:
    """Zero RHS returns zeros; `1e-20` RHS meets `rtol` with `atol=0`;
    all-zero `C` accepts `d = 0` and flags `d != 0` as breakdown."""
    a, c = spd(6), torch.ones(1, 6, **_dd())
    b_zero, d_zero = torch.zeros(6, **_dd()), torch.zeros(1, **_dd())

    res_zero = constrained_solve(
        matvec, b_zero, c, d_zero, a, rtol=1e-12, atol=0.0
    )
    assert res_zero.status.item() == STATUS_CONVERGED
    assert torch.equal(res_zero.solution, b_zero)

    b_tiny, d_tiny = 1e-20 * _randn(6, seed=7), 1e-20 * _randn(1, seed=8)
    res_tiny = constrained_solve(
        matvec, b_tiny, c, d_tiny, a, rtol=1e-12, atol=0.0
    )
    assert res_tiny.status.item() == STATUS_CONVERGED
    torch.testing.assert_close(
        res_tiny.solution,
        reference(a, b_tiny, c, d_tiny)[0],
        rtol=1e-10,
        atol=0.0,
    )

    c_zero = torch.zeros(1, 6, **_dd())
    assert (
        constrained_solve(
            matvec, b_zero, c_zero, d_zero, a, rtol=1e-12, atol=0.0
        ).status.item()
        == STATUS_CONVERGED
    )
    assert (
        constrained_solve(
            matvec, b_zero, c_zero, torch.ones(1, **_dd()), a, rtol=1e-12
        ).status.item()
        == STATUS_BREAKDOWN
    )


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize(
    "dtype, factor",
    [(torch.float, 1e-30), (torch.float, 1e30), (torch.double, 1e-300)],
)
def test_size_of_rhs(m: int, dtype: torch.dtype, factor: float) -> None:
    """
    The squares of a tiny (huge) right-hand side vanish (overflow). Its system
    still converges, also that of a derivative.
    """
    n = 6
    a = spd(n).to(dtype)
    b, d = _randn(n, seed=1).to(dtype), _randn(m, seed=3).to(dtype)
    c = _randn(m, n, seed=2).to(dtype)

    def solve(rhs: Tensor, value: Tensor) -> ConstrainedSolveResult:
        return constrained_solve(
            matvec,
            rhs,
            c,
            value,
            a,
            preconditioner=jacobi,
            residual_scale=diag_scale,
            rtol=1e-12,
            atol=0.0,
        )

    def solution(rhs: Tensor) -> Tensor:
        return solve(rhs, d).solution

    result, expected = solve(factor * b, factor * d), solve(b, d)
    assert result.status.item() == STATUS_CONVERGED
    assert result.iterations == expected.iterations > 0

    tol = 1e-6 if dtype == torch.float else 1e-14
    assert_close(result.solution / factor, expected.solution, tol)
    assert_close(result.multiplier / factor, expected.multiplier, 10 * tol)

    tangent = jvp(solution, (b,), (factor * b,))[1]
    assert_close(tangent / factor, jvp(solution, (b,), (b,))[1], tol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_start_without_residual(dtype: torch.dtype) -> None:
    """
    The graph Laplacian of two rings maps the start to exactly zero if only the
    sum of each ring is given. The start is the solution then, also that of a
    derivative.
    """
    eye = torch.eye(4, dtype=dtype, device=DEVICE)
    ring, row = 2.0 * eye - eye.roll(1, 0) - eye.roll(-1, 0), eye.new_ones(1, 4)
    a, c = torch.block_diag(ring, ring), torch.block_diag(row, row)
    b = eye.new_tensor([1.0, -1.0, 0.5, -0.5, 2.0, -1.0, -1.0, 0.0])
    d = eye.new_tensor([1.0, 2.0])

    def solve(rhs: Tensor, value: Tensor) -> ConstrainedSolveResult:
        return constrained_solve(matvec, rhs, c, value, a, atol=0.0)

    def solution(value: Tensor) -> Tensor:
        return solve(b, value).solution

    result = solve(torch.zeros_like(b), d)
    assert result.status.item() == STATUS_CONVERGED
    assert_close(result.solution, 0.25 * d @ c, 1e-6)
    assert_close(jacfwd(solution)(d), 0.25 * c.mT, 1e-6)


def test_projected_cg_single_preconditioner_call_per_step() -> None:
    """Reuse `z = M r` across multiplier update and projection (1 call/step)."""
    n = 10
    a, b = spd(n), _randn(n, seed=1)
    c, d = torch.ones(1, n, **_dd()), _randn(1, seed=3)
    calls = 0

    def counting_jacobi(r: Tensor, mat: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        return jacobi(r, mat)

    res = constrained_solve(
        matvec, b, c, d, a, preconditioner=counting_jacobi, rtol=1e-12
    )
    assert res.status.item() == STATUS_CONVERGED

    # Setup: 1 call for M c + 1 call for initial r; then at most 1 call per
    # loop trip (iterations + final true-residual check).
    assert calls <= int(res.iterations.item()) + 3


def test_constrained_derivative_tolerances() -> None:
    """`derivative_maxiter` applies to reverse and forward derivative solves."""
    a, b, c, d = _inputs()

    def fn(rhs: Tensor) -> Tensor:
        res = constrained_solve(
            matvec, rhs, c, d, a, rtol=1e-12, derivative_maxiter=0
        )
        assert res.status.item() == STATUS_CONVERGED
        return res.solution.sum()

    assert torch.isnan(jacrev(fn)(b)).all()
    assert torch.isnan(jacfwd(fn)(b)).all()


@pytest.mark.parametrize(
    "scale_op", [None, diag_scale], ids=["no-scale", "diag-scale"]
)
def test_block_targets_converge_without_dimensional_mixing(
    scale_op: Callable[[Tensor, Tensor], Tensor] | None,
) -> None:
    """With ``||A|| << ||C||``, stationarity converges to its own block target."""
    a, b, c, d = _scaled_dct_problem(32, 1e-4)
    ref_x, _ = reference(a, b, c, d)
    res = constrained_solve(
        matvec,
        b,
        c,
        d,
        a,
        preconditioner=jacobi,
        residual_scale=scale_op,
        rtol=1e-12,
        atol=0.0,
    )
    assert res.status.item() == STATUS_CONVERGED and res.residual <= res.target

    ax, ctmu = matvec(res.solution, a), c.squeeze(0) * res.multiplier
    ax_scale = (
        ax.norm()
        if scale_op is None
        else torch.maximum(ax.norm(), scale_op(res.solution.abs(), a).norm())
    )
    eps = torch.finfo(b.dtype).eps
    stat_target = 1e-12 * b.norm() + 10.0 * eps * (ax_scale + ctmu.norm())
    assert (ax + ctmu - b).norm() <= stat_target
    assert_close(res.solution, ref_x, 1e-7)


def test_block_targets_do_not_mask_unconverged_stationarity() -> None:
    """Unconverged stationarity reports `STATUS_NOT_CONVERGED` even when
    combined `hypot` residual is below combined target."""
    a = torch.diag(torch.tensor([1.0, 2.0, 3.0], **_dd())) * 1e-10
    b, c, d = (
        torch.zeros(3, **_dd()),
        torch.ones(1, 3, **_dd()),
        torch.ones(1, **_dd()),
    )
    early = constrained_solve(
        matvec, b, c, d, a, rtol=1e-6, atol=0.0, maxiter=1
    )
    assert (
        early.status.item() == STATUS_NOT_CONVERGED
        and early.residual <= early.target
    )


def test_residual_scale_prevents_cancellation_stagnation() -> None:
    """On a cancelling system, `residual_scale` converges where unscaled CG stagnates."""
    a, b, c, d = _scaled_dct_problem(32, 1e4)
    res = constrained_solve(
        matvec,
        b,
        c,
        d,
        a,
        preconditioner=jacobi,
        residual_scale=diag_scale,
        rtol=1e-12,
        atol=0.0,
    )
    assert res.status.item() == STATUS_CONVERGED and res.residual <= res.target
    assert_close(res.solution, reference(a, b, c, d)[0], 1e-7)

    no_scale = constrained_solve(
        matvec, b, c, d, a, preconditioner=jacobi, rtol=1e-12, atol=0.0
    )
    assert no_scale.status.item() == STATUS_STAGNATED


def test_residual_scale_derivatives_and_vmap() -> None:
    """`residual_scale` propagates into reverse-mode derivatives and `vmap`."""
    a, b, c, d = _scaled_dct_problem(32, 1e4)
    kw: dict[str, Any] = dict(
        preconditioner=jacobi, residual_scale=diag_scale, rtol=1e-12, atol=0.0
    )

    def loss_rs(rhs: Tensor, val: Tensor) -> Tensor:
        return (
            constrained_solve(matvec, rhs, c, val, a, **kw)
            .solution.square()
            .sum()
        )

    def loss_ref(rhs: Tensor, val: Tensor) -> Tensor:
        return reference(a, rhs, c, val)[0].square().sum()

    for got, ref in zip(
        jacrev(loss_rs, argnums=(0, 1))(b, d),
        jacrev(loss_ref, argnums=(0, 1))(b, d),
    ):
        assert_close(got, ref, 1e-7)

    def solve_vmapped(mat: Tensor, rhs: Tensor, val: Tensor) -> Tensor:
        return require_convergence(
            constrained_solve(matvec, rhs, c, val, mat, **kw)
        )

    got_vmap = vmap(solve_vmapped)(
        torch.stack((a, 0.5 * a)), torch.stack((b, -b)), torch.stack((d, -d))
    )
    ref_vmap = torch.stack(
        (reference(a, b, c, d)[0], reference(0.5 * a, -b, c, -d)[0])
    )
    assert_close(got_vmap, ref_vmap, 1e-7)


def test_nonfinite_infinite_rhs_constrained() -> None:
    """Infinite rhs or constraint values report `STATUS_NONFINITE`."""
    dd = _dd()
    a, c = torch.eye(3, **dd), torch.ones(1, 3, **dd)
    for b_val, d_val in (
        (torch.tensor([math.inf, 0.0, 1.0], **dd), torch.zeros(1, **dd)),
        (torch.zeros(3, **dd), torch.tensor([math.inf], **dd)),
    ):
        res = constrained_solve(matvec, b_val, c, d_val, a)
        assert (
            res.status.item() == STATUS_NONFINITE and not res.converged.item()
        )

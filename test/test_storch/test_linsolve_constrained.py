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

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc._version import __tversion__
from tad_mctc.exceptions import DtypeError
from tad_mctc.storch.linsolve import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    STATUS_NOT_CONVERGED,
    STATUS_STAGNATED,
    ConstrainedSolveResult,
    constrained_solve,
    dense_solve,
    require_convergence,
)
from tad_mctc.storch.linsolve.krylov import projected_cg
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph


def matvec(x: Tensor, a: Tensor) -> Tensor:
    return torch.einsum("...ij,...j->...i", a, x)


def jacobi(r: Tensor, a: Tensor) -> Tensor:
    return r / a.diagonal(dim1=-2, dim2=-1)


def diag_scale(x: Tensor, a: Tensor) -> Tensor:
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
    """Scaled DCT-II SPD problem ``(A, b, C, d)`` with sum constraint."""
    idx = torch.arange(n, **_dd())
    a = _dct_spd(n, scale, condition)
    b = torch.sin(idx + 0.5)
    c = torch.ones(1, n, **_dd())
    d = b.new_tensor([2.0])
    return a, b, c, d


def _randn(*shape: int, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        *shape, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)


def spd(n: int, batch: tuple[int, ...] = (), seed: int = 0) -> Tensor:
    s = _randn(*batch, n, n, seed=seed)
    return s @ s.mT + n * torch.eye(n, dtype=torch.double, device=DEVICE)


def kkt_matrix(a: Tensor, c: Tensor) -> Tensor:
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
    """Dense KKT solve: solution and multipliers."""
    n = b.shape[-1]
    k = kkt_matrix(a, c)
    batch = k.shape[:-2]
    rhs = torch.cat((b.expand(*batch, n), d.expand(*batch, d.shape[-1])), -1)
    v = dense_solve(k, rhs, "lu")
    return v[..., :n], v[..., n:]


def solve(a: Tensor, b: Tensor, c: Tensor, d: Tensor, **kwargs) -> Tensor:
    return constrained_solve(matvec, b, c, d, a, **kwargs).solution


def assert_close(x: Tensor, y: Tensor, tol: float = 1e-8) -> None:
    assert x.shape == y.shape
    torch.testing.assert_close(x, y, atol=tol, rtol=tol)


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("batch", [(), (3,)], ids=["single", "batch"])
def test_solution(m: int, batch: tuple[int, ...]) -> None:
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
    """Negative curvature on the null space, a rank-deficient C."""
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


def _dd() -> dict:
    return {"dtype": torch.double, "device": DEVICE}


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "refined"])
def test_constraint_residual(fast: bool) -> None:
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

    def fast_matvec(x: Tensor, a: Tensor) -> Tensor:
        return matvec(x.float(), a.float()).double()

    result = constrained_solve(
        matvec, b, c, d, a, rtol=1e-6, fast_matvec=fast_matvec if fast else None
    )
    assert result.converged.all()
    violation = (c @ result.solution.unsqueeze(-1)).squeeze(-1) - d
    assert_close(result.constraint_residual, violation.norm(dim=-1), 1e-15)

    # rounding: far below the tolerance of the bordered system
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
    """With the constraint part, the rows of C need no products with A."""
    a, b = spd(10), _randn(10, seed=1)
    c, d = _randn(3, 10, seed=2), _randn(3, seed=3)

    calls = []

    def bordered(v: Tensor, a: Tensor, c: Tensor) -> Tensor:
        calls.append(1)
        return constraint(v, a, c) + torch.cat(
            (matvec(v[..., :10], a), torch.zeros_like(d))
        )

    def constraint(v: Tensor, a: Tensor, c: Tensor) -> Tensor:
        x, mu = v[..., :10], v[..., 10:]
        return torch.cat((c.mT @ mu, c @ x))

    rhs = torch.cat((b, d))
    out = projected_cg(bordered, rhs, a, c, constraints=3)
    without = len(calls)
    calls.clear()
    ref = projected_cg(
        bordered, rhs, a, c, constraints=3, constraint=constraint
    )
    assert len(calls) == without - 3
    assert_close(out.solution, ref.solution, 1e-10)
    assert_close(ref.solution[:10], reference(a, b, c, d)[0])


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
    n = 6
    a, b = spd(n, (3,)), _randn(3, n, seed=1)
    c, d = _randn(3, 1, n, seed=2), _randn(3, 1, seed=3)

    early = constrained_solve(matvec, b, c, d, a, early_exit=True)
    full = constrained_solve(matvec, b, c, d, a, early_exit=False, maxiter=40)
    for x, y in zip(early, full):
        assert (x == y).all()


def test_require_convergence() -> None:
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


def _solver(a: Tensor, b: Tensor, c: Tensor, d: Tensor):
    result = constrained_solve(matvec, b, c, d, a, rtol=1e-13)
    return result.solution, result.multiplier


TRANSFORMS = {
    "jacrev": jacrev,
    "jacfwd": jacfwd,
    "jacrev-jacrev": lambda f, argnums: jacrev(jacrev(f, argnums), argnums),
    "jacfwd-jacrev": lambda f, argnums: jacfwd(jacrev(f, argnums), argnums),
    "jacrev-jacfwd": lambda f, argnums: jacrev(jacfwd(f, argnums), argnums),
    "jacfwd-jacfwd": lambda f, argnums: jacfwd(jacfwd(f, argnums), argnums),
}


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("argnum", [0, 1, 2, 3], ids=["A", "b", "C", "d"])
def test_derivatives(transform: str, argnum: int) -> None:
    inputs = _inputs()
    t = TRANSFORMS[transform]
    out = t(loss(_solver), argnum)(*inputs)
    ref = t(loss(reference), argnum)(*inputs)
    assert_close(out, ref, 1e-7)


def test_vmap_of_gradient() -> None:
    """`vmap` over a batch of the gradients with respect to C and d."""
    a = spd(N, (3,))
    b, c, d = (
        _randn(3, N, seed=1),
        _randn(3, M, N, seed=2),
        _randn(3, M, seed=3),
    )
    grad = jacrev(loss(_solver), argnums=(2, 3))
    ref = jacrev(loss(reference), argnums=(2, 3))

    out = vmap(grad)(a, b, c, d)
    expected = vmap(ref)(a, b, c, d)
    for x, y in zip(out, expected):
        assert_close(x, y, 1e-7)


def test_preconditioned_derivatives() -> None:
    """The derivative solves use the preconditioner as well."""
    inputs = _inputs()

    def solver(a, b, c, d):
        result = constrained_solve(
            matvec, b, c, d, a, preconditioner=jacobi, rtol=1e-13
        )
        return result.solution, result.multiplier

    out = jacfwd(jacrev(loss(solver)))(*inputs)
    ref = jacfwd(jacrev(loss(reference)))(*inputs)
    assert_close(out, ref, 1e-7)


########################################################################
# arguments


def test_invalid_shapes() -> None:
    a, b, c, d = _inputs()
    with pytest.raises(ValueError, match="constraint matrix"):
        constrained_solve(matvec, b, c[..., :-1], d, a)
    with pytest.raises(ValueError, match="constraint matrix"):
        constrained_solve(matvec, b, c[0], d, a)
    with pytest.raises(ValueError, match="constraint values"):
        constrained_solve(matvec, b, c, d[:1], a)
    with pytest.raises(ValueError, match="initial guess"):
        constrained_solve(matvec, b, c, d, a, x0=b[:-1])
    with pytest.raises(DtypeError):
        constrained_solve(matvec, b, c.to(torch.int64), d, a)


def test_projected_cg_arguments() -> None:
    """Reject invalid `vdims`, constraint count, and unbordered setup."""
    a, b, c, d = _inputs()
    rhs = torch.cat((b, d))
    bordered = lambda v, a: v  # noqa: E731
    with pytest.raises(ValueError, match="vdims=1"):
        projected_cg(bordered, rhs.unsqueeze(0), a, constraints=1, vdims=2)

    with pytest.raises(ValueError, match="number of constraints"):
        projected_cg(bordered, rhs, a, constraints=0)

    with pytest.raises(ValueError, match="number of constraints"):
        projected_cg(bordered, rhs, a, constraints=rhs.shape[-1])

    with pytest.raises(ValueError, match="requires `constraint`"):
        projected_cg(bordered, rhs, a, constraints=1, unbordered=True)


########################################################################
# Compilation, scaling, and preconditioner reuse


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("m", [1, 2])
def test_compile_constrained_solve(m: int) -> None:
    """`constrained_solve` compiles cleanly for fwd, backward, and jacrev."""
    n = 4
    a = spd(n)
    b = _randn(n, seed=1)
    c = _randn(m, n, seed=2)
    d = _randn(m, seed=3)

    def fn(mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor) -> Tensor:
        res = constrained_solve(matvec, rhs, con, val, mat, maxiter=6)
        return (res.solution**2).sum()

    assert_close(compile_fullgraph(fn)(a, b, c, d), fn(a, b, c, d))

    args_cmp = tuple(t.clone().requires_grad_(True) for t in (a, b, c, d))
    compile_fullgraph(fn)(*args_cmp).backward()
    args_ref = tuple(t.clone().requires_grad_(True) for t in (a, b, c, d))
    fn(*args_ref).backward()
    for t_cmp, t_ref in zip(args_cmp, args_ref):
        assert t_cmp.grad is not None and t_ref.grad is not None
        assert_close(t_cmp.grad, t_ref.grad)

    if __tversion__ >= (2, 11, 0):
        grad_fn = jacrev(fn, argnums=(0, 1, 2, 3))
        got = compile_fullgraph(grad_fn)(a, b, c, d)
        ref = grad_fn(a, b, c, d)
        for g_cmp, g_ref in zip(got, ref):
            assert_close(g_cmp, g_ref)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_and_vmap_extra_preconditioner_param() -> None:
    """
    Passing a detached inverse diagonal as an extra param works under vmap
    and `compile_fullgraph`.
    """
    n = 4
    a = spd(n, (2,))
    b = _randn(2, n, seed=1)
    c = torch.ones(2, 1, n, **_dd())
    d = _randn(2, 1, seed=3)

    def mv_extra(x: Tensor, mat: Tensor, inv_diag: Tensor) -> Tensor:
        del inv_diag
        return matvec(x, mat)

    def prec_extra(r: Tensor, mat: Tensor, inv_diag: Tensor) -> Tensor:
        del mat
        return r * inv_diag

    def solve_one(mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor) -> Tensor:
        inv_diag = 1.0 / mat.diagonal(dim1=-2, dim2=-1).detach()
        res = constrained_solve(
            mv_extra,
            rhs,
            con,
            val,
            mat,
            inv_diag,
            preconditioner=prec_extra,
            maxiter=6,
        )
        return (res.solution**2).sum()

    def ref_one(mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor) -> Tensor:
        return (reference(mat, rhs, con, val)[0] ** 2).sum()

    got_vmap = vmap(jacrev(solve_one, argnums=(0, 1)))(a, b, c, d)
    ref_vmap = vmap(jacrev(ref_one, argnums=(0, 1)))(a, b, c, d)
    for x, y in zip(got_vmap, ref_vmap):
        assert_close(x, y, 1e-7)

    assert_close(
        compile_fullgraph(solve_one)(a[0], b[0], c[0], d[0]),
        ref_one(a[0], b[0], c[0], d[0]),
    )


def test_scaled_spd_and_extreme_rhs() -> None:
    """Scaled KKT (`||A||=1e6`), `diag(1..1e-7)`, zero, and tiny RHS work."""
    n = 16
    a_scaled, b, c, d = _scaled_dct_problem(n, 1e4)

    res_scaled = constrained_solve(
        matvec,
        b,
        c,
        d,
        a_scaled,
        preconditioner=jacobi,
        residual_scale=diag_scale,
        rtol=1e-12,
        atol=0.0,
    )
    assert res_scaled.status.item() == STATUS_CONVERGED
    assert_close(res_scaled.solution, reference(a_scaled, b, c, d)[0], 1e-7)

    # Ill-conditioned diagonal diag(1..1e-7) with Jacobi preconditioner.
    a_diag = torch.diag(torch.logspace(0, -7, n, **_dd()))
    res_diag = constrained_solve(
        matvec, b, c, d, a_diag, preconditioner=jacobi, rtol=1e-12, atol=0.0
    )
    assert res_diag.status.item() == STATUS_CONVERGED
    assert_close(res_diag.solution, reference(a_diag, b, c, d)[0], 1e-7)

    # Zero RHS and tiny 1e-20 RHS (scale invariance with atol=0.0).
    a_unit = spd(6)
    c_small = torch.ones(1, 6, **_dd())
    b_zero = torch.zeros(6, **_dd())
    d_zero = torch.zeros(1, **_dd())
    res_zero = constrained_solve(
        matvec, b_zero, c_small, d_zero, a_unit, rtol=1e-12, atol=0.0
    )
    assert res_zero.status.item() == STATUS_CONVERGED
    assert torch.equal(res_zero.solution, b_zero)

    b_tiny = 1e-20 * _randn(6, seed=7)
    d_tiny = 1e-20 * _randn(1, seed=8)
    res_tiny = constrained_solve(
        matvec, b_tiny, c_small, d_tiny, a_unit, rtol=1e-12, atol=0.0
    )
    assert res_tiny.status.item() == STATUS_CONVERGED
    ref_tiny = reference(a_unit, b_tiny, c_small, d_tiny)[0]
    torch.testing.assert_close(
        res_tiny.solution, ref_tiny, rtol=1e-10, atol=0.0
    )

    # Singular all-zero constraint accepts zero RHS and rejects d != 0.
    c_zero = torch.zeros(1, 6, **_dd())
    res_c0 = constrained_solve(
        matvec, b_zero, c_zero, d_zero, a_unit, rtol=1e-12, atol=0.0
    )
    assert res_c0.status.item() == STATUS_CONVERGED
    res_c0_bad = constrained_solve(
        matvec, b_zero, c_zero, torch.ones(1, **_dd()), a_unit, rtol=1e-12
    )
    assert res_c0_bad.status.item() == STATUS_BREAKDOWN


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

    # Setup: 1 call for M c + 1 call for initial r; then 1 call per loop trip
    # (iterations + 1 final true-residual check).
    assert calls <= int(res.iterations.item()) + 3


def test_constrained_derivative_tolerances() -> None:
    """`derivative_rtol` and `derivative_maxiter` reach derivative solves."""
    a, b, c, d = _inputs()

    def fn(rhs: Tensor) -> Tensor:
        res = constrained_solve(
            matvec, rhs, c, d, a, rtol=1e-12, derivative_maxiter=0
        )
        assert res.status.item() == STATUS_CONVERGED
        return res.solution.sum()

    assert torch.isnan(jacrev(fn)(b)).all()


@pytest.mark.parametrize("n", [32, 64])
def test_block_targets_no_dimensional_mixing(n: int) -> None:
    """When `||A|| << ||C||`, constraint units do not inflate stationarity."""
    a, b, c, d = _scaled_dct_problem(n, 1e-4)
    ref_x, _ = reference(a, b, c, d)
    eps = torch.finfo(b.dtype).eps

    for scale_op in (None, diag_scale):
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
        assert res.status.item() == STATUS_CONVERGED
        assert res.residual <= res.target
        ax = matvec(res.solution, a)
        ctmu = c.squeeze(0) * res.multiplier
        r1 = (ax + ctmu - b).norm()
        ax_scale = (
            ax.norm()
            if scale_op is None
            else torch.maximum(
                ax.norm(), scale_op(res.solution.abs(), a).norm()
            )
        )
        stat_target = 1e-12 * b.norm() + 10.0 * eps * (ax_scale + ctmu.norm())
        assert r1 <= stat_target
        assert_close(res.solution, ref_x, 1e-7)

    # An unconverged stationarity block is not masked by a larger constraint
    # target even when `hypot(r1, r2) <= hypot(stat_target, cons_target)`.
    if n == 32:
        early = constrained_solve(
            matvec,
            b,
            c,
            d,
            a,
            preconditioner=jacobi,
            rtol=1e-12,
            atol=0.0,
            maxiter=25,
        )
        assert early.status.item() == STATUS_NOT_CONVERGED
        assert early.residual <= early.target


@pytest.mark.parametrize("n", [32, 64])
def test_residual_scale_cancellation(n: int) -> None:
    """`residual_scale` handles `||A x|| << |||A| |x|||` cancellation."""
    a, b, c, d = _scaled_dct_problem(n, 1e4)
    ref_x, _ = reference(a, b, c, d)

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
    assert res.status.item() == STATUS_CONVERGED
    assert res.residual <= res.target
    assert_close(res.solution, ref_x, 1e-7)

    if n == 32:
        # Without `residual_scale`, float64 cancellation exceeds `10*eps*||Ax||`
        # and projected CG stops cleanly as stagnated.
        no_scale = constrained_solve(
            matvec, b, c, d, a, preconditioner=jacobi, rtol=1e-12, atol=0.0
        )
        assert no_scale.status.item() == STATUS_STAGNATED

        # `residual_scale` also propagates through derivative solves and vmap.
        def loss_rs(rhs: Tensor, val: Tensor) -> Tensor:
            out = constrained_solve(
                matvec,
                rhs,
                c,
                val,
                a,
                preconditioner=jacobi,
                residual_scale=diag_scale,
                rtol=1e-12,
                atol=0.0,
            )
            return out.solution.square().sum()

        def loss_ref(rhs: Tensor, val: Tensor) -> Tensor:
            return reference(a, rhs, c, val)[0].square().sum()

        got_b = jacrev(loss_rs, argnums=0)(b, d)
        got_d = jacrev(loss_rs, argnums=1)(b, d)
        ref_b = jacrev(loss_ref, argnums=0)(b, d)
        ref_d = jacrev(loss_ref, argnums=1)(b, d)
        assert_close(got_b, ref_b, 1e-7)
        assert_close(got_d, ref_d, 1e-7)

        a_batch = torch.stack((a, 0.5 * a))
        b_batch = torch.stack((b, -b))
        d_batch = torch.stack((d, -d))

        def mv_extra(
            x: Tensor, mat: Tensor, safe_diag: Tensor, inv_diag: Tensor
        ) -> Tensor:
            del safe_diag, inv_diag
            return matvec(x, mat)

        def prec_extra(
            r: Tensor, mat: Tensor, safe_diag: Tensor, inv_diag: Tensor
        ) -> Tensor:
            del mat, safe_diag
            return r * inv_diag

        def scale_extra(
            x: Tensor, mat: Tensor, safe_diag: Tensor, inv_diag: Tensor
        ) -> Tensor:
            del mat, inv_diag
            return safe_diag * x

        def solve_vmapped(mat: Tensor, rhs: Tensor, val: Tensor) -> Tensor:
            safe_diag = mat.diagonal(dim1=-2, dim2=-1).detach().abs()
            inv_diag = safe_diag.reciprocal()
            out = constrained_solve(
                mv_extra,
                rhs,
                c,
                val,
                mat,
                safe_diag,
                inv_diag,
                preconditioner=prec_extra,
                residual_scale=scale_extra,
                rtol=1e-12,
                atol=0.0,
            )
            return require_convergence(out)

        got_vmap = vmap(solve_vmapped)(a_batch, b_batch, d_batch)
        ref_vmap = torch.stack(
            (reference(a, b, c, d)[0], reference(0.5 * a, -b, c, -d)[0])
        )
        assert_close(got_vmap, ref_vmap, 1e-7)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_residual_scale() -> None:
    """`constrained_solve` with `residual_scale` compiles with fullgraph."""
    n = 32
    a, b, c, d = _scaled_dct_problem(n, 1e4)
    ref_x, _ = reference(a, b, c, d)
    x0 = ref_x + 1e-14 * torch.cos(torch.arange(n, **_dd()))

    def solve_fn(
        mat: Tensor, rhs: Tensor, con: Tensor, val: Tensor, guess: Tensor
    ) -> tuple[Tensor, Tensor]:
        res = constrained_solve(
            matvec,
            rhs,
            con,
            val,
            mat,
            preconditioner=jacobi,
            residual_scale=diag_scale,
            x0=guess,
            rtol=1e-12,
            atol=0.0,
            maxiter=6,
        )
        return res.solution, res.status

    sol, status = compile_fullgraph(solve_fn)(a, b, c, d, x0)
    assert status.item() == STATUS_CONVERGED
    assert_close(sol, ref_x, 1e-7)


def test_refinement_fallback() -> None:
    """
    When `fast_matvec` breaks down or stagnates, `fallback=True` recovers
    the exact constrained solution using the unbordered exact operator.
    """
    n = 8
    a, b = spd(n), _randn(n, seed=4)
    c, d = _randn(2, n, seed=5), _randn(2, seed=6)
    ref_x, ref_mu = reference(a, b, c, d)

    def bad_fast(x: Tensor, mat: Tensor) -> Tensor:
        return -matvec(x, mat)

    res = constrained_solve(
        matvec,
        b,
        c,
        d,
        a,
        fast_matvec=bad_fast,
        refinements=1,
        fallback=True,
    )
    assert res.status.item() == STATUS_CONVERGED
    assert res.refinement_status is not None
    assert res.refinement_status.item() == STATUS_BREAKDOWN
    assert res.fallback_iterations is not None
    assert res.fallback_iterations.item() > 0
    assert_close(res.solution, ref_x)
    assert_close(res.multiplier, ref_mu)

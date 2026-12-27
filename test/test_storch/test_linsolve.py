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
Test the iterative linear solvers (forward solution and diagnostics).

Every solution is compared with a dense direct solve, and every status with
the true residual. Derivatives are tested in `test_linsolve_implicit.py`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch.func import vmap

from tad_mctc.exceptions import ConvergenceError, DeviceError, DtypeError
from tad_mctc.storch import linsolve
from tad_mctc.storch.linsolve import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    STATUS_NONFINITE,
    STATUS_NOT_CONVERGED,
    STATUS_STAGNATED,
    LinearSolveResult,
    cg,
    gmres,
    require_convergence,
)
from tad_mctc.storch.linsolve._common import finalize, unit_scale
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE

SOLVERS = {"cg": cg, "gmres": gmres}

Solver = Callable[..., LinearSolveResult]


def matvec(x: Tensor, a: Tensor) -> Tensor:
    return torch.einsum("...ij,...j->...i", a, x)


def jacobi(r: Tensor, a: Tensor) -> Tensor:
    return r / a.diagonal(dim1=-2, dim2=-1)


def spd(n: int, dd: DD, batch: tuple[int, ...] = (), seed: int = 0) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randn(
        *batch, n, n, generator=gen, dtype=torch.double, device="cpu"
    )
    a = s @ s.mT + n * torch.eye(n, dtype=torch.double, device="cpu")
    return a.to(**dd)


def general(
    n: int, dd: DD, batch: tuple[int, ...] = (), seed: int = 0
) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randn(
        *batch, n, n, generator=gen, dtype=torch.double, device="cpu"
    )
    return (
        s + 2 * n**0.5 * torch.eye(n, dtype=torch.double, device="cpu")
    ).to(**dd)


def rhs(shape: tuple[int, ...], dd: DD, seed: int = 1) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        *shape, generator=gen, dtype=torch.double, device="cpu"
    ).to(**dd)


def matrix(name: str, n: int, dd: DD, batch: tuple[int, ...] = ()) -> Tensor:
    return spd(n, dd, batch) if name == "cg" else general(n, dd, batch)


def check_result(result: LinearSolveResult, a: Tensor, b: Tensor) -> None:
    """The reported residual is the true residual of the solution."""
    true = torch.linalg.vector_norm(b - matvec(result.solution, a), dim=-1)
    torch.testing.assert_close(result.residual, true, atol=1e-14, rtol=1e-6)
    converged = result.residual <= result.target
    assert (converged == result.converged).all()


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_single(name: str, dtype: torch.dtype) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    a, b = matrix(name, 8, dd), rhs((8,), dd)

    result = SOLVERS[name](matvec, b, a)
    ref = torch.linalg.solve(a, b)

    tol = 1e-5 if dtype == torch.float else 1e-10
    torch.testing.assert_close(result.solution, ref, atol=tol, rtol=0)
    assert result.converged.item()
    assert result.status.dtype == torch.int64
    assert result.iterations.shape == ()
    assert 0 < result.iterations.item() <= 16
    check_result(result, a, b)


@pytest.mark.parametrize("name", SOLVERS)
def test_batch(name: str) -> None:
    """Independent systems with different iteration counts."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = matrix(name, 10, dd, batch=(2, 3))
    a[0, 1] = torch.eye(10, **dd) * 2.0  # converges in one iteration
    b = rhs((2, 3, 10), dd)

    result = SOLVERS[name](matvec, b, a)
    ref = torch.linalg.solve(a, b)

    torch.testing.assert_close(result.solution, ref, atol=1e-10, rtol=0)
    assert result.status.shape == (2, 3)
    assert result.converged.all()
    assert result.iterations[0, 1] == 1
    assert (result.iterations[0, 1] < result.iterations[1, 1]).all()
    check_result(result, a, b)


@pytest.mark.parametrize("name", SOLVERS)
def test_batch_matches_loop(name: str) -> None:
    """Batched results equal the results of the single systems."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 6, dd, batch=(4,)), rhs((4, 6), dd)

    result = SOLVERS[name](matvec, b, a)
    for i in range(4):
        single = SOLVERS[name](matvec, b[i], a[i])
        torch.testing.assert_close(
            result.solution[i], single.solution, atol=1e-13, rtol=0
        )
        assert single.iterations == result.iterations[i]


@pytest.mark.parametrize("name", SOLVERS)
def test_multiple_rhs(name: str) -> None:
    """Several right-hand sides of one matrix as a batch dimension."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 7, dd), rhs((3, 7), dd)

    result = SOLVERS[name](matvec, b, a)  # `a` broadcasts over the rhs
    ref = torch.linalg.solve(a, b.mT).mT

    torch.testing.assert_close(result.solution, ref, atol=1e-10, rtol=0)
    assert result.status.shape == (3,)


@pytest.mark.parametrize("name", SOLVERS)
def test_vdims(name: str) -> None:
    """A matrix-valued unknown (`vdims=2`), e.g. a Fock-like state."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = matrix(name, 12, dd)
    b = rhs((2, 3, 4), dd)

    def op(x: Tensor, a: Tensor) -> Tensor:
        return matvec(x.flatten(-2), a).unflatten(-1, (3, 4))

    result = SOLVERS[name](op, b, a, vdims=2)
    ref = torch.linalg.solve(a, b.flatten(-2).mT).mT.unflatten(-1, (3, 4))

    torch.testing.assert_close(result.solution, ref, atol=1e-10, rtol=0)
    assert result.status.shape == (2,)
    assert result.converged.all()


@pytest.mark.parametrize("name", SOLVERS)
def test_zero_rhs(name: str) -> None:
    """A zero right-hand side converges without iterating, without NaN."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 5, dd, batch=(2,)), rhs((2, 5), dd)
    b[1] = 0.0

    result = SOLVERS[name](matvec, b, a)

    assert result.converged.all()
    assert result.iterations[1] == 0
    assert (result.solution[1] == 0).all()
    assert torch.isfinite(result.solution).all()


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize(
    "dtype, factor",
    [(torch.float, 1e-30), (torch.float, 1e30), (torch.double, 1e-300)],
)
def test_size_of_rhs(name: str, dtype: torch.dtype, factor: float) -> None:
    """
    The squares of a tiny (huge) right-hand side vanish (overflow). Its system
    still converges, together with systems of another size in the same batch.
    """
    dd: DD = {"device": DEVICE, "dtype": dtype}
    a, b = matrix(name, 8, dd), rhs((8,), dd)

    result = SOLVERS[name](
        matvec, torch.stack((b, factor * b, 0 * b)), a, atol=0.0
    )

    assert result.converged.all()
    assert result.iterations[1] == result.iterations[0] > 0
    assert (result.solution[2] == 0).all()

    tol = 1e-6 if dtype == torch.float else 1e-14
    torch.testing.assert_close(
        result.solution[1] / factor, result.solution[0], atol=tol, rtol=0
    )


def test_unit_scale() -> None:
    """The factor is a finite power of two, also at the limits of the dtype."""
    dd: DD = {"device": DEVICE, "dtype": torch.float}
    sizes = torch.tensor([3e-25, 0.7, 5e25, 0, 1e-45, 3e38], **dd)
    invalid = torch.tensor([math.inf, math.nan], **dd)
    vectors = torch.cat((sizes, invalid)).unsqueeze(-1)

    scale = unit_scale(vectors, torch.zeros_like(vectors), 0.0, 1)

    assert torch.isfinite(scale).all()
    assert (torch.frexp(scale).mantissa == 0.5).all()

    scaled = (vectors * scale)[:3]
    assert ((scaled >= 1) & (scaled < 2)).all()


@pytest.mark.parametrize("name", SOLVERS)
def test_converged_initial_guess(name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 5, dd), rhs((5,), dd)
    x0 = torch.linalg.solve(a, b)

    result = SOLVERS[name](matvec, b, a, x0=x0)

    assert result.converged.item()
    assert result.iterations.item() == 0
    assert (result.solution == x0).all()


@pytest.mark.parametrize("name", SOLVERS)
def test_initial_guess(name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 9, dd), rhs((9,), dd)
    ref = torch.linalg.solve(a, b)

    result = SOLVERS[name](matvec, b, a, x0=ref + 1e-3 * rhs((9,), dd, 5))
    cold = SOLVERS[name](matvec, b, a)

    torch.testing.assert_close(result.solution, ref, atol=1e-10, rtol=0)
    assert result.iterations.item() <= cold.iterations.item()


@pytest.mark.parametrize("name", SOLVERS)
def test_maxiter(name: str) -> None:
    """Hitting the iteration limit is not reported as convergence."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 20, dd), rhs((20,), dd)

    result = SOLVERS[name](matvec, b, a, maxiter=2)
    assert result.status.item() == STATUS_NOT_CONVERGED
    assert result.iterations.item() == 2
    check_result(result, a, b)

    calls = 0

    def counted_matvec(x: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return matvec(x, mat)

    result = SOLVERS[name](counted_matvec, b, a, maxiter=0)
    assert result.status.item() == STATUS_NOT_CONVERGED
    assert (result.solution == 0).all()
    if name == "cg":
        assert calls == 1


@pytest.mark.parametrize("name", SOLVERS)
def test_early_exit(name: str) -> None:
    """The loop exit policy does not change the result."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 6, dd, batch=(3,)), rhs((3, 6), dd)

    early = SOLVERS[name](matvec, b, a, early_exit=True)
    full = SOLVERS[name](matvec, b, a, early_exit=False, maxiter=30)

    for x, y in zip(early, full):
        assert (x == y).all()


@pytest.mark.parametrize("name", SOLVERS)
def test_tolerance(name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 30, dd), rhs((30,), dd)

    loose = SOLVERS[name](matvec, b, a, rtol=1e-3, atol=0.0)
    tight = SOLVERS[name](matvec, b, a, rtol=1e-12, atol=0.0)

    norm = torch.linalg.vector_norm(b)
    torch.testing.assert_close(
        loose.target.item(), 1e-3 * norm.item(), atol=1e-12, rtol=1e-6
    )
    assert loose.residual <= 1e-3 * norm
    assert tight.residual <= 1e-12 * norm
    assert loose.iterations < tight.iterations


def test_tolerance_floor() -> None:
    """The relative tolerance is never below 10 eps of the dtype."""
    dd: DD = {"device": DEVICE, "dtype": torch.float}
    a, b = spd(6, dd), rhs((6,), dd)

    result = cg(matvec, b, a, rtol=1e-14, atol=0.0)

    eps = torch.finfo(torch.float).eps
    norm = torch.linalg.vector_norm(b)
    torch.testing.assert_close(
        result.target.item(), 10 * eps * norm.item(), atol=1e-12, rtol=1e-6
    )
    assert result.converged.item()


def single_precision(
    condition: float, batch: tuple[int, ...] = (), seed: int = 3
) -> tuple[Tensor, Tensor]:
    """SPD system of size 40 in single precision with a given condition."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cpu: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    s = torch.randn(*batch, 40, 40, generator=gen, **cpu)
    q, _ = torch.linalg.qr(s)
    spectrum = torch.logspace(0, math.log10(condition), 40, **cpu)
    a = ((q * spectrum.unsqueeze(-2)) @ q.mT).float()
    b = torch.randn(*batch, 40, generator=gen, **cpu).float()
    return (0.5 * (a + a.mT)).to(DEVICE), b.to(DEVICE)


def test_true_residual_check() -> None:
    """
    In single precision, the recursive residual drifts from the true one.
    A system whose recursive residual meets the target only stops if its
    true residual does, or if that stagnated (the tolerance of 10 eps is
    then below the attainable accuracy); it never stops early as
    "iteration limit reached".
    """
    a, b = single_precision(1e2, batch=(20,))

    result = cg(matvec, b, a, rtol=0.0, atol=0.0, maxiter=400)
    check_result(result, a, b)
    status = result.status.tolist()
    assert set(status) <= {STATUS_CONVERGED, STATUS_STAGNATED}
    assert STATUS_CONVERGED in status

    # Stagnated just above the target, at the attainable accuracy.
    assert (result.residual < 4 * result.target).all()

    # The same without stopping early (as under `vmap`).
    full = cg(matvec, b, a, rtol=0.0, atol=0.0, maxiter=400, early_exit=False)
    assert full.status.tolist() == status
    assert (full.solution == result.solution).all()


def test_stagnation() -> None:
    """An unattainable tolerance stops long before the iteration limit."""
    a, b = single_precision(1e4)

    result = cg(matvec, b, a, rtol=0.0, atol=0.0, maxiter=4000)

    assert result.status.item() == STATUS_STAGNATED
    assert result.iterations.item() < 1000
    check_result(result, a, b)
    with pytest.raises(ConvergenceError, match="attainable accuracy"):
        require_convergence(result)


def test_operator_applications() -> None:
    """
    The check of the true residual replaces its recomputation after the
    loop: no extra product for CG.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix("cg", 20, dd), rhs((20,), dd)
    calls = []

    def counted(x: Tensor, a: Tensor) -> Tensor:
        calls.append(1)
        return matvec(x, a)

    result = cg(counted, b, a)

    assert result.converged.item()

    # Initial residual, iterations, and the true-residual check.
    expected = 1 + (result.iterations.item() + 1)
    assert len(calls) == expected


@pytest.mark.parametrize("name", SOLVERS)
def test_preconditioner(name: str) -> None:
    """Jacobi preconditioning of a badly scaled system."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    scale = torch.logspace(0, 4, 40, **dd)
    a = matrix(name, 40, dd) * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    b = rhs((40,), dd)
    ref = torch.linalg.solve(a, b)

    plain = SOLVERS[name](matvec, b, a, maxiter=400)
    prec = SOLVERS[name](matvec, b, a, preconditioner=jacobi, maxiter=400)

    assert prec.converged.item()
    assert prec.iterations < plain.iterations
    torch.testing.assert_close(prec.solution, ref, atol=0, rtol=1e-6)


def test_cg_indefinite() -> None:
    """CG stops at a direction of negative curvature."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.diag(torch.tensor([1.0, 2.0, -3.0, 4.0], **dd))
    b = torch.ones(4, **dd)

    result = cg(matvec, b, a)

    assert result.status.item() == STATUS_BREAKDOWN
    assert not result.converged.item()
    assert torch.isfinite(result.solution).all()
    check_result(result, a, b)


def test_cg_bordered_eeq_like() -> None:
    """
    The bordered (KKT) matrix of a constrained SPD problem is indefinite.
    CG must not report it converged if it is not.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = spd(6, dd)
    c = torch.ones(6, 1, **dd)
    kkt = torch.cat(
        (torch.cat((a, c), -1), torch.cat((c.mT, torch.zeros(1, 1, **dd)), -1)),
        -2,
    )
    b = rhs((7,), dd)

    result = cg(matvec, b, kkt)

    if result.converged.item():  # pragma: no cover
        ref = torch.linalg.solve(kkt, b)
        torch.testing.assert_close(result.solution, ref, atol=1e-8, rtol=0)
    else:
        assert result.status.item() in (STATUS_BREAKDOWN, STATUS_NOT_CONVERGED)
    check_result(result, kkt, b)


@pytest.mark.parametrize("name", SOLVERS)
def test_empty_vector(name: str) -> None:
    """A system without unknowns is converged, also with a fixed budget."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = torch.zeros((0, 0), **dd), torch.zeros(0, **dd)

    result = SOLVERS[name](matvec, b, a, maxiter=3, early_exit=False)

    assert result.converged.item()
    assert result.solution.shape == b.shape


@pytest.mark.parametrize("name", SOLVERS)
def test_singular(name: str) -> None:
    """An inconsistent singular system never reports convergence."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.diag(torch.tensor([1.0, 2.0, 0.0], **dd))
    b = torch.ones(3, **dd)

    result = SOLVERS[name](matvec, b, a)

    assert not result.converged.item()
    assert result.status.item() in (
        STATUS_BREAKDOWN,
        STATUS_NOT_CONVERGED,
        STATUS_STAGNATED,
    )

    if name == "gmres":
        # never worse than the initial guess
        assert result.residual <= torch.linalg.vector_norm(b)


@pytest.mark.parametrize("name", SOLVERS)
def test_nonfinite(name: str) -> None:
    """NaN in one system is reported, the other system is unaffected."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 4, dd, batch=(2,)), rhs((2, 4), dd)
    a[0, 0, 0] = torch.nan

    result = SOLVERS[name](matvec, b, a)

    assert result.status[0].item() == STATUS_NONFINITE
    assert result.status[1].item() == STATUS_CONVERGED
    ref = torch.linalg.solve(a[1], b[1])
    torch.testing.assert_close(result.solution[1], ref, atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", SOLVERS)
def test_nonfinite_infinite_rhs_and_target(name: str) -> None:
    """Infinite right-hand sides or tolerances report `STATUS_NONFINITE`."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    def identity(x: Tensor) -> Tensor:
        return x

    # Single infinite rhs (`inf <= inf` must not mark convergence).
    for sign in (1.0, -1.0):
        res = SOLVERS[name](identity, torch.tensor([sign * math.inf], **dd))
        assert res.status.item() == STATUS_NONFINITE
        assert not res.converged.item()

    # Batched finite + infinite rhs leaves the finite lane converged.
    a, b = matrix(name, 4, dd, batch=(2,)), rhs((2, 4), dd)
    b[0, 0] = math.inf
    batched = SOLVERS[name](matvec, b, a)
    assert batched.status.tolist() == [STATUS_NONFINITE, STATUS_CONVERGED]
    ref = torch.linalg.solve(a[1], b[1])
    torch.testing.assert_close(batched.solution[1], ref, atol=1e-10, rtol=0)

    # Non-finite target tolerance with finite rhs also reports non-finite.
    inf_tol = SOLVERS[name](identity, torch.tensor([1.0], **dd), atol=math.inf)
    assert inf_tol.status.item() == STATUS_NONFINITE

    # Non-finite initial guess exits immediately without entering the loop.
    inf_x0 = SOLVERS[name](
        identity,
        torch.tensor([1.0, 2.0], **dd),
        x0=torch.tensor([math.inf, 0.0], **dd),
    )
    assert inf_x0.status.item() == STATUS_NONFINITE
    assert inf_x0.iterations.item() == 0


def test_finalize_nonfinite_beats_converged() -> None:
    """`finalize` prioritizes `STATUS_NONFINITE` over `STATUS_CONVERGED`."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    res = finalize(
        solution=torch.zeros(2, **dd),
        residual=torch.tensor([math.inf], **dd),
        target=torch.tensor([math.inf], **dd),
        iterations=torch.zeros(1, dtype=torch.int64, device=DEVICE),
        breakdown=torch.zeros(1, dtype=torch.bool, device=DEVICE),
        vdims=1,
        stagnation=torch.zeros(1, dtype=torch.bool, device=DEVICE),
        converged=torch.ones(1, dtype=torch.bool, device=DEVICE),
        finite=torch.zeros(1, dtype=torch.bool, device=DEVICE),
    )
    assert res.status.item() == STATUS_NONFINITE


@pytest.mark.parametrize("name", SOLVERS)
def test_vmap(name: str) -> None:
    """`vmap` with different convergence speeds and a failed system."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = matrix(name, 5, dd, batch=(3,)), rhs((3, 5), dd)
    a[1] = torch.eye(5, **dd)
    b[2, 0] = torch.nan

    def f(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        result = SOLVERS[name](matvec, b, a)
        return result.solution, result.status, result.iterations

    x, status, iterations = vmap(f)(a, b)
    batched = SOLVERS[name](matvec, b, a)

    torch.testing.assert_close(x[:2], batched.solution[:2], atol=1e-12, rtol=0)
    assert (status == batched.status).all()
    assert (iterations == batched.iterations).all()
    assert status.tolist() == [STATUS_CONVERGED] * 2 + [STATUS_NONFINITE]


def test_result_is_pytree() -> None:
    """The result can be returned from a transform as a whole."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = spd(4, dd, batch=(2,)), rhs((2, 4), dd)

    def run_cg(mat: Tensor, vec: Tensor) -> LinearSolveResult:
        return cg(matvec, vec, mat)

    result = vmap(run_cg)(a, b)
    assert isinstance(result, LinearSolveResult)
    assert result.converged.shape == (2,)


def test_unrolled_gradient() -> None:
    """
    The plain solvers are ordinary PyTorch code: their gradient is the
    gradient of the executed iterations, which converges to the exact one.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = spd(6, dd), rhs((6,), dd).requires_grad_(True)

    (grad,) = torch.autograd.grad(cg(matvec, b, a).solution.sum(), b)
    ref = torch.linalg.solve(a, torch.ones(6, **dd))
    torch.testing.assert_close(grad, ref, atol=1e-8, rtol=0)


########################################################################
# Argument validation


def test_invalid_arguments() -> None:
    """Reject bad `vdims`, `x0`, non-shape-preserving operators, and negative
    `maxiter`."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a, b = spd(3, dd), rhs((3,), dd)

    def scalar_op(x: Tensor, mat: Tensor) -> Tensor:
        return (mat @ x).sum()

    with pytest.raises(ValueError, match="vector dimensions"):
        cg(matvec, b, a, vdims=0)
    with pytest.raises(ValueError, match="vector dimensions"):
        cg(matvec, b, a, vdims=2)
    with pytest.raises(ValueError, match="initial guess"):
        cg(matvec, b, a, x0=torch.zeros(4, **dd))
    with pytest.raises(ValueError, match="preserve the shape"):
        cg(scalar_op, b, a)
    with pytest.raises(ValueError, match="negative"):
        cg(matvec, b, a, maxiter=-1)
    with pytest.raises(ValueError, match="restart"):
        gmres(matvec, b, a, restart=0)


def test_exports() -> None:
    from tad_mctc import storch

    assert storch.cg is linsolve.cg
    assert storch.implicit_solve is linsolve.implicit_solve


def test_require_convergence() -> None:
    """Eager checks raise, empty batches pass, and `vmap` masks failed lanes
    across `vdims` = 0, 1, 2."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    a = torch.stack((torch.eye(3, **dd), torch.zeros(3, 3, **dd)))
    b = torch.ones(2, 3, **dd)

    good = cg(matvec, b[0], a[0])
    assert torch.equal(require_convergence(good), good.solution)

    empty = LinearSolveResult(
        solution=torch.empty((0, 3), **dd),
        residual=torch.empty((0,), **dd),
        target=torch.empty((0,), **dd),
        iterations=torch.empty((0,), dtype=torch.int64, device=DEVICE),
        status=torch.empty((0,), dtype=torch.int64, device=DEVICE),
    )
    assert require_convergence(empty).shape == (0, 3)

    failed = cg(matvec, b, a)
    with pytest.raises(ConvergenceError, match="1 of 2 system"):
        require_convergence(failed, name="Test solve")

    def solve_1d(mat: Tensor, vec: Tensor) -> Tensor:
        return require_convergence(cg(matvec, vec, mat))

    out = torch.vmap(solve_1d)(a, b)
    torch.testing.assert_close(out[0], b[0], atol=1e-12, rtol=1e-6)
    assert torch.isnan(out[1]).all()

    # Broadcast mask across `vdims=0` (scalar) and `vdims=2` (matrix) under vmap.
    statuses = torch.tensor(
        [STATUS_CONVERGED, STATUS_NOT_CONVERGED], device=DEVICE
    )
    zeros = torch.zeros(2, **dd)
    iters = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    for vdims, shape in ((0, (2,)), (2, (2, 2, 3))):
        sol = torch.ones(shape, **dd)

        def mask_lane(
            x_i: Tensor, s_i: Tensor, z_i: Tensor, it_i: Tensor
        ) -> Tensor:
            res = LinearSolveResult(x_i, z_i, z_i, it_i, s_i)
            return require_convergence(res, vdims=vdims)

        masked = torch.vmap(mask_lane)(sol, statuses, zeros, iters)
        assert torch.equal(masked[0], sol[0]) and torch.isnan(masked[1]).all()


def test_require_convergence_worst_system() -> None:
    """Reports the worst system by `residual / target`, treating NaN as worst."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    result = LinearSolveResult(
        solution=torch.zeros(3, 2, **dd),
        residual=torch.tensor([1.0, 5.0, 0.1], **dd),
        target=torch.tensor([2.0, 1.0, 0.01], **dd),
        iterations=torch.zeros(3, dtype=torch.int64, device=DEVICE),
        status=torch.tensor(
            [STATUS_CONVERGED, STATUS_NOT_CONVERGED, STATUS_STAGNATED],
            device=DEVICE,
        ),
    )
    with pytest.raises(ConvergenceError) as error:
        require_convergence(result)
    message = str(error.value)
    assert "2 of 3 system(s)" in message
    assert "iteration limit reached" in message and "stagnation" in message
    assert "residual 1.000e-01, target 1.000e-02" in message

    nan_res = result._replace(residual=torch.tensor([1.0, math.nan, 0.1], **dd))
    with pytest.raises(ConvergenceError, match="residual nan"):
        require_convergence(nan_res)


@pytest.mark.parametrize("name", SOLVERS)
def test_operator_dtype_device_and_integer_params(name: str) -> None:
    """Reject non-real/complex/mixed-precision/other-device inputs; allow int."""
    b = torch.ones(2, dtype=torch.double)
    a_c, a_d = torch.eye(2, dtype=torch.cdouble), torch.eye(
        2, dtype=torch.double
    )

    for dtype in (torch.cdouble, torch.int64):
        with pytest.raises(DtypeError, match="right-hand side"):
            SOLVERS[name](matvec, torch.ones(2, dtype=dtype), a_d)
        with pytest.raises(DtypeError, match="initial guess"):
            SOLVERS[name](matvec, b, a_d, x0=torch.ones(2, dtype=dtype))
    with pytest.raises(DtypeError, match="Parameter 0"):
        SOLVERS[name](lambda x, a: a @ x, b, a_c)
    with pytest.raises(DtypeError, match="operator output"):
        SOLVERS[name](lambda x: a_c @ x.to(a_c.dtype), b)
    with pytest.raises(DtypeError, match="operator output"):
        SOLVERS[name](lambda x: a_d @ x.double(), b.float())
    with pytest.raises(DeviceError, match="operator output"):
        SOLVERS[name](lambda x: x.to("meta"), b)

    res = SOLVERS[name](
        lambda x, k: 2.0**k * x,
        torch.ones(3, dtype=torch.double),
        torch.tensor(1),
    )
    torch.testing.assert_close(
        res.solution.tolist(), [0.5, 0.5, 0.5], atol=1e-12, rtol=1e-6
    )

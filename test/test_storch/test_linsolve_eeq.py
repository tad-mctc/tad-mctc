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
Acceptance test of the constrained solve on a charge equilibration (EEQ) model.

The model has the form of the EEQ: Gaussian charges of radii ``alpha``,
hardnesses ``eta`` and electronegativities ``chi`` (parameters of the
magnitude of the EEQ parameters for H, C, N and O), and a total charge.
The charges are the minimizer of

    E(q) = chi^T q + 1/2 q^T A q   subject to   sum(q) = Q,

with ``A_ii = eta_i + sqrt(2 / pi) / alpha_i`` and the pair terms
``erf(r_ij / sqrt(alpha_i^2 + alpha_j^2)) / r_ij``. The charges, the energy
and their derivatives with respect to the positions and the parameters
(forces, the Hessian, the parameter derivatives of the charges and of the
forces, and a third derivative) are compared with a dense solve of the
bordered system, for plain and Jacobi-preconditioned projected CG.

The model itself (parameters, coordination numbers, periodic systems) is
tested in tad-multicharge.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch.func import jacfwd, jacrev

from tad_mctc.storch.linsolve import constrained_solve, require_convergence
from tad_mctc.typing import DD as DDType
from tad_mctc.typing import Tensor

from ..conftest import DEVICE

DD: DDType = {"device": DEVICE, "dtype": torch.double}

# Radius (bohr), hardness and electronegativity (hartree) of H, C, N, O.
PARAMS = {
    "H": (0.84, 0.47, 1.24),
    "C": (1.39, 0.18, 1.26),
    "N": (1.54, 0.11, 1.32),
    "O": (1.24, 0.17, 1.54),
}
TOTAL = 1.0


def diagonal(alpha: Tensor, eta: Tensor) -> Tensor:
    """Diagonal of the EEQ Coulomb matrix."""
    return eta + math.sqrt(2 / math.pi) / alpha


def coulomb_matrix(pos: Tensor, alpha: Tensor, eta: Tensor) -> Tensor:
    """Dense EEQ Coulomb matrix ``A``."""
    n = pos.shape[0]
    diff = pos.unsqueeze(-2) - pos.unsqueeze(-3)
    eye = torch.eye(n, device=pos.device, dtype=torch.bool)
    r = torch.sqrt(torch.where(eye, 1.0, (diff * diff).sum(-1)))
    gamma = torch.rsqrt(alpha[:, None] ** 2 + alpha[None, :] ** 2)
    off = torch.where(eye, 0.0, torch.erf(r * gamma) / r)
    return off + torch.diag(diagonal(alpha, eta))


def structure(side: tuple[int, int, int]) -> tuple[Tensor, ...]:
    """Atoms on a jittered grid of 2.6 bohr, with H, C, N and O."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    axes = [torch.arange(s, dtype=torch.double, device="cpu") for s in side]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    positions = 2.6 * grid + 0.5 * torch.rand(
        grid.shape, generator=gen, dtype=torch.double, device="cpu"
    )
    n = positions.shape[0]
    symbols = [list(PARAMS)[i % 4] for i in range(n)]
    alpha, eta, chi = (
        torch.tensor(
            [PARAMS[s][k] for s in symbols], dtype=torch.double, device="cpu"
        )
        for k in range(3)
    )
    return tuple(t.to(DEVICE) for t in (positions, alpha, eta, chi))


def matvec(q: Tensor, pos: Tensor, alpha: Tensor, eta: Tensor) -> Tensor:
    """Apply the EEQ Coulomb operator ``A q``."""
    return coulomb_matrix(pos, alpha, eta) @ q


def jacobi_preconditioner(
    r: Tensor, pos: Tensor, alpha: Tensor, eta: Tensor
) -> Tensor:
    """Jacobi preconditioner using the inverse diagonal of ``A``."""
    del pos
    return r / diagonal(alpha, eta).detach()


Charges = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def dense_charges(
    pos: Tensor, alpha: Tensor, eta: Tensor, chi: Tensor
) -> Tensor:
    """The bordered system, solved densely."""
    n = pos.shape[0]
    a = coulomb_matrix(pos, alpha, eta)
    ones = torch.ones(n, 1, **DD)
    kkt = torch.cat(
        (
            torch.cat((a, ones), 1),
            torch.cat((ones.T, torch.zeros(1, 1, **DD)), 1),
        )
    )
    rhs = torch.cat((-chi, torch.tensor([TOTAL], **DD)))
    return torch.linalg.solve(kkt, rhs)[:n]


def iterative_charges(variant: str) -> Charges:
    """Projected CG charge solver (plain or Jacobi-preconditioned)."""
    prec = jacobi_preconditioner if variant == "jacobi" else None

    def charges(pos: Tensor, alpha: Tensor, eta: Tensor, chi: Tensor) -> Tensor:
        n = pos.shape[0]
        result = constrained_solve(
            matvec,
            -chi,
            torch.ones(1, n, **DD),
            torch.tensor([TOTAL], **DD),
            pos,
            alpha,
            eta,
            preconditioner=prec,
            rtol=1e-13,
        )
        return require_convergence(result)

    return charges


VARIANTS = ["cg", "jacobi"]


def _energy_from_charges(
    q: Tensor, pos: Tensor, alpha: Tensor, eta: Tensor, chi: Tensor
) -> Tensor:
    """Electrostatic energy for given charges ``q``."""
    return (chi * q).sum() + 0.5 * (q * matvec(q, pos, alpha, eta)).sum()


def energy(charges: Charges) -> Callable[..., Tensor]:
    """Total EEQ electrostatic energy."""

    def f(pos: Tensor, alpha: Tensor, eta: Tensor, chi: Tensor) -> Tensor:
        q = charges(pos, alpha, eta, chi)
        return _energy_from_charges(q, pos, alpha, eta, chi)

    return f


def assert_close(x: Tensor, y: Tensor, tol: float) -> None:
    """Assert matching shapes and values within ``tol``."""
    assert x.shape == y.shape
    torch.testing.assert_close(x.detach(), y.detach(), atol=tol, rtol=tol)


@pytest.mark.parametrize("variant", VARIANTS)
def test_charges_and_energy(variant: str) -> None:
    """Charges, total charge, and energy match dense KKT solve."""
    inputs = structure((3, 3, 2))
    q = iterative_charges(variant)(*inputs)
    ref = dense_charges(*inputs)
    assert_close(q, ref, 1e-11)
    assert abs(q.sum().item() - TOTAL) < 1e-13
    assert_close(
        _energy_from_charges(q, *inputs),
        _energy_from_charges(ref, *inputs),
        1e-11,
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_forces_and_hessian(variant: str) -> None:
    """First and second coordinate derivatives match dense KKT solve."""
    inputs = structure((2, 2, 2))
    out, ref = energy(iterative_charges(variant)), energy(dense_charges)

    assert_close(jacrev(out)(*inputs), jacrev(ref)(*inputs), 1e-10)
    assert_close(
        jacfwd(jacrev(out))(*inputs), jacfwd(jacrev(ref))(*inputs), 1e-9
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_parameter_derivatives(variant: str) -> None:
    """Verify ``dq/dtheta`` and the parameter derivatives of the forces."""
    inputs = structure((2, 2, 2))
    params = (1, 2, 3)  # alpha, eta, chi

    out = jacrev(iterative_charges(variant), argnums=params)(*inputs)
    ref = jacrev(dense_charges, argnums=params)(*inputs)
    for x, y in zip(out, ref):
        assert_close(x, y, 1e-10)

    # The total charge does not depend on the parameters.
    for x in out:
        assert x.sum(0).abs().max() < 1e-12

    forces_out = jacrev(energy(iterative_charges(variant)))
    forces_ref = jacrev(energy(dense_charges))
    out = jacrev(forces_out, argnums=params)(*inputs)
    ref = jacrev(forces_ref, argnums=params)(*inputs)
    for x, y in zip(out, ref):
        assert_close(x, y, 1e-9)


def test_third_derivative() -> None:
    """Verify the radius derivative of the Hessian (a fit to Hessians)."""
    inputs = structure((2, 2, 1))
    hess_out = jacfwd(jacrev(energy(iterative_charges("jacobi"))))
    hess_ref = jacfwd(jacrev(energy(dense_charges)))

    out = jacrev(hess_out, argnums=1)(*inputs)
    ref = jacrev(hess_ref, argnums=1)(*inputs)
    assert_close(out, ref, 1e-8)

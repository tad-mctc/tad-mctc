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
Test :func:`tad_mctc.neighbor.atm.atm_energy` on a CUDA device: the Triton
kernel (:mod:`tad_mctc.neighbor._triton_atm`) and the fixed-shape PyTorch
passes give the energies of the PyTorch sum, with its derivatives by the
factors, for weights of one (from the fused forward pass) and others (from
a backward walk), and to second order.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
import torch

from tad_mctc.neighbor import _triton_atm
from tad_mctc.neighbor.atm import atm_energy, runs_natively
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.typing import Tensor

from ..utils import hydrogens
from .test_atm import (
    COEFFICIENTS,
    _assert_close_to_scale,
    _assert_grads_close,
    _atm_torch,
    _damping,
    _factors,
    _index,
)

CUDA = torch.device("cuda")


@pytest.fixture(name="backend", params=["triton", "torch"])
def fixture_backend(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[str, None, None]:
    """The Triton kernel (skipped without `triton`), which runs without
    deterministic algorithms only (the test suite enables them), or the
    general sum."""
    deterministic = torch.are_deterministic_algorithms_enabled()
    if request.param == "triton":
        if not _triton_atm.applicable(torch.empty(0, device=CUDA)):
            pytest.skip("`triton` not installed")
        torch.use_deterministic_algorithms(False)
    else:
        monkeypatch.setattr(_triton_atm, "applicable", lambda *_: False)
    yield request.param
    torch.use_deterministic_algorithms(deterministic)


def _on_gpu(
    name: str, dtype: torch.dtype = torch.float64
) -> tuple[Triangles, Tensor, Tensor, Tensor]:
    index = _index(name).to(device=CUDA)
    u, g, z = (t.detach().to(CUDA) for t in _factors(_index(name), dtype))
    return index, u.requires_grad_(), g.requires_grad_(), z.requires_grad_()


def _close(got: Tensor, ref: Tensor, rtol: float = 1e-12) -> None:
    _assert_close_to_scale(got, ref, rtol=rtol, atol_scale=rtol)


@pytest.mark.cuda
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
@pytest.mark.parametrize("name", ["cell", "molecule", "batch"])
def test_matches_pytorch(
    name: str, coefficient: float | None, backend: str
) -> None:
    """Energies, and the derivatives for weights of one, per system and
    others (the first two scaled from the fused pass, the last walked)."""
    index, u, g, z = _on_gpu(name)
    damping = _damping(z, coefficient)
    factors = (u, g) if damping is None else (u, g, z)
    assert runs_natively(index, *factors) == (backend == "triton")

    energy = atm_energy(index, u, g, damping)
    assert energy.device.type == "cuda"
    expected = _atm_torch(index, u, g, damping)
    assert expected.abs().sum() > 0
    _close(energy, expected)

    with torch.no_grad():
        plain = atm_energy(index, u, g, damping)
    _close(plain, expected)

    live = g.detach() != 0
    n = index.n_point
    gen = torch.Generator(device=CUDA).manual_seed(3)
    per_system = torch.ones(n, dtype=u.dtype, device=CUDA)
    per_system[n // 2 :] = 2.5
    weights = (
        torch.ones(n, dtype=u.dtype, device=CUDA),
        per_system,
        torch.rand(n, generator=gen, dtype=u.dtype, device=CUDA),
    )
    for weight in weights:
        grads = torch.autograd.grad(energy, factors, weight, retain_graph=True)
        want = torch.autograd.grad(expected, factors, weight, retain_graph=True)
        _assert_grads_close(grads, want, g, rtol=1e-12, atol_scale=1e-12)
        assert (grads[1][~live] == 0).all()


@pytest.mark.cuda
def test_float32(backend: str) -> None:
    """In single precision, the energies accumulated in double."""
    del backend
    index, u, g, z = _on_gpu("molecule", torch.float32)
    energy = atm_energy(index, u, g, (z, 6.0))
    assert energy.dtype == torch.float32
    exact = _atm_torch(index, u.double(), g.double(), (z.double(), 6.0))
    assert (energy.double() - exact).abs().max() < 1e-6 * exact.abs().max()
    grads = torch.autograd.grad(energy.sum(), (u, g, z))
    want = torch.autograd.grad(
        _atm_torch(index, u, g, (z, 6.0)).sum(), (u, g, z)
    )
    _assert_grads_close(
        grads, want, g, rtol=1e-4, atol_scale=1e-4, cast_double=True
    )


@pytest.mark.cuda
def test_deterministic(backend: str) -> None:
    """With deterministic algorithms, the general sum of :mod:`.trisum`
    (also where the kernel is available): two runs give the same bits."""
    del backend
    index, u, g, z = _on_gpu("cell")
    torch.use_deterministic_algorithms(True)
    assert not runs_natively(index, u)

    def run() -> tuple[Tensor, ...]:
        energy = atm_energy(index, u, g, (z, 6.0))
        weight = torch.linspace(0.5, 1.5, index.n_point, device=CUDA)
        return (
            energy,
            *torch.autograd.grad(energy, (u, g, z), weight.double()),
        )

    first, second = run(), run()
    for a, b in zip(first, second):
        assert torch.equal(a, b)


@pytest.mark.cuda
def test_second_order(backend: str) -> None:
    """Second derivatives of dependent factors, by PyTorch, as those of the
    PyTorch sum."""
    del backend
    index = _index("molecule").to(device=CUDA)
    n = index.slot.shape[-1]
    gen = torch.Generator(device=CUDA).manual_seed(11)
    x = torch.rand(n, generator=gen, dtype=torch.float64, device=CUDA) + 1.0
    x.requires_grad_()
    vector = torch.rand(n, generator=gen, dtype=torch.float64, device=CUDA)
    dead = torch.arange(n, device=CUDA) % 5 == 0

    def hvp(gpu: bool) -> Tensor:
        u = 3.0 * x + 2.0
        g = torch.where(dead, 0.0, 1.0 / u)
        z = 0.3 * u.sqrt()
        energy = (
            atm_energy(index, u, g, (z, 6.0))
            if gpu
            else _atm_torch(index, u, g, (z, 6.0))
        )
        (grad,) = torch.autograd.grad(energy.sum(), x, create_graph=True)
        (product,) = torch.autograd.grad((grad * vector).sum(), x)
        return product

    _close(hvp(True), hvp(False))


@pytest.mark.cuda
def test_empty_index(backend: str) -> None:
    """No pairs: zero energies, empty gradients."""
    del backend
    structure = hydrogens(torch.empty((0, 3), dtype=torch.float64, device=CUDA))
    index = Triangles.build(build_neighborlist(structure, 5.0))
    u, g, z = (
        torch.empty((0,), dtype=torch.float64, device=CUDA).requires_grad_()
        for _ in range(3)
    )
    energy = atm_energy(index, u, g, (z, 6.0))
    assert energy.shape == (0,)
    grads = torch.autograd.grad(energy.sum(), (u, g, z))
    assert all(grad.shape == (0,) for grad in grads)


@pytest.mark.cuda
def test_mixed_devices() -> None:
    """Factors on another device than the index: no fast kernel, and an
    error that says why."""
    index = _index("molecule")
    u, g, z = (t.detach().to(CUDA) for t in _factors(index))
    assert not runs_natively(index, u, g, z)
    with pytest.raises(ValueError, match="index is on cpu"):
        atm_energy(index, u, g, (z, 6.0))

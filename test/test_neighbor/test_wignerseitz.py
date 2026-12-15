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
Test the Wigner-Seitz cell against a line-by-line port of mctc-lib's
`reduce_basis`, `get_wignerseitz_translations`, `find_wsc_pairs`, and
`get_wignerseitz_weights` (`cutoff.f90`, `wignerseitz.f90`), weights and
derivatives, and the mctc-lib order of the lattice shifts.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc.autograd import dgradcheck, dgradgradcheck, no_vmap_fallback
from tad_mctc.data.structures import get_structure
from tad_mctc.neighbor import (
    active_lattice,
    lattice_shifts_mctclib,
    wignerseitz_cell,
    wrap_to_central_cell,
)
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import load_batch

dd: DD = {"device": DEVICE, "dtype": torch.float64}

CELLS = [("x23", "CO2"), ("x23", "formamide"), ("ice10", "vi")]

PERIODIC = torch.tensor([True, True, True], device=DEVICE)

THR = math.sqrt(torch.finfo(torch.float64).eps)
TOL = 0.3


def _fortran_order(rep: tuple[int, int, int], origin: bool) -> list[list[int]]:
    """`get_lattice_points(lat, rep, origin, trans)` of mctc-lib"""
    out = []
    for ix in range(rep[0] + 1):
        for iy in range(rep[1] + 1):
            for iz in range(rep[2] + 1):
                if not origin and ix == iy == iz == 0:
                    continue
                for jx in range(1, -2 if ix > 0 else 0, -2):
                    for jy in range(1, -2 if iy > 0 else 0, -2):
                        for jz in range(1, -2 if iz > 0 else 0, -2):
                            out.append([ix * jx, iy * jy, iz * jz])
    return out


def _fortran_pairs(rij: Tensor, trans: Tensor) -> list[int]:
    """`get_pairs` of mctc-lib: the nearest image first, then the images
    within `tol` of it by distance"""
    dist, index = [], []
    for itr in range(len(trans)):
        r2 = ((rij - trans[itr]) ** 2).sum().item()
        if r2 < THR:
            continue
        dist.append(r2)
        index.append(itr)
    if not dist:
        return []
    order = sorted(range(len(dist)), key=lambda k: dist[k])  # stable
    return [index[k] for k in order if dist[k] - dist[order[0]] <= TOL]


def _switch(x: float) -> float:
    return max(0.0, 1.0 - 10.0 * x**3 + 15.0 * x**4 - 6.0 * x**5)


def _switch_derivative(x: float) -> float:
    return -30.0 * x * x * (1.0 - x) ** 2 / TOL


def _fortran_weights(
    rij: Tensor, trans: Tensor, list_: list[int]
) -> tuple[list[float], list[Tensor]]:
    """`get_wignerseitz_weights` of mctc-lib: weights and `dwdr`"""
    refvec = rij - trans[list_[0]]
    shapes, dshapes, ddeltas = [], [], []
    for idx in list_:
        vec = rij - trans[idx]
        delta = max(0.0, (vec @ vec - refvec @ refvec).item())
        x = min(1.0, delta / TOL)
        shapes.append(_switch(x))
        dshapes.append(_switch_derivative(x))
        ddeltas.append(2.0 * (vec - refvec))
    total = sum(shapes)
    weights = [w / total for w in shapes]
    sum_dr = sum(d * dd for d, dd in zip(dshapes, ddeltas))
    dwdr = [
        (d * dd - w * sum_dr) / total
        for d, dd, w in zip(dshapes, ddeltas, weights)
    ]
    return weights, dwdr


def _fortran_anint(x: float) -> float:
    """Fortran ``anint``: round half away from zero."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def _fortran_reduce_basis(lat: Tensor) -> Tensor:
    """Literal port of ``reduce_basis`` (``mctc-lib/src/mctc/cutoff.f90``)."""
    basis = lat.clone()
    reduced = False
    while not reduced:
        reduced = True
        for i in range(3):
            for j in range(3):
                norm2 = float((basis[j] * basis[j]).sum())
                if i == j or not norm2 > 0.0:
                    continue

                q = _fortran_anint(float((basis[i] * basis[j]).sum()) / norm2)
                vec = basis[i] - q * basis[j]
                if float((vec * vec).sum()) < (1.0 - 1e-12) * float(
                    (basis[i] * basis[i]).sum()
                ):
                    basis[i] = vec
                    reduced = False

    return basis


def _fortran_translations(
    positions: Tensor, lattice: Tensor, periodic: Tensor
) -> Tensor:
    """Literal port of ``get_wignerseitz_translations`` of mctc-lib."""
    if not bool(periodic.any()):
        return torch.zeros((1, 3), **dd)

    lat = _fortran_reduce_basis(active_lattice(lattice, periodic))
    metric = lat @ lat.T + torch.diag((~periodic).to(dtype=lat.dtype))
    ginv = torch.linalg.inv(metric)
    for k in range(3):
        if not bool(periodic[k]):
            ginv[k, :] = 0.0
            ginv[:, k] = 0.0

    lengths = [float(lat[k].norm()) for k in range(3)]
    kmin = min(
        (k for k in range(3) if lengths[k] > 0.0), key=lengths.__getitem__
    )

    nat = positions.shape[0]
    frac = positions @ lat.T @ ginv
    perp = positions - frac @ lat
    bound = [0.0, 0.0, 0.0]
    for i in range(nat):
        for j in range(i + 1):
            sij = frac[i] - frac[j]
            perp2 = float(((perp[i] - perp[j]) ** 2).sum())
            diff = torch.tensor(
                [
                    float(sij[k]) - _fortran_anint(float(sij[k]))
                    for k in range(3)
                ],
                **dd,
            )
            par2 = float(((diff @ lat) ** 2).sum())
            if perp2 + par2 < 4.0 * THR:
                step = (
                    math.trunc(
                        (2.0 * math.sqrt(THR) + math.sqrt(par2)) / lengths[kmin]
                    )
                    + 1.0
                )
                diff[kmin] = diff[kmin] + step
                par2 = float(((diff @ lat) ** 2).sum())

            for k in range(3):
                val = abs(float(sij[k])) + math.sqrt(
                    (par2 + TOL) * float(ginv[k, k])
                )
                bound[k] = max(bound[k], val)

    eps = torch.finfo(torch.float64).eps
    bound = [b + math.sqrt(eps) * (1.0 + b) for b in bound]
    rep = (int(bound[0]), int(bound[1]), int(bound[2]))
    return torch.tensor(_fortran_order(rep, True), **dd) @ lat


def _fortran_cell(
    positions: Tensor, lattice: Tensor, periodic: Tensor = PERIODIC
) -> tuple[Tensor, Tensor]:
    """`new_wignerseitz_cell` and `get_wignerseitz_weights` of mctc-lib,
    with Python loops"""
    trans = _fortran_translations(positions, lattice, periodic)
    nat = positions.shape[0]
    weights = torch.zeros(nat, nat, len(trans), **dd)
    for i in range(nat):
        for j in range(nat):
            rij = positions[i] - positions[j]
            list_ = _fortran_pairs(rij, trans)
            w, _ = _fortran_weights(rij, trans, list_)
            weights[i, j, list_] = torch.tensor(w, **dd)

    return trans, weights


def _verify_against_exhaustive(
    positions: Tensor, lattice: Tensor, periodic: Tensor, n_ref: int
) -> None:
    """Compare `wignerseitz_cell` against exhaustive search over ``±n_ref``."""
    wsc = wignerseitz_cell(positions, lattice, periodic)
    a_act = active_lattice(lattice, periodic)
    wsc_trans = wsc.shifts.to(positions.dtype) @ a_act

    rep = tuple(n_ref if bool(p) else 0 for p in periodic)
    ref_shifts = lattice_shifts_mctclib(
        (rep[0], rep[1], rep[2]), origin=True, device=positions.device
    )
    ref_trans = ref_shifts.to(positions.dtype) @ a_act

    vectors = positions[None, :, :] - positions[:, None, :]
    ref_d2 = ((vectors[..., None, :] + ref_trans[None, None, :, :]) ** 2).sum(
        -1
    )
    ref_cand = ref_d2 >= THR
    ref_min = torch.where(ref_cand, ref_d2, math.inf).amin(-1)
    ref_nimg = (ref_cand & ((ref_d2 - ref_min[..., None]) <= TOL)).sum(-1)

    wsc_d2 = ((vectors[..., None, :] + wsc_trans[None, None, :, :]) ** 2).sum(
        -1
    )
    wsc_used = wsc.weights > 0
    assert torch.equal(wsc_used.sum(-1), ref_nimg)

    wsc_min = torch.where(wsc_used, wsc_d2, math.inf).amin(-1)
    assert torch.allclose(wsc_min, ref_min, atol=THR, rtol=0)
    assert torch.allclose(
        wsc.weights.sum(-1),
        torch.where(ref_nimg > 0, 1.0, 0.0).to(dtype=positions.dtype),
        atol=1e-12,
        rtol=0,
    )


def _pair_weight_map(
    shifts: Tensor, weights: Tensor, i: int, j: int
) -> dict[tuple[int, int, int], float]:
    """Map active original-basis shifts to weights for atom pair ``(i, j)``."""
    w_ij = weights[i, j]
    return {
        tuple(int(c) for c in shifts[k].tolist()): float(w_ij[k])
        for k in torch.where(w_ij > 0)[0].tolist()
    }


def _near_tie() -> tuple[Tensor, Tensor]:
    """A cubic cell with an atom just off the face of the Wigner-Seitz
    cell of another, so that two images compete within `TOL`, and a third
    atom in general position"""
    lattice = torch.tensor(
        [[4.0, 0.0, 0.0], [0.1, 4.2, 0.0], [0.0, -0.2, 4.4]], **dd
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.03, 0.02, -0.01], [0.7, 2.06, 1.3]], **dd
    )
    return positions, lattice


@pytest.mark.parametrize("rep", [(1, 1, 1), (2, 2, 2), (0, 1, 2)])
@pytest.mark.parametrize("origin", [True, False])
def test_shift_order(rep: tuple[int, int, int], origin: bool) -> None:
    shifts = lattice_shifts_mctclib(rep, origin=origin)
    assert shifts.dtype == torch.long
    assert shifts.tolist() == _fortran_order(rep, origin)

    # every shift of the box, once
    box = math.prod(2 * r + 1 for r in rep) - (0 if origin else 1)
    assert len({tuple(s) for s in shifts.tolist()}) == box == len(shifts)


@pytest.mark.parametrize("cell", CELLS, ids="-".join)
def test_matches_fortran(cell: tuple[str, str]) -> None:
    """Translations and weights match mctc-lib, including unwrapped cells."""
    structure = get_structure(*cell, **dd)
    assert structure.lattice is not None
    wsc = wignerseitz_cell(structure.positions, structure.lattice, PERIODIC)

    ref_trans, ref_weights = _fortran_cell(
        structure.positions, structure.lattice, PERIODIC
    )
    got_trans = wsc.shifts.to(structure.lattice.dtype) @ structure.lattice
    assert torch.allclose(got_trans, ref_trans, atol=1e-12, rtol=0)
    assert torch.allclose(wsc.weights, ref_weights, atol=1e-12, rtol=0)
    assert torch.allclose(
        wsc.weights.sum(-1), torch.ones_like(ref_weights[..., 0])
    )


def test_cubic() -> None:
    """Two atoms half a cell apart see each other twice; every atom sees
    six images of itself, none at the zero shift."""
    lattice = 4.0 * torch.eye(3, **dd)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], **dd)
    wsc = wignerseitz_cell(positions, lattice, PERIODIC)

    pair = wsc.shifts[wsc.weights[0, 1] > 0].tolist()
    assert sorted(pair) == [[-1, 0, 0], [0, 0, 0]]
    assert torch.allclose(wsc.weights[0, 1].sum(), torch.tensor(1.0, **dd))

    for i in range(2):
        own = wsc.shifts[wsc.weights[i, i] > 0]
        assert len(own) == 6
        assert (own.abs().sum(-1) == 1).all()
        assert torch.allclose(
            wsc.weights[i, i][wsc.weights[i, i] > 0],
            torch.full((6,), 1 / 6, **dd),
        )


def test_open_axis() -> None:
    """A shift along an axis that is not periodic is never an image, even
    with a short placeholder lattice vector."""
    lattice = torch.diag(torch.tensor([4.0, 4.0, 1.0], **dd))
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], **dd)
    periodic = torch.tensor([True, True, False], device=DEVICE)
    wsc = wignerseitz_cell(positions, lattice, periodic)

    used = wsc.weights > 0
    assert not used[..., wsc.shifts[:, 2] != 0].any()
    assert wsc.shifts[wsc.weights[0, 1] > 0].tolist() == [[0, 0, 0]]
    assert len(wsc.shifts[wsc.weights[0, 0] > 0]) == 4


def test_molecule() -> None:
    """Without periodic axes, an atom has no image of itself: zero
    weights, not `nan`."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], **dd)
    periodic = torch.tensor([False, False, False], device=DEVICE)
    wsc = wignerseitz_cell(positions, torch.eye(3, **dd), periodic)
    assert (wsc.weights[0, 0] == 0).all()
    assert wsc.weights[0, 1].sum() == 1.0


def test_wrap_invariant() -> None:
    """Moving an atom by a lattice vector changes its shifts, but not the
    image vectors they select."""
    structure = get_structure("x23", "CO2", **dd)
    lattice = structure.lattice
    assert lattice is not None
    moved = structure.positions.clone()
    moved[0] += lattice[1]
    wrapped, _ = wrap_to_central_cell(moved, lattice, PERIODIC)

    def image_vectors(positions: Tensor) -> Tensor:
        wsc = wignerseitz_cell(positions, lattice, PERIODIC)
        trans = wsc.shifts.to(positions.dtype) @ lattice
        vectors = positions[None, :, :] - positions[:, None, :]
        images = vectors[..., None, :] + trans
        return (wsc.weights[..., None] * images).sum(-2)

    assert torch.allclose(
        image_vectors(wrapped), image_vectors(structure.positions), atol=1e-12
    )


def test_batch() -> None:
    """Batched evaluation matches per-system active shifts and weights."""
    structure = load_batch(CELLS[:2], dd)
    assert structure.lattice is not None
    wsc = wignerseitz_cell(
        structure.positions, structure.lattice, PERIODIC.expand(2, 3)
    )
    assert wsc.shifts.ndim == 3 and wsc.shifts.shape[0] == 2

    for b, cell in enumerate(CELLS[:2]):
        single = get_structure(*cell, **dd)
        assert single.lattice is not None
        n = single.positions.shape[0]
        expected = wignerseitz_cell(single.positions, single.lattice, PERIODIC)
        for i in range(n):
            for j in range(n):
                got = _pair_weight_map(
                    wsc.shifts[b], wsc.weights[b, :n, :n], i, j
                )
                ref = _pair_weight_map(expected.shifts, expected.weights, i, j)
                assert got.keys() == ref.keys()
                for key in ref:
                    assert math.isclose(got[key], ref[key], abs_tol=1e-12)

    # Mixed 0D + sheared 3D batch with different periodicity masks.
    pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [12.5, 0.5, 0.0]],
        ],
        **dd,
    )
    lat = torch.tensor(
        [
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[5.0, 0.0, 0.0], [25.0, 1.0, 0.0], [0.0, 0.0, 5.0]],
        ],
        **dd,
    )
    per = torch.tensor(
        [[False, False, False], [True, True, True]], device=DEVICE
    )
    mixed = wignerseitz_cell(pos, lat, per)
    assert (mixed.weights[0, 0, 0] == 0).all()
    assert math.isclose(float(mixed.weights[0, 0, 1].sum()), 1.0, abs_tol=1e-12)
    assert int((mixed.weights[1, 0, 1] > 0).sum()) == 4


def test_vmap() -> None:
    """`vmap` works over positions and sheared lattices without fallback."""
    structure = get_structure("x23", "CO2", **dd)
    lattice = structure.lattice
    assert lattice is not None
    batch = torch.stack(
        [structure.positions, structure.positions + 0.3, structure.positions]
    )

    def weights_of_pos(positions: Tensor) -> Tensor:
        return wignerseitz_cell(positions, lattice, PERIODIC).weights

    with no_vmap_fallback():
        batched = vmap(weights_of_pos)(batch)

    assert torch.equal(batched, torch.stack([weights_of_pos(p) for p in batch]))

    # `vmap` over both positions and differently sheared lattices, plus grads.
    pos_b = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [3.01, 2.995, 3.0035]],
            [[0.0, 0.0, 0.0], [12.5, 0.5, 0.0]],
        ],
        **dd,
    )
    lat_b = torch.tensor(
        [
            [[6.0, 0.0, 0.0], [6.0, 6.0, 0.0], [-6.0, 6.0, 6.0]],
            [[5.0, 0.0, 0.0], [25.0, 1.0, 0.0], [0.0, 0.0, 5.0]],
        ],
        **dd,
    )

    def wsc_both(p: Tensor, cell: Tensor) -> tuple[Tensor, Tensor]:
        res = wignerseitz_cell(p, cell, PERIODIC)
        return res.shifts, res.weights

    def weights_both(p: Tensor, cell: Tensor) -> Tensor:
        return wignerseitz_cell(p, cell, PERIODIC).weights

    with no_vmap_fallback():
        shifts_v, weights_v = vmap(wsc_both)(pos_b, lat_b)
        jr_p = vmap(jacrev(weights_both, argnums=0))(pos_b, lat_b)
        jf_p = vmap(jacfwd(weights_both, argnums=0))(pos_b, lat_b)
        jr_l = vmap(jacrev(weights_both, argnums=1))(pos_b, lat_b)
        jf_l = vmap(jacfwd(weights_both, argnums=1))(pos_b, lat_b)

    ref_b = wignerseitz_cell(pos_b, lat_b, PERIODIC)
    assert torch.equal(shifts_v, ref_b.shifts)
    assert torch.equal(weights_v, ref_b.weights)
    assert torch.allclose(jr_p, jf_p, atol=1e-12, rtol=0)
    assert torch.allclose(jr_l, jf_l, atol=1e-12, rtol=0)


def test_near_tie() -> None:
    """Competing images get smooth weights, as in mctc-lib."""
    positions, lattice = _near_tie()
    wsc = wignerseitz_cell(positions, lattice, PERIODIC)

    _, ref = _fortran_cell(positions, lattice, PERIODIC)
    assert torch.allclose(wsc.weights, ref, atol=1e-12, rtol=0)

    # two images of atom 1 compete, neither at full weight
    pair = wsc.weights[0, 1][wsc.weights[0, 1] > 0]
    assert len(pair) == 2 and (pair < 1.0).all()


def test_derivative_matches_fortran() -> None:
    """Autograd gives `dwdr` of mctc-lib, also where the reference image
    matters."""
    positions, lattice = _near_tie()
    trans = _fortran_translations(positions, lattice, PERIODIC)
    nat = positions.shape[0]

    def weights(x: Tensor) -> Tensor:
        return wignerseitz_cell(x, lattice, PERIODIC).weights

    # (nat, nat, n_shift, nat, 3)
    jac = torch.autograd.functional.jacobian(weights, positions)

    for i in range(nat):
        for j in range(nat):
            if i == j:
                continue
            rij = positions[i] - positions[j]
            list_ = _fortran_pairs(rij, trans)
            _, dwdr = _fortran_weights(rij, trans, list_)
            for idx, d in zip(list_, dwdr):
                # `rij = x_i - x_j`
                assert torch.allclose(jac[i, j, idx, i], d, atol=1e-12)
                assert torch.allclose(jac[i, j, idx, j], -d, atol=1e-12)


def test_continuous() -> None:
    """Crossing the face of the Wigner-Seitz cell changes the weights
    smoothly."""
    lattice = 4.0 * torch.eye(3, **dd)
    weights = []
    for x in (2.0 - 1e-7, 2.0 + 1e-7):
        positions = torch.tensor([[0.0, 0.0, 0.0], [x, 0.3, 0.0]], **dd)
        weights.append(wignerseitz_cell(positions, lattice, PERIODIC).weights)
    assert torch.allclose(weights[0], weights[1], atol=1e-6)


@pytest.mark.parametrize("check", [dgradcheck, dgradgradcheck])
@pytest.mark.parametrize("wrt", ["positions", "lattice"])
@pytest.mark.parametrize("kind", ["near-tie", "sheared-3d", "slab-2d"])
def test_gradcheck(check: Callable[..., bool], wrt: str, kind: str) -> None:
    """First and second derivatives pass on general, sheared, and slab cells."""
    if kind == "near-tie":
        positions, lattice = _near_tie()
        periodic = PERIODIC
    elif kind == "sheared-3d":
        positions = torch.tensor([[0.0, 0.0, 0.0], [3.05, 3.16, 3.24]], **dd)
        lattice = torch.tensor(
            [[6.0, 0.0, 0.0], [12.1, 6.3, 0.0], [-5.9, 6.1, 6.5]], **dd
        )
        periodic = PERIODIC
    else:
        positions = torch.tensor([[0.0, 0.0, 0.0], [3.01, 2.995, 0.4]], **dd)
        lattice = torch.tensor(
            [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]], **dd
        )
        periodic = torch.tensor([True, True, False], device=DEVICE)

    inputs = {"positions": positions, "lattice": lattice}
    value = inputs.pop(wrt).clone().requires_grad_(True)

    def func(x: Tensor) -> Tensor:
        return wignerseitz_cell(**{wrt: x}, **inputs, periodic=periodic).weights

    assert check(func, value)


def test_gradcheck_across_basis_reduction_flip() -> None:
    """Physical image sums stay C2-smooth even when `reduce_basis` flips `U`."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [3.01, 2.995, 3.0035]], **dd)
    lattice = torch.tensor(
        [[6.0, 0.0, 0.0], [6.0, 6.0, 0.0], [-6.0, 6.0, 6.0]], **dd
    )

    def pair_observable(cell: Tensor) -> Tensor:
        wsc = wignerseitz_cell(positions, cell, PERIODIC)
        trans = wsc.shifts.to(positions.dtype) @ cell
        vec = positions[1] - positions[0] + trans
        r2 = (vec * vec).sum(-1)
        return (wsc.weights[0, 1] * torch.exp(-0.1 * r2)).sum()

    assert dgradcheck(pair_observable, lattice.clone().requires_grad_(True))
    assert dgradgradcheck(pair_observable, lattice.clone().requires_grad_(True))


def test_inactive_rows_nonfinite_ignored_and_zero_grad() -> None:
    """
    Non-finite or huge inactive rows do not affect Wigner-Seitz weights or
    leak non-zero/NaN gradients in 2D or 0D periodicity.
    """
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.9, 0.3, 0.5]], **dd)
    cases = [
        (
            torch.tensor(
                [[4.0, 0.0, 0.0], [0.5, 4.0, 0.0], [0.0, 0.0, 0.0]], **dd
            ),
            torch.tensor([True, True, False], device=DEVICE),
            torch.tensor([float("nan"), float("inf"), 1e200], **dd),
        ),
        (
            torch.zeros((3, 3), **dd),
            torch.tensor([False, False, False], device=DEVICE),
            torch.tensor([float("nan"), -float("inf"), 1e200], **dd),
        ),
    ]

    for lat_zero, periodic, bad_row in cases:
        ref = wignerseitz_cell(positions, lat_zero, periodic).weights
        alt = lat_zero.clone()
        alt[~periodic] = bad_row
        lat = alt.clone().requires_grad_(True)
        weights = wignerseitz_cell(positions, lat, periodic).weights
        assert torch.allclose(weights, ref, atol=1e-12, rtol=0)

        (grad,) = torch.autograd.grad(weights.square().sum(), lat)
        assert torch.isfinite(grad).all()
        assert torch.equal(grad[~periodic], torch.zeros_like(grad[~periodic]))


def test_skewed_and_sheared_cells() -> None:
    """Skewed, sheared, and unwrapped 1D/2D/3D cells find nearest images."""
    # Skewed 2D cell where nearest vector `b - 3a = (-1, 1, 0)` lies outside
    # the fixed `(-1..1)^3` shift box.
    lat_2d = torch.tensor(
        [[5.0, 0.0, 0.0], [14.0, 1.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    wsc_2d = wignerseitz_cell(torch.zeros((1, 3), **dd), lat_2d, per_2d)
    own_2d = sorted(wsc_2d.shifts[wsc_2d.weights[0, 0] > 0].tolist())
    assert own_2d == [[-3, 1, 0], [3, -1, 0]]

    # Skewed 3D cell (`test_wsc_skewed_3d` in mctc-lib): 4 tied images outside
    # next-neighbour cells.
    lat_sk = torch.tensor(
        [[5.0, 0.0, 0.0], [25.0, 1.0, 0.0], [0.0, 0.0, 5.0]], **dd
    )
    pos_sk = torch.tensor([[0.0, 0.0, 0.0], [12.5, 0.5, 0.0]], **dd)
    wsc_sk = wignerseitz_cell(pos_sk, lat_sk, PERIODIC)
    used_sk = wsc_sk.weights[0, 1] > 0
    assert sorted(wsc_sk.shifts[used_sk].tolist()) == [
        [-3, 0, 0],
        [-2, 0, 0],
        [2, -1, 0],
        [3, -1, 0],
    ]
    assert torch.allclose(
        wsc_sk.weights[0, 1][used_sk], torch.full((4,), 0.25, **dd), atol=1e-12
    )

    # Strongly sheared 3D cell with unwrapped atoms matches reduced reference.
    a1 = torch.tensor([5.0, 0.3, 0.1], **dd)
    a2 = torch.tensor([0.4, 5.5, -0.2], **dd)
    a3 = torch.tensor([0.2, -0.3, 6.0], **dd)
    lat_ref = torch.stack((a1, a2, a3))
    lat_sh = torch.stack((a1, a2 + 6.0 * a1, a3 - 6.0 * a2 + 6.0 * a1))
    xyz_ref = torch.tensor(
        [[0.1, 0.2, -0.3], [2.6, 1.9, 3.1], [-1.7, 2.4, 1.2]], **dd
    )
    xyz_sh = torch.stack(
        (
            xyz_ref[0],
            xyz_ref[1] + 3.0 * lat_sh[0] - 2.0 * lat_sh[1],
            xyz_ref[2] - lat_sh[1] + 2.0 * lat_sh[2],
        )
    )
    wsc_ref = wignerseitz_cell(xyz_ref, lat_ref, PERIODIC)
    wsc_sh = wignerseitz_cell(xyz_sh, lat_sh, PERIODIC)
    assert torch.equal(
        (wsc_sh.weights > 0).sum(-1), (wsc_ref.weights > 0).sum(-1)
    )

    def avg_images(
        pos: Tensor, lat: Tensor, wsc: tuple[Tensor, Tensor]
    ) -> Tensor:
        trans = wsc[0].to(pos.dtype) @ lat
        vecs = pos[None, :, :] - pos[:, None, :]
        return (wsc[1][..., None] * (vecs[..., None, :] + trans)).sum(-2)

    assert torch.allclose(
        avg_images(xyz_sh, lat_sh, wsc_sh),
        avg_images(xyz_ref, lat_ref, wsc_ref),
        atol=1e-12,
        rtol=0,
    )

    # Unwrapped 1D wire (`test_wsc_cell_1d`) and oblique sheared 2D slab.
    lat_1d = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    pos_1d = torch.tensor([[0.0, 0.0, 0.0], [10.5, 14.0, 1.2]], **dd)
    _verify_against_exhaustive(
        pos_1d, lat_1d, torch.tensor([False, True, False], device=DEVICE), 6
    )

    ang = math.radians(65.0)
    b1 = torch.tensor([4.8, 0.3, -0.2], **dd)
    b2 = 3.5 * torch.tensor(
        [4.8 * math.cos(ang), 4.8 * math.sin(ang), 0.4], **dd
    )
    lat_slab = torch.stack((b1, torch.zeros(3, **dd), b2 + 2.0 * b1))
    p0 = torch.tensor([0.1, -0.2, 0.3], **dd)
    pos_slab = torch.stack(
        (
            p0,
            p0 + 1.39 * b1 + 1.39 * b2 + torch.tensor([0.0, 0.0, 0.5], **dd),
            p0 - 2.45 * b1 + 3.48 * b2 + torch.tensor([0.0, 0.0, -0.4], **dd),
        )
    )
    _verify_against_exhaustive(
        pos_slab, lat_slab, torch.tensor([True, False, True], device=DEVICE), 16
    )


def test_high_symmetry_and_many_images() -> None:
    """Small cubic (56 images), 2D hexagonal (6), and 3D FCC (12) cells work."""
    origin = torch.zeros((1, 3), **dd)

    # Small cubic cell (`a = 0.25`): 56 images fall inside `tol = 0.3` (> 27).
    wsc_small = wignerseitz_cell(origin, 0.25 * torch.eye(3, **dd), PERIODIC)
    w_small = wsc_small.weights[0, 0]
    assert int((w_small > 0).sum()) == 56
    assert torch.allclose(w_small.sum(), torch.tensor(1.0, **dd), atol=1e-12)

    # 2D 60-degree hexagonal cell: 6 equidistant self-images.
    lat_hex = torch.tensor(
        [[6.0, 0.0, 0.0], [3.0, 3.0 * math.sqrt(3.0), 0.0], [0.0, 0.0, 0.0]],
        **dd,
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    w_hex = wignerseitz_cell(origin, lat_hex, per_2d).weights[0, 0]
    assert int((w_hex > 0).sum()) == 6
    assert torch.allclose(
        w_hex[w_hex > 0], torch.full((6,), 1.0 / 6.0, **dd), atol=1e-12
    )

    # 3D FCC primitive cell: 12 equidistant self-images.
    lat_fcc = torch.tensor(
        [[0.0, 4.0, 4.0], [4.0, 0.0, 4.0], [4.0, 4.0, 0.0]], **dd
    )
    w_fcc = wignerseitz_cell(origin, lat_fcc, PERIODIC).weights[0, 0]
    assert int((w_fcc > 0).sum()) == 12
    assert torch.allclose(
        w_fcc[w_fcc > 0], torch.full((12,), 1.0 / 12.0, **dd), atol=1e-12
    )


@pytest.mark.parametrize(
    "ncell,eta",
    [
        (11904, -1.9993706177917171e-14),
        (15702, -1.7747065442496475e-14),
        (14557, 1.1962650749815001e-14),
        (657, -1.4853366378160838e-15),
    ],
)
def test_window_edge_unwrapped_atoms(ncell: int, eta: float) -> None:
    """Distant unwrapped edge images stay included with non-negative weights."""
    a = math.sqrt(0.3 / (1.8 * (1.0 + eta)))
    lat = torch.tensor([[a, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd)
    pos = torch.tensor([[0.0, 0.0, 0.0], [(ncell + 0.6) * a, 0.3, 0.0]], **dd)
    per = torch.tensor([True, False, False], device=DEVICE)

    wsc = wignerseitz_cell(pos, lat, per)
    assert bool((wsc.weights >= 0.0).all())

    n_idx = torch.arange(
        -(ncell + 6), ncell + 7, dtype=torch.long, device=DEVICE
    )
    d2 = (((pos[1] - pos[0]) + n_idx[:, None].double() * lat[0]) ** 2).sum(-1)
    d2_min = d2[d2 >= THR].min()
    nimg_ref = int(((d2 >= THR) & ((d2 - d2_min) <= TOL)).sum())
    assert int((wsc.weights[0, 1] > 0).sum()) == nimg_ref


def test_empty_atoms_empty_batch_and_float32() -> None:
    """Empty atom lists, empty batches, and `float32` inputs are handled."""
    lat = 4.0 * torch.eye(3, **dd)
    wsc_empty = wignerseitz_cell(torch.empty((0, 3), **dd), lat, PERIODIC)
    assert wsc_empty.shifts.shape == (1, 3)
    assert wsc_empty.weights.shape == (0, 0, 1)

    wsc_ebatch = wignerseitz_cell(
        torch.empty((0, 2, 3), **dd), torch.empty((0, 3, 3), **dd), PERIODIC
    )
    assert wsc_ebatch.shifts.shape == (0, 1, 3)
    assert wsc_ebatch.weights.shape == (0, 2, 2, 1)

    lat_sk = torch.tensor(
        [[6.0, 0.0, 0.0], [6.0, 6.0, 0.0], [-6.0, 6.0, 6.0]], **dd
    )
    pos_sk = torch.tensor([[0.0, 0.0, 0.0], [3.01, 2.995, 3.0035]], **dd)
    wsc64 = wignerseitz_cell(pos_sk, lat_sk, PERIODIC)
    wsc32 = wignerseitz_cell(pos_sk.float(), lat_sk.float(), PERIODIC)
    assert wsc32.weights.dtype == torch.float32
    assert torch.equal(wsc32.shifts, wsc64.shifts)
    assert torch.allclose(wsc32.weights.double(), wsc64.weights, atol=1e-5)


def test_rejects_degenerate_lattice_and_translation_limit() -> None:
    """Collinear lattices, huge candidate boxes, and NaN coordinates fail."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], **dd)
    collinear = torch.tensor(
        [[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    with pytest.raises(RuntimeError):
        wignerseitz_cell(
            pos, collinear, torch.tensor([True, True, False], device=DEVICE)
        )

    # Atoms 120,000 periods apart exceed `max_wsc_trans = 100_000`.
    lat_1d = torch.tensor(
        [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    far_pos = torch.tensor([[0.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]], **dd)
    with pytest.raises(ValueError, match="Too many candidate translations"):
        wignerseitz_cell(far_pos, lat_1d, per_1d)

    nan_pos = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]], **dd)
    with pytest.raises(ValueError, match="Too many candidate translations"):
        wignerseitz_cell(nan_pos, lat_1d, per_1d)

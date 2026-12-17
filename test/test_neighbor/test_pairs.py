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
Test :mod:`tad_mctc.neighbor.pairs`: :class:`PairGeometry` and
:func:`sum_over_neighborlist` across molecules, shared cells, per-system
batched cells, autograd, ``vmap``, and ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

import pytest
import torch
from torch.func import vmap

from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import sum_over_neighborlist as ncoord_sum
from tad_mctc.neighbor import (
    PairGeometry,
    build_neighborlist,
    gather_rows,
    sum_over_neighborlist,
)
from tad_mctc.neighbor import pairs as pairs_module
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    jacfwd,
    jacrev,
    load_batch,
    load_structure,
    run_compiled_or_skip,
)

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}


def _reference_r2(
    structure: Structure, idx_i: Tensor, idx_j: Tensor, shift: Tensor
) -> Tensor:
    flat_pos = structure.positions.reshape(-1, 3)
    diff = flat_pos[idx_j] - flat_pos[idx_i]
    if structure.lattice is not None:
        assert structure.periodic is not None
        active = torch.where(
            structure.periodic.unsqueeze(-1), structure.lattice, 0.0
        )
        if active.ndim == 2 or active.shape[0] == 1:
            cell = active.reshape(3, 3)
            diff = diff + shift.to(diff.dtype) @ cell
        else:
            nat = structure.positions.shape[-2]
            sys_idx = torch.div(idx_i.long(), nat, rounding_mode="trunc")
            cells = active.reshape(-1, 3, 3)[sys_idx]
            diff = diff + torch.einsum(
                "ni,nij->nj", shift.to(diff.dtype), cells
            )
    return (diff * diff).sum(-1)


def _batched_cells() -> Structure:
    return load_batch(
        [("other", "periodic_cubic"), ("other", "periodic_triclinic")],
        DD_DOUBLE,
    )


@pytest.mark.parametrize("kind", ["molecule", "cell", "batched_cells"])
def test_pair_geometry_matches_reference(kind: str) -> None:
    if kind == "molecule":
        structure = load_structure("mb16_43", "01", DD_DOUBLE)
    elif kind == "cell":
        structure = load_structure("other", "periodic_triclinic", DD_DOUBLE)
    else:
        structure = _batched_cells()

    nbl = build_neighborlist(structure, cutoff=6.0)
    idx_i, idx_j, shift = nbl.real_entries()

    geom = PairGeometry.from_structure(structure)
    got = geom.distance_squared(idx_i, idx_j, shift)
    ref = _reference_r2(structure, idx_i, idx_j, shift)
    torch.testing.assert_close(got, ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("kind", ["molecule", "cell", "batched_cells"])
def test_pair_geometry_with_phantom_and_sum(kind: str) -> None:
    """`PairGeometry(pad_phantom=True)` + `sum_over_neighborlist` handles
    padded slots (including phantom system cells), derivatives, and `compile`.
    """
    if kind == "molecule":
        structure = load_structure("mb16_43", "01", DD_DOUBLE)
    elif kind == "cell":
        structure = load_structure("other", "periodic_triclinic", DD_DOUBLE)
    else:
        structure = _batched_cells()

    nbl = build_neighborlist(structure, cutoff=5.0)
    real_i, real_j, real_shift = nbl.real_entries()
    total_atoms = structure.positions.reshape(-1, 3).shape[0]

    def energy_sparse(positions: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(
            positions,
            lattice=structure.lattice,
            periodic=structure.periodic,
            pad_phantom=True,
        )

        def contrib(
            idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
        ) -> tuple[Tensor, Tensor]:
            r2 = geom.distance_squared(idx_i, idx_j, shift)
            e = torch.where(mask, torch.exp(-0.2 * r2), 0.0)
            return e, e

        return sum_over_neighborlist(
            nbl, contrib, positions.reshape(-1, 3)
        ).reshape(structure.numbers.shape)

    def energy_ref(positions: Tensor) -> Tensor:
        r2 = _reference_r2(
            structure.replace(positions=positions), real_i, real_j, real_shift
        )
        e = torch.exp(-0.2 * r2)
        out = positions.new_zeros(total_atoms)
        out = out.index_add(0, real_i.long(), e)
        out = out.index_add(0, real_j.long(), e)
        return out.reshape(structure.numbers.shape)

    pos = structure.positions
    torch.testing.assert_close(
        energy_sparse(pos), energy_ref(pos), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        jacrev(energy_sparse)(pos),
        jacrev(energy_ref)(pos),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        jacfwd(energy_sparse)(pos),
        jacfwd(energy_ref)(pos),
        rtol=1e-12,
        atol=1e-12,
    )

    batched = torch.stack([pos, 1.02 * pos])
    torch.testing.assert_close(
        vmap(energy_sparse)(batched),
        vmap(energy_ref)(batched),
        rtol=1e-12,
        atol=1e-12,
    )

    compiled = run_compiled_or_skip(energy_sparse, pos)
    torch.testing.assert_close(
        compiled, energy_ref(pos), rtol=1e-12, atol=1e-12
    )


def test_pair_geometry_validation_and_reexport() -> None:
    """Bad coordinate shapes raise; `ncoord.common` re-exports the same walk."""
    with pytest.raises(ValueError, match="positions"):
        PairGeometry.from_positions(torch.zeros(4, 2, **DD_DOUBLE))
    with pytest.raises(ValueError, match="periodic"):
        PairGeometry.from_positions(
            torch.zeros(4, 3, **DD_DOUBLE), lattice=torch.eye(3, **DD_DOUBLE)
        )
    assert ncoord_sum is sum_over_neighborlist


def test_pair_geometry_masks_inactive_nonfinite_lattice_rows() -> None:
    """Inactive rows (including NaN/Inf) are masked to zero."""
    pos = torch.zeros(4, 3, **DD_DOUBLE)
    lat_nan = torch.tensor(
        [
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [float("nan"), float("inf"), 1e10],
        ],
        **DD_DOUBLE,
    )
    per = torch.tensor([True, True, False], device=DEVICE)

    for lattice in (lat_nan, lat_nan.unsqueeze(0)):
        geom = PairGeometry.from_positions(pos, lattice=lattice, periodic=per)
        assert geom.shared_lattice is not None
        assert geom.system_lattice_columns is None
        assert torch.isfinite(geom.shared_lattice).all()
        assert torch.equal(geom.shared_lattice[2], torch.zeros(3, **DD_DOUBLE))


def _three_pair_cases() -> (
    dict[
        str, tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]
    ]
):
    """Positions, int64 indices, shifts, lattice, periodic for 3 cases."""
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    positions = torch.randn(6, 3, generator=generator, **DD_DOUBLE)
    idx_i = torch.randint(0, 6, (40,), generator=generator)
    idx_j = torch.randint(0, 6, (40,), generator=generator)
    shift = torch.randint(-2, 3, (40, 3), generator=generator).short()
    zero_shift = torch.zeros_like(shift)
    cell = torch.tensor(
        [[5.0, 0.3, 0.0], [0.2, 6.0, 0.4], [0.0, 0.1, 7.0]], **DD_DOUBLE
    )
    per = torch.tensor([True, True, True], device=DEVICE)
    return {
        "molecule": (positions, idx_i, idx_j, zero_shift, None, None),
        "shared_cell": (positions, idx_i, idx_j, shift, cell, per),
        "cell_per_system": (
            positions,
            idx_i,
            idx_j,
            shift,
            torch.stack([cell, 1.5 * cell]),
            per.expand(2, 3),
        ),
    }


def _row_distance_squared(
    positions: Tensor,
    idx_i: Tensor,
    idx_j: Tensor,
    shift: Tensor,
    lattice: Tensor | None,
) -> Tensor:
    """Reference row-gather formula."""
    difference = positions.index_select(0, idx_j) - positions.index_select(
        0, idx_i
    )
    if lattice is not None:
        if lattice.ndim == 2:
            difference = difference + shift.to(positions.dtype) @ lattice
        else:
            cells = lattice.index_select(0, idx_i // 3)
            difference = difference + (
                shift.to(positions.dtype).unsqueeze(-2) @ cells
            ).squeeze(-2)
    x, y, z = difference[..., 0], difference[..., 1], difference[..., 2]
    return x * x + y * y + z * z


@pytest.mark.parametrize("case", ["molecule", "shared_cell", "cell_per_system"])
def test_pair_geometry_int32_matches_int64_across_transforms(
    case: str,
) -> None:
    """
    Column-wise ``PairGeometry.distance_squared`` matches the row formula
    and produces identical bits for ``int32`` and ``int64`` indices across
    eager, ``jacrev``, ``jacfwd``, ``vmap``, ``compile``, and compiled
    ``jacrev``.
    """
    positions, idx_i, idx_j, shift, lattice, periodic = _three_pair_cases()[
        case
    ]

    def eval_with(i: Tensor, j: Tensor, pos: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(
            pos, lattice=lattice, periodic=periodic, atoms_per_system=3
        )
        return geom.distance_squared(i, j, shift)

    def f_int32(pos: Tensor) -> Tensor:
        return eval_with(idx_i.int(), idx_j.int(), pos)

    def f_int64(pos: Tensor) -> Tensor:
        return eval_with(idx_i, idx_j, pos)

    ref = _row_distance_squared(positions, idx_i, idx_j, shift, lattice)
    got32 = f_int32(positions)
    got64 = f_int64(positions)
    assert torch.equal(got32, got64)
    if case == "molecule":
        assert torch.equal(got32, ref)
    else:
        torch.testing.assert_close(got32, ref, rtol=1e-14, atol=1e-14)

    rev32, rev64 = jacrev(f_int32)(positions), jacrev(f_int64)(positions)
    fwd32, fwd64 = jacfwd(f_int32)(positions), jacfwd(f_int64)(positions)
    assert torch.equal(rev32, rev64)
    assert torch.equal(fwd32, fwd64)
    torch.testing.assert_close(rev32, fwd32, rtol=1e-12, atol=1e-12)

    batch = torch.stack([positions, 1.1 * positions, positions + 0.3])
    expected_vmap = torch.stack([f_int32(p) for p in batch])
    assert torch.equal(vmap(f_int32)(batch), expected_vmap)

    compiled = run_compiled_or_skip(f_int32, positions)
    torch.testing.assert_close(compiled, got32, rtol=1e-14, atol=0)

    compiled_jac = run_compiled_or_skip(torch.func.jacrev(f_int32), positions)
    torch.testing.assert_close(compiled_jac, rev32, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("case", ["shared_cell", "cell_per_system"])
def test_pair_geometry_lattice_gradients_match_reference(case: str) -> None:
    """Chained ``addcmul`` translation matches matrix-product lattice gradients."""
    positions, idx_i, idx_j, shift, lattice, periodic = _three_pair_cases()[
        case
    ]
    assert lattice is not None
    lattice = lattice.clone().requires_grad_(True)

    geom = PairGeometry.from_positions(
        positions, lattice=lattice, periodic=periodic, atoms_per_system=3
    )
    got = geom.distance_squared(idx_i.int(), idx_j.int(), shift)
    ref = _row_distance_squared(positions, idx_i, idx_j, shift, lattice)
    torch.testing.assert_close(got, ref, rtol=1e-14, atol=1e-14)

    (g_got,) = torch.autograd.grad(got.sum(), lattice)
    (g_ref,) = torch.autograd.grad(ref.sum(), lattice)
    torch.testing.assert_close(g_got, g_ref, rtol=1e-13, atol=1e-13)


def test_gather_rows_is_index_select_in_eager() -> None:
    table = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    assert torch.equal(gather_rows(table, index), table.index_select(0, index))
    assert torch.equal(gather_rows(table[:, 0], index), table[:, 0][index])


def test_gather_rows_takes_the_indexing_path_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tracing-only branch runs eagerly here, since coverage cannot see
    code that `torch.compile` traces."""
    monkeypatch.setattr(pairs_module, "_COMPILED_INDEX_SELECT_JACREV_BUG", True)
    monkeypatch.setattr(pairs_module, "is_compiling", lambda: True)
    table = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    assert torch.equal(gather_rows(table, index), table[index])


def test_gather_rows_keeps_index_select_where_the_bug_is_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pairs_module, "_COMPILED_INDEX_SELECT_JACREV_BUG", False
    )
    monkeypatch.setattr(pairs_module, "is_compiling", lambda: True)
    table = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    assert torch.equal(gather_rows(table, index), table.index_select(0, index))


def test_compiled_gather_rows_gradient() -> None:
    """``torch.compile(jacrev(f))`` of an ``index_select`` is wrong on
    PyTorch 2.5 to 2.13: every row came out as the sum of all rows."""
    x = torch.arange(1.0, 5.0, **DD_DOUBLE)
    index = torch.tensor([3, 2, 1, 0], device=DEVICE)

    def f(p: Tensor) -> Tensor:
        return gather_rows(p, index) ** 2

    expected = torch.flip(torch.diag(2 * x.flip(0)), (1,))
    assert torch.equal(torch.func.jacrev(f)(x), expected)
    result = run_compiled_or_skip(torch.func.jacrev(f), x)
    assert torch.equal(result, expected)

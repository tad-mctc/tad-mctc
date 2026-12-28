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
`vmap` over *different* structures, each with its own neighbour list, stacked
as PyTree `Node`s (`stack(systems)`, `stack(nbls)`).
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import CNModel
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.tree import stack
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import load_batch
from ._variants import PRESETS
from .samples import CELL_PAIR, MOLECULE_PAIR

REP_PRESETS = ["cn_d3", "cn_d4", "cn_eeq", "cn_eeq_en"]


def _systems(dtype: torch.dtype) -> list[Structure]:
    """Padded `MOLECULE_PAIR` split into single systems of equal `nat`."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    batch = load_batch(MOLECULE_PAIR, dd)
    systems = [
        Structure(numbers=batch.numbers[i], positions=batch.positions[i])
        for i in range(2)
    ]
    assert int((systems[0].numbers != 0).sum()) != int(
        (systems[1].numbers != 0).sum()
    )
    return systems


def _cells() -> list[Structure]:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    batch = load_batch(CELL_PAIR, dd)
    assert batch.lattice is not None and batch.periodic is not None
    return [
        Structure(
            numbers=batch.numbers[i],
            positions=batch.positions[i],
            lattice=batch.lattice[i],
            periodic=batch.periodic[i],
        )
        for i in range(2)
    ]


def _lists(
    model: CNModel, systems: list[Structure], capacity: int | None = None
) -> list[NeighborList]:
    nbls = [
        build_neighborlist(s, model.cutoff, capacity=capacity) for s in systems
    ]
    if capacity is not None:
        return nbls
    largest = max(nbl.idx_i.shape[0] for nbl in nbls)
    return [
        build_neighborlist(s, model.cutoff, capacity=largest) for s in systems
    ]


@pytest.mark.parametrize("variant_name", REP_PRESETS)
@pytest.mark.parametrize(
    "dtype,atol", [(torch.double, 1e-12), (torch.float, 1e-5)]
)
def test_vmap_over_stacked_molecules(
    variant_name: str, dtype: torch.dtype, atol: float
) -> None:
    """`vmap` over stacked molecules + stacked `NeighborList`s matches loop."""
    model = PRESETS[variant_name]
    systems = _systems(dtype)
    nbls = _lists(model, systems)
    stacked_s, stacked_nbl = stack(systems), stack(nbls)

    out = torch.func.vmap(model, in_dims=0)(stacked_s, stacked_nbl)
    loop = torch.stack([model(s, n) for s, n in zip(systems, nbls)])
    torch.testing.assert_close(out, loop, atol=atol, rtol=0)
    assert (out[stacked_s.numbers == 0] == 0).all()

    if dtype == torch.double:

        def eval_mol(pos: Tensor, s: Structure, nbl: NeighborList) -> Tensor:
            return model(s.replace(positions=pos), nbl)

        def total(pos: Tensor, s: Structure, nbl: NeighborList) -> Tensor:
            return eval_mol(pos, s, nbl).sum()

        grad = torch.func.vmap(torch.func.grad(total, argnums=0))(
            stacked_s.positions, stacked_s, stacked_nbl
        )
        jac = torch.func.vmap(torch.func.jacrev(eval_mol, argnums=0))(
            stacked_s.positions, stacked_s, stacked_nbl
        )
        assert torch.isfinite(grad).all() and torch.isfinite(jac).all()
        assert (grad[stacked_s.numbers == 0] == 0).all()


def test_vmap_manual_list_reconstruction_matches_tree_stack() -> None:
    """Rebuilding `NeighborList.create` per lane matches `stack(nbls)`."""
    model = PRESETS["cn_d4"]
    systems = _systems(torch.double)
    nbls = _lists(model, systems)
    ref = nbls[0]
    stacked_tensors = tuple(
        torch.stack([getattr(nbl, name) for nbl in nbls])
        for name in ("idx_i", "idx_j", "shift", "mask")
    )

    def f(
        numbers: Tensor,
        positions: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        shift: Tensor,
        mask: Tensor,
    ) -> Tensor:
        nbl = NeighborList.create(
            idx_i,
            idx_j,
            shift,
            mask,
            build_positions=positions,
            build_real_mask=numbers != 0,
            cutoff=ref.cutoff,
            skin=ref.skin,
            overflow=False,
        )
        return model(Structure(numbers=numbers, positions=positions), nbl)

    stacked_s = stack(systems)
    manual = torch.func.vmap(f)(
        stacked_s.numbers, stacked_s.positions, *stacked_tensors
    )
    tree = torch.func.vmap(model, in_dims=0)(stacked_s, stack(nbls))
    torch.testing.assert_close(tree, manual, atol=1e-12, rtol=0)


def test_overflowed_list_is_rejected_before_vmap() -> None:
    model = PRESETS["cn_d3"]
    systems = _systems(torch.double)
    nbls = _lists(model, systems, capacity=4)
    assert nbls[0].overflow
    with pytest.raises(ValueError, match="overflow"):
        nbls[0].check_compatible(systems[0], model.cutoff)


@pytest.mark.parametrize("variant_name", REP_PRESETS)
def test_vmap_over_stacked_cells_values_and_gradients(
    variant_name: str,
) -> None:
    """`vmap` and `vmap(grad)` over stacked periodic cells & lists match loop."""
    model = PRESETS[variant_name]
    cells = _cells()
    nbls = _lists(model, cells)
    stacked_c, stacked_nbl = stack(cells), stack(nbls)
    assert stacked_c.lattice is not None

    out = torch.func.vmap(model, in_dims=0)(stacked_c, stacked_nbl)
    loop = torch.stack([model(c, n) for c, n in zip(cells, nbls)])
    torch.testing.assert_close(out, loop, atol=1e-12, rtol=0)
    assert (out[stacked_c.numbers == 0] == 0).all()

    def total(
        pos: Tensor, lat: Tensor, cell: Structure, nbl: NeighborList
    ) -> Tensor:
        return model(cell.replace(positions=pos, lattice=lat), nbl).sum()

    d_pos, d_lat = torch.func.vmap(torch.func.grad(total, argnums=(0, 1)))(
        stacked_c.positions, stacked_c.lattice, stacked_c, stacked_nbl
    )
    assert torch.isfinite(d_pos).all() and torch.isfinite(d_lat).all()

    for i, (cell, nbl) in enumerate(zip(cells, nbls)):
        assert cell.lattice is not None

        def single(pos: Tensor, lat: Tensor) -> Tensor:
            return model(cell.replace(positions=pos, lattice=lat), nbl).sum()

        e_pos, e_lat = torch.func.grad(single, argnums=(0, 1))(
            cell.positions, cell.lattice
        )
        torch.testing.assert_close(d_pos[i], e_pos, atol=1e-10, rtol=0)
        torch.testing.assert_close(d_lat[i], e_lat, atol=1e-10, rtol=0)


def test_vmap_vmapped_list_with_shared_structure_and_periodic() -> None:
    """Shared (unmapped) `Structure` / `periodic` with a `vmap`-batched
    `NeighborList` succeeds in `check_compatible`, `stale`, and `cn_d3`."""
    model = PRESETS["cn_d3"]

    # Molecular: shared `numbers`, vmapped `positions` and `NeighborList`.
    base_mol = _systems(torch.double)[0]
    mol_pos = torch.stack([base_mol.positions, base_mol.positions * 1.02])
    mol_frames = [base_mol.replace(positions=mol_pos[i]) for i in range(2)]
    mol_nbls = _lists(model, mol_frames)
    stacked_mol_nbl = stack(mol_nbls)

    def check_mol(pos: Tensor, nbl: NeighborList) -> Tensor:
        nbl.check_compatible(base_mol.replace(positions=pos), model.cutoff)
        return pos

    torch.func.vmap(check_mol)(mol_pos, stacked_mol_nbl)

    got_mol = torch.func.vmap(
        lambda pos, nbl: model(base_mol.replace(positions=pos), nbl)
    )(mol_pos, stacked_mol_nbl)
    want_mol = torch.stack([model(f, n) for f, n in zip(mol_frames, mol_nbls)])
    torch.testing.assert_close(got_mol, want_mol, atol=1e-12, rtol=0)

    # Periodic: shared `numbers` and `periodic`, vmapped `positions`,
    # `lattice`, and `NeighborList`.
    base_cell = _cells()[0]
    assert base_cell.lattice is not None
    cell_pos = torch.stack([base_cell.positions, base_cell.positions * 1.01])
    cell_lat = torch.stack([base_cell.lattice, base_cell.lattice * 1.01])
    cell_frames = [
        base_cell.replace(positions=cell_pos[i], lattice=cell_lat[i])
        for i in range(2)
    ]
    cell_nbls = _lists(model, cell_frames)
    stacked_cell_nbl = stack(cell_nbls)

    def check_cell(pos: Tensor, lat: Tensor, nbl: NeighborList) -> Tensor:
        nbl.check_compatible(
            base_cell.replace(positions=pos, lattice=lat), model.cutoff
        )
        return pos

    torch.func.vmap(check_cell)(cell_pos, cell_lat, stacked_cell_nbl)

    got_cell = torch.func.vmap(
        lambda pos, lat, nbl: model(
            base_cell.replace(positions=pos, lattice=lat), nbl
        )
    )(cell_pos, cell_lat, stacked_cell_nbl)
    want_cell = torch.stack(
        [model(f, n) for f, n in zip(cell_frames, cell_nbls)]
    )
    torch.testing.assert_close(got_cell, want_cell, atol=1e-12, rtol=0)

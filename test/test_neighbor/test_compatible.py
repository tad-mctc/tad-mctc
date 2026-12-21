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
Test `check_compatible` on `PeriodicShifts`, `NeighborList`, and
`TileTriangles`: which structure and cutoff each may be used with.

Periodic shifts may cover more axes than a structure is periodic along; a
neighbour list or tile-triangle index must match them exactly, since its
pair shifts already encode the axes it was built for.
"""

from __future__ import annotations

import pytest
import torch
from torch.autograd import forward_ad

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor.images import (
    PeriodicShifts,
    build_periodic_shifts,
)
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import load_structure

CUTOFF = 8.0

ALL_AXES = [True, True, True]
SLAB_AXES = [True, True, False]
INDEX_KINDS = ("list", "tiles")
DD64: DD = {"device": DEVICE, "dtype": torch.double}


def _cell(periodic: list[bool]) -> Structure:
    """A cubic cell, periodic along the axes `periodic` marks."""
    structure = load_structure("other", "periodic_cubic", DD64)
    mask = torch.tensor(periodic, device=DEVICE)
    return structure.replace(periodic=mask)


def _shifts_for(
    structure: Structure, periodic: list[bool], cutoff: float
) -> PeriodicShifts:
    assert structure.lattice is not None
    mask = torch.tensor(periodic, device=structure.positions.device)
    return build_periodic_shifts(structure.lattice, mask, cutoff)


def _build_index(
    kind: str, structure: Structure, cutoff: float, *, skin: float = 0.0
) -> NeighborList | TileTriangles:
    if kind == "list":
        return build_neighborlist(structure, cutoff, skin=skin)
    return TileTriangles.build(structure, cutoff, skin=skin)


def _index_for(
    kind: str, structure: Structure, periodic: list[bool], cutoff: float
) -> NeighborList | TileTriangles:
    mask = torch.tensor(periodic, device=structure.positions.device)
    return _build_index(kind, structure.replace(periodic=mask), cutoff)


########################################################################
# PeriodicShifts


def test_shifts_axes_cutoff_and_lattice_checks() -> None:
    """Matching or wider axes pass; missing axes, short cutoff, and missing
    lattice raise."""
    slab = _cell(SLAB_AXES)
    bulk = _cell(ALL_AXES)
    molecule = bulk.replace(lattice=None, periodic=None)

    _shifts_for(slab, SLAB_AXES, CUTOFF).check_compatible(slab, CUTOFF)
    _shifts_for(slab, ALL_AXES, CUTOFF).check_compatible(slab, CUTOFF)

    with pytest.raises(ValueError, match="periodic_axes"):
        _shifts_for(bulk, SLAB_AXES, CUTOFF).check_compatible(bulk, CUTOFF)
    with pytest.raises(ValueError, match="cutoff"):
        _shifts_for(bulk, ALL_AXES, CUTOFF / 2).check_compatible(bulk, CUTOFF)
    with pytest.raises(ValueError, match="lattice"):
        _shifts_for(bulk, ALL_AXES, CUTOFF).check_compatible(molecule, CUTOFF)


def test_shifts_cell_size_and_batch_checks() -> None:
    """Compressed cells need more rings than a larger cell's table; a smaller
    cell's table or a batch table covers the larger cell."""
    bulk = _cell(ALL_AXES)
    assert bulk.lattice is not None
    compressed = bulk.replace(
        positions=0.5 * bulk.positions, lattice=0.5 * bulk.lattice
    )
    batch = pack_structures([bulk, compressed])
    assert batch.lattice is not None and batch.periodic is not None

    bulk_shifts = _shifts_for(bulk, ALL_AXES, CUTOFF)
    with pytest.raises(ValueError, match="image rings"):
        bulk_shifts.check_compatible(compressed, CUTOFF)
    with pytest.raises(ValueError, match="image rings"):
        bulk_shifts.check_compatible(batch, CUTOFF)

    _shifts_for(compressed, ALL_AXES, CUTOFF).check_compatible(bulk, CUTOFF)
    build_periodic_shifts(
        batch.lattice, batch.periodic, CUTOFF
    ).check_compatible(batch, CUTOFF)


########################################################################
# NeighborList and TileTriangles


@pytest.mark.parametrize("kind", INDEX_KINDS)
def test_index_axes_cutoff_and_periodicity_checks(kind: str) -> None:
    """Matching axes pass; extra/missing axes, short or invalid cutoffs,
    and periodic/molecular mismatches raise."""
    slab = _cell(SLAB_AXES)
    bulk = _cell(ALL_AXES)
    molecule = bulk.replace(lattice=None, periodic=None)

    _index_for(kind, slab, SLAB_AXES, CUTOFF).check_compatible(slab, CUTOFF)

    with pytest.raises(ValueError, match="periodic_axes"):
        _index_for(kind, slab, ALL_AXES, CUTOFF).check_compatible(slab, CUTOFF)
    with pytest.raises(ValueError, match="periodic_axes"):
        _index_for(kind, bulk, SLAB_AXES, CUTOFF).check_compatible(bulk, CUTOFF)

    short = _index_for(kind, bulk, ALL_AXES, CUTOFF / 2)
    with pytest.raises(ValueError, match="cutoff"):
        short.check_compatible(bulk, CUTOFF)
    for bad in (-1.0, float("nan"), float("inf"), -float("inf"), True):
        with pytest.raises(ValueError, match="cutoff"):
            short.check_compatible(bulk, bad)

    with pytest.raises(ValueError, match="lattice"):
        _index_for(kind, bulk, ALL_AXES, CUTOFF).check_compatible(
            molecule, CUTOFF
        )
    mol_match = "molecular list" if kind == "list" else "molecular index"
    with pytest.raises(ValueError, match=mol_match):
        _build_index(kind, molecule, CUTOFF).check_compatible(bulk, CUTOFF)


def test_overflowed_list_raise() -> None:
    bulk = _cell(ALL_AXES)
    nbl = build_neighborlist(bulk, CUTOFF, capacity=1)
    assert nbl.overflow is True
    with pytest.raises(ValueError, match="overflow"):
        nbl.check_compatible(bulk, CUTOFF)


@pytest.mark.parametrize("kind", INDEX_KINDS)
def test_index_for_other_atoms_raise(kind: str) -> None:
    """An index serves only the atom layout it was built over."""
    bulk = _cell(ALL_AXES)
    batch = pack_structures([bulk, bulk])
    with pytest.raises(ValueError, match="shape"):
        _index_for(kind, bulk, ALL_AXES, CUTOFF).check_compatible(batch, CUTOFF)


@pytest.mark.parametrize("kind", INDEX_KINDS)
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("built", "current"), [(6, 0), (0, 6)])
def test_index_rejects_a_changed_real_atom_mask(
    kind: str, periodic: bool, built: int, current: int
) -> None:
    """Neither index may cross a real-atom/padding transition."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=torch.double,
    )
    lattice = 12.0 * torch.eye(3, dtype=torch.double) if periodic else None
    structure = Structure(
        numbers=torch.tensor([1, built, 8]),
        positions=positions,
        lattice=lattice,
    )
    changed = structure.replace(numbers=torch.tensor([1, current, 8]))

    index = _build_index(kind, structure, CUTOFF, skin=1.0)
    with pytest.raises(ValueError, match="real-atom mask"):
        index.check_compatible(changed, CUTOFF)
    assert index.stale(changed)


@pytest.mark.parametrize("kind", INDEX_KINDS)
def test_batched_index_real_mask_and_element_swap(kind: str) -> None:
    """A padding transition in one batch member invalidates the index;
    swapping nonzero elements keeps it compatible and fresh."""
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        ],
        dtype=torch.double,
    )
    batch = Structure(
        numbers=torch.tensor([[1, 6, 8], [1, 0, 8]]), positions=positions
    )
    changed = batch.replace(numbers=torch.tensor([[1, 0, 8], [1, 0, 8]]))
    idx_batch = _build_index(kind, batch, CUTOFF, skin=1.0)
    with pytest.raises(ValueError, match="real-atom mask"):
        idx_batch.check_compatible(changed, CUTOFF)
    assert idx_batch.stale(changed)

    bulk = _cell(ALL_AXES)
    swapped = bulk.replace(numbers=bulk.numbers.roll(1, dims=-1))
    assert bool((swapped.numbers != 0).all())
    idx_bulk = _build_index(kind, bulk, CUTOFF, skin=1.0)
    idx_bulk.check_compatible(swapped, CUTOFF)
    assert not idx_bulk.stale(swapped)


@pytest.mark.parametrize("kind", INDEX_KINDS)
def test_index_check_compatible_under_transforms(kind: str) -> None:
    """Non-differentiated `numbers`/`periodic` are still validated inside
    `jacrev` and `forward_ad`, while `vmap` over them skips host reads."""
    bulk = _cell(ALL_AXES)
    slab_mask = torch.tensor(SLAB_AXES, device=DEVICE)
    bad_nums = bulk.numbers.clone()
    bad_nums[0] = 0
    index = _build_index(kind, bulk, CUTOFF, skin=1.0)

    def ok_fn(pos: Tensor) -> Tensor:
        index.check_compatible(bulk.replace(positions=pos), CUTOFF)
        return pos.sum()

    def bad_mask_fn(pos: Tensor) -> Tensor:
        index.check_compatible(
            bulk.replace(positions=pos, numbers=bad_nums), CUTOFF
        )
        return pos.sum()

    def bad_axes_fn(pos: Tensor) -> Tensor:
        index.check_compatible(
            bulk.replace(positions=pos, periodic=slab_mask), CUTOFF
        )
        return pos.sum()

    assert torch.isfinite(torch.func.jacrev(ok_fn)(bulk.positions)).all()
    with pytest.raises(ValueError, match="real-atom mask"):
        torch.func.jacrev(bad_mask_fn)(bulk.positions)
    with pytest.raises(ValueError, match="periodic_axes"):
        torch.func.jacrev(bad_axes_fn)(bulk.positions)

    with forward_ad.dual_level():
        dual_pos = forward_ad.make_dual(
            bulk.positions, torch.ones_like(bulk.positions)
        )
        index.check_compatible(bulk.replace(positions=dual_pos), CUTOFF)
        with pytest.raises(ValueError, match="periodic_axes"):
            index.check_compatible(
                bulk.replace(positions=dual_pos, periodic=slab_mask), CUTOFF
            )

    def check_vmapped(nums: Tensor, per: Tensor) -> Tensor:
        index.check_compatible(bulk.replace(numbers=nums, periodic=per), CUTOFF)
        return bulk.positions.sum()

    assert bulk.periodic is not None
    out = torch.func.vmap(check_vmapped)(
        torch.stack([bulk.numbers, bad_nums]),
        torch.stack([bulk.periodic, slab_mask]),
    )
    assert out.shape == (2,)

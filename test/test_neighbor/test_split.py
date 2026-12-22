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
Test :func:`tad_mctc.neighbor.list.split_by_system`: the list of a batch,
split into the list of each system, is the list of that system built on its
own, for molecules and cells (shared or own lattice, mixed periodicity), and
runs under ``vmap`` over the systems.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.utils import _pytree as pytree

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.ncoord import cn_d3
from tad_mctc.neighbor.list import (
    NeighborList,
    build_neighborlist,
    split_by_system,
)
from tad_mctc.typing import DD

from ..conftest import DEVICE
from ..utils import load_structure

DD64: DD = {"device": DEVICE, "dtype": torch.double}

CUTOFF = 8.0


def _batch(kind: str) -> Structure:
    if kind == "molecules":
        return pack_structures(
            [
                load_structure("mb16_43", "SiH4", DD64),
                load_structure("mb16_43", "01", DD64),
                load_structure("mb16_43", "LiH", DD64),
            ]
        )
    if kind == "cells":
        return pack_structures(
            [
                load_structure("other", "periodic_triclinic", DD64),
                load_structure("other", "periodic_one_atom", DD64),
            ]
        )
    cell = load_structure("other", "periodic_triclinic", DD64)
    assert cell.lattice is not None
    moved = cell.positions + 0.3
    if kind == "shared lattice":
        return Structure(
            numbers=torch.stack([cell.numbers, cell.numbers]),
            positions=torch.stack([cell.positions, moved]),
            lattice=cell.lattice,
        )
    # "mixed periodicity": a bulk cell and a slab of it, one lattice each
    periodic = torch.tensor(
        [[True, True, True], [True, False, True]], device=DEVICE
    )
    return Structure(
        numbers=torch.stack([cell.numbers, cell.numbers]),
        positions=torch.stack([cell.positions, moved]),
        lattice=torch.stack([cell.lattice, cell.lattice]),
        periodic=periodic,
    )


def _system(value: Any, b: int) -> Any:
    return pytree.tree_map(lambda t: t[b], value)


def _pairs(nbl: NeighborList) -> set[tuple[int, int, tuple[int, ...]]]:
    """The pairs of a list, each in one orientation (which atom is
    ``idx_i`` is not specified)."""
    out = set()
    for i, j, s in zip(*nbl.real_entries()):
        shift = tuple(int(x) for x in s)
        pair = (int(i), int(j), shift)
        out.add(min(pair, (int(j), int(i), tuple(-x for x in shift))))
    return out


KINDS = ["molecules", "cells", "shared lattice", "mixed periodicity"]


@pytest.mark.parametrize("kind", KINDS)
def test_each_system_is_its_own_list(kind: str) -> None:
    batch = _batch(kind)
    n_system, nat = batch.numbers.shape
    split = split_by_system(build_neighborlist(batch, CUTOFF, skin=0.5))

    assert split.idx_i.shape[0] == n_system
    assert split.numbers_shape == (nat,)
    for b in range(n_system):
        system = Structure(
            numbers=batch.numbers[b],
            positions=batch.positions[b],
            lattice=(
                None
                if batch.lattice is None
                else batch.lattice.expand(n_system, 3, 3)[b]
            ),
            periodic=(
                None
                if batch.periodic is None
                else batch.periodic.expand(n_system, 3)[b]
            ),
        )
        alone = build_neighborlist(system, CUTOFF, skin=0.5)
        got = _system(split, b)

        assert _pairs(got) == _pairs(alone)
        assert got.periodic == alone.periodic
        assert (got.idx_i[~got.mask] == nat).all()
        assert (got.idx_j[~got.mask] == nat).all()
        got.check_compatible(system, CUTOFF)
        for name in ("build_lattice", "periodic_axes", "build_real_mask"):
            want = getattr(alone, name)
            have = getattr(got, name)
            assert (want is None) == (have is None)
            if want is not None:
                assert torch.equal(want, have)


def test_capacity() -> None:
    """By default, room for the system with the most pairs; a smaller
    capacity truncates and sets `overflow`; a least capacity pads."""
    nbl = build_neighborlist(_batch("molecules"), CUTOFF)
    split = split_by_system(nbl)
    most = int(split.mask.sum(-1).max())
    assert most <= split.idx_i.shape[-1] < 2 * most
    assert not split.overflow
    assert int(split.mask.sum()) == int(nbl.mask.sum())

    small = split_by_system(nbl, capacity=most - 1)
    assert small.overflow and small.idx_i.shape[-1] == most - 1
    assert torch.equal(
        small.mask.sum(-1), split.mask.sum(-1).clamp(max=most - 1)
    )

    with pytest.raises(ValueError, match="negative"):
        split_by_system(nbl, capacity=-1)

    # a least capacity pads the lists out to it, a smaller one does nothing
    wide = split_by_system(nbl, min_capacity=2 * most)
    assert wide.idx_i.shape[-1] == 2 * most
    assert torch.equal(wide.mask.sum(-1), split.mask.sum(-1))
    narrow = split_by_system(nbl, min_capacity=1)
    assert narrow.idx_i.shape[-1] == split.idx_i.shape[-1]


def test_vmap() -> None:
    """The coordination number of each system, under ``vmap`` with its
    list, is that of the batch with the list of the batch."""
    batch = _batch("cells")
    nbl = build_neighborlist(batch, 25.0)  # the default of `cn_d3`

    def cn(structure: Structure, pairs: NeighborList) -> torch.Tensor:
        return cn_d3(structure, pairs, mode="graph")

    got = torch.func.vmap(cn)(batch, split_by_system(nbl))
    want = cn_d3(batch, nbl)
    torch.testing.assert_close(got, want, atol=1e-12, rtol=0)


def test_not_a_batch() -> None:
    single = load_structure("mb16_43", "SiH4", DD64)
    with pytest.raises(ValueError, match="list of a batch"):
        split_by_system(build_neighborlist(single, CUTOFF))


def test_spacious_capacity_and_unknown_axes() -> None:
    """A capacity above the largest system pads the lists, and a periodic
    list that does not name its axes gives lists that do not either."""
    nbl = build_neighborlist(_batch("cells"), CUTOFF)
    reference = split_by_system(nbl)
    assert reference.periodic_axes is not None

    capacity = int(reference.mask.sum(-1).max()) + 5
    split = split_by_system(nbl.replace(periodic_axes=None), capacity=capacity)
    assert split.periodic_axes is None and not split.overflow
    assert split.idx_i.shape == (2, capacity)
    for b in range(2):
        assert _pairs(_system(split, b)) == _pairs(_system(reference, b))

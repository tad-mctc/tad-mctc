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
Test :mod:`tad_mctc.neighbor.triangles`: the triangles of a neighbour list
are those of a brute-force loop over all triples of atoms and images (no
neighbour list), each once, and the index is linear in the pairs, keeps its
shape over rebuilds and decodes under ``torch.compile`` and ``vmap``.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch
from torch.utils import _pytree as pytree

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor.list import (
    NeighborList,
    build_neighborlist,
    split_by_system,
)
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, hydrogens

Shift = tuple[int, int, int]
Point = tuple[int, Shift]
"""An atom and an image shift, compared lexicographically, as the index
orders its points."""

Triple = tuple[int, Point, Point]
"""``(centre, j, k)``: the centre atom, at no shift, and its two neighbours,
sorted."""


def _triple(centre: int, first: Point, second: Point) -> Triple:
    low, high = sorted([first, second])
    return (centre, low, high)


def _decode(code: int, base: int) -> Shift:
    """The shift of a code of the index, ``(s0 * base + s1) * base + s2``
    with digits of at most ``(base - 1) / 2`` in magnitude."""
    half = (base - 1) // 2
    digits = []
    for _ in range(3):
        digit = (code + half) % base - half
        digits.append(digit)
        code = (code - digit) // base
    return cast(Shift, tuple(reversed(digits)))


def _triangles(index: Triangles) -> list[Triple]:
    """Every triangle of the index, the shifts of its sides decoded."""
    chunk = index.chunk(0, index.capacity)
    valid = chunk.valid
    base = int(index.base)
    codes = index.code
    out = []
    for c, j, k, code_j, code_k in zip(
        chunk.idx_c[valid].tolist(),
        chunk.idx_j[valid].tolist(),
        chunk.idx_k[valid].tolist(),
        codes.index_select(0, chunk.side_cj[valid]).tolist(),
        codes.index_select(0, chunk.side_ck[valid]).tolist(),
    ):
        out.append(
            _triple(c, (j, _decode(code_j, base)), (k, _decode(code_k, base)))
        )
    return out


def _brute_force(
    positions: Tensor,
    lattice: Tensor | None,
    periodic: list[bool],
    cutoff: float,
    offset: int = 0,
) -> set[Triple]:
    """
    Every triangle of a system, from explicit lattice translations alone,
    no neighbour list: for each atom ``c`` of the central cell, its
    neighbours are the points ``(atom, shift)`` within `cutoff`, and a
    triangle is two of them larger than ``(c, 0)`` (*upward*) and within
    `cutoff` of each other. Atoms are numbered from `offset`. Asserts that
    no side lies within 1e-6 of the cutoff, so that the comparison cannot
    hinge on rounding.
    """
    nat = positions.shape[0]
    if lattice is None:
        lattice = torch.eye(3, dtype=positions.dtype, device=positions.device)
        periodic = [False, False, False]
    spread = float((positions[:, None] - positions[None]).norm(dim=-1).max())
    inverse = torch.linalg.inv(lattice)
    reach = [
        (
            int(torch.ceil((cutoff + spread) * inverse[:, axis].norm())) + 1
            if periodic[axis]
            else 0
        )
        for axis in range(3)
    ]
    shifts = [
        (a, b, c)
        for a in range(-reach[0], reach[0] + 1)
        for b in range(-reach[1], reach[1] + 1)
        for c in range(-reach[2], reach[2] + 1)
    ]
    translation = (
        torch.tensor(shifts, dtype=positions.dtype, device="cpu")
        @ lattice.cpu()
    )
    points = positions.cpu()[:, None, :] + translation[None]  # (nat, n, 3)

    result: set[Triple] = set()
    for c in range(nat):
        distance = (points - positions[c].cpu()).norm(dim=-1)
        assert not bool(((distance - cutoff).abs() < 1e-6).any())

        upward = [
            (atom, shift)
            for atom in range(nat)
            for n, shift in enumerate(shifts)
            if float(distance[atom, n]) <= cutoff
            and (atom, shift) > (c, (0, 0, 0))
        ]
        for p, (a, shift_a) in enumerate(upward):
            x_a = points[a, shifts.index(shift_a)]
            for b, shift_b in upward[p + 1 :]:
                third = float((x_a - points[b, shifts.index(shift_b)]).norm())
                assert abs(third - cutoff) >= 1e-6
                if third <= cutoff:
                    result.add(
                        _triple(
                            c + offset,
                            (a + offset, shift_a),
                            (b + offset, shift_b),
                        )
                    )
    return result


def _random_positions(nat: int, density: float, seed: int, dd: DD) -> Tensor:
    edge = (nat / density) ** (1.0 / 3.0)
    generator = torch.Generator().manual_seed(seed)
    positions = torch.rand(nat, 3, generator=generator, device="cpu")
    return positions.to(**dd) * edge


def _fcc_cell(dd: DD) -> tuple[Tensor, Tensor]:
    """Two atoms in an fcc primitive cell: pairs between the atoms and
    between images of each atom."""
    a = 2.6
    positions = torch.tensor([[0.0, 0.0, 0.0], [a, a, a]], **dd)
    lattice = torch.tensor([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]], **dd) * 2.0
    return positions, lattice


def _triclinic_cell(dd: DD) -> tuple[Tensor, Tensor]:
    """Four atoms in a triclinic cell, the last one outside of it."""
    positions = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [2.0, 0.5, 1.0],
            [-3.0, 4.0, 1.5],
            [9.5, 2.5, 7.0],
        ],
        **dd,
    )
    lattice = torch.tensor(
        [[7.0, 0.0, 0.0], [1.5, 6.5, 0.0], [0.8, 1.2, 7.5]], **dd
    )
    return positions, lattice


def _small_and_larger_cell(dd: DD) -> tuple[Structure, Structure]:
    """A 2-atom and a 3-atom cell with different lattices: packed, the
    first carries one padding atom."""
    small = hydrogens(
        torch.tensor([[0.3, 0.2, 0.1], [2.1, 1.7, 2.9]], **dd),
        lattice=torch.tensor(
            [[5.0, 0.0, 0.0], [0.5, 5.5, 0.0], [0.3, 0.4, 6.0]], **dd
        ),
    )
    larger = hydrogens(
        torch.tensor(
            [[0.0, 0.1, 0.2], [2.5, 2.4, 2.6], [-1.0, 3.5, 4.0]], **dd
        ),
        lattice=torch.tensor(
            [[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [1.0, 1.0, 5.0]], **dd
        ),
    )
    return small, larger


DD64: DD = {"device": DEVICE, "dtype": torch.double}


def test_molecule_matches_brute_force() -> None:
    """A molecular triangle of atoms ``a < b < c`` once, with ``a`` as the
    centre."""
    positions = _random_positions(30, density=0.05, seed=1, dd=DD64)
    cutoff = 8.0
    expected = _brute_force(positions, None, [False] * 3, cutoff)
    assert len(expected) > 0, "box too sparse to exercise any triangles"

    nbl = build_neighborlist(hydrogens(positions), cutoff=cutoff, tile=16)
    got = _triangles(Triangles.build(nbl))
    assert len(got) == len(set(got)), "a triangle was listed twice"
    assert set(got) == expected


def _cell(name: str) -> tuple[Structure, list[bool], float]:
    if name == "one atom":
        positions = torch.tensor([[0.3, 0.2, 0.1]], **DD64)
        lattice = torch.eye(3, **DD64) * 5.0
        return hydrogens(positions, lattice=lattice), [True] * 3, 7.3
    if name == "fcc":
        positions, lattice = _fcc_cell(DD64)
        return hydrogens(positions, lattice=lattice), [True] * 3, 8.3
    if name == "slab":
        positions = torch.tensor(
            [[0.1, 0.2, 0.0], [2.0, 1.5, 1.2], [3.5, 3.0, -1.4]], **DD64
        )
        lattice = torch.tensor(
            [[5.0, 0.0, 0.0], [1.0, 5.5, 0.0], [0.0, 0.0, 20.0]], **DD64
        )
        periodic = torch.tensor([True, True, False], device=DEVICE)
        structure = hydrogens(positions, lattice=lattice, periodic=periodic)
        return structure, [True, True, False], 7.1
    positions, lattice = _triclinic_cell(DD64)
    return hydrogens(positions, lattice=lattice), [True] * 3, 8.1


@pytest.mark.parametrize("name", ["one atom", "fcc", "triclinic", "slab"])
def test_cell_matches_brute_force(name: str) -> None:
    """The triangles of a cell, also of images of one atom (an entry of an
    atom with itself stands for the images at ``+S`` and ``-S``), and of an
    atom outside the cell, each once."""
    structure, periodic, cutoff = _cell(name)
    assert structure.lattice is not None
    expected = _brute_force(
        structure.positions, structure.lattice, periodic, cutoff
    )
    assert len(expected) > 0

    nbl = build_neighborlist(structure, cutoff=cutoff, tile=16)
    if name == "fcc":
        real = nbl.mask
        assert bool((nbl.idx_i[real] == nbl.idx_j[real]).any()), "self-image"
    got = _triangles(Triangles.build(nbl))
    assert len(got) == len(set(got)), "a triangle was listed twice"
    assert set(got) == expected
    if name == "slab":
        assert all(j[1][2] == 0 and k[1][2] == 0 for _, j, k in got)


def test_one_per_translation_class() -> None:
    """A triangle is three points up to a common lattice translation:
    moved so that its smallest point is at the origin, no two coincide,
    whichever atom is the centre."""
    for positions, lattice in (_fcc_cell(DD64), _triclinic_cell(DD64)):
        structure = hydrogens(positions, lattice=lattice)
        nbl = build_neighborlist(structure, cutoff=8.1, tile=16)

        classes = []
        for c, j, k in _triangles(Triangles.build(nbl)):
            points = sorted([(c, (0, 0, 0)), j, k])
            origin = points[0][1]
            classes.append(
                tuple(
                    (atom, tuple(s - o for s, o in zip(shift, origin)))
                    for atom, shift in points
                )
            )
        assert len(classes) > 0
        assert len(classes) == len(set(classes))


def _within(
    structure: Structure, triangles: list[Triple], cutoff: float
) -> set[Triple]:
    """The triangles with all three sides within `cutoff`."""
    positions = structure.positions.reshape(-1, 3).cpu()
    lattice = structure.lattice
    assert lattice is not None
    lattice = lattice.cpu()

    def point(atom: int, shift: Shift) -> Tensor:
        return (
            positions[atom]
            + torch.tensor(shift, dtype=lattice.dtype, device="cpu") @ lattice
        )

    out = set()
    for c, (j, sj), (k, sk) in triangles:
        x_c, x_j, x_k = point(c, (0, 0, 0)), point(j, sj), point(k, sk)
        sides = [(x_c - x_j).norm(), (x_c - x_k).norm(), (x_j - x_k).norm()]
        if all(float(side) <= cutoff for side in sides):
            out.add((c, (j, sj), (k, sk)))
    return out


def test_skinned_list_holds_the_exact_triangles() -> None:
    """A list built with a skin has more triangles; those within the cutoff
    are the triangles of the exact list (a consumer masks the others)."""
    positions, lattice = _triclinic_cell(DD64)
    structure = hydrogens(positions, lattice=lattice)
    cutoff = 8.1
    exact = build_neighborlist(structure, cutoff=cutoff, tile=16)
    skinned = build_neighborlist(structure, cutoff=cutoff, tile=16, skin=3.0)

    wider = _triangles(Triangles.build(skinned))
    want = set(_triangles(Triangles.build(exact)))
    assert len(wider) > len(want)
    assert _within(structure, wider, cutoff) == want


def test_batch_of_cells_of_different_sizes() -> None:
    """A 2-atom and a 3-atom cell, each with its own lattice: the
    triangles of each system, numbered ``b * nat + i``; none touches the
    padding atom (flat index 2)."""
    small, larger = _small_and_larger_cell(DD64)
    cutoff = 7.1
    expected = set()
    for b, system in enumerate((small, larger)):
        assert system.lattice is not None
        expected |= _brute_force(
            system.positions, system.lattice, [True] * 3, cutoff, offset=3 * b
        )
    assert len(expected) > 0

    batch = pack_structures([small, larger])
    assert batch.numbers.tolist() == [[1, 1, 0], [1, 1, 1]]
    got = _triangles(
        Triangles.build(build_neighborlist(batch, cutoff, tile=16))
    )
    assert len(got) == len(set(got))
    assert set(got) == expected
    assert all(2 not in (c, j[0], k[0]) for c, j, k in got)


def test_molecule_in_a_batch_of_cells() -> None:
    """A molecule packed next to a cell (no periodic axis) has exactly its
    molecular triangles, all at zero shifts."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.2, 0.1], [0.3, 2.0, 1.1]], **DD64
    )
    as_cell = hydrogens(
        positions,
        lattice=torch.eye(3, **DD64),
        periodic=torch.tensor([False] * 3, device=DEVICE),
    )
    _, cell = _small_and_larger_cell(DD64)
    assert cell.lattice is not None
    cutoff = 7.1

    molecule = _brute_force(positions, None, [False] * 3, cutoff)
    assert len(molecule) > 0
    periodic = _brute_force(
        cell.positions, cell.lattice, [True] * 3, cutoff, offset=3
    )
    batch = pack_structures([as_cell, cell])
    got = _triangles(
        Triangles.build(build_neighborlist(batch, cutoff, tile=16))
    )
    assert len(got) == len(set(got))
    assert set(got) == molecule | periodic


def _index() -> tuple[NeighborList, Triangles]:
    """Two atoms in a small, skewed cell: many candidates, most of images
    of one atom, also of the centre itself."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], **DD64)
    lattice = torch.tensor(
        [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]], **DD64
    )
    nbl = build_neighborlist(hydrogens(positions, lattice=lattice), 9.0)
    return nbl, Triangles.build(nbl)


def test_chunks_cover_the_candidates() -> None:
    """Chunks of any size enumerate the candidates of one chunk."""
    _, triangles = _index()
    whole = triangles.chunk(0, triangles.capacity)
    size = 1000
    parts = [
        triangles.chunk(start, min(size, triangles.capacity - start))
        for start in range(0, triangles.capacity, size)
    ]
    assert len(parts) > 1
    for field in whole._fields:
        joined = torch.cat([getattr(part, field) for part in parts])
        assert torch.equal(joined, getattr(whole, field))


def test_index_is_linear_in_the_pairs() -> None:
    """Every array of the index has the size of the list, whatever the
    number of candidates; slots and atoms as narrow as the list's."""
    nbl, triangles = _index()
    n_slot = nbl.idx_i.shape[0]
    assert triangles.capacity > 3 * n_slot
    for name in ("slot", "centre", "other", "code", "key"):
        assert getattr(triangles, name).shape[0] == n_slot
    assert triangles.first.shape[0] == n_slot + 1
    for name in ("slot", "centre", "other"):
        assert getattr(triangles, name).dtype == nbl.idx_i.dtype
    chunk = triangles.chunk(0, 8)
    assert all(field.dtype == torch.long for field in chunk[:-1])


def _jittered(structure: Structure, seed: int, size: float) -> Structure:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(
        structure.positions.shape, generator=generator, device="cpu"
    )
    return structure.replace(
        positions=structure.positions + size * noise.to(**DD64)
    )


def test_shape_kept_over_rebuilds() -> None:
    """Rebuilt after the atoms moved a little, with the capacity of the
    first build (and a margin) pinned, as over a molecular dynamics, the
    index has the same shape; the list keeps its capacity by itself (it is
    rounded up)."""
    _, lattice = _triclinic_cell(DD64)
    fractions = torch.rand(
        16, 3, generator=torch.Generator().manual_seed(5), device="cpu"
    )
    structure = hydrogens(fractions.to(**DD64) @ lattice, lattice=lattice)
    first = Triangles.build(build_neighborlist(structure, 8.1))
    capacity = first.capacity + first.capacity // 8

    shapes = set()
    for seed in range(4):
        moved = _jittered(structure, seed, 0.02)
        nbl = build_neighborlist(moved, 8.1)
        triangles = Triangles.build(nbl, capacity=capacity)
        shapes.add((triangles.slot.shape[0], triangles.capacity))
    assert len(shapes) == 1


def test_given_capacity() -> None:
    """A larger capacity gives the same triangles; a smaller one than the
    candidates raises, instead of losing triangles."""
    nbl, triangles = _index()
    total = int(triangles.first[-1])
    wider = Triangles.build(nbl, capacity=triangles.capacity + 777)
    assert wider.capacity == triangles.capacity + 777
    assert sorted(_triangles(wider)) == sorted(_triangles(triangles))
    with pytest.raises(ValueError, match="candidate triangles"):
        Triangles.build(nbl, capacity=total - 1)


def test_from_bare_pairs() -> None:
    """From the real pairs of a list, without it, in the list's own narrow
    integer types, the index has the same triangles; its slots number the
    given pairs."""
    nbl, triangles = _index()
    i, j, shift = nbl.real_entries()
    assert i.dtype == torch.int32 and shift.dtype == torch.int16
    bare = Triangles.from_pairs(i, j, shift, n_point=nbl.numbers_shape[-1])
    assert bare.pairs is None
    assert bare.slot.shape[0] == i.shape[0]
    assert sorted(_triangles(bare)) == sorted(_triangles(triangles))
    with pytest.raises(TypeError, match="bare pairs"):
        bare.stale(hydrogens(torch.zeros(2, 3, **DD64)))


def test_reversed_pairs() -> None:
    """A pair given the other way round, with the negated shift, is the
    same pair: the same triangles."""
    nbl, triangles = _index()
    i, j, shift = nbl.real_entries()
    generator = torch.Generator().manual_seed(3)
    turn = torch.rand(i.shape, generator=generator, device="cpu") < 0.5
    turn = turn.to(DEVICE)
    assert bool(turn.any()) and not bool(turn.all())
    turned = Triangles.from_pairs(
        torch.where(turn, j, i),
        torch.where(turn, i, j),
        torch.where(turn[:, None], -shift, shift),
        n_point=nbl.numbers_shape[-1],
    )
    assert sorted(_triangles(turned)) == sorted(_triangles(triangles))


def test_bare_pairs_are_checked() -> None:
    """Points outside ``[0, n_point)`` raise: the key of ``(0, 5)`` of
    three points is that of ``(1, 2)``, a false closing side. So do points
    that are not integers."""
    i = torch.tensor([0, 0, 0], device=DEVICE)
    for j in ([1, 2, 5], [1, 2, -1]):
        with pytest.raises(ValueError, match=r"in \[0, 3\)"):
            Triangles.from_pairs(
                i, torch.tensor(j, device=DEVICE), None, n_point=3
            )
    with pytest.raises(TypeError, match="'idx_j' must be integers"):
        Triangles.from_pairs(i, i + 1.5, None, n_point=3)
    with pytest.raises(TypeError, match="'shift' must be integers"):
        Triangles.from_pairs(
            i, i + 1, torch.zeros(3, 3, device=DEVICE), n_point=3
        )


def test_keys_beyond_32_bits() -> None:
    """Points numbered so high that the keys of their pairs exceed 32 bits,
    from `int32` indices."""
    n_point = 100_000
    a, b, c = 50_000, 50_001, 99_999
    assert a * n_point > 2**31
    i = torch.tensor([a, a, b], dtype=torch.int32, device=DEVICE)
    j = torch.tensor([c, b, c], dtype=torch.int32, device=DEVICE)
    index = Triangles.from_pairs(i, j, None, n_point=n_point)
    assert _triangles(index) == [(a, (b, (0, 0, 0)), (c, (0, 0, 0)))]


def test_no_pairs() -> None:
    """Without pairs there are no candidates: the default capacity is zero
    and the chunk empty; a positive capacity, or a chunk of candidates,
    raises."""
    empty = torch.empty(0, dtype=torch.int32, device=DEVICE)
    index = Triangles.from_pairs(empty, empty, None, n_point=3)
    assert index.capacity == 0
    assert index.chunk(0, 0).valid.shape == (0,)
    with pytest.raises(ValueError, match="only an empty chunk"):
        index.chunk(0, 4)
    with pytest.raises(ValueError, match="no slots"):
        Triangles.from_pairs(empty, empty, None, n_point=3, capacity=32)

    apart = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], **DD64)
    nbl = build_neighborlist(hydrogens(apart), 5.0)
    assert nbl.idx_i.shape[0] == 0
    assert Triangles.build(nbl).capacity == 0


def test_chunk_bounds() -> None:
    """Candidates past the end, also past the capacity, are not valid; a
    negative start or size raises."""
    _, triangles = _index()
    beyond = triangles.chunk(triangles.capacity - 3, 10)
    total = int(triangles.first[-1])
    assert beyond.valid.tolist() == [
        n < total for n in range(triangles.capacity - 3, triangles.capacity + 7)
    ]
    for start, size in ((-1, 4), (0, -1)):
        with pytest.raises(ValueError, match="non-negative"):
            triangles.chunk(start, size)


def _sides_contract(nbl: NeighborList, index: Triangles) -> None:
    """
    What a consumer relies on: the sides of each triangle are the entries
    of its pairs, from the smaller point, the closing side from ``j`` to
    ``k`` at the difference of the shifts of the other two; and each entry
    is its slot of the list, in one direction or the other.
    """
    chunk = index.chunk(0, index.capacity)
    valid = chunk.valid
    assert bool(valid.any())
    c, j, k = chunk.idx_c[valid], chunk.idx_j[valid], chunk.idx_k[valid]
    cj, ck, jk = (
        chunk.side_cj[valid],
        chunk.side_ck[valid],
        chunk.side_jk[valid],
    )
    for side, low, high in ((cj, c, j), (ck, c, k), (jk, j, k)):
        assert torch.equal(index.centre[side].long(), low)
        assert torch.equal(index.other[side].long(), high)
    if index.periodic:
        assert torch.equal(index.code[jk], index.code[ck] - index.code[cj])
    else:
        assert bool((j < k).all())

    # each real entry is its slot, as it is or reversed
    real = index.key < torch.iinfo(torch.long).max
    slot = index.slot[real]
    i_of, j_of = nbl.idx_i[slot].long(), nbl.idx_j[slot].long()
    base = int(index.base)
    shift = nbl.shift[slot].long()
    code = (shift[:, 0] * base + shift[:, 1]) * base + shift[:, 2]
    centre, other, mine = (
        index.centre[real],
        index.other[real],
        index.code[real],
    )
    as_is = (i_of == centre) & (j_of == other)
    reversed_ = (i_of == other) & (j_of == centre)
    if index.periodic:
        as_is = as_is & (code == mine)
        reversed_ = reversed_ & (code == -mine)
    assert bool((as_is | reversed_).all())
    assert int(real.sum()) == int(nbl.mask.sum())

    # the documented rule: as its slot exactly if the slot starts at the
    # centre and, for an atom with its own image, its shift is forward
    rule = (i_of == centre) & ((i_of != j_of) | (code > 0))
    assert torch.equal(as_is, rule)
    assert bool((i_of == j_of).any()) == index.periodic


def test_sides_of_a_cell() -> None:
    nbl, triangles = _index()
    _sides_contract(nbl, triangles)


def test_sides_of_a_molecule() -> None:
    positions = _random_positions(20, 0.05, 1, DD64)
    nbl = build_neighborlist(hydrogens(positions), 7.1)
    _sides_contract(nbl, Triangles.build(nbl))


def test_too_wide_shifts_raise() -> None:
    """Keys that do not fit into 64 bits raise, instead of colliding, and
    points that do not fit into 32 bits, as in the list."""
    idx = torch.tensor([0], device=DEVICE)
    shift = torch.tensor([[100_000, 0, 0]], device=DEVICE)
    with pytest.raises(ValueError, match="64-bit"):
        Triangles.from_pairs(idx, idx + 1, shift, n_point=1_000_000)
    with pytest.raises(ValueError, match="32-bit"):
        Triangles.from_pairs(idx, idx + 1, None, n_point=2**31)


def test_stale_and_compatible_are_the_lists() -> None:
    """Valid exactly as long as its list."""
    positions, lattice = _triclinic_cell(DD64)
    structure = hydrogens(positions, lattice=lattice)
    triangles = Triangles.build(build_neighborlist(structure, 8.1, skin=1.0))
    assert not bool(triangles.stale(structure))
    assert bool(triangles.stale(_jittered(structure, 0, 2.0)))
    triangles.check_compatible(structure, 8.1)
    with pytest.raises(ValueError):
        triangles.check_compatible(structure, 9.5)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_chunk_compiles() -> None:
    """Decoding a chunk is fixed-shape tensor algebra: it traces with
    ``fullgraph=True`` and gives the eager chunk."""
    _, triangles = _index()

    def decode(index: Triangles) -> tuple[Tensor, ...]:
        return tuple(index.chunk(0, index.capacity))

    compiled = compile_fullgraph(decode)
    for want, got in zip(decode(triangles), compiled(triangles)):
        assert torch.equal(want, got)


def _stacked_batch(kind: str) -> Structure:
    if kind == "cells":
        return pack_structures(list(_small_and_larger_cell(DD64)))
    return pack_structures(
        [
            hydrogens(_random_positions(nat, 0.05, seed, DD64))
            for seed, nat in enumerate((12, 20))
        ]
    )


@pytest.mark.parametrize("kind", ["molecules", "cells"])
def test_stacked_lists(kind: str) -> None:
    """The index of the stacked lists of the systems of a batch holds, for
    each system, the triangles of its own list, at one capacity, and decodes
    under ``vmap`` as each system on its own."""
    split = split_by_system(build_neighborlist(_stacked_batch(kind), 7.1))
    stacked = Triangles.build(split)
    assert stacked.slot.shape == split.idx_i.shape

    def decode(index: Triangles) -> tuple[Tensor, ...]:
        return tuple(index.chunk(0, stacked.capacity))

    batched = torch.func.vmap(decode)(stacked)
    for b in range(split.idx_i.shape[0]):
        alone = Triangles.build(pytree.tree_map(lambda t: t[b], split))
        mine = pytree.tree_map(lambda t: t[b], stacked)
        assert len(_triangles(alone)) > 0
        assert sorted(_triangles(mine)) == sorted(_triangles(alone))
        for want, got in zip(decode(mine), batched):
            assert torch.equal(want, got[b])

    most = int(stacked.first[:, -1].max())
    with pytest.raises(ValueError, match="candidate triangles"):
        Triangles.build(split, capacity=most - 1)


def test_stacked_with_a_system_without_pairs() -> None:
    """A system without pairs next to a dense cell: no triangles of its
    own, the cell's all."""
    apart = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]], **DD64),
        lattice=60.0 * torch.eye(3, **DD64),
    )
    _, cell = _small_and_larger_cell(DD64)
    split = split_by_system(
        build_neighborlist(pack_structures([apart, cell]), 7.1)
    )
    assert int(split.mask[0].sum()) == 0
    stacked = Triangles.build(split)
    empty, dense = (
        pytree.tree_map(lambda t, b=b: t[b], stacked) for b in range(2)
    )
    assert _triangles(empty) == []
    alone = Triangles.build(pytree.tree_map(lambda t: t[1], split))
    assert sorted(_triangles(dense)) == sorted(_triangles(alone))
    assert len(_triangles(alone)) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu() -> None:
    """The same triangles on CUDA as on the CPU."""
    dd: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    positions, lattice = _triclinic_cell(dd)
    cpu = hydrogens(positions, lattice=lattice)
    cuda = hydrogens(positions.cuda(), lattice=lattice.cuda())
    on_cpu = _triangles(Triangles.build(build_neighborlist(cpu, 8.1)))
    on_cuda = _triangles(Triangles.build(build_neighborlist(cuda, 8.1)))
    assert len(on_cpu) > 0
    assert sorted(on_cuda) == sorted(on_cpu)

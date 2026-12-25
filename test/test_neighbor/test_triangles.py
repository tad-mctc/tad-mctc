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

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch.utils import _pytree as pytree

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor._backends import native as _native
from tad_mctc.neighbor.list import (
    NeighborList,
    build_neighborlist,
    split_by_system,
)
from tad_mctc.neighbor.triangles import (
    TriangleChunk,
    Triangles,
    _triangle_candidates,
    _triangles_native,
)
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


# the native extension decodes on a CPU only
cpu_only = pytest.mark.skipif(
    DEVICE is not None, reason="The native extension is CPU-only."
)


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


def _index(cutoff: float = 9.0) -> tuple[NeighborList, Triangles]:
    """Two atoms in a small, skewed cell: many candidates, most of images
    of one atom, also of the centre itself."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], **DD64)
    lattice = torch.tensor(
        [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]], **DD64
    )
    nbl = build_neighborlist(hydrogens(positions, lattice=lattice), cutoff)
    return nbl, Triangles.build(nbl)


def _chunk_ranges(index: Triangles) -> list[tuple[int, int]]:
    """Boundary-spanning `(start, size)` ranges for chunk parity tests."""
    total = int(index.first[-1])
    return [(0, 0)] + [
        (start, size)
        for size in (1, 7, 100, index.capacity + 10)
        for start in (0, 5, total // 2 + 1, total - 3, total, total + 4)
        if total > 0 and start >= 0
    ]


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
    given pairs, padded as given, or rounded up, and fewer slots than pairs
    raise."""
    nbl, triangles = _index()
    i, j, shift = nbl.real_entries()
    assert i.dtype == torch.int32 and shift.dtype == torch.int16
    n_point = nbl.numbers_shape[-1]
    bare = Triangles.from_pairs(i, j, shift, n_point=n_point)
    assert bare.pairs is None
    assert bare.slot.shape[0] >= i.shape[0]
    assert sorted(_triangles(bare)) == sorted(_triangles(triangles))
    assert sorted(bare.slot[: i.shape[0]].tolist()) == list(range(len(i)))

    wider = Triangles.from_pairs(
        i, j, shift, n_point=n_point, n_slot=i.shape[0] + 7
    )
    assert wider.slot.shape[0] == i.shape[0] + 7
    assert sorted(_triangles(wider)) == sorted(_triangles(triangles))
    with pytest.raises(ValueError, match="slots"):
        Triangles.from_pairs(
            i, j, shift, n_point=n_point, n_slot=i.shape[0] - 1
        )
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
    three points is that of ``(1, 2)``, a false closing side. So do systems
    outside ``[0, n_system)``, and points that are not integers."""
    i = torch.tensor([0, 0, 0], device=DEVICE)
    for j in ([1, 2, 5], [1, 2, -1]):
        with pytest.raises(ValueError, match=r"in \[0, 3\)"):
            Triangles.from_pairs(
                i, torch.tensor(j, device=DEVICE), None, n_point=3
            )
    # Without `n_system`, all pairs are expected in one system.
    for first, given in ((0, {}), (1, {"n_system": 3}), (-1, {"n_system": 3})):
        system = torch.arange(first, first + 3, device=DEVICE)
        with pytest.raises(ValueError, match="The systems of the pairs"):
            Triangles.from_pairs(
                i, i + 1, None, n_point=3, n_slot=4, system=system, **given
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


def _compact_index(name: str) -> Triangles:
    if name == "cell":
        return _index()[1]
    if name == "bare pairs":
        nbl, _ = _index()
        i, j, shift = nbl.real_entries()
        return Triangles.from_pairs(i, j, shift, n_point=nbl.numbers_shape[-1])
    if name == "no pairs":
        empty = torch.empty(0, dtype=torch.int32, device=DEVICE)
        return Triangles.from_pairs(empty, empty, None, n_point=3)
    positions = _random_positions(30, density=0.05, seed=1, dd=DD64)
    nbl = build_neighborlist(hydrogens(positions), cutoff=8.0, tile=16)
    return Triangles.build(nbl)


@pytest.mark.parametrize(
    "native", [False, pytest.param(True, marks=pytest.mark.native)]
)
@pytest.mark.parametrize("name", ["cell", "molecule", "bare pairs", "no pairs"])
def test_compact_chunks(name: str, native: bool) -> None:
    """
    A compact chunk holds the valid candidates of the chunk, in their
    order, on the Python path and decoded by the native extension: for
    chunks from the start, from within the candidates of an entry, and at
    and beyond the end. The cell has many entries of an atom with its own
    images, and a closing side of such an entry for most candidates.
    """
    index = _compact_index(name)
    for start, size in _chunk_ranges(index):
        candidates = index.chunk(start, size)
        keep = candidates.valid.nonzero().squeeze(-1)
        got = index.chunk(start, size, compact=True)
        assert bool(got.valid.all())
        for field, value in zip(TriangleChunk._fields, candidates):
            assert torch.equal(getattr(got, field), value.index_select(0, keep))


@cpu_only
@pytest.mark.native
@pytest.mark.parametrize("name", ["cell", "molecule", "bare pairs"])
def test_native_chunks(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Decoded by the native extension, the candidates of a chunk, triangles
    or not, are those of the Python path, value for value: from the start,
    from within the candidates of an entry, and at and beyond the end.
    """
    index = _compact_index(name)
    ranges = _chunk_ranges(index)
    assert _native.is_available()
    native = [index.chunk(start, size) for start, size in ranges]
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    assert not _native.is_available()
    for (start, size), got in zip(ranges, native):
        want = index.chunk(start, size)
        for field in TriangleChunk._fields:
            assert torch.equal(getattr(got, field), getattr(want, field))


@cpu_only
@pytest.mark.native
@pytest.mark.usefixtures("restore_torch_state")
def test_native_compact_chunk_on_threads() -> None:
    """Decoded by the native extension on several threads, each writing a
    part of the candidates, a compact chunk is the same as on one."""
    _, index = _index(cutoff=11.0)
    assert int(index.first[-1]) > 4 * 16384, "too few for four threads"

    torch.set_num_threads(1)
    one = index.chunk(0, index.capacity, compact=True)
    torch.set_num_threads(4)
    several = index.chunk(0, index.capacity, compact=True)
    for field in TriangleChunk._fields:
        assert torch.equal(getattr(several, field), getattr(one, field))


@cpu_only
@pytest.mark.native
def test_native_compact_chunk_under_jacrev() -> None:
    """Built under ``torch.func.jacrev``, the index is wrapped like the
    transform's tensors; the native extension decodes the triangles of the
    plain index underneath, the same as outside the transform."""
    nbl, index = _index()
    expected = index.chunk(0, index.capacity, compact=True)
    chunks = []

    def f(x: Tensor) -> Tensor:
        inner = Triangles.build(nbl)
        assert torch._C._functorch.is_gradtrackingtensor(inner.first)
        chunk = inner.chunk(0, inner.capacity, compact=True)
        chunks.append(chunk)
        return x * chunk.idx_c.sum()

    x = torch.ones((), **DD64)
    assert float(torch.func.jacrev(f)(x)) == float(expected.idx_c.sum())
    for field in TriangleChunk._fields:
        assert torch.equal(getattr(chunks[0], field), getattr(expected, field))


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


def _assert_native_chunk_compiles(
    fn: Callable[[Triangles], tuple[Tensor, ...]],
    triangles: Triangles,
    expected: tuple[Tensor, ...],
) -> None:
    """Assert `fn(triangles)` compiles with `tad_mctc.triangle_candidates` in
    the FX graph and matches `expected` exactly."""
    graphs: list[str] = []

    def backend(gm: torch.fx.GraphModule, _: list[Tensor]) -> object:
        graphs.append(str(gm.graph))
        return gm.forward

    got = torch.compile(fn, backend=backend, fullgraph=True)(triangles)
    assert any("tad_mctc.triangle_candidates" in graph for graph in graphs)
    for value, want in zip(got, expected):
        assert torch.equal(value, want)


@cpu_only
@requires_compile
@pytest.mark.native
@pytest.mark.usefixtures("reset_dynamo")
def test_native_chunk_compiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``torch.compile(fullgraph=True)``, chunk decoding emits the
    native custom operator and matches the Python path."""
    _, triangles = _index()

    def decode(index: Triangles) -> tuple[Tensor, ...]:
        return tuple(index.chunk(0, index.capacity))

    with monkeypatch.context() as mp:
        mp.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
        want = decode(triangles)

    _assert_native_chunk_compiles(decode, triangles, want)


@cpu_only
@requires_compile
@pytest.mark.native
@pytest.mark.parametrize("kind", ["molecules", "cells"])
@pytest.mark.usefixtures("reset_dynamo")
def test_native_stacked_chunk_compiles(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under ``torch.compile(vmap(...), fullgraph=True)``, a stacked index
    uses the custom operator's ``vmap`` rule and matches the Python path."""
    split = split_by_system(build_neighborlist(_stacked_batch(kind), 7.1))
    stacked = Triangles.build(split)

    def decode(index: Triangles) -> tuple[Tensor, ...]:
        return tuple(index.chunk(0, stacked.capacity))

    batched_decode = torch.func.vmap(decode)
    with monkeypatch.context() as mp:
        mp.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
        want = batched_decode(stacked)

    _assert_native_chunk_compiles(batched_decode, stacked, want)


@cpu_only
@pytest.mark.native
@pytest.mark.parametrize("kind", ["molecules", "cells"])
def test_native_triangle_candidates_vmap(kind: str) -> None:
    """Eager ``vmap`` over :func:`_triangle_candidates` matches
    per-system decoding and handles empty batches."""
    assert _native.is_available()
    split = split_by_system(build_neighborlist(_stacked_batch(kind), 7.1))
    stacked = Triangles.build(split)
    code = stacked.code if stacked.periodic else None

    def call_candidates(
        first: Tensor,
        centre: Tensor,
        other: Tensor,
        code_i: Tensor | None,
        key: Tensor,
        base: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return _triangle_candidates(
            first, centre, other, code_i, key, base, stacked.n_point, 0, 8
        )

    in_dims = (0, 0, 0, 0 if code is not None else None, 0, 0)
    rows, valid = torch.func.vmap(call_candidates, in_dims=in_dims)(
        stacked.first,
        stacked.centre,
        stacked.other,
        code,
        stacked.key,
        stacked.base,
    )
    for b in range(stacked.first.shape[0]):
        mine = pytree.tree_map(lambda t, idx=b: t[idx], stacked)
        chunk = mine.chunk(0, 8)
        assert torch.equal(rows[b], torch.stack(chunk[:6]))
        assert torch.equal(valid[b], chunk.valid)

    empty_code = None if code is None else code[:0]
    empty_rows, empty_valid = torch.func.vmap(call_candidates, in_dims=in_dims)(
        stacked.first[:0],
        stacked.centre[:0],
        stacked.other[:0],
        empty_code,
        stacked.key[:0],
        stacked.base[:0],
    )
    assert empty_rows.shape == (0, 6, 8)
    assert empty_valid.shape == (0, 8)


@pytest.mark.native
def test_non_cpu_device_skips_native() -> None:
    """Non-CPU indices skip the native triangle decoders and fall back to the
    PyTorch path."""
    _, triangles = _index()
    meta = triangles.to(device=torch.device("meta"))

    chunk = meta.chunk(0, 4)
    assert chunk.idx_c.device.type == "meta"
    assert chunk.idx_c.shape == (4,)

    assert (
        _triangles_native(
            meta.first,
            meta.centre,
            meta.other,
            meta.code if meta.periodic else None,
            meta.key,
            meta.base,
            n_point=meta.n_point,
            start=0,
            size=4,
        )
        is None
    )


@pytest.mark.native
def test_compact_under_vmap_skips_native() -> None:
    """Compact decoding under ``vmap`` skips the native decoder and fails in
    the data-dependent PyTorch fallback."""
    split = split_by_system(
        build_neighborlist(_stacked_batch("molecules"), 7.1)
    )
    stacked = Triangles.build(split)

    def compact_chunk(index: Triangles) -> Tensor:
        return index.chunk(0, 4, compact=True).idx_c

    with pytest.raises(RuntimeError):
        torch.func.vmap(compact_chunk)(stacked)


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


@pytest.mark.parametrize("kind", ["molecules", "cells"])
def test_stacked_bare_pairs(kind: str) -> None:
    """From bare pairs with the system of each, given out of order, the
    index of each system holds the triangles of its own list; its slots
    number the pairs of the system in the given order."""
    split = split_by_system(build_neighborlist(_stacked_batch(kind), 7.1))
    n_system, n_point = split.idx_i.shape[0], split.numbers_shape[-1]
    real = split.mask.nonzero()
    system = real[:, 0].flip(0)
    i, j = (t[split.mask].flip(0) for t in (split.idx_i, split.idx_j))
    shift = split.shift[split.mask].flip(0) if split.periodic else None
    stacked = Triangles.from_pairs(
        i, j, shift, n_point=n_point, system=system, n_system=n_system
    )
    for b in range(n_system):
        alone = Triangles.build(pytree.tree_map(lambda t: t[b], split))
        mine = pytree.tree_map(lambda t: t[b], stacked)
        assert sorted(_triangles(mine)) == sorted(_triangles(alone))

        # the real entries come first, each the pair its slot names
        given = (system == b).nonzero().squeeze(-1)
        n = given.shape[0]
        pair = given[mine.slot[:n].long()]
        ends = torch.stack([i[pair], j[pair]]).sort(0).values.to(mine.centre)
        assert torch.equal(ends[0], mine.centre[:n])
        assert torch.equal(ends[1], mine.other[:n])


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


@pytest.mark.parametrize("name", ["cell", "molecule", "no pairs"])
def test_centre_offsets(name: str) -> None:
    """CSR offsets and max degree match real entries per centre, cache on the
    same index, and recompute on :meth:`Triangles.replace` /
    :meth:`Triangles.to`."""
    index = _compact_index(name)
    begin, max_degree = index.centre_offsets

    # Verify exact CSR slices against real entries (padding excluded).
    real = index.key != torch.iinfo(torch.int64).max
    assert begin.shape == (index.n_point + 1,)
    assert int(begin[0]) == 0
    assert int(begin[-1]) == int(real.sum())
    max_deg = 0
    for c in range(index.n_point):
        start, end = int(begin[c]), int(begin[c + 1])
        deg = end - start
        max_deg = max(max_deg, deg)
        expected = int(((index.centre == c) & real).sum())
        assert deg == expected
        if deg > 0:
            assert bool((index.centre[start:end] == c).all())
            assert bool(real[start:end].all())
    assert max_degree == max_deg

    # Cached on the same instance, invalidated on replace().
    begin_again, max_degree_again = index.centre_offsets
    assert begin_again is begin and max_degree_again == max_degree

    copied = index.replace(key=index.key.clone())
    begin_copy, max_degree_copy = copied.centre_offsets
    assert begin_copy is not begin
    assert torch.equal(begin_copy, begin)
    assert max_degree_copy == max_degree

    if torch.cuda.is_available():
        gpu_index = index.to(device=torch.device("cuda"))
        gpu_begin, gpu_max_degree = gpu_index.centre_offsets
        assert gpu_begin.device.type == "cuda"
        assert torch.equal(gpu_begin.cpu(), begin.cpu())
        assert gpu_max_degree == max_degree


def test_centre_offsets_empty_and_stacked() -> None:
    """Empty 0-point index gives ``([0], 0)``; stacked index raises."""
    empty_structure = hydrogens(torch.empty((0, 3), **DD64))
    empty = Triangles.build(build_neighborlist(empty_structure, 5.0))
    begin, max_degree = empty.centre_offsets
    assert begin.tolist() == [0]
    assert max_degree == 0

    split = split_by_system(
        build_neighborlist(_stacked_batch("molecules"), 7.1)
    )
    stacked = Triangles.build(split)
    with pytest.raises(ValueError, match="single Triangles index"):
        _ = stacked.centre_offsets

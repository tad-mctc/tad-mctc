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
Test the padded neighbour list: `NeighborList`, `build_neighborlist` and
`build_neighborlists`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tad_mctc.batch import real_atoms
from tad_mctc.data.structures import get_structure
from tad_mctc.exceptions import StructureError
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.ncoord import cn_d3
from tad_mctc.neighbor._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    convert_broadcast_child,
)
from tad_mctc.neighbor._pair_filter import FoundPairs, Padding, join_pairs
from tad_mctc.neighbor._search import (
    _ghost_pool,
    _ghost_shift_in_original_coordinates,
    _split_cells_by_pair_budget,
    _tile_screen_cutoff,
)
from tad_mctc.neighbor.cell import (
    ActiveCell,
    _is_forward,
    wrap_to_central_cell,
)
from tad_mctc.neighbor.images import (
    build_periodic_shifts,
    count_image_rings,
)
from tad_mctc.neighbor.list import (
    NeighborList,
    _neighbor_list,
    build_neighborlist,
    build_neighborlists,
)
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.tree import Node, stack
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import hydrogens, load_structure


def dense_pair_set(positions: Tensor, cutoff: float) -> set[tuple[int, int]]:
    """All atom pairs ``i < j`` within ``cutoff``, from a dense distance
    matrix."""
    nat = positions.shape[0]
    distances = torch.cdist(positions, positions)

    index = torch.arange(nat, device=positions.device)
    row_index = index.unsqueeze(-1).expand(nat, nat)
    col_index = index.unsqueeze(0).expand(nat, nat)

    strict_upper_triangle = row_index < col_index
    within_cutoff = distances <= cutoff
    keep = strict_upper_triangle & within_cutoff

    rows, cols = keep.nonzero(as_tuple=True)
    return set(zip(rows.tolist(), cols.tolist()))


def neighborlist_pair_set(nbl) -> set[tuple[int, int]]:  # type: ignore[no-untyped-def]
    """The real pairs held by a `NeighborList`, as a set of ``i < j``
    tuples. Also checks that no pair appears twice."""
    idx_i = nbl.idx_i[nbl.mask].tolist()
    idx_j = nbl.idx_j[nbl.mask].tolist()

    pairs = set()
    for i, j in zip(idx_i, idx_j):
        lo, hi = (i, j) if i < j else (j, i)
        pairs.add((lo, hi))

    assert len(pairs) == len(idx_i), "a pair was listed more than once"
    return pairs


def batched_neighborlist_pair_set(
    nbl: NeighborList, nat: int
) -> set[tuple[int, int, int]]:
    """Real pairs as ``(system, atom_i, atom_j)`` tuples."""
    idx_i = nbl.idx_i[nbl.mask].tolist()
    idx_j = nbl.idx_j[nbl.mask].tolist()
    pairs: set[tuple[int, int, int]] = set()
    for i, j in zip(idx_i, idx_j):
        system_i, atom_i = divmod(i, nat)
        system_j, atom_j = divmod(j, nat)
        assert system_i == system_j
        lo, hi = sorted((atom_i, atom_j))
        pairs.add((system_i, lo, hi))
    assert len(pairs) == len(idx_i), "a pair was listed more than once"
    return pairs


def _skip_baddbmm_off_cpu(distance_kernel: str) -> None:
    """`baddbmm` is only applicable on CPU; forcing it elsewhere raises."""
    if distance_kernel == "baddbmm" and DEVICE is not None:
        if DEVICE.type != "cpu":
            pytest.skip("distance_kernel='baddbmm' is CPU-only")


@pytest.mark.parametrize("distance_kernel", ["broadcast", "baddbmm"])
def test_batched_pair_set_is_independent_of_tile_width(
    distance_kernel: str,
) -> None:
    """Changing tile width must not change which batched pairs are kept."""
    _skip_baddbmm_off_cpu(distance_kernel)
    one_system = torch.tensor(
        [
            [7.204627990722656, 76.56523895263672, 39.61363983154297],
            [6.2777299880981445, 76.33467864990234, 39.317493438964844],
        ],
        dtype=torch.float32,
        device=DEVICE,
    )
    structure = Structure(
        numbers=torch.ones((4, 2), dtype=torch.long, device=DEVICE),
        positions=one_system.unsqueeze(0).expand(4, -1, -1).clone(),
    )

    by_tile = {
        tile: batched_neighborlist_pair_set(
            build_neighborlist(
                structure,
                cutoff=1.0,
                tile=tile,
                distance_kernel=distance_kernel,
            ),
            nat=2,
        )
        for tile in (1, 2)
    }

    assert by_tile[1] == by_tile[2]


@pytest.mark.parametrize("distance_kernel", ["broadcast", "baddbmm"])
def test_batched_double_cutoff_pairs_survive_tile_screen(
    distance_kernel: str,
) -> None:
    """Separated-system binning must retain double pairs at the cutoff."""
    _skip_baddbmm_off_cpu(distance_kernel)

    # Draw on the CPU so every device sees the same systems, then move.
    cpu: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    generator = torch.Generator().manual_seed(742)
    n_systems = 4096
    direction = torch.randn((n_systems, 3), **cpu, generator=generator)
    direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)

    ulp_offset = torch.randint(
        -8, 9, (n_systems,), generator=generator, device=cpu["device"]
    )
    radius = torch.ones(n_systems, **cpu)
    for _ in range(8):
        radius = torch.where(
            ulp_offset > 0,
            torch.nextafter(radius, torch.full_like(radius, float("inf"))),
            radius,
        )
        radius = torch.where(
            ulp_offset < 0,
            torch.nextafter(radius, torch.zeros_like(radius)),
            radius,
        )
        ulp_offset = ulp_offset.sign() * (ulp_offset.abs() - 1).clamp_min(0)

    origin = torch.rand((n_systems, 3), **cpu, generator=generator) * 100.0
    positions = torch.stack((origin, origin + direction * radius[:, None]), 1)
    positions = positions.to(DEVICE)
    structure = Structure(
        numbers=torch.ones((n_systems, 2), dtype=torch.long, device=DEVICE),
        positions=positions,
    )
    dense_distance_squared = ((positions[:, 1] - positions[:, 0]) ** 2).sum(-1)
    expected = {
        (int(system), 0, 1)
        for system in (dense_distance_squared <= 1.0).nonzero().flatten()
    }

    by_tile = {
        tile: batched_neighborlist_pair_set(
            build_neighborlist(
                structure,
                cutoff=1.0,
                tile=tile,
                distance_kernel=distance_kernel,
            ),
            nat=2,
        )
        for tile in (1, 2)
    }

    assert by_tile[1] == by_tile[2]
    assert expected <= by_tile[1]


_GEOMETRIES: list[tuple[str, str]] = [
    ("mb16_43", "H2"),
    ("heavy28", "h2o"),
    ("mb16_43", "CH4"),
    ("mb16_43", "SiH4"),
    ("other", "C6H5I-CH3SH"),
    ("mb16_43", "01"),
]


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("collection,record", _GEOMETRIES)
def test_matches_dense_distance_matrix(
    dtype: torch.dtype, collection: str, record: str
) -> None:
    """The padded list's real pairs must equal, as a set, the dense
    brute-force ones."""
    positions = get_structure(
        collection, record, device=DEVICE, dtype=dtype
    ).positions

    cutoff = 6.0
    nbl = build_neighborlist(hydrogens(positions), cutoff, tile=4)

    assert neighborlist_pair_set(nbl) == dense_pair_set(positions, cutoff)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_padding_targets_the_phantom_row(dtype: torch.dtype) -> None:
    """Padded slots must carry `idx_i == idx_j == nat` and `mask ==
    False`."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    torch.manual_seed(0)
    positions = torch.randn(30, 3, **dd) * 6.0
    nat = positions.shape[0]

    nbl = build_neighborlist(
        hydrogens(positions), cutoff=3.0, tile=8, min_capacity=500
    )
    padded = ~nbl.mask

    assert bool(padded.any()), "test needs a list with padded slots"
    assert bool((nbl.idx_i[padded] == nat).all())
    assert bool((nbl.idx_j[padded] == nat).all())
    assert bool((nbl.idx_i[nbl.mask] != nat).all())
    assert bool((nbl.idx_j[nbl.mask] != nat).all())


def test_padding_atoms_of_a_single_structure_have_no_pairs() -> None:
    """Padding atoms (`numbers == 0`) of a single structure must get no
    pairs, as in a batch, even when they sit on top of real atoms: the
    sparse CN must then match the dense one."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers = torch.tensor([8, 1, 1, 0, 0], device=DEVICE)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [-0.5, 1.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        **dd,
    )
    structure = Structure(numbers=numbers, positions=positions)

    nbl = build_neighborlist(structure, cn_d3.cutoff)

    assert neighborlist_pair_set(nbl) == {(0, 1), (0, 2), (1, 2)}
    assert torch.allclose(cn_d3(structure, nbl), cn_d3(structure))


def test_to_keeps_integer_and_boolean_slots() -> None:
    """`NeighborList.to()` / `type()` cast floating-point leaves only, keep
    index/mask dtypes intact, and return `self` on no-op."""
    positions = torch.randn(10, 3, dtype=torch.float64)
    nbl = build_neighborlist(hydrogens(positions), cutoff=3.0, tile=4)

    assert nbl.to() is nbl
    assert nbl.to(dtype=torch.float64) is nbl

    for moved in (nbl.to(dtype=torch.float32), nbl.type(torch.float32)):
        assert moved.dtype == torch.float32
        assert moved.idx_i.dtype == torch.int32
        assert moved.idx_j.dtype == torch.int32
        assert moved.shift.dtype == torch.int16
        assert moved.mask.dtype == torch.bool


def test_to_device_preserves_zero_stride_molecular_views() -> None:
    """Moving a molecular index to another device preserves zero-stride
    broadcast storage for `NeighborList.shift`, `TileTriangles.tp_shift`/
    `tp_code`, and `Triangles.code`."""
    torch.manual_seed(0)
    structure = hydrogens(torch.randn(16, 3, dtype=torch.double) * 2.0)
    nbl = build_neighborlist(structure, cutoff=4.0, tile=4)
    tiles = TileTriangles.build(structure, cutoff=4.0)
    tri = Triangles.build(nbl)

    meta_nbl = nbl.to(device="meta")
    assert meta_nbl.shift.device.type == "meta"
    assert meta_nbl.shift.shape == nbl.shift.shape
    assert meta_nbl.shift.stride(0) == 0
    assert meta_nbl.shift.untyped_storage().nbytes() == 6

    meta_tiles = tiles.to(device="meta")
    assert meta_tiles.tp_shift.device.type == "meta"
    assert meta_tiles.tp_shift.shape == tiles.tp_shift.shape
    assert meta_tiles.tp_shift.stride(0) == 0
    assert meta_tiles.tp_shift.untyped_storage().nbytes() == 6
    assert meta_tiles.tp_code.shape == tiles.tp_code.shape
    assert meta_tiles.tp_code.stride(0) == 0
    assert meta_tiles.tp_code.untyped_storage().nbytes() == 8

    meta_tri = tri.to(device="meta")
    assert meta_tri.code.device.type == "meta"
    assert meta_tri.code.shape == tri.code.shape
    assert meta_tri.code.stride(0) == 0
    assert meta_tri.code.untyped_storage().nbytes() == 8


def test_convert_broadcast_child_unindexed_cuda_vs_cuda1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unindexed ``'cuda'`` resolves to ``current_device()`` in
    ``convert_broadcast_child`` so moving from ``cuda:1`` preserves zero-stride
    broadcasting instead of falling through to ``Node._convert_child``."""
    torch.manual_seed(0)
    structure = hydrogens(torch.randn(8, 3, dtype=torch.double) * 2.0)
    nbl = build_neighborlist(structure, cutoff=4.0, tile=4)

    class _FakeCudaTensor(torch.Tensor):
        _fake_device: torch.device

        @staticmethod
        def __new__(
            cls, data: Tensor, fake_device: torch.device
        ) -> _FakeCudaTensor:
            out = torch.Tensor._make_subclass(cls, data)
            out._fake_device = fake_device
            return out

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    zeros_calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    real_zeros = torch.zeros

    def fake_zeros(
        size: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        zeros_calls.append((tuple(size), dtype, torch.device(device)))
        return real_zeros(size, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "zeros", fake_zeros)

    fallback_calls: list[str] = []
    monkeypatch.setattr(
        Node,
        "_convert_child",
        staticmethod(
            lambda _node, name, val, _dev, _dt: (
                fallback_calls.append(name),
                val,
            )[1]
        ),
    )

    base = real_zeros((3,), dtype=torch.int16).expand(8, 3)

    # `cuda:1` -> `"cuda"` (`current_device() == 0`): must re-create zero-stride
    # broadcast view on `cuda:0`, NOT fall through to `Node._convert_child`.
    val_cuda1 = _FakeCudaTensor(base, torch.device("cuda", 1))
    moved = convert_broadcast_child(
        nbl, "shift", val_cuda1, "cuda", None, zero_trailing=(3,)
    )
    assert moved.shape == (8, 3)
    assert moved.stride() == (0, 1)
    assert zeros_calls == [((3,), torch.int16, torch.device("cuda", 0))]
    assert fallback_calls == []

    # `cuda:0` -> `"cuda"` (`current_device() == 0`): same device, delegates.
    val_cuda0 = _FakeCudaTensor(base, torch.device("cuda", 0))
    same = convert_broadcast_child(
        nbl, "shift", val_cuda0, "cuda", None, zero_trailing=(3,)
    )
    assert same is val_cuda0
    assert len(zeros_calls) == 1
    assert fallback_calls == ["shift"]


def test_undersized_capacity_sets_overflow_without_raising() -> None:
    """An explicit `capacity` too small for the real pair count must set
    `overflow`, not raise."""
    torch.manual_seed(1)
    positions = torch.randn(150, 3) * 12.0

    full = build_neighborlist(hydrogens(positions), cutoff=6.0, tile=16)
    npair = int(full.mask.sum().item())
    assert npair > 8, "test needs a system with more than 8 real pairs"

    small_capacity = npair // 2
    truncated = build_neighborlist(
        hydrogens(positions), cutoff=6.0, tile=16, capacity=small_capacity
    )

    assert truncated.overflow is True
    assert truncated.idx_i.shape[0] == small_capacity
    assert int(truncated.mask.sum().item()) == small_capacity


def test_sufficient_capacity_does_not_overflow() -> None:
    """A `capacity` large enough for the real pair count must not set
    `overflow`."""
    torch.manual_seed(1)
    positions = torch.randn(150, 3) * 12.0

    full = build_neighborlist(hydrogens(positions), cutoff=6.0, tile=16)
    npair = int(full.mask.sum().item())

    generous = build_neighborlist(
        hydrogens(positions), cutoff=6.0, tile=16, capacity=npair + 64
    )
    assert generous.overflow is False


def _floor_structure(kind: str) -> Structure:
    """A molecule, one with padding atoms, a cell and a batch of two
    molecules, for the four paths that pad a list."""
    generator = torch.Generator().manual_seed(4)
    positions = torch.rand(120, 3, generator=generator, device="cpu") * 14.0
    positions = positions.to(DEVICE)
    if kind == "cell":
        lattice = torch.eye(3, device=DEVICE) * 14.0
        return hydrogens(positions, lattice=lattice)
    if kind == "batch":
        return pack_structures(
            [hydrogens(positions), hydrogens(positions[:90])]
        )
    structure = hydrogens(positions)
    if kind == "padded molecule":
        numbers = structure.numbers.clone()
        numbers[-7:] = 0
        structure = Structure(numbers=numbers, positions=positions)
    return structure


@pytest.mark.parametrize(
    "kind", ["molecule", "padded molecule", "cell", "batch"]
)
def test_min_capacity(kind: str) -> None:
    """A least capacity pads a list out to it, as to the capacity of the
    list of a step before; a smaller one leaves the rounded capacity. The
    pairs are those without, the slots beyond them padding."""
    structure = _floor_structure(kind)
    cutoffs = (4.0, 6.0)
    plain = build_neighborlists(structure, cutoffs)
    floor = (plain[0].idx_i.shape[-1] + 5000, 1)
    got = build_neighborlists(structure, cutoffs, min_capacity=floor)

    assert got[0].idx_i.shape[-1] == floor[0]
    assert got[1].idx_i.shape[-1] == plain[1].idx_i.shape[-1]
    phantom = structure.numbers.numel()
    for new, old in zip(got, plain):
        n = int(old.mask.sum())
        assert int(new.mask.sum()) == n and not new.overflow
        assert torch.equal(new.idx_i[:n], old.idx_i[:n])
        assert torch.equal(new.idx_j[:n], old.idx_j[:n])
        assert torch.equal(new.shift[:n], old.shift[:n])
        assert bool((new.idx_i[n:] == phantom).all())
        assert bool((new.shift[n:] == 0).all())

    one = build_neighborlist(structure, cutoffs[0], min_capacity=floor[0])
    assert one.idx_i.shape[-1] == floor[0]


def test_min_capacity_rejects_wrong_length() -> None:
    """`min_capacity` length must match `cutoffs` when non-empty."""
    structure = _floor_structure("molecule")
    with pytest.raises(ValueError, match="least capacities"):
        build_neighborlists(structure, (4.0, 6.0), min_capacity=(100,))


_SNAPSHOT_INDEX_KINDS = ("list", "tiles")


def _build_snapshot_index(
    kind: str, structure: Structure, cutoff: float, *, skin: float = 0.0
) -> NeighborList | TileTriangles:
    if kind == "list":
        return build_neighborlist(structure, cutoff, tile=8, skin=skin)
    return TileTriangles.build(structure, cutoff, skin=skin)


@pytest.mark.parametrize("kind", _SNAPSHOT_INDEX_KINDS)
def test_build_snapshot_validation_rejects_malformed_fields(kind: str) -> None:
    """`NeighborList` and `TileTriangles` validate their build-snapshot and
    index dtypes on construction / `replace`."""
    positions = torch.rand(5, 3, dtype=torch.double)
    index = _build_snapshot_index(kind, hydrogens(positions), cutoff=3.0)

    with pytest.raises(ValueError, match="dtype `bool`"):
        index.replace(build_real_mask=torch.ones(5, dtype=torch.long))
    with pytest.raises(ValueError, match="shape does not match"):
        index.replace(build_real_mask=torch.ones(4, dtype=torch.bool))
    with pytest.raises(ValueError, match="periodic"):
        index.replace(periodic=True)
    with pytest.raises(ValueError, match="numbers_shape"):
        index.replace(numbers_shape=(4,))
    with pytest.raises(ValueError, match="periodic_axes"):
        index.replace(periodic_axes=torch.ones(3, dtype=torch.long))

    if isinstance(index, TileTriangles):
        with pytest.raises(ValueError, match="int32"):
            index.replace(tp_a=index.tp_a.long())
        with pytest.raises(ValueError, match="int16"):
            index.replace(tp_shift=index.tp_shift.long())
        with pytest.raises(ValueError, match="bool"):
            index.replace(pair_mask=index.pair_mask.long())


@pytest.mark.parametrize("kind", _SNAPSHOT_INDEX_KINDS)
def test_molecular_stale_contract(kind: str) -> None:
    """Shared molecular `stale` contract: zero skin, empty structure with skin,
    atom-count/padding change, drift, in-place mutation, cross-device, and
    `vmap`."""
    torch.manual_seed(3)
    positions = torch.randn(10, 3, dtype=torch.double) * 4.0
    structure = hydrogens(positions)

    # Zero skin is always stale; empty structure with positive skin is fresh.
    assert bool(
        _build_snapshot_index(kind, structure, 3.0, skin=0.0).stale(structure)
    )
    empty = hydrogens(torch.empty((0, 3), dtype=torch.double))
    assert not bool(
        _build_snapshot_index(kind, empty, 3.0, skin=1.0).stale(empty)
    )

    index = _build_snapshot_index(kind, structure, 3.0, skin=2.0)
    assert bool(index.stale(hydrogens(positions[:5])))

    padded_nums = structure.numbers.clone()
    padded_nums[-1] = 0
    assert bool(index.stale(structure.replace(numbers=padded_nums)))

    tiny = positions.clone()
    tiny[0, 0] += 1e-6
    assert not bool(index.stale(hydrogens(tiny)))

    large = positions.clone()
    large[0, 0] += 100.0
    assert bool(index.stale(hydrogens(large)))

    # Cross-device check (CPU index vs meta structure) does not crash.
    meta_stale = index.stale(structure.to(device="meta"))
    assert meta_stale.device.type == "meta"

    # Under `vmap`, real-atom mask changes are detected per lane.
    def is_stale_for_numbers(nums: Tensor) -> Tensor:
        return index.stale(structure.replace(numbers=nums))

    vmapped = torch.func.vmap(is_stale_for_numbers)(
        torch.stack([structure.numbers, padded_nums])
    )
    assert vmapped.tolist() == [False, True]

    # In-place position mutation must not alias `build_positions`.
    structure.positions[0, 0] += 100.0
    assert bool(index.stale(structure))

    # Passing a periodic structure to a molecular index raises `ValueError`.
    periodic_struct = hydrogens(
        positions, lattice=10.0 * torch.eye(3, dtype=torch.double)
    )
    with pytest.raises(ValueError, match="molecular"):
        index.stale(periodic_struct)


@pytest.mark.parametrize("kind", _SNAPSHOT_INDEX_KINDS)
def test_stale_nan_real_and_padded_atoms(kind: str) -> None:
    """Padded `NaN` atoms are ignored by `stale`, while real `NaN` atoms are stale."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.double,
    )
    structure = Structure(numbers=torch.tensor([6, 6, 0]), positions=positions)
    index = _build_snapshot_index(kind, structure, 5.0, skin=1.0)

    # Padded atom becomes NaN while real atoms stay within skin -> fresh.
    pad_nan_fresh = positions.clone()
    pad_nan_fresh[2, 0] = float("nan")
    assert not bool(index.stale(structure.replace(positions=pad_nan_fresh)))

    # Padded atom is NaN while a real atom drifts past skin/2 -> stale.
    pad_nan_drifted = pad_nan_fresh.clone()
    pad_nan_drifted[0, 0] = 100.0
    assert bool(index.stale(structure.replace(positions=pad_nan_drifted)))

    # Real atom becomes NaN -> stale (never silently fresh).
    real_nan = positions.clone()
    real_nan[0, 0] = float("nan")
    assert bool(index.stale(structure.replace(positions=real_nan)))


@pytest.mark.parametrize("kind", _SNAPSHOT_INDEX_KINDS)
def test_vmap_vmapped_index_with_shared_structure_stale(kind: str) -> None:
    """`vmap` over a stacked `NeighborList`/`TileTriangles` with shared
    (unmapped) `structure.numbers` / `structure.periodic` works for both
    `stale` and `check_compatible`, and detects real-mask changes."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    pos0 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.8],
            [0.0, 0.0, 0.0],
        ],
        **dd,
    )
    nums = torch.tensor([6, 6, 6, 6, 6, 0], device=DEVICE)

    # Molecular: shared `numbers`, vmapped `positions` + vmapped index.
    mol = Structure(numbers=nums, positions=pos0)
    idx0 = _build_snapshot_index(kind, mol, 4.0, skin=1.0)
    idx1 = _build_snapshot_index(kind, mol, 4.0, skin=1.0)
    stacked_idx = stack([idx0, idx1])

    pos_fresh = pos0 + 0.05
    pos_drifted = pos0.clone()
    pos_drifted[0, 0] = 2.0
    pos_batch = torch.stack([pos_fresh, pos_drifted])

    stale = torch.func.vmap(
        lambda pos, idx: idx.stale(mol.replace(positions=pos))
    )(pos_batch, stacked_idx)
    assert stale.tolist() == [False, True]

    def check_mol(pos: Tensor, idx: NeighborList | TileTriangles) -> Tensor:
        idx.check_compatible(mol.replace(positions=pos), 4.0)
        return pos

    torch.func.vmap(check_mol)(pos_batch, stacked_idx)

    # Padding/real-mask change inside `vmap` is detected rather than ignored.
    nums_changed = torch.tensor([6, 6, 6, 6, 0, 0], device=DEVICE)
    nums_batch = torch.stack([nums, nums_changed])
    mask_stale = torch.func.vmap(
        lambda n, idx: idx.stale(mol.replace(numbers=n))
    )(nums_batch, stacked_idx)
    assert mask_stale.tolist() == [False, True]

    # Periodic: shared `numbers` and `periodic`, vmapped `positions` + index.
    lat = torch.eye(3, **dd) * 8.0
    per = torch.tensor([True, True, True], device=DEVICE)
    cell = Structure(numbers=nums, positions=pos0, lattice=lat, periodic=per)
    c_idx0 = _build_snapshot_index(kind, cell, 4.0, skin=1.0)
    c_idx1 = _build_snapshot_index(kind, cell, 4.0, skin=1.0)
    c_stacked = stack([c_idx0, c_idx1])

    c_stale = torch.func.vmap(
        lambda pos, idx: idx.stale(cell.replace(positions=pos))
    )(pos_batch, c_stacked)
    assert c_stale.tolist() == [False, True]

    def check_cell(pos: Tensor, idx: NeighborList | TileTriangles) -> Tensor:
        idx.check_compatible(cell.replace(positions=pos), 4.0)
        return pos

    torch.func.vmap(check_cell)(pos_batch, c_stacked)


@pytest.mark.parametrize("kind", _SNAPSHOT_INDEX_KINDS)
def test_periodic_stale_contract(kind: str) -> None:
    """Shared periodic `stale` contract: cell strain, in-place lattice and
    periodic-axis mutation, missing lattice, axis toggle, batched changes,
    cross-device, and `vmap`."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.5, 0.2]], **dd)
    slab_lat = torch.tensor(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    bulk_lat = slab_lat.clone()
    bulk_lat[2, 2] = 10.0
    slab_per = torch.tensor([True, True, False], device=DEVICE)
    bulk_per = torch.tensor([True, True, True], device=DEVICE)

    bulk_lat_live = bulk_lat.clone()
    bulk = hydrogens(pos, lattice=bulk_lat_live, periodic=bulk_per.clone())
    idx_bulk = _build_snapshot_index(kind, bulk, 4.0, skin=1.0)
    assert not bool(idx_bulk.stale(bulk))
    assert bool(idx_bulk.stale(bulk.replace(lattice=1.05 * bulk_lat)))
    assert bool(idx_bulk.stale(bulk.replace(periodic=slab_per)))
    with pytest.raises(ValueError, match="periodic"):
        idx_bulk.stale(hydrogens(pos))
    assert idx_bulk.stale(bulk.to(device="meta")).device.type == "meta"

    # In-place cell strain must not alias `build_lattice`.
    bulk_lat_live *= 1.05
    assert bool(idx_bulk.stale(bulk))

    # Axis activation, in-place periodic mutation, and `vmap` over `periodic`.
    slab = hydrogens(pos, lattice=slab_lat, periodic=slab_per.clone())
    idx_slab = _build_snapshot_index(kind, slab, 4.0, skin=1.0)
    assert not bool(idx_slab.stale(slab))
    assert bool(idx_slab.stale(hydrogens(pos, bulk_lat, bulk_per)))
    assert bool(idx_slab.stale(hydrogens(pos, slab_lat, bulk_per)))

    def is_stale_for_mask(mask: Tensor) -> Tensor:
        return idx_slab.stale(slab.replace(periodic=mask))

    vmapped = torch.func.vmap(is_stale_for_mask)(
        torch.stack([slab_per, bulk_per])
    )
    assert vmapped.tolist() == [False, True]

    assert slab.periodic is not None
    slab.periodic[2] = True
    assert idx_slab.periodic_axes is not None
    assert idx_slab.periodic_axes.tolist() == [True, True, False]
    assert bool(idx_slab.stale(slab))

    # Batched strain and per-member periodic-axis change.
    batch = pack_structures(
        [
            hydrogens(pos, lattice=bulk_lat, periodic=bulk_per),
            hydrogens(pos, lattice=slab_lat, periodic=slab_per),
        ]
    )
    idx_batch = _build_snapshot_index(kind, batch, 4.0, skin=1.0)
    assert not bool(idx_batch.stale(batch))
    assert batch.lattice is not None and batch.periodic is not None
    strained_lat = batch.lattice.clone()
    strained_lat[1] *= 1.01
    assert bool(idx_batch.stale(batch.replace(lattice=strained_lat)))
    changed_per = batch.periodic.clone()
    changed_per[1, 2] = True
    assert bool(idx_batch.stale(batch.replace(periodic=changed_per)))
    assert bool(idx_batch.stale(batch.replace(periodic=bulk_per)))


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_batch_produces_no_cross_system_pairs(dtype: torch.dtype) -> None:
    """Two systems that overlap in space, packed into one batched
    `Structure`, must never produce a pair between them, and each
    system's own pairs must match its standalone dense reference."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    torch.manual_seed(4)
    n1, n2 = 40, 55
    positions_1 = torch.randn(n1, 3, **dd) * 6.0
    positions_2 = torch.randn(n2, 3, **dd) * 6.0  # deliberately overlapping

    batch = pack_structures([hydrogens(positions_1), hydrogens(positions_2)])
    nat = batch.numbers.shape[-1]  # atom `i` of system `b` is `b * nat + i`

    cutoff = 4.0
    nbl = build_neighborlist(batch, cutoff, tile=8)
    got = neighborlist_pair_set(nbl)

    for i, j in got:
        same_system = (i < nat) == (j < nat)
        assert same_system, "cross-system pair leaked into the list"

    want_1 = dense_pair_set(positions_1, cutoff)
    want_2 = dense_pair_set(positions_2, cutoff)

    got_1 = {(i, j) for i, j in got if j < nat}
    got_2 = {(i - nat, j - nat) for i, j in got if i >= nat}

    assert got_1 == want_1
    assert got_2 == want_2


def test_batch_coarsened_grid_produces_no_cross_system_pairs() -> None:
    """`Tiles.__init__` must recompute the bin width after its halving
    loop coarsens `n_axis`. With the pre-coarsening width, the last bin
    along an axis would silently absorb atoms that are many bins away.

    `_separate_systems` relies on `Tiles`' bounding-box screen to reject
    cross-system tile pairs by shifting systems apart in space. With a
    stale width, atoms from different, widely-separated systems would land
    in the same oversized terminal tile, and the exact distance filter
    would then approve the pair using each atom's real (unshifted,
    genuinely close) coordinates. `tile=32` here forces the halving loop
    (`max_cells = 4 * ceil(4 / 32) = 4`, but the pre-coarsening grid along
    the long axis is enormous)."""
    positions = torch.tensor(
        [[[0.0, 0, 0], [1.0, 0, 0]], [[0.2, 0, 0], [1.2, 0, 0]]],
        dtype=torch.double,
    )

    nbl = build_neighborlist(hydrogens(positions), 4.0, tile=32)
    got = neighborlist_pair_set(nbl)

    for i, j in got:
        same_system = (i < 2) == (j < 2)
        assert same_system, "cross-system pair leaked into the list"

    assert got == {(0, 1), (2, 3)}


def test_batch_many_single_atom_systems_produces_no_cross_system_pairs() -> (
    None
):
    """`Tiles.__init__` sizes its `max_cells` budget purely from total atom
    count and the caller's `tile`, oblivious to the artificial spatial
    separation `_separate_systems` introduces between batched systems.
    With `nat=16` and the default `tile=32`, `max_cells = 4 * ceil(16 /
    32) = 4`, forcing the coarsening loop to produce a bin far wider than
    the inter-system gap -- atoms from different systems then land in the
    same bin/tile, and the exact distance filter approves the pair using
    real (correctly close, but cross-system) coordinates.

    16 single-atom systems on a line, `cutoff=2.0`: no two atoms share a
    system, so the correct answer is exactly 0 pairs; a bin wider than the
    gap gives 26."""
    n_systems = 16
    cutoff = 2.0
    positions = torch.tensor(
        [[[float(s), 0.0, 0.0]] for s in range(n_systems)], dtype=torch.double
    )

    nbl = build_neighborlist(hydrogens(positions), cutoff)
    got = neighborlist_pair_set(nbl)

    assert got == set(), "no two atoms share a system: expected 0 pairs"


@pytest.mark.parametrize("n_systems", [10, 50, 200])
def test_batch_scale_sweep_produces_no_cross_system_pairs(
    n_systems: int,
) -> None:
    """Scale sweep for the same property as
    `test_batch_many_single_atom_systems_produces_no_cross_system_pairs`:
    a leak of cross-system pairs through a stale bin width would grow with
    batch size rather than show up only at small `nat`, so this sweeps
    `n_systems` with small, random per-system clusters at the default
    `tile=32` and checks every size, not just the smallest one.

    Cross-checked against a dense/brute-force reference restricted to
    each system's own atoms (masking by `batch[i] == batch[j]`, not just
    real distance): two atoms in *different* systems that happen to sit
    close together in raw coordinates must never appear together, no
    matter how close.

    At `n_systems=10` with this seed, this also pins the coarsening
    bound. `Tiles`' coarsening loop is constrained by `2 * cutoff` (see
    `_separate_systems`'s docstring for the derivation), not by the looser
    `separation` (`box_span + 2 * cutoff`). With `separation`, atom 2
    (system 0) and atom 4 (system 1) land in the same coarsened tile and
    are real-space neighbours (distance a little over 2, under
    `cutoff=3.0`), so this test fails; running this configuration with
    each bound confirms it. Do not "fix" a future failure here by widening
    the bound towards `separation`."""
    torch.manual_seed(0)
    atoms_per_system = 3
    cutoff = 3.0

    per_system_positions = [
        torch.randn(atoms_per_system, 3, dtype=torch.double) * 2.0
        for _ in range(n_systems)
    ]
    # Systems of equal size, so atom `i` of system `b` is `b * 3 + i`,
    # both in the batched list and in `batch` below.
    structure = hydrogens(torch.stack(per_system_positions))
    batch = torch.repeat_interleave(torch.arange(n_systems), atoms_per_system)

    nbl = build_neighborlist(structure, cutoff)
    got = neighborlist_pair_set(nbl)

    want = set()
    for s, system_positions in enumerate(per_system_positions):
        offset = s * atoms_per_system
        for i, j in dense_pair_set(system_positions, cutoff):
            want.add((i + offset, j + offset))

    for i, j in got:
        assert batch[i] == batch[j], (
            f"cross-system pair ({i}, {j}) leaked into the list "
            f"(batch {int(batch[i])} vs {int(batch[j])})"
        )

    assert got == want


def test_build_neighborlists_matches_separate_calls() -> None:
    """`build_neighborlists` sharing one traversal must be set-equal to
    two separate `build_neighborlist` calls, and the shorter-cutoff list
    must have a strictly smaller capacity."""
    torch.manual_seed(5)
    positions = torch.rand(3000, 3) * 40.0

    long_shared, short_shared = build_neighborlists(
        hydrogens(positions), (10.0, 4.0), tile=32
    )
    long_alone = build_neighborlist(hydrogens(positions), 10.0, tile=32)
    short_alone = build_neighborlist(hydrogens(positions), 4.0, tile=32)

    assert neighborlist_pair_set(long_shared) == neighborlist_pair_set(
        long_alone
    )
    assert neighborlist_pair_set(short_shared) == neighborlist_pair_set(
        short_alone
    )

    # The shared traversal fixes no pair ordering, so only set equality
    # is asserted above, never tensor equality.
    assert short_shared.idx_i.shape[0] < long_shared.idx_i.shape[0]


##############################################################################
# Periodic boundary conditions
##############################################################################


def test_one_atom_cell_folds_every_neighbour_to_three_entries() -> None:
    """A single atom in a periodic cell has, for a cutoff between the
    lattice constant and its face diagonal, exactly six image neighbours
    (one in each of ``+x``, ``-x``, ``+y``, ``-y``, ``+z``, ``-z``). All
    six are self-image pairs, so the list's folding of ``+shift``/``-shift``
    together (see `NeighborList`'s docstring) halves that count to three
    stored entries, not six."""
    sample = get_structure("other", "periodic_one_atom")
    assert sample.lattice is not None and sample.periodic is not None
    positions = sample.positions.to(dtype=torch.double)
    lattice = sample.lattice.to(dtype=torch.double)
    periodic = sample.periodic

    cutoff = (
        6.0  # between the 5 Bohr lattice constant and its face diagonal (~7.07)
    )
    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=cutoff
    )

    assert int(nbl.mask.sum().item()) == 3


@pytest.mark.parametrize("kernel", ["baddbmm", "broadcast"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.double])
def test_images_exactly_at_the_cutoff_are_kept_by_every_kernel(
    kernel: str, dtype: torch.dtype
) -> None:
    """The images of an atom at integer multiples of the lattice constant lie
    exactly at a cutoff that is such a multiple. Whether the squared distance
    rounds above or below the squared cutoff depends on the arithmetic of the
    kernel (the `baddbmm` expansion vs. the broadcast difference), so the
    list keeps them with a few ulps of slack, for all kernels alike."""
    _skip_baddbmm_off_cpu(kernel)
    edge = 4.0
    cutoff = 5 * edge
    positions = torch.tensor(
        [
            [3.8802120072262123, 2.831279457599152, 1.8375317725098035],
            [3.682990736487841, 2.580096480491059, 3.1645915687212147],
        ],
        dtype=dtype,
    )
    lattice = torch.eye(3, dtype=dtype) * edge
    periodic = torch.ones(3, dtype=torch.bool)

    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff=cutoff,
        distance_kernel=kernel,
    )

    # Every atom with its own images: all lattice vectors n with |n| <= 5,
    # stored once per pair of +n and -n.
    r = range(-5, 6)
    n_images = sum(
        1 for a in r for b in r for c in r if 0 < a * a + b * b + c * c <= 25
    )
    own_images = nbl.mask & (nbl.idx_i == nbl.idx_j)
    assert int(own_images.sum().item()) == 2 * (n_images // 2)


def _canonical_periodic_pair(
    i: int, j: int, shift: list[int]
) -> tuple[int, int, int, int, int]:
    """Orient a periodic pair so ``i < j`` (or positive shift for ``i == j``)."""
    if i > j or (i == j and tuple(shift) < (0, 0, 0)):
        i, j, shift = j, i, [-component for component in shift]

    return (i, j, shift[0], shift[1], shift[2])


def periodic_neighborlist_pair_set(
    nbl: NeighborList,
) -> set[tuple[int, int, int, int, int]]:
    """The real pairs held by a periodic `NeighborList`, as a set of
    `(idx_i, idx_j, shift_x, shift_y, shift_z)` tuples. Also checks that
    no pair appears twice.

    An entry may store a pair in either direction, `(i, j, +n)` or
    `(j, i, -n)`. Each tuple is written in the direction with `i < j`, or
    for a self-image pair with the first non-zero shift component
    positive, so that two lists compare equal whenever they describe the
    same pairs."""
    idx_i = nbl.idx_i[nbl.mask].tolist()
    idx_j = nbl.idx_j[nbl.mask].tolist()
    shift = nbl.shift[nbl.mask].tolist()

    pairs = {
        _canonical_periodic_pair(i, j, s)
        for i, j, s in zip(idx_i, idx_j, shift)
    }

    assert len(pairs) == len(idx_i), "a pair was listed more than once"
    return pairs


def periodic_pair_geometry(
    nbl: NeighborList, positions: Tensor, lattice: Tensor
) -> set[tuple[int, int, float]]:
    """The *physics* a periodic `NeighborList` describes: every real pair
    as `(idx_i, idx_j, distance)`, with the distance reconstructed the
    way a consumer does it (``positions[j] - positions[i] + shift @
    lattice``, see ``ncoord/common.py``).

    Unlike `periodic_neighborlist_pair_set`, this is invariant under
    which periodic image the list chose to anchor a pair at, so it can
    compare two lists built from coordinates that differ by whole
    lattice vectors. The two atoms are sorted, since an entry may store
    a pair in either direction.
    """
    idx_i = nbl.idx_i[nbl.mask]
    idx_j = nbl.idx_j[nbl.mask]
    shift = nbl.shift[nbl.mask]

    difference = positions[idx_j] - positions[idx_i]
    difference = difference + shift.to(positions.dtype) @ lattice
    distance = difference.norm(dim=-1)

    return {
        (min(i, j), max(i, j), round(d, 8))
        for i, j, d in zip(idx_i.tolist(), idx_j.tolist(), distance.tolist())
    }


def _cn_via_explicit_supercell(
    numbers: Tensor,
    positions: Tensor,
    lattice: Tensor,
    cutoff: float,
    margin: int,
) -> Tensor:
    """Coordination number of every atom in `positions`, from an explicit,
    non-periodic supercell enumeration rather than the periodic
    `NeighborList` under test: replicate `margin` rings of images by
    hand, run the already-tested *molecular* sparse path (`nbl` with no
    `lattice`) on the whole supercell at the same cutoff, and read off the
    center cell's atoms. `margin` must be generous enough that `cutoff`
    never reaches the supercell's own edge starting from the center cell,
    so this is independent of anything `count_image_rings` decided."""
    nat = numbers.shape[0]
    axis_range = torch.arange(-margin, margin + 1, device=positions.device)
    shifts = torch.cartesian_prod(axis_range, axis_range, axis_range)
    translations = shifts.to(positions.dtype) @ lattice

    super_positions = (
        positions.unsqueeze(0) + translations.unsqueeze(1)
    ).reshape(-1, 3)
    super_numbers = numbers.repeat(translations.shape[0])

    # The test cutoff is smaller than `cn_d3`'s own default. The model
    # masks pairs at its own cutoff and rejects a list built at a smaller
    # one, so it is set to the cutoff this comparison runs at.
    model = cn_d3.replace(cutoff=cutoff)
    nbl_super = build_neighborlist(
        hydrogens(super_positions), cutoff, capacity=None
    )
    supercell = Structure(numbers=super_numbers, positions=super_positions)
    cn_super = model(supercell, pairs=nbl_super)

    center = int((shifts == 0).all(-1).nonzero(as_tuple=True)[0])
    return cn_super[center * nat : (center + 1) * nat]


_CUBIC_CELL = 8.0 * torch.eye(3, dtype=torch.double)
_TRICLINIC_CELL = torch.tensor(
    [[7.0, 0.0, 0.0], [1.2, 6.5, 0.0], [0.6, 0.9, 6.0]], dtype=torch.double
)


@pytest.mark.parametrize(
    "lattice, cutoff, margin",
    [
        (_CUBIC_CELL, 9.0, 2),  # cutoff larger than the box edge
        (_TRICLINIC_CELL, 8.0, 2),
    ],
)
def test_periodic_matches_explicit_supercell_enumeration(
    lattice: Tensor, cutoff: float, margin: int
) -> None:
    """A periodic `NeighborList`, consumed by the already-tested sparse
    `cn_d3`, must match an independent, non-periodic supercell
    enumeration to floating-point noise."""
    torch.manual_seed(6)
    nat = 6
    lattice = lattice.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    fractional = torch.rand(nat, 3, dtype=torch.double, device=DEVICE)
    positions = fractional @ lattice  # every atom stays inside the cell
    numbers = torch.randint(1, 30, (nat,), device=DEVICE)

    model = cn_d3.replace(cutoff=cutoff)
    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff,
        capacity=None,
    )
    structure = Structure(numbers=numbers, positions=positions, lattice=lattice)
    got = model(structure, pairs=nbl)
    want = _cn_via_explicit_supercell(
        numbers, positions, lattice, cutoff, margin
    )

    assert torch.allclose(got, want, atol=1e-11, rtol=1e-10)


def test_periodic_pairs_survive_coordinates_outside_the_cell() -> None:
    """The same physical system written with an atom several cells over
    must give the same pairs at the same distances.

    The ghost pool is sized from `lattice` and `cutoff` alone, so without
    wrapping it only reaches `rings` cells out and a pair needing a
    larger image simply disappears -- silently, which is the ordinary
    case for an unwrapped MD trajectory.
    """
    edge = 10.0
    lattice = edge * torch.eye(3, dtype=torch.double, device=DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    inside = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.double, device=DEVICE
    )
    outside = inside.clone()
    outside[1, 0] += 2.0 * edge  # same bond, written two cells over

    def build(positions: Tensor) -> NeighborList:
        return build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=3.0
        )

    got = periodic_pair_geometry(build(outside), outside, lattice)
    want = periodic_pair_geometry(build(inside), inside, lattice)

    assert want == {(0, 1, 1.0)}, "the in-cell reference itself is wrong"
    assert got == want


def test_periodic_pairs_survive_a_translation_of_thousands_of_cells() -> None:
    """A structure written 20000 cells away folds by more than the
    ``int16`` shifts of `_ghost_shift_in_original_coordinates` can hold,
    so the search keeps them in ``int64``; the pairs must not change."""
    edge = 10.0
    lattice = edge * torch.eye(3, dtype=torch.double, device=DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    inside = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=torch.double,
        device=DEVICE,
    )
    far_away = inside.clone()
    far_away[:, 0] += 20000 * edge

    def build(positions: Tensor) -> NeighborList:
        return build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=3.0
        )

    got = periodic_pair_geometry(build(far_away), far_away, lattice)
    want = periodic_pair_geometry(build(inside), inside, lattice)

    assert len(want) > 0, "the in-cell reference found no pairs at all"
    assert got == want


def test_periodic_pairs_survive_atoms_written_hundreds_of_cells_apart() -> None:
    """In an unwrapped MD trajectory the two atoms of a pair can drift
    hundreds of cells apart; their shift then exceeds ``int8`` (127
    cells) and must still be stored exactly."""
    edge = 10.0
    lattice = edge * torch.eye(3, dtype=torch.double, device=DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    inside = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=torch.double,
        device=DEVICE,
    )
    apart = inside.clone()
    apart[1, 0] += 200 * edge  # one atom written 200 cells over
    apart[2, 1] -= 300 * edge  # another 300 cells the other way

    def build(positions: Tensor) -> NeighborList:
        return build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=3.0
        )

    nbl = build(apart)
    got = periodic_pair_geometry(nbl, apart, lattice)
    want = periodic_pair_geometry(build(inside), inside, lattice)

    assert len(want) > 0, "the in-cell reference found no pairs at all"
    assert got == want
    assert int(nbl.shift[nbl.mask].abs().max()) == 300


def test_periodic_shift_beyond_its_dtype_names_unwrapped_positions() -> None:
    """A pair whose atoms are written farther apart than the stored shift
    can count must raise, and the message must point at the unwrapped
    positions, not only at the cutoff."""
    edge = 10.0
    lattice = edge * torch.eye(3, dtype=torch.double, device=DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.double, device=DEVICE
    )
    positions[1, 0] += 40000 * edge

    with pytest.raises(ValueError, match=r"(?i)wrap `positions`"):
        build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=3.0
        )


def test_shift_range_is_checked_only_for_the_pairs_kept() -> None:
    """A pair dropped by a too-small `capacity` is not stored, so a shift
    out of `NeighborList.shift`'s range on it must not raise and hide
    `overflow`, and `join_pairs` always emits `(capacity, 3)` `int16`."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    idx_i = torch.tensor([0, 0], dtype=torch.int32, device=DEVICE)
    idx_j = torch.tensor([1, 1], dtype=torch.int32, device=DEVICE)
    shift = torch.tensor([[0, 0, 0], [40000, 0, 0]], device=DEVICE)
    pairs = join_pairs(
        [idx_i],
        [idx_j],
        Padding(capacity=1, value=2, min_capacity=()),
        idx_i.device,
        fragments_shift=[shift],
    )
    assert pairs.shift is not None
    assert pairs.shift.shape == (1, 3) and pairs.shift.dtype == torch.int16

    nbl = _neighbor_list(
        pairs,
        cutoff=3.0,
        skin=0.0,
        build_positions=torch.zeros(2, 3, **dd),
        build_real_mask=torch.ones(2, dtype=torch.bool, device=DEVICE),
        dd=dd,
        lattice=10.0 * torch.eye(3, **dd),
        periodic_axes=torch.tensor([True, True, True], device=DEVICE),
    )

    assert nbl.overflow is True
    assert nbl.shift.tolist() == [[0, 0, 0]]


def test_shift_at_both_ends_of_its_dtype_is_stored() -> None:
    """``int16`` holds -32768 but not +32768, so the range check must
    compare each bound on its own rather than the magnitude."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    idx = torch.tensor([0, 0], dtype=torch.int32, device=DEVICE)
    shift = torch.tensor([[-32768, 0, 0], [0, 32767, 0]], device=DEVICE)
    pairs = FoundPairs(idx_i=idx, idx_j=idx + 1, n_found=2, shift=shift)

    nbl = _neighbor_list(
        pairs,
        cutoff=3.0,
        skin=0.0,
        build_positions=torch.zeros(2, 3, **dd),
        build_real_mask=torch.ones(2, dtype=torch.bool, device=DEVICE),
        dd=dd,
        lattice=10.0 * torch.eye(3, **dd),
        periodic_axes=torch.tensor([True, True, True], device=DEVICE),
    )

    assert nbl.shift.tolist() == [[-32768, 0, 0], [0, 32767, 0]]


def test_shift_just_beyond_either_end_of_its_dtype_raises() -> None:
    """One cell past ``int16``'s range, on either side, must raise
    instead of wrapping around."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    idx = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    for shift in (
        torch.tensor([[-32769, 0, 0]], device=DEVICE),
        torch.tensor([[0, 0, 32768]], device=DEVICE),
    ):
        pairs = FoundPairs(idx_i=idx, idx_j=idx + 1, n_found=1, shift=shift)
        with pytest.raises(ValueError, match="lies outside"):
            _neighbor_list(
                pairs,
                cutoff=3.0,
                skin=0.0,
                build_positions=torch.zeros(2, 3, **dd),
                build_real_mask=torch.ones(2, dtype=torch.bool, device=DEVICE),
                dd=dd,
                lattice=10.0 * torch.eye(3, **dd),
                periodic_axes=torch.tensor([True, True, True], device=DEVICE),
            )


def test_ghost_shifts_are_int16_only_when_their_differences_fit() -> None:
    """A ghost's shift is its image shift plus its atom's fold, narrowed
    to ``int16`` only while the difference of two cannot overflow."""
    owner = torch.tensor([0, 1, 1], device=DEVICE)
    ghost_shift = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0]], device=DEVICE)

    near_fold = torch.tensor([[2, 0, 0], [-3, 0, 0]], device=DEVICE)
    near = _ghost_shift_in_original_coordinates(ghost_shift, owner, near_fold)
    assert near.dtype == torch.int16
    assert near.tolist() == [[2, 0, 0], [-3, 0, 0], [-2, 0, 0]]

    far_fold = torch.tensor([[20000, 0, 0], [20000, 0, 0]], device=DEVICE)
    far = _ghost_shift_in_original_coordinates(ghost_shift, owner, far_fold)
    assert far.dtype == torch.int64
    assert far.tolist() == [[20000, 0, 0], [20000, 0, 0], [20001, 0, 0]]


@pytest.mark.parametrize(
    "lattice, periodic_axes",
    [
        (_CUBIC_CELL, [True, True, True]),
        (_TRICLINIC_CELL, [True, True, True]),
        (_CUBIC_CELL, [True, True, False]),
    ],
)
def test_periodic_pairs_are_invariant_under_whole_cell_translations(
    lattice: Tensor, periodic_axes: list[bool]
) -> None:
    """Translating individual atoms by whole lattice vectors along the
    periodic axes describes the *same* crystal, so it must give the same
    pairs at the same distances -- for a skewed cell and for a slab, not
    just a cube, and with offsets big enough that the un-wrapped ghost
    pool could never have reached them."""
    torch.manual_seed(11)
    nat = 5
    lattice = lattice.to(DEVICE)
    periodic = torch.tensor(periodic_axes, device=DEVICE)

    fractional = torch.rand(nat, 3, dtype=torch.double, device=DEVICE)
    inside = fractional @ lattice

    offsets = torch.randint(-3, 4, (nat, 3), device=DEVICE)
    offsets = torch.where(periodic, offsets, torch.zeros_like(offsets))
    outside = inside + offsets.to(torch.double) @ lattice

    def build(positions: Tensor) -> NeighborList:
        return build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic),
            cutoff=5.0,
            tile=4,
        )

    want = periodic_pair_geometry(build(inside), inside, lattice)
    got = periodic_pair_geometry(build(outside), outside, lattice)

    assert len(want) > 0, "the in-cell reference found no pairs at all"
    assert got == want


def test_periodic_cn_is_invariant_under_whole_cell_translations() -> None:
    """The same invariance one level up, through the physics: `cn_d3`
    must not notice which periodic image an atom was written in.

    The cutoff deliberately avoids ``_TRICLINIC_CELL``'s own vector
    lengths (7.0, 6.61, 6.11). A self-image sitting at *exactly* the
    cutoff is a knife-edge that no floating-point implementation can
    resolve translation-invariantly -- the pair's distance is
    reconstructed from coordinates of different magnitude in the two
    builds -- and pinning that would be testing rounding, not the
    wrapping this covers.
    """
    torch.manual_seed(12)
    nat = 6
    cutoff = 5.5
    lattice = _TRICLINIC_CELL.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    numbers = torch.randint(1, 30, (nat,), device=DEVICE)
    inside = torch.rand(nat, 3, dtype=torch.double, device=DEVICE) @ lattice
    offsets = torch.randint(-2, 3, (nat, 3), device=DEVICE)
    outside = inside + offsets.to(torch.double) @ lattice

    model = cn_d3.replace(cutoff=cutoff)

    def coordination(positions: Tensor) -> Tensor:
        nbl = build_neighborlist(
            hydrogens(positions, lattice=lattice, periodic=periodic), cutoff
        )
        structure = Structure(
            numbers=numbers, positions=positions, lattice=lattice
        )
        return model(structure, pairs=nbl)

    assert torch.allclose(coordination(outside), coordination(inside))


def test_periodic_padding_targets_the_phantom_row() -> None:
    """Padded slots in a periodic list must still carry `idx_i == idx_j
    == nat` and `mask == False`."""
    torch.manual_seed(7)
    nat = 10
    lattice = _CUBIC_CELL.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)
    positions = torch.rand(nat, 3, dtype=torch.double, device=DEVICE) @ lattice

    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff=6.0,
        tile=4,
        min_capacity=2000,
    )
    padded = ~nbl.mask

    assert bool(padded.any()), "test needs a list with padded slots"
    assert bool((nbl.idx_i[padded] == nat).all())
    assert bool((nbl.idx_j[padded] == nat).all())
    assert bool((nbl.shift[padded] == 0).all())
    assert bool((nbl.idx_i[nbl.mask] != nat).all())
    assert bool((nbl.idx_j[nbl.mask] != nat).all())


def test_periodic_explicit_capacity_keeps_the_leading_entries() -> None:
    """A periodic list with an explicit `capacity` holds the same leading
    entries as the auto-sized one: all of them, then padding, for a larger
    capacity, and the first `capacity` of them, flagged as `overflow`, for
    a smaller one."""
    torch.manual_seed(7)
    nat = 10
    lattice = _CUBIC_CELL.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)
    positions = torch.rand(nat, 3, dtype=torch.double, device=DEVICE) @ lattice
    structure = hydrogens(positions, lattice=lattice, periodic=periodic)

    full = build_neighborlist(structure, cutoff=6.0, tile=4)
    npair = int(full.mask.sum())

    for capacity in (npair + 37, npair // 2):
        nbl = build_neighborlist(
            structure, cutoff=6.0, tile=4, capacity=capacity
        )
        kept = min(npair, capacity)

        assert nbl.idx_i.shape[0] == capacity
        assert nbl.shift.shape == (capacity, 3)
        assert nbl.overflow is (capacity < npair)
        assert int(nbl.mask.sum()) == kept
        assert torch.equal(nbl.idx_i[:kept], full.idx_i[:kept])
        assert torch.equal(nbl.idx_j[:kept], full.idx_j[:kept])
        assert torch.equal(nbl.shift[:kept], full.shift[:kept])
        assert bool((nbl.idx_i[kept:] == nat).all())
        assert bool((nbl.shift[kept:] == 0).all())


def test_padding_atoms_of_a_single_cell_have_no_pairs() -> None:
    """Padding atoms (`numbers == 0`) of a single periodic structure must
    get no pairs, not even with images of real atoms: the sparse CN must
    then match the dense one."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers = torch.tensor([8, 1, 1, 0, 0], device=DEVICE)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [-0.5, 1.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        **dd,
    )
    lattice = 8.0 * torch.eye(3, **dd)
    structure = Structure(numbers=numbers, positions=positions, lattice=lattice)

    nbl = build_neighborlist(structure, cn_d3.cutoff)
    real_pairs = nbl.idx_i[nbl.mask], nbl.idx_j[nbl.mask]

    assert bool((real_pairs[0] < 3).all())
    assert bool((real_pairs[1] < 3).all())
    assert torch.allclose(cn_d3(structure, nbl), cn_d3(structure))


def test_periodic_stale_sees_an_atom_rewrapped_into_the_cell() -> None:
    """An atom that an MD code re-wraps into the cell has moved by a whole
    lattice vector in the caller's coordinates. The stored shifts are
    relative to those coordinates, so the list must read as stale: kept,
    its pair across the boundary would be measured a box length apart."""
    edge = 10.0
    lattice = edge * torch.eye(3, dtype=torch.double, device=DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    # 0.4 apart across x = 0
    positions = torch.tensor(
        [[0.2, 5.0, 5.0], [edge - 0.2, 5.0, 5.0]],
        dtype=torch.double,
        device=DEVICE,
    )
    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff=3.0,
        skin=1.0,
    )

    rewrapped = positions.clone()
    rewrapped[0, 0] = edge - 0.1  # physically moved by -0.3, across x = 0
    assert bool(nbl.stale(hydrogens(rewrapped, lattice, periodic)))

    drifted = positions.clone()
    drifted[0, 0] -= 0.3  # the same physical move, left unwrapped
    assert not bool(nbl.stale(hydrogens(drifted, lattice, periodic)))


def test_periodic_large_lattice_reproduces_molecular_pairs() -> None:
    """A lattice much larger than the cutoff must reproduce the
    non-periodic pair set exactly, pair for pair, every shift zero."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    positions = get_structure("mb16_43", "01", **dd).positions

    cutoff = 6.0
    lattice = 500.0 * torch.eye(3, **dd)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    periodic_nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic), cutoff, tile=4
    )
    molecular_nbl = build_neighborlist(hydrogens(positions), cutoff, tile=4)

    got = periodic_neighborlist_pair_set(periodic_nbl)
    want = {(i, j, 0, 0, 0) for i, j in neighborlist_pair_set(molecular_nbl)}

    assert got == want


def test_neighborlist_has_no_public_lattice_attribute() -> None:
    """`NeighborList` carries no gradient, including no captured lattice:
    consumers receive the lattice as a call-time argument instead (see
    `tad_mctc.ncoord.common`), never by reading it off the list."""
    lattice = _CUBIC_CELL
    periodic = torch.tensor([True, True, True])
    positions = torch.rand(5, 3, dtype=torch.double) @ lattice

    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff=4.0,
        tile=4,
    )
    assert not hasattr(nbl, "lattice")


def test_negative_cutoff_raises() -> None:
    """There is no physically meaningful negative real-space cutoff --
    `cutoff < 0` must raise immediately rather than silently produce a
    tile-layout-dependent, inconsistent result.
    """
    positions = torch.rand(10, 3, dtype=torch.double)

    with pytest.raises(ValueError):
        build_neighborlist(hydrogens(positions), cutoff=-1.0)


def test_negative_cutoff_in_build_neighborlists_raises() -> None:
    """Same as `test_negative_cutoff_raises`, but for the multi-cutoff
    entry point and naming the offending cutoff among several valid
    ones."""
    positions = torch.rand(10, 3, dtype=torch.double)

    with pytest.raises(ValueError):
        build_neighborlists(hydrogens(positions), (2.0, -1.0))


def test_negative_skin_raises() -> None:
    """`skin < 0` is just as physically meaningless as a negative cutoff
    and must raise immediately as well."""
    positions = torch.rand(10, 3, dtype=torch.double)

    with pytest.raises(ValueError):
        build_neighborlist(hydrogens(positions), cutoff=1.0, skin=-1.0)


def _batched_build_capturing_tiles(
    monkeypatch: pytest.MonkeyPatch,
    structure: Structure,
    cutoff: float,
) -> tuple[NeighborList, int]:
    """Run a batched `build_neighborlist` and report both the list and
    the number of bins the search grid it built actually had.

    The bin count is what the cost of a batched build scales with, and
    the public API exposes no handle on it, so it is captured from the
    `Tiles` the build constructs rather than recomputed here from the
    same formula the implementation uses.
    """
    from tad_mctc.neighbor import _search as search_module

    captured: list[int] = []
    original = search_module.Tiles

    def recording_tiles(*args, **kwargs):  # type: ignore[no-untyped-def]
        tiles = original(*args, **kwargs)
        captured.append(tiles.ncells)
        return tiles

    monkeypatch.setattr(search_module, "Tiles", recording_tiles)
    nbl = build_neighborlist(structure, cutoff)

    assert len(captured) == 1, "expected exactly one Tiles build"
    return nbl, captured[0]


@pytest.mark.parametrize("outlier", [0.0, 1.0e3, 1.0e6])
def test_batch_grid_size_is_independent_of_a_far_outlier(
    monkeypatch: pytest.MonkeyPatch, outlier: float
) -> None:
    """A batched build must not let one distant atom blow up the search
    grid. The inter-system gap the separation strategy guarantees is
    proportional to the search radius, so when the radius is small next
    to the batch's own spread, the bin grid forced to stay below that
    gap grows without bound -- linearly in how far the outlier sits.

    The outlier here is displaced along axis 1, which the separation
    strategy never shifts along, so it has no business affecting the
    grid at all.
    """
    torch.manual_seed(0)
    n_systems, atoms_per_system = 50, 3
    nat = n_systems * atoms_per_system

    positions = torch.randn(nat, 3, dtype=torch.double)
    positions[0, 1] = outlier
    batch = torch.arange(n_systems).repeat_interleave(atoms_per_system)

    # Systems of equal size, so atom `i` of system `b` is
    # `b * atoms_per_system + i`, both in the batched list and in `batch`.
    structure = hydrogens(positions.reshape(n_systems, atoms_per_system, 3))
    nbl, ncells = _batched_build_capturing_tiles(
        monkeypatch, structure, cutoff=4.0
    )

    # Generous: one bin per atom plus a couple per system is already far
    # more than a sane grid needs. A grid bounded only by the inter-system
    # gap reaches ~6.1e6 here.
    assert ncells <= 4 * (nat + n_systems)

    # And the pairs must still be right -- a cheaper grid is worthless if
    # it costs correctness.
    distances = torch.cdist(positions, positions)
    want = {
        (i, j)
        for i in range(nat)
        for j in range(i + 1, nat)
        if batch[i] == batch[j] and distances[i, j] <= 4.0
    }
    assert neighborlist_pair_set(nbl) == want


def test_float32_batch_keeps_pairs_of_systems_shifted_far_out() -> None:
    """The systems of a batch are shifted apart for the tile screen, by
    about 2e5 Bohr each here, so the last ones sit near 4e7 Bohr, where
    float32 coordinates are 4 Bohr apart. Each pair's ends round apart
    past the cutoff there unless the shift is taken in float64."""
    n_systems = 200
    positions = torch.zeros(n_systems, 2, 3, dtype=torch.float32, device=DEVICE)
    positions[:, 0, 0] = 1.9
    positions[:, 1, 0] = 1.9 + 4.9
    positions[:, :, 1] = 0.3
    # One wide system sets the shift between neighbouring systems.
    positions[0, 1, 0] = 1e5
    structure = Structure(
        numbers=torch.ones(n_systems, 2, dtype=torch.long, device=DEVICE),
        positions=positions,
    )

    nbl = build_neighborlist(structure, 5.0, tile=1)

    # Every system but the wide one holds one pair.
    assert int(nbl.mask.sum()) == n_systems - 1


def test_batch_with_zero_search_radius_raises() -> None:
    """A batched search keeps systems apart by shifting them along one
    axis and relying on a guaranteed gap proportional to the search
    radius. At `cutoff == 0` with `skin == 0` there is no such gap, and
    the search silently pairs coincident atoms belonging to *different*
    systems -- so the degenerate request is rejected instead.
    """
    two_single_atom_systems = hydrogens(
        torch.zeros(2, 1, 3, dtype=torch.double)
    )

    with pytest.raises(ValueError, match="positive search radius"):
        build_neighborlist(two_single_atom_systems, 0.0)


def test_zero_cutoff_without_batch_still_pairs_coincident_atoms() -> None:
    """The rejection above is about *batching*, not about `cutoff == 0`
    itself: a single system at zero cutoff still correctly reports the
    pairs that sit at exactly distance zero."""
    positions = torch.zeros(2, 3, dtype=torch.double)

    nbl = build_neighborlist(hydrogens(positions), cutoff=0.0)

    assert neighborlist_pair_set(nbl) == {(0, 1)}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_planar_half_precision_structure_matches_dense_pairs(
    dtype: torch.dtype,
) -> None:
    """A planar structure has a flat axis, whose bin width is a tiny
    floor. Dividing the cutoff by it must not overflow a half-precision
    dtype."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.5, 1.7, 0.0], [6.0, 6.0, 0.0]],
        dtype=dtype,
        device=DEVICE,
    )

    nbl = build_neighborlist(hydrogens(positions), cutoff=4.0)

    assert neighborlist_pair_set(nbl) == {(0, 1), (0, 2), (1, 2)}


@pytest.mark.parametrize("tile", [0, -1])
def test_non_positive_tile_raises(tile: int) -> None:
    """`tile` is a tile's atom capacity, so it must be at least one.
    Without the check it fails deep inside the build with an error that
    names internals (`ZeroDivisionError` from the `nat / tile` cell
    budget, or a negative tensor dimension) rather than the caller's
    mistake.
    """
    positions = torch.rand(10, 3, dtype=torch.double)

    with pytest.raises(ValueError):
        build_neighborlist(hydrogens(positions), cutoff=1.0, tile=tile)


@pytest.mark.cuda
def test_build_neighborlist_stays_on_input_device() -> None:
    """`build_neighborlist` (molecular and periodic) must return a list
    whose tensors all live on `positions`' device, without relying on the
    ambient default device -- this test never touches it."""
    torch.manual_seed(8)
    positions = torch.randn(20, 3, dtype=torch.double, device="cuda") * 6.0

    molecular = build_neighborlist(hydrogens(positions), cutoff=4.0, tile=4)
    assert molecular.idx_i.device.type == "cuda"
    assert molecular.idx_j.device.type == "cuda"
    assert molecular.shift.device.type == "cuda"
    assert molecular.mask.device.type == "cuda"

    lattice = 8.0 * torch.eye(3, dtype=torch.double, device="cuda")
    periodic = torch.tensor([True, True, True], device="cuda")
    periodic_nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic),
        cutoff=4.0,
        tile=4,
    )
    assert periodic_nbl.idx_i.device.type == "cuda"
    assert periodic_nbl.shift.device.type == "cuda"


@pytest.mark.cuda
def test_build_neighborlists_shared_cutoffs_stay_on_input_device() -> None:
    """The multi-cutoff entry point shares the same construction path, so
    it needs the same device check."""
    torch.manual_seed(9)
    positions = torch.randn(20, 3, dtype=torch.double, device="cuda") * 6.0

    small, large = build_neighborlists(hydrogens(positions), (3.0, 6.0), tile=4)
    assert small.idx_i.device.type == "cuda"
    assert large.idx_i.device.type == "cuda"


########################################################################
# The forward half of the ghost pool, and pruning its tile pairs


def test_exactly_one_of_a_shift_and_its_negative_is_forward() -> None:
    """Every non-zero shift has exactly one forward direction, and the zero
    shift (the primary cell) counts as forward."""
    axis = torch.arange(-2, 3, device=DEVICE)
    shifts = torch.cartesian_prod(axis, axis, axis)
    is_zero = (shifts == 0).all(-1)

    forward = _is_forward(shifts)
    backward = _is_forward(-shifts)

    assert bool(forward[is_zero].all())
    assert bool((forward ^ backward)[~is_zero].all())


def test_periodic_list_stores_each_bond_once() -> None:
    """A bond from `i` to image `n` of `j` is the same bond as the one from
    `j` to image `-n` of `i`, so the list must hold only one of the two.
    For a self-image bond (`i == j`) that means only one of `+n`, `-n`."""
    torch.manual_seed(8)
    lattice = _TRICLINIC_CELL.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)
    positions = torch.rand(6, 3, dtype=torch.double, device=DEVICE) @ lattice

    nbl = build_neighborlist(
        hydrogens(positions, lattice=lattice, periodic=periodic), cutoff=9.0
    )

    seen = set()
    idx_i = nbl.idx_i[nbl.mask].tolist()
    idx_j = nbl.idx_j[nbl.mask].tolist()
    shift = nbl.shift[nbl.mask].tolist()
    for i, j, (x, y, z) in zip(idx_i, idx_j, shift):
        bond = (i, j, x, y, z)
        mirror = (j, i, -x, -y, -z)
        assert bond not in seen and mirror not in seen
        seen.add(bond)
    assert any(i == j for i, j in zip(idx_i, idx_j)), "no self-image bond"


########################################################################
# Batched structures: one list over the padded, flattened atoms


def _offset_pairs(
    pairs: set[tuple[int, ...]], offset: int
) -> set[tuple[int, ...]]:
    """`pairs` with both atom indices moved by `offset`, as for system
    `b` of a batch padded to `nat` atoms (`offset = b * nat`)."""
    return {(i + offset, j + offset, *rest) for i, j, *rest in pairs}


def test_batched_molecules_index_the_padded_flattened_atoms() -> None:
    """Atom `i` of system `b` is `b * nat + i`, and a padding atom has no
    pairs: the batched list holds exactly each system's own list, moved
    by its offset."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    cutoff = 6.0
    small = load_structure("mb16_43", "SiH4", dd)
    large = load_structure("mb16_43", "01", dd)
    batch = pack_structures([small, large])
    nat = batch.numbers.shape[-1]

    nbl = build_neighborlist(batch, cutoff)

    want = neighborlist_pair_set(build_neighborlist(small, cutoff))
    want |= _offset_pairs(
        neighborlist_pair_set(build_neighborlist(large, cutoff)), nat
    )
    assert neighborlist_pair_set(nbl) == want
    assert nbl.numbers_shape == tuple(batch.numbers.shape)


@pytest.mark.parametrize("nat", [0, 3])
def test_batched_molecules_of_padding_only_have_no_pairs(nat: int) -> None:
    """A batch holding no real atom at all gets an empty list, as a single
    structure of padding atoms does, instead of failing on an empty
    reduction."""
    numbers = torch.zeros((2, nat), dtype=torch.long, device=DEVICE)
    positions = torch.rand((2, nat, 3), dtype=torch.double, device=DEVICE)
    structure = Structure(numbers=numbers, positions=positions)

    nbl = build_neighborlist(structure, 5.0)

    assert neighborlist_pair_set(nbl) == set()


@pytest.mark.parametrize("nat", [0, 3])
def test_batched_cells_of_padding_only_have_no_pairs(nat: int) -> None:
    """A batch of cells holding no real atom at all gets an empty list:
    its ghost pool is empty, like the atoms of a molecular batch."""
    numbers = torch.zeros((2, nat), dtype=torch.long, device=DEVICE)
    positions = torch.rand((2, nat, 3), dtype=torch.double, device=DEVICE)
    lattice = 10.0 * torch.eye(3, dtype=torch.double, device=DEVICE)
    structure = Structure(numbers=numbers, positions=positions, lattice=lattice)

    nbl = build_neighborlist(structure, 5.0)

    assert periodic_neighborlist_pair_set(nbl) == set()


def test_batched_cells_keep_their_own_periodicity() -> None:
    """A batch of a bulk cell and a slab searches each with its own
    lattice and `periodic` mask: the slab gets no images along its open
    axis, and no pair crosses between systems."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    cutoff = 6.0
    bulk = load_structure("other", "periodic_cubic", dd)
    slab = bulk.replace(
        periodic=torch.tensor([True, True, False], device=DEVICE)
    )
    batch = pack_structures([bulk, slab])
    nat = batch.numbers.shape[-1]

    nbl = build_neighborlist(batch, cutoff)

    want = periodic_neighborlist_pair_set(build_neighborlist(bulk, cutoff))
    want |= _offset_pairs(
        periodic_neighborlist_pair_set(build_neighborlist(slab, cutoff)), nat
    )
    assert periodic_neighborlist_pair_set(nbl) == want


@pytest.mark.parametrize("pair_budget", [1, 60, 2_000_000])
def test_batched_cells_match_their_own_lists(
    pair_budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cells of different atom counts and periodicity (bulk, slab, wire,
    triclinic), padded to one width and searched together, hold exactly
    the pairs of each cell's own list, moved by its offset -- at two
    cutoffs and with skin, whose search radius is what the shared ghost
    pool is sized for. The pair budget makes the search run as one chunk
    or as one chunk per cell, with the same result."""
    monkeypatch.setattr(
        "tad_mctc.neighbor._search._PAIRS_PER_CELL_SEARCH", pair_budget
    )
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    bulk = load_structure("other", "periodic_cubic", dd)
    cells = [
        bulk,
        bulk.replace(periodic=torch.tensor([True, True, False], device=DEVICE)),
        bulk.replace(
            periodic=torch.tensor([True, False, False], device=DEVICE)
        ),
        load_structure("other", "periodic_triclinic", dd),
        load_structure("other", "periodic_one_atom", dd),
    ]
    batch = pack_structures(cells)
    nat = batch.numbers.shape[-1]
    cutoffs, skin = (3.0, 6.0), 0.5

    batched = build_neighborlists(batch, cutoffs, skin=skin)

    for nbl, cutoff in zip(batched, cutoffs):
        want: set[tuple[int, ...]] = set()
        for b, cell in enumerate(cells):
            own = build_neighborlist(cell, cutoff, skin=skin)
            want |= _offset_pairs(periodic_neighborlist_pair_set(own), b * nat)
        assert periodic_neighborlist_pair_set(nbl) == want


def test_ghost_pool_of_a_batch_gives_each_cell_only_its_own_images() -> None:
    """The shift table of a batch is sized for its most demanding cell, but
    a small cell next to large ones must not hand them its many image
    rings: the batch's pool holds exactly the ghosts of the cells' own
    pools."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    # 4 rings for the 5 Bohr cell, 3 for the 8 Bohr one
    cutoff = 20.0
    small = load_structure("other", "periodic_one_atom", dd)
    large = load_structure("other", "periodic_cubic", dd)
    batch = pack_structures([small, large])
    assert batch.lattice is not None and batch.periodic is not None
    is_real = batch.numbers != 0
    periodics = batch.periodic.expand(2, 3)

    wrapped, _ = wrap_to_central_cell(batch.positions, batch.lattice, periodics)
    cell = ActiveCell.from_lattice(batch.lattice, periodics)
    _, owner, _, system, _ = _ghost_pool(is_real, wrapped, cell, cutoff)

    for b in range(2):
        own_pool, _, _, _, _ = _ghost_pool(
            is_real[b : b + 1],
            wrapped[b : b + 1],
            cell.slice_batch(b, b + 1),
            cutoff,
        )
        assert int((system == b).sum()) == own_pool.shape[0]
        # atoms of the large cell come after the padded small cell
        atoms = owner[system == b]
        assert int(atoms.min()) >= b * batch.numbers.shape[-1]


def test_ghost_pool_matches_a_loop_over_systems_atoms_and_shifts() -> None:
    """
    The pruned pool of a padded batch emits all primary atoms first followed
    by every reachable non-zero forward shift, omitting only images beyond
    `cutoff` from every primary atom of their system.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    cutoff = 20.0
    small = load_structure("other", "periodic_one_atom", dd)
    large = load_structure("other", "periodic_cubic", dd)
    batch = pack_structures([large, small, large])
    assert batch.lattice is not None and batch.periodic is not None
    n_systems, nat = batch.numbers.shape
    is_real = batch.numbers != 0
    periodics = batch.periodic.expand(n_systems, 3)

    cell = ActiveCell.from_lattice(batch.lattice, periodics)
    ghost_positions, owner, shift, system, is_primary = _ghost_pool(
        is_real, batch.positions, cell, cutoff
    )

    n_primary = int(is_real.sum())
    assert bool(is_primary[:n_primary].all())
    assert not bool(is_primary[n_primary:].any())
    assert bool((shift[:n_primary] == 0).all())
    assert bool((shift[n_primary:] != 0).any(-1).all())

    shifts = build_periodic_shifts(batch.lattice, periodics, cutoff).shifts
    shifts = shifts[_is_forward(shifts)]
    rings = count_image_rings(batch.lattice, periodics, cutoff)
    pool_map = {
        (int(sys_i), int(own_i), tuple(s_i)): pos
        for sys_i, own_i, s_i, pos in zip(
            system.tolist(),
            owner.tolist(),
            shift.tolist(),
            ghost_positions,
        )
    }
    assert len(pool_map) == ghost_positions.shape[0]

    checked: set[tuple[int, int, tuple[int, ...]]] = set()
    for b in range(n_systems):
        primary_pos = batch.positions[b, is_real[b]]
        for i in range(nat):
            if not is_real[b, i]:
                continue

            for s in shifts:
                if bool((s.abs() > rings[b]).any()):
                    continue

                pos = (
                    batch.positions[b, i] + s.to(dd["dtype"]) @ batch.lattice[b]
                )
                key = (b, b * nat + i, tuple(s.tolist()))
                if key in pool_map:
                    assert torch.equal(pool_map[key], pos)
                    checked.add(key)
                else:
                    min_dist = float((primary_pos - pos).norm(dim=-1).min())
                    assert min_dist > cutoff

    assert checked == set(pool_map)


def test_ghost_pool_holds_the_primary_cell_and_half_of_the_images() -> None:
    """
    The pruned pool keeps every primary atom once, only forward shifts,
    fewer ghosts than the unpruned half-box, and every reachable image.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    cutoff = 12.0
    cell = load_structure("other", "periodic_cubic", dd)
    assert cell.lattice is not None and cell.periodic is not None
    nat = cell.numbers.shape[-1]

    active = ActiveCell.from_lattice(
        cell.lattice.unsqueeze(0), cell.periodic.unsqueeze(0)
    )
    ghost_positions, _, shift, _, is_primary = _ghost_pool(
        torch.ones(1, nat, dtype=torch.bool, device=DEVICE),
        cell.positions.unsqueeze(0),
        active,
        cutoff,
    )
    n_shifts = build_periodic_shifts(cell.lattice, cell.periodic, cutoff)
    n_images = nat * (n_shifts.shifts.shape[0] - 1)
    assert int(is_primary.sum()) == nat
    assert int((shift == 0).all(-1).sum()) == nat
    assert nat < ghost_positions.shape[0] < nat + n_images // 2
    assert bool(_is_forward(shift).all())


def _brute_force_periodic_pairs(
    positions: Tensor, lattice: Tensor, periodic: Tensor, cutoff: float
) -> set[tuple[int, int, int, int, int]]:
    """Exact unordered periodic pairs from explicit wrapped shift search."""
    wrapped, cell_shift = wrap_to_central_cell(positions, lattice, periodic)
    shifts = build_periodic_shifts(lattice, periodic, cutoff).shifts
    a_act = torch.where(periodic.unsqueeze(-1), lattice, 0.0)
    trans = shifts.to(positions.dtype) @ a_act
    cutoff_sq = cutoff * cutoff
    diff_base = wrapped.unsqueeze(0) - wrapped.unsqueeze(1)
    shift_diff = cell_shift.unsqueeze(0) - cell_shift.unsqueeze(1)

    pairs: set[tuple[int, int, int, int, int]] = set()
    for s, t in zip(shifts, trans):
        disp = diff_base + t
        within = (disp * disp).sum(-1) <= cutoff_sq
        if not bool((s != 0).any()):
            within.fill_diagonal_(False)

        ii, jj = within.nonzero(as_tuple=True)
        if ii.numel() == 0:
            continue

        orig_s = s + shift_diff[ii, jj]
        for i, j, sv in zip(ii.tolist(), jj.tolist(), orig_s.tolist()):
            pairs.add(_canonical_periodic_pair(i, j, sv))

    return pairs


_TRICLINIC_PRUNING_CASES: tuple[
    tuple[str, list[list[float]], list[bool], float, int], ...
] = (
    (
        "3d-triclinic",
        [[10.0, 0.0, 0.0], [9.0, 3.0, 0.0], [8.0, 2.0, 3.5]],
        [True, True, True],
        5.0,
        0,
    ),
    (
        "2d-slab",
        [[9.0, 0.0, 0.0], [7.5, 3.2, 0.0], [0.0, 0.0, 0.0]],
        [True, True, False],
        5.0,
        0,
    ),
    (
        "1d-wire",
        [[4.5, 1.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [True, False, False],
        5.5,
        0,
    ),
    # Small cell (L < cutoff) requiring multi-ring shifts (|s| = 2, 3).
    (
        "3d-multiring",
        [[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.0, 0.4, 3.1]],
        [True, True, True],
        8.5,
        2,
    ),
)

_BOUNDARY_FRAC = [
    [1e-6, 1e-6, 1e-6],
    [1.0 - 1e-6, 1.0 - 1e-6, 1.0 - 1e-6],
    [1e-6, 1.0 - 1e-6, 0.5],
    [0.37, 0.61, 0.19],
    [0.82, 0.14, 0.93],
]


def test_ghost_pool_pruning_shrinks_large_cell() -> None:
    """
    Boundary-shell pruning shrinks a large-cell (``L >> cutoff``) ghost pool
    far below the unpruned 14-image count while keeping exact pair parity.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    lat = 60.0 * torch.eye(3, **dd)
    per = torch.tensor([True, True, True], device=DEVICE)

    # Four interior atoms (no boundary ghosts) plus a face- and a
    # corner-straddling pair across periodic cell boundaries.
    pos = torch.tensor(
        [
            [29.0, 30.0, 30.0],
            [31.0, 30.0, 30.0],
            [30.0, 29.0, 31.0],
            [30.0, 31.0, 29.0],
            [0.5, 30.0, 30.0],
            [59.5, 30.0, 30.0],
            [0.5, 0.5, 0.5],
            [59.5, 59.5, 59.5],
        ],
        **dd,
    )
    cutoff = 6.0

    ghost_pos, _, _, _, _ = _ghost_pool(
        torch.ones((1, pos.shape[0]), dtype=torch.bool, device=DEVICE),
        pos.unsqueeze(0),
        ActiveCell.from_lattice(lat.unsqueeze(0), per.unsqueeze(0)),
        cutoff,
    )
    assert ghost_pos.shape[0] < 3 * pos.shape[0]

    nbl = build_neighborlist(
        hydrogens(pos, lattice=lat, periodic=per), cutoff=cutoff
    )
    assert bool((nbl.real_entries()[2] != 0).any())
    ref = _brute_force_periodic_pairs(pos, lat, per, cutoff)
    assert periodic_neighborlist_pair_set(nbl) == ref


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "lat_raw,per_raw,rcut,min_shift",
    [
        pytest.param(lat_raw, per_raw, rcut, min_shift, id=case_id)
        for case_id, lat_raw, per_raw, rcut, min_shift in (
            _TRICLINIC_PRUNING_CASES
        )
    ],
)
def test_ghost_pool_pruning_triclinic_and_multiring(
    dtype: torch.dtype,
    lat_raw: list[list[float]],
    per_raw: list[bool],
    rcut: float,
    min_shift: int,
) -> None:
    """
    Boundary-shell pruning preserves every cutoff pair on skewed 1D/2D/3D and
    multi-ring cells with unwrapped boundary atoms in float32 and float64.
    """
    dd: DD = {"device": DEVICE, "dtype": dtype}
    base_frac = torch.tensor(_BOUNDARY_FRAC, **dd)
    unwrapped_offsets = torch.tensor(
        [[5, -3, 2], [-4, 5, -1], [0, 0, 0], [2, -2, 4], [-3, 1, -5]], **dd
    )
    open_offsets = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.2, 0.4],
            [0.1, 0.0, 0.8],
            [0.0, 0.3, -0.5],
            [0.2, -0.4, 0.1],
        ],
        **dd,
    )

    lat = torch.tensor(lat_raw, **dd)
    per = torch.tensor(per_raw, device=DEVICE)
    a_act = torch.where(per.unsqueeze(-1), lat, 0.0)
    pos = (base_frac + unwrapped_offsets) @ a_act + open_offsets * (~per).to(
        dtype
    )

    nbl = build_neighborlist(
        hydrogens(pos, lattice=lat, periodic=per), cutoff=rcut
    )
    got = periodic_neighborlist_pair_set(nbl)
    ref = _brute_force_periodic_pairs(pos, lat, per, rcut)
    assert got >= ref
    if min_shift:
        assert int(nbl.real_entries()[2].abs().max()) >= min_shift


def test_ghost_pool_pruning_mixed_periodicity_batch() -> None:
    """
    Pruned ghost pool on a padded batch mixing 3D, 2D, 1D, and 0D cells
    matches building each cell individually.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    base_frac = torch.tensor(_BOUNDARY_FRAC, **dd)
    cases_by_id = {
        case_id: (lat_raw, per_raw)
        for case_id, lat_raw, per_raw, _, _ in _TRICLINIC_PRUNING_CASES
    }
    mixed = []
    for case_id, n_atoms in (
        ("3d-triclinic", 4),
        ("2d-slab", 3),
        ("1d-wire", 2),
    ):
        lat_raw, per_raw = cases_by_id[case_id]
        lat = torch.tensor(lat_raw, **dd)
        mixed.append(
            hydrogens(
                base_frac[:n_atoms] @ lat,
                lattice=lat,
                periodic=torch.tensor(per_raw, device=DEVICE),
            )
        )

    mixed.append(
        hydrogens(
            torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **dd),
            lattice=torch.zeros((3, 3), **dd),
            periodic=torch.tensor([False, False, False], device=DEVICE),
        )
    )

    batch = pack_structures(mixed)
    bnbl = build_neighborlist(batch, cutoff=5.0)
    nat_b = batch.numbers.shape[-1]
    want: set[tuple[int, ...]] = set()
    for idx, single in enumerate(mixed):
        snbl = build_neighborlist(single, cutoff=5.0)
        want |= _offset_pairs(periodic_neighborlist_pair_set(snbl), idx * nat_b)

    assert periodic_neighborlist_pair_set(bnbl) == want


def test_ghost_pool_mixed_1d_batch_checks_rings_per_system() -> None:
    """
    Three orthogonal 1D wires with 700 rings each have ``(1401)^3 > int32``
    for their cross-system max, yet only ``701`` forward shifts per atom;
    `_ghost_pool` checks shift counts per system and accepts the batch.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    is_real = torch.ones((3, 1), dtype=torch.bool, device=DEVICE)
    positions = torch.zeros((3, 1, 3), **dd)
    lattices = torch.eye(3, **dd).unsqueeze(0).expand(3, 3, 3).clone()
    periodics = torch.eye(3, dtype=torch.bool, device=DEVICE)

    ghost_pos, owner, shift, system, is_primary = _ghost_pool(
        is_real,
        positions,
        ActiveCell.from_lattice(lattices, periodics),
        cutoff=700.0,
    )
    assert ghost_pos.shape == (3 * 701, 3)
    assert bool(is_primary[:3].all())
    assert not bool(is_primary[3:].any())
    assert owner.tolist() == [0, 1, 2] + [0] * 700 + [1] * 700 + [2] * 700
    assert system.tolist() == [0, 1, 2] + [0] * 700 + [1] * 700 + [2] * 700
    assert int(shift.abs().max()) == 700


def test_cells_are_split_into_chunks_by_estimated_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three equal cells of about 40 estimated pairs each: a budget of 100
    takes two per chunk, a budget below one cell still takes one, and a
    large budget takes all."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    cell = load_structure("other", "periodic_cubic", dd)
    batch = pack_structures([cell, cell, cell])
    lattice = batch.lattice
    periodic = batch.periodic
    assert lattice is not None and periodic is not None
    is_real = real_atoms(batch.numbers)
    active_cell = ActiveCell.from_lattice(lattice, periodic)

    def chunks(budget: int) -> list[tuple[int, int]]:
        monkeypatch.setattr(
            "tad_mctc.neighbor._search._PAIRS_PER_CELL_SEARCH", budget
        )
        return _split_cells_by_pair_budget(is_real, active_cell, 6.5)

    assert chunks(100) == [(0, 2), (2, 3)]
    assert chunks(1) == [(0, 1), (1, 2), (2, 3)]
    assert chunks(10**9) == [(0, 3)]


def test_batched_cells_with_zero_search_radius_raise() -> None:
    """As for a batch of molecules: with no search radius there is no gap
    that keeps the cells apart."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    bulk = load_structure("other", "periodic_cubic", dd)
    batch = pack_structures([bulk, bulk])

    with pytest.raises(ValueError, match="positive search radius"):
        build_neighborlist(batch, cutoff=0.0)


@pytest.mark.parametrize(
    "lattice",
    [
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
        # The volume is zero up to rounding errors only.
        [[5.2, 6.3, 0.8], [0.2, 6.7, 3.5], [5.4, 13.0, 4.3]],
    ],
)
def test_cell_of_zero_volume_raises(lattice: list[list[float]]) -> None:
    """A cell whose active periodic rows are linearly dependent is rejected."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    degenerate = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], **dd),
        lattice=torch.tensor(lattice, **dd),
        periodic=torch.tensor([True, True, True], device=DEVICE),
    )

    with pytest.raises(RuntimeError, match="linearly independent"):
        build_neighborlist(degenerate, cutoff=4.0)


def test_batched_cell_of_zero_volume_raises() -> None:
    """A batched cell with degenerate active rows is rejected before search."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    bulk = load_structure("other", "periodic_cubic", dd)
    degenerate = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], **dd),
        lattice=torch.tensor(
            [[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
        ),
        periodic=torch.tensor([True, True, False], device=DEVICE),
    )
    batch = pack_structures([bulk, degenerate])

    with pytest.raises(RuntimeError, match="linearly independent"):
        build_neighborlist(batch, cutoff=4.0)


@pytest.mark.parametrize(
    "per_raw",
    [[True, True, False], [True, False, False], [False, False, False]],
    ids=["2d-slab", "1d-wire", "0d"],
)
def test_inactive_lattice_rows_ignored_by_list_and_stale(
    per_raw: list[bool],
) -> None:
    """
    Huge or non-finite inactive lattice rows do not affect `_ghost_pool`,
    `build_neighborlist`, or `NeighborList.stale`.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.5, 0.2]], **dd)
    is_real = torch.ones((1, 2), dtype=torch.bool, device=DEVICE)
    bad_rows = (
        torch.tensor([1e10, -5e9, 2e10], **dd),
        torch.tensor([float("nan"), float("inf"), -float("inf")], **dd),
    )

    per = torch.tensor(per_raw, device=DEVICE)
    lat_zero = torch.where(per.unsqueeze(-1), 5.0 * torch.eye(3, **dd), 0.0)
    ref_pool = _ghost_pool(
        is_real,
        pos.unsqueeze(0),
        ActiveCell.from_lattice(lat_zero.unsqueeze(0), per.unsqueeze(0)),
        6.0,
    )
    base = hydrogens(pos, lattice=lat_zero, periodic=per)
    ref_nbl = build_neighborlist(base, cutoff=6.0, skin=1.0)

    nbl = ref_nbl
    alt = lat_zero
    for bad_row in bad_rows:
        alt = lat_zero.clone()
        alt[~per] = bad_row
        pool = _ghost_pool(
            is_real,
            pos.unsqueeze(0),
            ActiveCell.from_lattice(alt.unsqueeze(0), per.unsqueeze(0)),
            6.0,
        )
        assert torch.isfinite(pool[0]).all()
        assert torch.equal(pool[0], ref_pool[0])
        assert torch.equal(pool[2], ref_pool[2])

        struct = hydrogens(pos, lattice=alt, periodic=per)
        nbl = build_neighborlist(struct, cutoff=6.0, skin=1.0)
        assert periodic_neighborlist_pair_set(
            nbl
        ) == periodic_neighborlist_pair_set(ref_nbl)
        assert not bool(nbl.stale(struct))
        assert not bool(nbl.stale(base))

    if bool(per.any()):
        strained = alt.clone()
        strained[0, 0] += 0.1
        assert bool(nbl.stale(hydrogens(pos, lattice=strained, periodic=per)))


def test_search_rejects_invalid_arguments() -> None:
    """`build_neighborlist` rejects non-finite or boolean cutoff/skin/tile, a
    negative capacity and non-finite positions, but takes NumPy numbers, whose
    integers would overflow in a sum."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = hydrogens(torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **dd))
    nbl = build_neighborlist(mol, cutoff=np.uint8(2), skin=np.uint8(254))  # type: ignore[arg-type]
    assert (nbl.cutoff, nbl.skin, int(nbl.mask.sum())) == (2.0, 254.0, 1)

    for bad in (float("nan"), float("inf"), -float("inf"), True):
        with pytest.raises(ValueError, match="cutoff"):
            build_neighborlist(mol, cutoff=bad)

        with pytest.raises(ValueError, match="skin"):
            build_neighborlist(mol, cutoff=2.0, skin=bad)

    with pytest.raises(ValueError, match="tile"):
        build_neighborlist(mol, cutoff=2.0, tile=True)

    with pytest.raises(ValueError, match="capacity"):
        build_neighborlist(mol, cutoff=2.0, capacity=-1)

    broken = hydrogens(torch.tensor([[0.0, 0.0, 0.0], [math.nan, 0, 0]], **dd))
    with pytest.raises(StructureError, match="finite positions"):
        build_neighborlist(broken, cutoff=2.0)


def test_search_rejects_ring_and_shift_overflow() -> None:
    """`build_neighborlist` rejects cells with ring or shift overflow."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    # Per-axis ring overflow on a valid tiny 1D wire.
    wire = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0]], **dd),
        lattice=torch.tensor(
            [[1e-12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
        ),
        periodic=torch.tensor([True, False, False], device=DEVICE),
    )
    with pytest.raises(ValueError, match="integer range"):
        build_neighborlist(wire, cutoff=5.0)

    # Total shift-box overflow ((2*650 + 1)^3 > int32 max) caught pre-alloc.
    unit = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0]], **dd),
        lattice=torch.eye(3, **dd),
        periodic=torch.tensor([True, True, True], device=DEVICE),
    )
    with pytest.raises(ValueError, match="integer range"):
        build_neighborlist(unit, cutoff=650.0)


def test_ghost_pool_strongly_skewed_float32_boundary() -> None:
    """
    Adaptive Cartesian roundoff slack keeps a cutoff-boundary ghost in a
    rotated, strongly skewed `float32` cell that fixed fractional slack drops.
    """
    angle = 0.7
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot = torch.tensor(
        [[cos_a, sin_a, 0.0], [-sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.double,
        device=DEVICE,
    )
    lat64 = (
        torch.tensor(
            [[500.0, 0.0, 0.0], [499.87, 0.05, 0.0], [0.0, 0.0, 20.0]],
            dtype=torch.double,
            device=DEVICE,
        )
        @ rot
    )
    lat = lat64.to(torch.float32)
    per = torch.tensor([True, True, True], device=DEVICE)
    cutoff = 1.0

    # Place atom 1 on the cutoff boundary of atom 0 across a long skewed shift
    # where float32 roundoff exceeds `_GHOST_SHELL_SLACK`.
    cell = ActiveCell.from_lattice(lat, per)
    n0 = cell.pinv[:, 0] * cell.spacing[0]
    r_max = min(int(cell.image_rings(cutoff)[0]), 20)
    s_vec = torch.tensor([r_max, -r_max, 0], dtype=torch.double, device=DEVICE)
    origin = 0.01 * lat[0].double() + 0.01 * lat[1].double()
    w1 = (
        origin
        - s_vec @ lat.double()
        + _tile_screen_cutoff(cutoff, torch.float32) * n0
    )
    wrap1 = torch.floor(w1 @ cell.pinv)
    p1 = w1 - wrap1 @ lat.double()
    pos = torch.stack([origin, p1]).to(torch.float32)
    wrapped, cell_shift = cell.wrap(pos)

    _, owner, shift, _, _ = _ghost_pool(
        torch.ones((1, 2), dtype=torch.bool, device=DEVICE),
        wrapped.unsqueeze(0),
        ActiveCell.from_lattice(lat.unsqueeze(0), per.unsqueeze(0)),
        cutoff,
    )

    # Without `cart_slack`, atom 1's shift box clamps at `s_1 = -20` and drops
    # this boundary ghost at `target_shift = (20, -21, 0)`.
    target_shift = (
        s_vec.long() + wrap1.long() + cell_shift[1] - cell_shift[0]
    ).to(shift.dtype)
    present = (owner == 1) & (shift == target_shift).all(-1)
    assert bool(present.any())


def test_empty_periodic_pairs_with_wide_shifts() -> None:
    """Without any pair, unused wide shifts are narrowed without a check."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    empty = torch.zeros(2, dtype=IDX_DTYPE, device=DEVICE)
    shift = torch.full((2, 3), 2**40, dtype=torch.long, device=DEVICE)
    nbl = _neighbor_list(
        FoundPairs(empty, empty, 0, shift=shift),
        dd=dd,
        build_positions=torch.zeros((1, 3), **dd),
        build_real_mask=torch.ones(1, dtype=torch.bool, device=DEVICE),
        cutoff=1.0,
        skin=0.0,
        lattice=torch.eye(3, **dd),
    )
    assert nbl.shift.dtype == SHIFT_DTYPE
    assert not bool(nbl.mask.any()) and not nbl.overflow

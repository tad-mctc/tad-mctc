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
Test the ``int32`` storage of the neighbour list's atom indices.

``idx_i``/``idx_j`` are stored as ``int32`` (9 instead of 17 bytes per
slot). The consumers use ``int32`` slices directly, but widen them to
``int64`` one chunk at a time inside of transforms, where ``vmap`` is much
faster with these. Either way, the results must not differ by a single bit
from an ``int64`` list, under every transform.
"""

from __future__ import annotations

import types

import pytest
import torch

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.ncoord import cn_d3
from tad_mctc.neighbor import (
    PairGeometry,
    _index,
    gather_index,
)
from tad_mctc.neighbor import pairs as pairs_module
from tad_mctc.neighbor import sum_over_neighborlist
from tad_mctc.neighbor._backends import native as _native
from tad_mctc.neighbor._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    check_index_range,
    check_shift_range,
)
from tad_mctc.neighbor._pair_filter import Padding, filter_tile_pairs
from tad_mctc.neighbor._tiles import Tiles, tile_pairs
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    hydrogens,
    jacfwd,
    jacrev,
    load_structure,
    run_compiled_or_skip,
    set_chunk_size,
)

_INT32_MAX = 2**31 - 1
DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}


def _assert_same(actual: Tensor, expected: Tensor) -> None:
    """Bit-for-bit on the CPU. CUDA scatter-adds use float atomics whose
    order varies from run to run, so there two runs agree to rounding only."""
    if DEVICE is None or DEVICE.type == "cpu":
        assert torch.equal(actual, expected)
    else:
        assert torch.allclose(actual, expected, rtol=1e-12, atol=1e-12)


def _molecule() -> Structure:
    return load_structure("mb16_43", "01", DD_DOUBLE)


def _cell() -> Structure:
    return load_structure("other", "periodic_triclinic", DD_DOUBLE)


def _as_stored(index: Tensor) -> Tensor:
    """A stand-in for :func:`gather_index` that never widens an index."""
    return index


def _int64_view(nbl: NeighborList) -> types.SimpleNamespace:
    """What the list looked like before: ``int64`` indices, duck-typed for
    :func:`sum_over_neighborlist`, which reads only these fields."""
    return types.SimpleNamespace(
        idx_i=nbl.idx_i.long(),
        idx_j=nbl.idx_j.long(),
        mask=nbl.mask,
        shift=nbl.shift,
        numbers_shape=nbl.numbers_shape,
    )


def _pair_sum_from(
    nbl: object, structure: Structure, positions: Tensor
) -> Tensor:
    """A smooth pairwise sum over ``nbl`` using ``neighbor``'s own consumption
    seam, so only the index dtype differs between int32 and int64 callers."""
    geometry = PairGeometry.from_positions(
        positions,
        lattice=structure.lattice,
        periodic=structure.periodic,
        pad_phantom=True,
    )

    def contributions(
        idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
    ) -> tuple[Tensor, Tensor]:
        r2 = geometry.distance_squared(idx_i, idx_j, shift)
        val = torch.where(mask, torch.exp(-0.25 * r2), 0.0)
        return val, val

    return sum_over_neighborlist(nbl, contributions, positions)  # type: ignore[arg-type]


# ---------------------------------------------------------------- storage


def test_a_build_stores_int32() -> None:
    molecule = build_neighborlist(_molecule(), cutoff=6.0)
    cell = build_neighborlist(_cell(), cutoff=6.0)

    for nbl in (molecule, cell):
        assert nbl.idx_i.dtype == torch.int32 == IDX_DTYPE
        assert nbl.idx_j.dtype == torch.int32
        assert nbl.mask.dtype == torch.bool
    assert molecule.shift.dtype == torch.int16


def test_real_entries_keep_the_stored_dtype() -> None:
    nbl = build_neighborlist(_molecule(), cutoff=6.0)

    idx_i, idx_j, _ = nbl.real_entries()

    assert idx_i.dtype == torch.int32
    assert idx_j.dtype == torch.int32
    assert idx_i.shape[0] == int(nbl.mask.sum())


def test_bytes_per_slot_are_nine_and_fifteen() -> None:
    for structure, expected in ((_molecule(), 9), (_cell(), 15)):
        nbl = build_neighborlist(structure, cutoff=6.0)
        stored = [nbl.idx_i, nbl.idx_j, nbl.mask]
        if nbl.periodic:
            stored.append(nbl.shift)
        total = sum(t.element_size() * t.nelement() for t in stored)
        assert total == expected * nbl.idx_i.shape[0]


# ------------------------------------------- widening, bit for bit


@pytest.mark.parametrize("structure", [_molecule, _cell])
def test_pair_sum_matches_int64_indices_exactly(structure: object) -> None:
    """Values and gradients outside of transforms, which use ``int32``."""
    st = structure()  # type: ignore[operator]
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)
    weights = torch.linspace(0.5, 1.5, st.numbers.shape[-1], **DD_DOUBLE)

    def run(source: object) -> tuple[Tensor, Tensor]:
        positions = st.positions.clone().requires_grad_(True)
        value = _pair_sum_from(source, st, positions)
        (gradient,) = torch.autograd.grad(value, positions, weights)
        return value.detach(), gradient

    with_int32, with_int64 = run(nbl), run(_int64_view(nbl))

    _assert_same(with_int32[0], with_int64[0])
    _assert_same(with_int32[1], with_int64[1])


@pytest.mark.parametrize("structure", [_molecule, _cell])
@pytest.mark.parametrize("transform", ["jacrev", "jacfwd", "vmap"])
def test_transforms_do_not_depend_on_the_index_dtype(
    structure: object, transform: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The widened indices give the same bits as the stored ones."""
    st = structure()  # type: ignore[operator]
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)

    def f(p: Tensor) -> Tensor:
        return _pair_sum_from(nbl, st, p)

    def run() -> Tensor:
        if transform == "jacrev":
            return jacrev(f)(st.positions)
        if transform == "jacfwd":
            return jacfwd(f)(st.positions)
        batch = torch.stack([st.positions, 1.01 * st.positions])
        return torch.func.vmap(f)(batch)

    widened = run()
    monkeypatch.setattr(pairs_module, "gather_index", _as_stored)
    _assert_same(widened, run())


@requires_compile
@pytest.mark.parametrize("structure", [_molecule, _cell])
@pytest.mark.parametrize("wrap_jacrev", [False, True])
def test_compiled_matches_int64_indices(
    structure: object, wrap_jacrev: bool
) -> None:
    st = structure()  # type: ignore[operator]
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)

    def f(p: Tensor) -> Tensor:
        return _pair_sum_from(nbl, st, p)

    def reference(p: Tensor) -> Tensor:
        return _pair_sum_from(_int64_view(nbl), st, p)

    fn, ref = (jacrev(f), jacrev(reference)) if wrap_jacrev else (f, reference)
    compiled = run_compiled_or_skip(fn, st.positions)

    assert torch.allclose(compiled, ref(st.positions), rtol=1e-12, atol=1e-12)


def test_gradient_of_the_public_model_is_the_same_inside_of_a_transform() -> (
    None
):
    """``cn_d3(structure, pairs=nbl)`` has the same gradient by plain autograd
    (``int32``) and by ``torch.func`` (``int64``)."""
    st = _molecule()
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)

    def public(p: Tensor) -> Tensor:
        return cn_d3(st.replace(positions=p), pairs=nbl).square().sum()

    positions = st.positions.clone().requires_grad_(True)
    (direct,) = torch.autograd.grad(public(positions), positions)

    _assert_same(direct, torch.func.grad(public)(st.positions))


def test_several_chunks_give_the_same_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Widening per chunk is independent of the chunk size."""
    st = _molecule()
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)
    one_chunk = cn_d3(st, pairs=nbl)

    set_chunk_size(monkeypatch, 50)
    assert int(nbl.mask.sum()) > 100, "test needs pairs in several chunks"
    many = cn_d3(st, pairs=nbl)

    assert torch.allclose(one_chunk, many, rtol=1e-13, atol=1e-13)


# ------------------------------------------- where indices are widened


def test_gather_index_keeps_indices_outside_of_transforms() -> None:
    """No copy, whatever the dtype."""
    index = torch.arange(5, dtype=torch.int32)
    assert gather_index(index) is index

    wide = index.long()
    assert gather_index(wide) is wide


@pytest.mark.parametrize(
    "transform", ["none", "vmap", "grad", "jacrev", "jacfwd", "compile"]
)
def test_only_eager_transforms_widen_the_chunks(transform: str) -> None:
    """The indices that the pair function gets. ``jacrev`` maps only its
    backward pass, for which the forward pass already has to widen them."""
    st = _molecule()
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)
    seen: set[torch.dtype] = set()

    def contributions(
        idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
    ) -> tuple[Tensor, Tensor]:
        del shift
        seen.update((idx_i.dtype, idx_j.dtype))
        value = mask.to(torch.double)
        return value, value

    def f(p: Tensor) -> Tensor:
        return sum_over_neighborlist(nbl, contributions, p).sum() + p.sum()

    if transform == "none":
        f(st.positions)
    elif transform == "vmap":
        torch.func.vmap(f)(torch.stack([st.positions, st.positions]))
    elif transform == "compile":
        run_compiled_or_skip(f, st.positions)
    else:
        getattr(torch.func, transform)(f)(st.positions)

    eager = transform not in ("none", "compile")
    if DEVICE is not None and DEVICE.type != "cpu":
        eager = False
    assert seen == {torch.int64 if eager else torch.int32}


def _saved_index_copies(nbl: NeighborList, st: Structure, mode: str) -> int:
    """Bytes of integer tensors that autograd keeps for the backward pass
    of the sparse CN and that are not views of the list's own storage."""
    stored = (nbl.idx_i, nbl.idx_j, nbl.shift)
    own = {t.untyped_storage().data_ptr() for t in stored}
    copies: dict[int, int] = {}

    def pack(t: Tensor) -> Tensor:
        storage = t.untyped_storage()
        if not t.is_floating_point() and t.dtype != torch.bool:
            if storage.data_ptr() not in own:
                copies[storage.data_ptr()] = storage.nbytes()
        return t

    positions = st.positions.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        cn = cn_d3(st.replace(positions=positions), pairs=nbl, mode=mode)
    torch.autograd.grad(cn.sum(), positions)
    return sum(copies.values())


@pytest.mark.parametrize("mode", ["graph", "recompute"])
def test_the_backward_pass_keeps_no_index_copies(mode: str) -> None:
    """The memory regression of widening: every widened chunk was kept
    until the backward pass, 16 bytes per pair for the whole list."""
    st = _molecule()
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)

    assert _saved_index_copies(nbl, st, mode) == 0


@pytest.mark.parametrize("mode", ["graph", "recompute"])
def test_widening_keeps_one_int64_copy_of_the_list(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The accounting above sees the copies when there are some."""
    monkeypatch.setattr(pairs_module, "gather_index", Tensor.long)
    st = _molecule()
    nbl = build_neighborlist(st, cutoff=cn_d3.cutoff)

    assert _saved_index_copies(nbl, st, mode) == 16 * nbl.idx_i.shape[0]


# ----------------------------------------------------------------- batches


def _molecule_batch() -> Structure:
    return pack_structures(
        [
            load_structure("mb16_43", "SiH4", DD_DOUBLE),
            load_structure("mb16_43", "01", DD_DOUBLE),
            load_structure("mb16_43", "SiH4", DD_DOUBLE),
        ]
    )


def _cells() -> list[Structure]:
    return [
        load_structure("other", "periodic_cubic", DD_DOUBLE),
        load_structure("other", "periodic_triclinic", DD_DOUBLE),
        load_structure("other", "periodic_one_atom", DD_DOUBLE),
    ]


def _canonical(
    i: int, j: int, shift: tuple[int, ...]
) -> tuple[int, int, tuple[int, ...]]:
    """One of the two orientations of a pair, ``(i, j, +shift)`` and
    ``(j, i, -shift)``: which atom is ``idx_i`` is not specified."""
    reverse = (j, i, tuple(-x for x in shift))
    return min((i, j, shift), reverse)


def _pairs_of(nbl: NeighborList) -> set[tuple[int, int, tuple[int, ...]]]:
    idx_i, idx_j, shift = nbl.real_entries()
    return {
        _canonical(int(i), int(j), tuple(int(x) for x in s))
        for i, j, s in zip(idx_i, idx_j, shift)
    }


@pytest.mark.parametrize("pair_budget", [1, 2_000_000])
def test_batched_cells_with_offsets_stay_int32(
    pair_budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pair budget of 1 searches one cell per chunk, so the second and
    third cell are renumbered by a non-zero offset (``first * nat``)."""
    monkeypatch.setattr(
        "tad_mctc.neighbor._search._PAIRS_PER_CELL_SEARCH", pair_budget
    )
    cells = _cells()
    batch = pack_structures(cells)
    nat = batch.numbers.shape[-1]

    nbl = build_neighborlist(batch, cutoff=4.0, skin=0.5, min_capacity=100)

    assert nbl.idx_i.dtype == torch.int32
    assert nbl.idx_j.dtype == torch.int32
    assert int(nbl.idx_i.max()) == batch.numbers.numel()  # the phantom

    want: set[tuple[int, int, tuple[int, ...]]] = set()
    for b, cell in enumerate(cells):
        own = build_neighborlist(cell, cutoff=4.0, skin=0.5)
        want |= {
            _canonical(i + b * nat, j + b * nat, shift)
            for i, j, shift in _pairs_of(own)
            if i < cell.numbers.shape[-1] and j < cell.numbers.shape[-1]
        }
    assert _pairs_of(nbl) == want


def test_batched_molecules_match_their_own_lists() -> None:
    batch = _molecule_batch()
    nat = batch.numbers.shape[-1]

    nbl = build_neighborlist(batch, cutoff=8.0)

    assert nbl.idx_i.dtype == torch.int32
    assert int(nbl.idx_i.max()) == batch.numbers.numel()
    got = {(i, j) for i, j, _ in _pairs_of(nbl)}
    want: set[tuple[int, int]] = set()
    for b in range(batch.numbers.shape[0]):
        real = batch.numbers[b] != 0
        own = build_neighborlist(
            Structure(
                numbers=batch.numbers[b][real],
                positions=batch.positions[b][real],
            ),
            cutoff=8.0,
        )
        atoms = real.nonzero().squeeze(-1)
        want |= {
            (int(atoms[i]) + b * nat, int(atoms[j]) + b * nat)
            for i, j, _ in _pairs_of(own)
        }
    assert got == want


def test_batched_cn_matches_the_single_systems() -> None:
    batch = _molecule_batch()
    nbl = build_neighborlist(batch, cutoff=cn_d3.cutoff)

    cn = cn_d3(batch, pairs=nbl)

    for b in range(batch.numbers.shape[0]):
        real = batch.numbers[b] != 0
        single = Structure(
            numbers=batch.numbers[b][real], positions=batch.positions[b][real]
        )
        alone = cn_d3(single, pairs=build_neighborlist(single, cn_d3.cutoff))
        assert torch.allclose(cn[b][real], alone, rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------ guard


def test_check_index_range_is_a_pure_size_check() -> None:
    check_index_range(0)
    check_index_range(_INT32_MAX)

    with pytest.raises(ValueError, match=str(_INT32_MAX + 1)) as info:
        check_index_range(_INT32_MAX + 1)
    assert str(_INT32_MAX) in str(info.value)

    with pytest.raises(ValueError, match="ghost pool"):
        check_index_range(2**40, "ghost pool")


def test_index_range_guards_on_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lowering `_index.IDX_MAX` guards single, batched, and periodic builds
    for both `NeighborList` and `TileTriangles`, while accepting exact fits."""
    st = _molecule()
    n_mol = int(st.numbers.numel())
    assert n_mol > 10

    monkeypatch.setattr(_index, "IDX_MAX", 10)
    with pytest.raises(ValueError, match="int32 maximum"):
        build_neighborlist(st, cutoff=6.0)
    with pytest.raises(ValueError, match="int32 maximum"):
        TileTriangles.build(st, cutoff=6.0)

    batch = _molecule_batch()
    monkeypatch.setattr(_index, "IDX_MAX", 2 * batch.numbers.shape[-1])
    with pytest.raises(ValueError, match=str(batch.numbers.numel())):
        build_neighborlist(batch, cutoff=6.0)

    cell = _cell()
    monkeypatch.setattr(_index, "IDX_MAX", int(cell.numbers.numel()) + 1)
    with pytest.raises(ValueError, match="ghost pool"):
        build_neighborlist(cell, cutoff=12.0)

    monkeypatch.setattr(_index, "IDX_MAX", n_mol)
    nbl = build_neighborlist(st, cutoff=6.0)
    assert int(nbl.idx_i.max()) == n_mol


@pytest.mark.native
def test_the_native_kernel_refuses_a_padding_value_beyond_int32() -> None:
    if not _native.is_available():
        pytest.skip("native extension is not available")
    positions = torch.randn(40, 3, dtype=torch.double, device="cpu") * 3.0
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, 4.0)

    with pytest.raises(RuntimeError, match="int32"):
        filter_tile_pairs(
            tiles,
            tile_a,
            tile_b,
            positions,
            (4.0,),
            distance_kernel="native",
            padding=Padding(capacity=4096, value=_INT32_MAX + 1),
        )


@pytest.mark.native
def test_the_native_kernel_writes_int32() -> None:
    if not _native.is_available():
        pytest.skip("native extension is not available")
    positions = torch.randn(40, 3, dtype=torch.double, device="cpu") * 3.0
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, 4.0)

    (pairs,) = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        (4.0,),
        distance_kernel="native",
        padding=Padding(capacity=4096, value=40),
    )

    assert pairs.shift is None
    assert pairs.idx_i.dtype == torch.int32 == pairs.idx_j.dtype
    assert pairs.n_found > 0
    assert bool((pairs.idx_i[pairs.n_found :] == 40).all())


# ------------------------------------------------------ int64 still loads


def test_an_int64_list_is_loaded_as_int32() -> None:
    built = build_neighborlist(_molecule(), cutoff=6.0)

    loaded = NeighborList.create(
        idx_i=built.idx_i.long(),
        idx_j=built.idx_j.long(),
        shift=built.shift,
        mask=built.mask,
        build_positions=built.build_positions,
        build_real_mask=built.build_real_mask,
        cutoff=built.cutoff,
        skin=built.skin,
        overflow=False,
    )

    assert loaded.idx_i.dtype == torch.int32
    assert torch.equal(loaded.idx_i, built.idx_i)
    assert torch.equal(loaded.idx_j, built.idx_j)
    loaded.check_compatible(_molecule(), 6.0)


def test_an_int64_list_beyond_the_range_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = build_neighborlist(_molecule(), cutoff=6.0)
    monkeypatch.setattr(_index, "IDX_MAX", 5)

    with pytest.raises(ValueError, match="int32 maximum"):
        NeighborList.create(
            idx_i=built.idx_i.long(),
            idx_j=built.idx_j.long(),
            shift=built.shift,
            mask=built.mask,
            build_positions=built.build_positions,
            build_real_mask=built.build_real_mask,
            cutoff=built.cutoff,
            skin=built.skin,
            overflow=False,
        )


def test_another_index_dtype_is_refused() -> None:
    built = build_neighborlist(_molecule(), cutoff=6.0)

    with pytest.raises(ValueError, match="int32"):
        NeighborList.create(
            idx_i=built.idx_i.short(),
            idx_j=built.idx_j,
            shift=built.shift,
            mask=built.mask,
            build_positions=built.build_positions,
            build_real_mask=built.build_real_mask,
            cutoff=built.cutoff,
            skin=built.skin,
            overflow=False,
        )


def test_hydrogens_helper_still_builds_int32() -> None:
    positions = torch.randn(10, 3, dtype=torch.float64)
    nbl = build_neighborlist(hydrogens(positions), cutoff=3.0, tile=4)

    assert nbl.idx_i.dtype == torch.int32


def test_shift_range_of_nothing_to_check() -> None:
    """An empty tensor and one already stored as ``SHIFT_DTYPE`` always fit."""
    assert check_shift_range(torch.zeros((0, 3), dtype=torch.long)) is None
    assert check_shift_range(torch.ones((2, 3), dtype=SHIFT_DTYPE)) is None
    assert check_shift_range(torch.tensor([[-2, 0, 5]])) == (-2, 5)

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
Test :class:`tad_mctc.neighbor.tile_triangles.TileTriangles` construction,
periodic geometry, batches, caching/compatibility, and partial-tile vertex
singularity (generic ``triangle_sum`` parity lives in ``test_trisum.py``;
CUDA ATM kernel tests live in ``test_atm_gpu.py``).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor import _index, _tile_search
from tad_mctc.neighbor.atm import atm_angular, atm_energy, runs_natively
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.neighbor.pairs import PairGeometry
from tad_mctc.neighbor.tile_triangles import TILE_SIZE, TileTriangles
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.neighbor.trisum import triangle_sum
from tad_mctc.typing import DD, Tensor

from ..utils import hydrogens
from .test_atm import _assert_close_to_scale, _skewed_cell

CPU = torch.device("cpu")
DD64: DD = {"device": CPU, "dtype": torch.float64}


def _random_molecule(
    nat: int,
    seed: int = 1,
    *,
    density: float = 0.04,
    dtype: torch.dtype = torch.float64,
    device: torch.device = CPU,
) -> Structure:
    edge = (max(nat, 1) / density) ** (1.0 / 3.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pos = (
        torch.rand((nat, 3), generator=gen, dtype=torch.float64, device=CPU)
        * edge
    ).to(device=device, dtype=dtype)
    nums = torch.full((nat,), 6, dtype=torch.long, device=device)
    return Structure(numbers=nums, positions=pos)


def _single_atom_crystal(
    dtype: torch.dtype = torch.float64, device: torch.device = CPU
) -> Structure:
    """1-atom simple-cubic crystal exercising pure self-image triangles."""
    positions = torch.tensor([[0.2, 0.4, 0.6]], dtype=dtype, device=device)
    lattice = 3.0 * torch.eye(3, dtype=dtype, device=device)
    return hydrogens(positions, lattice=lattice)


def _slab_2d_with_nan_inactive(
    dtype: torch.dtype = torch.float64, device: torch.device = CPU
) -> Structure:
    """2D periodic slab whose inactive third lattice row contains NaN."""
    gen = torch.Generator(device="cpu").manual_seed(19)
    pos = torch.rand((11, 3), generator=gen, dtype=torch.float64, device=CPU)
    pos[:, :2] *= 6.0
    pos[:, 2] *= 4.0
    lattice = torch.tensor(
        [
            [6.0, 0.0, 0.0],
            [1.2, 5.8, 0.0],
            [float("nan"), float("inf"), 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    periodic = torch.tensor([True, True, False], device=device)
    return Structure(
        numbers=torch.full((11,), 6, dtype=torch.long, device=device),
        positions=pos.to(device=device, dtype=dtype),
        lattice=lattice,
        periodic=periodic,
    )


def _pair_factors_from_u(
    u: Tensor, live: Tensor, rc: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Smooth ATM factors ``(u_safe, g, z)`` from squared distances."""
    u_safe = torch.where(live, u, 1.0)
    r = u_safe.sqrt()
    rc2 = rc * rc
    active = live & (u_safe < rc2)
    g = torch.where(
        active, 3.0 * (1.0 - (u_safe / rc2) ** 4) / (u_safe * r), 0.0
    )
    z = torch.where(live, (2.2 / r) ** (16.0 / 3.0), 0.0)
    return u_safe, g, z


def _tri_pair_u(
    nbl: NeighborList, tri: Triangles, geom: PairGeometry
) -> tuple[Tensor, Tensor]:
    slot = tri.slot.long()
    u_raw = geom.distance_squared(
        nbl.idx_i.index_select(0, slot),
        nbl.idx_j.index_select(0, slot),
        nbl.shift.index_select(0, slot),
    )
    return u_raw, nbl.mask.index_select(0, slot)


def _ref_atm_from_structure(
    structure: Structure,
    cutoff: float,
    coefficient: float | None,
    *,
    skin: float = 0.0,
) -> Tensor:
    """Reference ATM energies via ``NeighborList`` + ``Triangles``."""
    nbl = build_neighborlist(structure, cutoff, skin=skin)
    tri = Triangles.build(nbl)
    geom = PairGeometry.from_structure(structure, pad_phantom=True)
    u_raw, live = _tri_pair_u(nbl, tri, geom)
    u, g, z = _pair_factors_from_u(u_raw, live, cutoff)
    return atm_energy(
        tri, u, g, None if coefficient is None else (z, coefficient)
    )


def _tile_atm_from_structure(
    tiles: TileTriangles,
    positions: Tensor,
    cutoff: float,
    coefficient: float | None,
    *,
    lattice: Tensor | None = None,
    periodic: Tensor | None = None,
) -> Tensor:
    """ATM energies evaluated on ``TileTriangles``."""
    u_raw = tiles.distance_squared(
        positions, lattice=lattice, periodic=periodic, fill=1.0
    )
    u, g, z = _pair_factors_from_u(u_raw, tiles.pair_mask, cutoff)
    return atm_energy(
        tiles, u, g, None if coefficient is None else (z, coefficient)
    )


def _cluster_with_disconnected(
    n_disconnected: int, *, device: torch.device = CPU
) -> Structure:
    """6-atom single-cluster molecule with ``n_disconnected`` isolated atoms at
    indices ``0..n_disconnected - 1`` and the rest clustered within 5.2 Bohr."""
    n_active = 6 - n_disconnected
    far = torch.zeros((n_disconnected, 3), dtype=torch.float64, device=CPU)
    far[:, 0] = (
        torch.arange(1, n_disconnected + 1, dtype=torch.float64, device=CPU)
        * 50.0
    )
    gen = torch.Generator(device="cpu").manual_seed(41)
    near = (
        torch.rand(
            (n_active, 3), generator=gen, dtype=torch.float64, device=CPU
        )
        * 3.0
    )
    pos = torch.cat([far, near], dim=0).to(device=device)
    nums = torch.full((6,), 6, dtype=torch.long, device=device)
    return Structure(numbers=nums, positions=pos)


def _vertex_singular_formula(sides: Any, vertices: Any, params: Any) -> Tensor:
    """Three-body formula singular at zero vertex weight."""
    del params
    (u1, g1), (u2, g2), (u3, g3) = sides
    (v1,), (v2,), (v3,) = vertices
    return (g1 * g2 * g3) * atm_angular(u1, u2, u3) / (v1 * v2 * v3)


def _close(got: Tensor, ref: Tensor, rtol: float = 1e-12) -> None:
    _assert_close_to_scale(got, ref, rtol=rtol, atol_scale=rtol, min_scale=1e-3)


@pytest.mark.parametrize("nat", [0, 1, 5, 9, 25])
def test_molecular_edge_sizes(nat: int) -> None:
    """TileTriangles matches Triangles across empty, single-cluster, and
    multi-cluster molecular sizes (energies + forces)."""
    cutoff = 8.0
    s = _random_molecule(nat, seed=nat + 3)
    pos_ref = s.positions.detach().clone().requires_grad_()
    e_ref = _ref_atm_from_structure(s.replace(positions=pos_ref), cutoff, 6.0)
    tiles = TileTriangles.build(s, cutoff)
    assert not runs_natively(tiles, pos_ref)
    pos_t = s.positions.detach().clone().requires_grad_()
    e_tile = _tile_atm_from_structure(tiles, pos_t, cutoff, 6.0)
    assert e_tile.shape == (nat,)
    if nat == 0 or e_ref.abs().sum() == 0:
        assert torch.equal(e_tile, e_ref)
    else:
        _close(e_tile, e_ref)
        (f_ref,) = torch.autograd.grad(e_ref.sum(), pos_ref)
        (f_tile,) = torch.autograd.grad(e_tile.sum(), pos_t)
        _close(f_tile, f_ref)


def test_padding_atoms_isolated() -> None:
    """Padding atoms (numbers == 0) never enter clusters and get zero energy
    and zero gradient."""
    cutoff = 8.0
    s_full = _random_molecule(13, seed=5)
    nums = s_full.numbers.clone()
    nums[[2, 7, 12]] = 0
    s = s_full.replace(numbers=nums)

    pos_ref = s.positions.detach().clone().requires_grad_()
    e_ref = _ref_atm_from_structure(s.replace(positions=pos_ref), cutoff, 6.0)
    (f_ref,) = torch.autograd.grad(e_ref.sum(), pos_ref)

    tiles = TileTriangles.build(s, cutoff)
    pos_t = s.positions.detach().clone().requires_grad_()
    e_tile = _tile_atm_from_structure(tiles, pos_t, cutoff, 6.0)
    (f_tile,) = torch.autograd.grad(e_tile.sum(), pos_t)

    _close(e_tile, e_ref)
    _close(f_tile, f_ref)
    pad = nums == 0
    assert (e_tile[pad] == 0).all() and (f_tile[pad] == 0).all()


@pytest.mark.parametrize(
    "kind", ["skewed", "single_atom", "slab2d", "wire1d", "box0d", "unwrapped"]
)
def test_periodic_geometries_and_lattice_grads(kind: str) -> None:
    """Periodic 0D/1D/2D/3D triclinic, self-image, NaN-inactive-row, and
    unwrapped systems match Triangles in energies, forces, and lattice grads."""
    if kind == "skewed":
        s, cutoff = _skewed_cell(), 6.5
    elif kind == "single_atom":
        s, cutoff = _single_atom_crystal(), 6.5
    elif kind == "slab2d":
        s, cutoff = _slab_2d_with_nan_inactive(), 7.0
    elif kind == "wire1d":
        gen = torch.Generator(device="cpu").manual_seed(23)
        pos = torch.rand((10, 3), generator=gen, **DD64)
        pos[:, :2] *= 3.0
        pos[:, 2] *= 5.0
        lat = torch.tensor(
            [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 0.0, 5.0]],
            **DD64,
        )
        s = Structure(
            numbers=torch.full((10,), 6, dtype=torch.long, device=CPU),
            positions=pos,
            lattice=lat,
            periodic=torch.tensor([False, False, True], device=CPU),
        )
        cutoff = 7.0
    elif kind == "box0d":
        mol = _random_molecule(12, seed=9)
        s = Structure(
            numbers=mol.numbers,
            positions=mol.positions,
            lattice=10.0 * torch.eye(3, **DD64),
            periodic=torch.tensor([False, False, False], device=CPU),
        )
        cutoff = 8.0
    else:
        base = _skewed_cell()
        assert base.lattice is not None
        offsets = torch.tensor([[3, -2, 1], [-4, 5, -2]], **DD64)
        s = base.replace(positions=base.positions + offsets @ base.lattice)
        cutoff = 6.5

    assert s.lattice is not None and s.periodic is not None
    pos_r = s.positions.detach().clone().requires_grad_()
    lat_r = s.lattice.detach().clone().requires_grad_()
    e_ref = _ref_atm_from_structure(
        s.replace(positions=pos_r, lattice=lat_r), cutoff, 6.0
    )
    f_ref, g_lat_ref = torch.autograd.grad(e_ref.sum(), (pos_r, lat_r))

    tiles = TileTriangles.build(s, cutoff)
    pos_t = s.positions.detach().clone().requires_grad_()
    lat_t = s.lattice.detach().clone().requires_grad_()
    e_tile = _tile_atm_from_structure(
        tiles, pos_t, cutoff, 6.0, lattice=lat_t, periodic=s.periodic
    )
    f_tile, g_lat_tile = torch.autograd.grad(e_tile.sum(), (pos_t, lat_t))

    assert e_ref.abs().sum() > 0
    _close(e_tile, e_ref)
    _close(f_tile, f_ref)
    assert torch.isfinite(g_lat_tile).all()
    _close(g_lat_tile, g_lat_ref)
    assert (g_lat_tile[~s.periodic] == 0).all()


@pytest.mark.parametrize("periodic", [False, True])
def test_batched_structures(periodic: bool) -> None:
    """Flat batches of molecules or mixed-periodicity cells never mix systems
    and match Triangles in energies, forces, and lattice gradients."""
    cutoff = 6.5
    if not periodic:
        s = pack_structures(
            [_random_molecule(11, seed=1), _random_molecule(17, seed=2)]
        )
    else:
        s = pack_structures([_skewed_cell(), _slab_2d_with_nan_inactive()])

    pos_r = s.positions.detach().clone().requires_grad_()
    lat_r = (
        s.lattice.detach().clone().requires_grad_()
        if s.lattice is not None
        else None
    )
    e_ref = _ref_atm_from_structure(
        s.replace(positions=pos_r, lattice=lat_r), cutoff, 6.0
    )

    tiles = TileTriangles.build(s, cutoff)
    pos_t = s.positions.detach().clone().requires_grad_()
    lat_t = (
        s.lattice.detach().clone().requires_grad_()
        if s.lattice is not None
        else None
    )
    e_tile = _tile_atm_from_structure(
        tiles, pos_t, cutoff, 6.0, lattice=lat_t, periodic=s.periodic
    )
    _close(e_tile, e_ref)
    leaves_r = (pos_r,) if lat_r is None else (pos_r, lat_r)
    leaves_t = (pos_t,) if lat_t is None else (pos_t, lat_t)
    for gt, gr in zip(
        torch.autograd.grad(e_tile.sum(), leaves_t),
        torch.autograd.grad(e_ref.sum(), leaves_r),
    ):
        assert torch.isfinite(gt).all()
        _close(gt, gr)


def test_vertex_singular_trisum_partial_tile() -> None:
    """Vertex-singular ``triangle_sum`` on partial tiles (``nat % 8 != 0``)
    keeps gradients finite, even with a ``NaN`` cotangent on disconnected
    ``first_real``."""
    cutoff = 8.0
    s = _cluster_with_disconnected(1)
    v_base = torch.linspace(0.5, 2.0, 6, **DD64)
    nbl = build_neighborlist(s, cutoff)
    tri, tiles = Triangles.build(nbl), TileTriangles.build(s, cutoff)
    assert int(tiles.cluster_atoms[0, 0]) == 0
    assert not bool(tiles.cluster_valid[0, -1])

    def eval_tri(pos: Tensor, v: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(pos, pad_phantom=True)
        u, g, _ = _pair_factors_from_u(*_tri_pair_u(nbl, tri, geom), cutoff)
        return triangle_sum(
            tri, _vertex_singular_formula, (u, g), (v,), fill=(1.0, 0.0)
        )

    def eval_tile(pos: Tensor, v: Tensor) -> Tensor:
        u_raw = tiles.distance_squared(pos, fill=1.0)
        u, g, _ = _pair_factors_from_u(u_raw, tiles.pair_mask, cutoff)
        return triangle_sum(
            tiles, _vertex_singular_formula, (u, g), (v,), fill=(1.0, 0.0)
        )

    p_r = s.positions.detach().clone().requires_grad_()
    v_r = v_base.clone().requires_grad_()
    p_t = s.positions.detach().clone().requires_grad_()
    v_t = v_base.clone().requires_grad_()
    e_r, e_t = eval_tri(p_r, v_r), eval_tile(p_t, v_t)
    assert torch.isfinite(e_t).all()
    _close(e_t, e_r)
    w_clean = torch.tensor([0.0, 1.0, 1.2, 1.4, 1.6, 1.8], **DD64)
    w_nan = w_clean.clone()
    w_nan[0] = float("nan")
    for w_t, w_r in (
        (torch.ones(6, **DD64), torch.ones(6, **DD64)),
        (w_nan, w_clean),
    ):
        gt = torch.autograd.grad(e_t, (p_t, v_t), w_t, retain_graph=True)
        gr = torch.autograd.grad(e_r, (p_r, v_r), w_r, retain_graph=True)
        for a, b in zip(gt, gr):
            assert torch.isfinite(a).all()
            _close(a, b)


def test_build_inside_transforms() -> None:
    """``TileTriangles.build`` succeeds inside ``jacrev`` and raises
    ``VMAP_BUILD_ERROR`` under ``vmap`` over ``numbers``."""
    cutoff = 7.5
    s = _random_molecule(10, seed=19)
    tiles_ref = TileTriangles.build(s, cutoff, materialize_triples=True)

    def energy_prebuilt(pos: Tensor) -> Tensor:
        return _tile_atm_from_structure(tiles_ref, pos, cutoff, 6.0)

    def energy_rebuilding(pos: Tensor) -> Tensor:
        tiles = TileTriangles.build(
            s.replace(positions=pos), cutoff, materialize_triples=True
        )
        return _tile_atm_from_structure(tiles, pos, cutoff, 6.0)

    _close(
        torch.func.jacrev(energy_rebuilding)(s.positions),
        torch.func.jacrev(energy_prebuilt)(s.positions),
    )

    def build_for_numbers(nums: Tensor) -> Tensor:
        return TileTriangles.build(s.replace(numbers=nums), cutoff).pair_mask

    nums_batch = torch.stack([s.numbers, s.numbers])
    with pytest.raises(
        RuntimeError, match="cannot be built inside `torch.func.vmap`"
    ):
        torch.func.vmap(build_for_numbers)(nums_batch)


def test_pair_values_and_skin_physics() -> None:
    """``pair_values``, ``pair_atoms``, ``fill``, and ``skin`` reuse match the
    dense reference after a sub-skin drift."""
    s = _random_molecule(14, seed=4)
    tiles = TileTriangles.build(s, cutoff=7.0, skin=1.0)
    assert 0.0 < tiles.fill <= 1.0

    s_small = s.replace(positions=s.positions + 0.1)
    assert not bool(tiles.stale(s_small))
    _close(
        _tile_atm_from_structure(tiles, s_small.positions, 7.0, 6.0),
        _ref_atm_from_structure(s_small, 7.0, 6.0),
    )

    idx_i, idx_j = tiles.pair_atoms()
    assert idx_i.shape == (tiles.n_tile_pairs, 1, TILE_SIZE)
    assert idx_j.shape == (tiles.n_tile_pairs, TILE_SIZE, 1)
    weights = torch.arange(1, 15, **DD64)
    wi, wj = tiles.pair_values(weights, fill=0.0)
    padded = torch.cat([weights, weights.new_zeros(1)])
    torch.testing.assert_close(wi, padded[idx_i.long()])
    torch.testing.assert_close(wj, padded[idx_j.long()])


def test_periodic_empty_batch_displacements_and_atm() -> None:
    """Periodic empty batch ``(0, nat)`` builds and differentiates without
    dividing by zero."""
    positions = torch.zeros((0, 5, 3), **DD64, requires_grad=True)
    lattice = torch.zeros((0, 3, 3), **DD64, requires_grad=True)
    periodic = torch.zeros((0, 3), dtype=torch.bool, device=CPU)
    s = Structure(
        numbers=torch.zeros((0, 5), dtype=torch.long, device=CPU),
        positions=positions,
        lattice=lattice,
        periodic=periodic,
    )
    tiles = TileTriangles.build(s, cutoff=5.0)
    diff = tiles.displacements(positions, lattice=lattice, periodic=periodic)
    assert diff.shape == (0, TILE_SIZE, TILE_SIZE, 3)

    e = _tile_atm_from_structure(
        tiles, positions, 5.0, 6.0, lattice=lattice, periodic=periodic
    )
    assert e.shape == (0,)
    g_pos, g_lat = torch.autograd.grad(e.sum(), (positions, lattice))
    assert g_pos.shape == positions.shape and g_lat.shape == lattice.shape


def test_tile_pair_index_range_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TileTriangles.build`` rejects ``n_tile_pairs > IDX_MAX`` on both
    molecular and periodic builds."""
    cell = _skewed_cell()
    assert TileTriangles.build(cell, cutoff=6.5).n_tile_pairs > 2

    monkeypatch.setattr(_index, "IDX_MAX", 2)
    with pytest.raises(ValueError, match="tile pair"):
        TileTriangles.build(cell, cutoff=6.5)

    # 130 atoms in a unit box -> 17 tiles -> 17 * 18 // 2 = 153 tile pairs,
    # exceeding `IDX_MAX = 140` while `n_point = 130` stays in range.
    mol = _random_molecule(130, seed=11)
    mol_tight = mol.replace(positions=mol.positions * 0.1)
    monkeypatch.setattr(_index, "IDX_MAX", 140)
    with pytest.raises(ValueError, match="tile pair"):
        TileTriangles.build(mol_tight, cutoff=5.0)


def test_molecular_binary_search_without_lut() -> None:
    """Molecular ``TileTriangles`` with ``pair_id=None`` (binary-search path)
    matches the dense-LUT path in ``atm_energy`` and ``triangle_sum``."""
    cutoff = 7.5
    s = _random_molecule(25, seed=42)
    t_lut = TileTriangles.build(s, cutoff)
    assert t_lut.pair_id is not None
    t_bs = t_lut.replace(pair_id=None)
    assert t_bs.pair_id is None

    p_lut = s.positions.detach().clone().requires_grad_()
    p_bs = s.positions.detach().clone().requires_grad_()
    e_lut = _tile_atm_from_structure(t_lut, p_lut, cutoff, 6.0)
    e_bs = _tile_atm_from_structure(t_bs, p_bs, cutoff, 6.0)
    _close(e_bs, e_lut)
    _close(
        torch.autograd.grad(e_bs.sum(), p_bs)[0],
        torch.autograd.grad(e_lut.sum(), p_lut)[0],
    )

    v = torch.linspace(0.5, 2.0, s.positions.shape[0], **DD64)
    u_lut, g_lut, _ = _pair_factors_from_u(
        t_lut.distance_squared(s.positions), t_lut.pair_mask, cutoff
    )
    u_bs, g_bs, _ = _pair_factors_from_u(
        t_bs.distance_squared(s.positions), t_bs.pair_mask, cutoff
    )
    _close(
        triangle_sum(
            t_bs, _vertex_singular_formula, (u_bs, g_bs), (v,), fill=(1.0, 0.0)
        ),
        triangle_sum(
            t_lut,
            _vertex_singular_formula,
            (u_lut, g_lut),
            (v,),
            fill=(1.0, 0.0),
        ),
    )


def test_periodic_broadcast_lattice_and_periodic() -> None:
    """Batched periodic ``Structure`` with ``(1, 3, 3)`` ``lattice`` and
    ``(1, 3)`` ``periodic`` works for both ``n_system=2`` and empty
    ``n_system=0`` batches."""
    cutoff = 6.5
    c0 = _skewed_cell()
    assert c0.lattice is not None and c0.periodic is not None
    p0 = c0.positions
    p1 = p0 + torch.tensor([[0.15, -0.1, 0.05], [-0.05, 0.2, -0.1]], **DD64)
    nums2 = torch.stack([c0.numbers, c0.numbers])
    pos2_b = torch.stack([p0, p1]).requires_grad_()
    lat_b = c0.lattice.unsqueeze(0).clone().requires_grad_()  # (1, 3, 3)
    per_b = c0.periodic.unsqueeze(0).clone()  # (1, 3)
    s_bcast = Structure(
        numbers=nums2, positions=pos2_b, lattice=lat_b, periodic=per_b
    )

    pos2_e = torch.stack([p0, p1]).requires_grad_()
    lat_e = c0.lattice.unsqueeze(0).expand(2, 3, 3).clone().requires_grad_()
    per_e = c0.periodic.unsqueeze(0).expand(2, 3).clone()
    s_exp = Structure(
        numbers=nums2, positions=pos2_e, lattice=lat_e, periodic=per_e
    )

    t_bcast = TileTriangles.build(s_bcast, cutoff=cutoff)
    t_exp = TileTriangles.build(s_exp, cutoff=cutoff)
    assert t_bcast.basis_transform is not None
    assert t_bcast.basis_transform.shape == (2, 3, 3)

    d_bcast = t_bcast.displacements(pos2_b, lattice=lat_b, periodic=per_b)
    d_exp = t_exp.displacements(pos2_e, lattice=lat_e, periodic=per_e)
    _close(d_bcast, d_exp)

    e_bcast = _tile_atm_from_structure(
        t_bcast, pos2_b, cutoff, 6.0, lattice=lat_b, periodic=per_b
    )
    e_exp = _tile_atm_from_structure(
        t_exp, pos2_e, cutoff, 6.0, lattice=lat_e, periodic=per_e
    )
    _close(e_bcast, e_exp)
    gp_b, gl_b = torch.autograd.grad(e_bcast.sum(), (pos2_b, lat_b))
    gp_e, gl_e = torch.autograd.grad(e_exp.sum(), (pos2_e, lat_e))
    _close(gp_b, gp_e)
    _close(gl_b, gl_e.sum(dim=0, keepdim=True))

    # Empty batch `(0, 5)` with broadcast `(1, 3, 3)` lattice / `(1, 3)` pbc.
    pos0 = torch.zeros((0, 5, 3), **DD64, requires_grad=True)
    lat0 = c0.lattice.unsqueeze(0).clone().requires_grad_()
    per0 = c0.periodic.unsqueeze(0).clone()
    s0 = Structure(
        numbers=torch.zeros((0, 5), dtype=torch.long, device=CPU),
        positions=pos0,
        lattice=lat0,
        periodic=per0,
    )
    t0 = TileTriangles.build(s0, cutoff=5.0)
    assert t0.basis_transform is not None
    assert t0.basis_transform.shape == (0, 3, 3)
    diff0 = t0.displacements(pos0, lattice=lat0, periodic=per0)
    assert diff0.shape == (0, TILE_SIZE, TILE_SIZE, 3)
    e0 = _tile_atm_from_structure(
        t0, pos0, 5.0, 6.0, lattice=lat0, periodic=per0
    )
    assert e0.shape == (0,)
    gp0, gl0 = torch.autograd.grad(e0.sum(), (pos0, lat0))
    assert gp0.shape == pos0.shape and gl0.shape == lat0.shape


def test_tile_triple_table_stores_only_three_indices() -> None:
    """Materialized ``_TileTripleTable`` stores only ``(ab, ac, bc)`` without
    redundant ``a_tile``/``b_tile``/``c_tile`` tensors."""
    s = _random_molecule(20, seed=3)
    tiles = TileTriangles.build(s, cutoff=7.0, materialize_triples=True)
    assert tiles.triples is not None
    assert tuple(f.name for f in dataclasses.fields(tiles.triples)) == (
        "ab",
        "ac",
        "bc",
    )
    assert not hasattr(tiles.triples, "a_tile")
    assert not hasattr(tiles.triples, "b_tile")
    assert not hasattr(tiles.triples, "c_tile")


def test_molecular_box_screening_modes_match_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Molecular box screening gives identical canonical ``(tp_a, tp_b,
    pair_mask)`` across single-system, homogeneous batch, heterogeneous batch
    with empty systems, and from few segments on in tiny chunks."""
    cutoff = 6.5

    def assert_canonical(idx: TileTriangles) -> None:
        assert bool((idx.tp_a <= idx.tp_b).all())
        if idx.n_tile_pairs > 1:
            keys = idx.tp_a.long() * idx.n_tiles + idx.tp_b.long()
            assert bool((keys[1:] > keys[:-1]).all())

    # 1. Single system: all pairs of tiles vs starting from two segments,
    # whose halves are not all cut equally often.
    single = _random_molecule(40, seed=10)
    t_single_ref = TileTriangles.build(single, cutoff)
    assert_canonical(t_single_ref)
    with monkeypatch.context() as mp:
        mp.setattr(_tile_search, "_SCREEN_LEVEL", -1)  # one cut
        mp.setattr(_tile_search, "_SCREEN_CHUNK", 4)
        t_single_chunked = TileTriangles.build(single, cutoff)
        # the square of a huge cutoff overflows
        t_single_all = TileTriangles.build(single, 1e200)
    assert int(t_single_all.pair_mask.sum()) == 40 * 39 // 2
    assert torch.equal(t_single_chunked.tp_a, t_single_ref.tp_a)
    assert torch.equal(t_single_chunked.tp_b, t_single_ref.tp_b)
    assert torch.equal(t_single_chunked.pair_mask, t_single_ref.pair_mask)

    # 2. Homogeneous batch of many 1-tile molecules + multi-tile batch.
    tiny_mols = [_random_molecule(5, seed=i + 1) for i in range(12)]
    batch_tiny = pack_structures(tiny_mols)
    t_tiny = TileTriangles.build(batch_tiny, cutoff)
    assert_canonical(t_tiny)
    _close(
        _tile_atm_from_structure(t_tiny, batch_tiny.positions, cutoff, 6.0),
        _ref_atm_from_structure(batch_tiny, cutoff, 6.0),
    )

    # 3. Heterogeneous batch including empty padded systems (`nt_s == 0`).
    mols = [
        _random_molecule(n, seed=i + 20) for i, n in enumerate((25, 6, 19, 4))
    ]
    packed = pack_structures(mols)
    max_nat = packed.numbers.shape[1]
    empty_nums = torch.zeros((1, max_nat), dtype=torch.long, device=CPU)
    empty_pos = torch.zeros((1, max_nat, 3), **DD64)
    het_nums = torch.cat(
        [
            packed.numbers[:1],
            empty_nums,
            packed.numbers[1:3],
            empty_nums,
            packed.numbers[3:],
        ],
        dim=0,
    )
    het_pos = torch.cat(
        [
            packed.positions[:1],
            empty_pos,
            packed.positions[1:3],
            empty_pos,
            packed.positions[3:],
        ],
        dim=0,
    )
    het = Structure(numbers=het_nums, positions=het_pos)

    t_het_batched = TileTriangles.build(het, cutoff)
    assert_canonical(t_het_batched)
    _close(
        _tile_atm_from_structure(t_het_batched, het.positions, cutoff, 6.0),
        _ref_atm_from_structure(het, cutoff, 6.0),
    )

    # Systems of one tile do not change while the others are cut in two.
    with monkeypatch.context() as mp:
        mp.setattr(_tile_search, "_SCREEN_LEVEL", -2)  # no cut
        t_het_split = TileTriangles.build(het, cutoff)
    assert torch.equal(t_het_split.tp_a, t_het_batched.tp_a)
    assert torch.equal(t_het_split.tp_b, t_het_batched.tp_b)
    assert torch.equal(t_het_split.pair_mask, t_het_batched.pair_mask)
    assert torch.equal(t_het_split.row_ptr, t_het_batched.row_ptr)
    assert t_het_split.pair_id is not None and t_het_batched.pair_id is not None
    assert torch.equal(t_het_split.pair_id, t_het_batched.pair_id)


def test_rcb_nonfinite_coords_preserve_system_isolation() -> None:
    """Non-finite coordinates in one system never scramble `tile_system`
    ownership or emit cross-system pairs in a batch."""
    mol0 = _random_molecule(10, seed=31)
    mol1 = _random_molecule(10, seed=32)
    pos0 = mol0.positions.clone()
    pos0[0, 0] = float("nan")
    pos0[1, 1] = float("inf")
    pos0[2, 2] = float("-inf")
    batch = pack_structures([mol0.replace(positions=pos0), mol1])

    cutoff = 6.5
    tiles = TileTriangles.build(batch, cutoff)
    nat = batch.numbers.shape[1]
    real_atoms_sys = torch.div(tiles.cluster_atoms, nat, rounding_mode="floor")
    expected_sys = tiles.tile_system.unsqueeze(1).expand_as(real_atoms_sys)
    assert bool(((real_atoms_sys == expected_sys) | ~tiles.cluster_valid).all())
    assert bool(
        (tiles.tile_system[tiles.tp_a] == tiles.tile_system[tiles.tp_b]).all()
    )

    # System 1's ATM energies are unaffected by system 0's non-finite coords.
    t1_solo = TileTriangles.build(mol1, cutoff)
    e1_solo = _tile_atm_from_structure(t1_solo, mol1.positions, cutoff, 6.0)
    e_batch = _tile_atm_from_structure(tiles, batch.positions, cutoff, 6.0)
    _close(e_batch[nat:], e1_solo)


def test_rcb_and_batched_box_screen_pass_repeat_interleave_output_size() -> (
    None
):
    """`rcb_clusters` and `_screen_boxes` pass `output_size` to every
    `repeat_interleave` call so CUDA incurs no hidden host syncs."""
    mols = [_random_molecule(n, seed=40 + i) for i, n in enumerate((12, 9, 15))]
    batch = pack_structures(mols)
    missing_output_size = 0
    seen_calls = 0

    class _RepeatCheck(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            nonlocal missing_output_size, seen_calls
            if str(func) == "aten.repeat_interleave.Tensor":
                seen_calls += 1
                if (kwargs or {}).get("output_size") is None:
                    missing_output_size += 1
            return func(*args, **(kwargs or {}))

    with _RepeatCheck():
        TileTriangles.build(batch, cutoff=6.5)
    assert seen_calls > 0 and missing_output_size == 0


@pytest.mark.parametrize("periodic", [False, True])
def test_nonfinite_structures_have_no_pairs(periodic: bool) -> None:
    """Positions that are all ``NaN`` give an empty index, for one system and
    for a batch screened together. One such atom only loses its own pairs."""
    lattice = 9.0 * torch.eye(3, **DD64) if periodic else None
    single = hydrogens(torch.full((9, 3), float("nan"), **DD64), lattice)
    batch = Structure(
        numbers=torch.ones((2, 9), dtype=torch.long, device=CPU),
        positions=torch.full((2, 9, 3), float("nan"), **DD64),
        lattice=lattice,
    )
    for structure in (single, batch):
        tiles = TileTriangles.build(structure, 5.0, materialize_triples=True)
        assert tiles.n_tiles > 0 and tiles.n_tile_pairs == 0

    positions = _random_molecule(20, seed=7).positions
    others = TileTriangles.build(hydrogens(positions[:-1], lattice), 5.0)
    positions[-1, 0] = float("nan")
    tiles = TileTriangles.build(hydrogens(positions, lattice), 5.0)
    assert int(tiles.pair_mask.sum()) == int(others.pair_mask.sum()) > 0


def test_periodic_batch_with_empty_and_isolated_systems(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Systems without atoms or without neighbours leave the tile pairs of
    the others unchanged, also with one pair of boxes screened at a time."""
    cell = _single_atom_crystal()
    assert cell.lattice is not None
    alone = TileTriangles.build(cell, 3.5)
    batch = Structure(
        numbers=torch.tensor([[0], [6], [6]], device=CPU),
        positions=cell.positions.expand(3, 1, 3).clone(),
        lattice=torch.stack([cell.lattice, 10.0 * cell.lattice, cell.lattice]),
    )

    for chunk in (_tile_search._SCREEN_CHUNK, 1):
        monkeypatch.setattr(_tile_search, "_SCREEN_CHUNK", chunk)
        tiles = TileTriangles.build(batch, 3.5)
        assert torch.equal(tiles.tp_shift, alone.tp_shift)
        assert torch.equal(tiles.pair_mask, alone.pair_mask)
        assert bool((tiles.tp_a == 1).all() and (tiles.tp_b == 1).all())

    # Neighbours along the axes only: pairs, but no triangle closes.
    assert alone.n_tile_pairs == 3
    triples = alone.materialize_triples().triples
    assert triples is not None and triples.ab.numel() == 0


def test_periodic_atoms_at_infinity_along_different_axes() -> None:
    """Two tiles at infinity along different axes have no neighbours, not even
    themselves, although the box around both is not empty."""
    positions = torch.zeros((2 * TILE_SIZE, 3), **DD64)
    positions[::2, 0] = positions[1::2, 1] = float("inf")
    lattice = 9.0 * torch.eye(3, **DD64)
    tiles = TileTriangles.build(hydrogens(positions, lattice), 4.0)
    assert tiles.n_tile_pairs == 0


def test_periodic_pair_key_overflow() -> None:
    """Tile pairs whose key exceeds 64 bits are rejected."""
    index = torch.zeros(1, dtype=torch.long)
    with pytest.raises(ValueError, match="64-bit"):
        _tile_search._sort_periodic_pairs(
            index,
            index,
            torch.tensor([[1, 0, 0]]),
            torch.ones((1, TILE_SIZE, TILE_SIZE), dtype=torch.bool),
            2**31 - 1,
        )


def test_triples_without_table_and_in_small_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Too many tiles for the lookup table, and candidates enumerated one at
    a time, give the same triples."""
    molecule = _random_molecule(40, seed=5, density=0.01)
    want = TileTriangles.build(molecule, 6.0).materialize_triples()
    assert want.pair_id is not None and want.triples is not None
    assert want.materialize_triples() is want

    monkeypatch.setattr(_tile_search, "_LUT_MAX_TILES", 1)
    monkeypatch.setattr(_tile_search, "_TRIPLE_CAND_CHUNK", 1)
    got = TileTriangles.build(molecule, 6.0, materialize_triples=True)
    assert got.pair_id is None and got.triples is not None
    for name in ("ab", "ac", "bc"):
        assert torch.equal(
            getattr(got.triples, name), getattr(want.triples, name)
        )


def test_invalid_arguments() -> None:
    """A wrong index dtype, a batch of batches, and a lattice that does not
    match the periodicity of the index are rejected."""
    molecule = _random_molecule(5)
    tiles = TileTriangles.build(molecule, 5.0)
    assert tiles.pair_id is not None
    with pytest.raises(ValueError, match="`pair_id` must have dtype"):
        tiles.replace(pair_id=tiles.pair_id.long())

    nested: Any = SimpleNamespace(numbers=torch.ones((1, 1, 2)))
    with pytest.raises(ValueError, match="must be 1D or 2D"):
        TileTriangles.build(nested, 5.0)

    cell = _single_atom_crystal()
    with pytest.raises(ValueError, match="is molecular"):
        tiles.displacements(molecule.positions, lattice=cell.lattice)
    with pytest.raises(ValueError, match="`lattice` is required"):
        TileTriangles.build(cell, 3.5).displacements(cell.positions)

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
"""Test CUDA ATM kernels (CSR Triton, 8x8x8 tile Triton, deterministic fallback)."""

from __future__ import annotations

import contextlib
from collections.abc import Generator

import pytest
import torch
from torch import autograd

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor._backends import triton as _triton
from tad_mctc.neighbor.atm import atm_energy, runs_natively
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..utils import compile_fullgraph
from .test_atm import (
    _assert_grads_close,
    _atm_torch,
    _check_empty,
    _check_transforms_step_aside,
    _factors,
    _index,
    _skewed_cell,
)
from .test_tile_triangles import (
    _close,
    _cluster_with_disconnected,
    _pair_factors_from_u,
    _random_molecule,
    _ref_atm_from_structure,
    _single_atom_crystal,
    _slab_2d_with_nan_inactive,
    _tile_atm_from_structure,
)

CUDA = torch.device("cuda")
DD64_GPU: DD = {"device": CUDA, "dtype": torch.float64}


@contextlib.contextmanager
def _deterministic(enabled: bool) -> Generator[None, None, None]:
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(enabled)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.fixture(autouse=True)
def _require_triton_runtime(request: pytest.FixtureRequest) -> None:
    """Skip ``@pytest.mark.triton`` tests when Triton cannot compile kernels."""
    if (
        request.node.get_closest_marker("triton") is not None
        and not _triton.is_available()
    ):
        pytest.skip(
            "Triton CUDA runtime unavailable (missing `triton` or Python.h)."
        )


@pytest.fixture(name="nondeterministic")
def fixture_nondeterministic() -> Generator[None, None, None]:
    """Disable deterministic algorithms so atomic Triton ATM kernels run."""
    with _deterministic(False):
        yield


def _gpu_structure(name: str) -> tuple[Structure, float]:
    if name == "skewed":
        return _skewed_cell(device=CUDA), 6.5
    if name == "single_atom":
        return _single_atom_crystal(device=CUDA), 6.5
    if name == "slab2d":
        return _slab_2d_with_nan_inactive(device=CUDA), 7.0
    m1 = _random_molecule(11, seed=2, device=CUDA)
    m2 = _random_molecule(19, seed=3, device=CUDA)
    return pack_structures([m1, m2]), 8.0


def _gpu_case(
    kind: str,
    name: str = "molecule",
    dtype: torch.dtype = torch.float64,
    *,
    small: bool = False,
) -> tuple[Triangles | TileTriangles, Tensor, Tensor, Tensor]:
    """Build a CUDA `(index, u, g, z)` case for either index type."""
    if kind == "triangles":
        if small:
            mol = _random_molecule(10, seed=7, dtype=dtype, device=CUDA)
            tri = Triangles.build(build_neighborlist(mol, 7.5))
        else:
            tri = _index(name).to(device=CUDA)
        u, g, z = (t.detach().to(CUDA) for t in _factors(tri.to("cpu"), dtype))
        return tri, u.requires_grad_(), g.requires_grad_(), z.requires_grad_()
    nat, cut = (10, 7.5) if small else (16, 8.5)
    s = (
        _gpu_structure("batch")[0]
        if name == "batch"
        else _random_molecule(nat, seed=4, dtype=dtype, device=CUDA)
    )
    tiles = TileTriangles.build(s, cut, materialize_triples=small)
    gen = torch.Generator().manual_seed(11)
    sh = tiles.entry_shape
    r0, r1, r2 = (
        torch.rand(sh, generator=gen, dtype=torch.float64).to(CUDA, dtype)
        for _ in range(3)
    )
    u, g, z = r0 * 30.0 + 2.0, torch.where(tiles.pair_mask, r1, 0.0), r2 + 0.05
    g[:, 0, ::2] = 0.0
    return tiles, u.requires_grad_(), g.requires_grad_(), z.requires_grad_()


def _ref_gpu(
    idx: Triangles | TileTriangles,
    u: Tensor,
    g: Tensor,
    damp: tuple[Tensor, float] | None,
) -> Tensor:
    """Reference GPU ATM sum without Triton kernels."""
    if isinstance(idx, Triangles):
        return _atm_torch(idx, u, g, damp)
    with _deterministic(True):
        return atm_energy(idx, u, g, damp)


def _weights(n: int, dtype: torch.dtype, batch: bool) -> list[Tensor]:
    ones = torch.ones(n, dtype=dtype, device=CUDA)
    ws = [ones, torch.linspace(0.5, 1.5, n, dtype=dtype, device=CUDA)]
    if batch:
        ps = ones.clone()
        ps[n // 2 :] = 2.5
        ws.extend([ones * 2.25, ps])
    return ws


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize(
    ("kind", "name", "coeff"),
    [
        ("triangles", "cell", 6.0),
        ("triangles", "molecule", 6.0),
        ("triangles", "batch", 6.0),
        ("triangles", "molecule", -0.4),
        ("triangles", "molecule", None),
        ("tile_triangles", "molecule", 6.0),
        ("tile_triangles", "batch", 6.0),
        ("tile_triangles", "molecule", -0.4),
        ("tile_triangles", "molecule", None),
    ],
)
def test_triton_factor_parity(
    kind: str, name: str, coeff: float | None
) -> None:
    """CSR and tile Triton match reference across geometries, damping, and ``g==0``."""
    idx, u, g, z = _gpu_case(kind, name)
    damp = None if coeff is None else (z, coeff)
    facs = (u, g) if damp is None else (u, g, z)
    assert runs_natively(idx, *facs)
    if kind == "triangles":
        assert runs_natively(None, *facs)
    e, ref = atm_energy(idx, u, g, damp), _ref_gpu(idx, u, g, damp)
    assert e.device.type == "cuda" and ref.abs().sum() > 0
    _close(e, ref)
    with torch.no_grad():
        _close(atm_energy(idx, u, g, damp), ref)
    for w in _weights(idx.n_point, u.dtype, name == "batch"):
        gs = autograd.grad(e, facs, w, retain_graph=True)
        want = autograd.grad(ref, facs, w, retain_graph=True)
        _assert_grads_close(gs, want, g, 1e-12, 1e-12)
        assert (gs[1][g.detach() == 0] == 0).all()


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize("name", ["skewed", "single_atom", "slab2d", "batch"])
def test_triton_tile_periodic_and_batch(name: str) -> None:
    """Tile Triton matches ``Triangles`` on periodic cells and flat batches."""
    s, cut = _gpu_structure(name)
    pr = s.positions.clone().requires_grad_()
    pt = s.positions.clone().requires_grad_()
    lr = None if s.lattice is None else s.lattice.clone().requires_grad_()
    lt = None if s.lattice is None else s.lattice.clone().requires_grad_()
    e_ref = _ref_atm_from_structure(
        s.replace(positions=pr, lattice=lr), cut, 6.0
    )
    tiles = TileTriangles.build(s, cut)
    e_t = _tile_atm_from_structure(
        tiles, pt, cut, 6.0, lattice=lt, periodic=s.periodic
    )
    _close(e_t, e_ref)
    tr = (pr,) if lr is None else (pr, lr)
    tt = (pt,) if lt is None else (pt, lt)
    ws = _weights(tiles.n_point, torch.float64, name == "batch")
    for w in (ws[0], ws[-1]):
        gt = autograd.grad(e_t, tt, w, retain_graph=True)
        gr = autograd.grad(e_ref, tr, w, retain_graph=True)
        for a, b in zip(gt, gr):
            assert torch.isfinite(a).all()
            _close(a, b)


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
def test_triton_tile_masks_and_inactive_cotangent() -> None:
    """Tile Triton ignores dirty ``~pair_mask`` slots and inactive cotangents."""

    def tile_case(s: Structure) -> tuple[TileTriangles, Tensor, Tensor, Tensor]:
        t = TileTriangles.build(s, 8.0)
        fs = _pair_factors_from_u(
            t.distance_squared(s.positions, fill=1.0), t.pair_mask, 8.0
        )
        u, g, z = (x.detach().requires_grad_() for x in fs)
        return t, u, g, z

    tm, uc, gc, zc = tile_case(_random_molecule(10, seed=1, device=CUDA))
    assert not bool(tm.pair_mask.all())
    ud = torch.where(tm.pair_mask, uc.detach(), 0.0).requires_grad_()
    gd = torch.where(tm.pair_mask, gc.detach(), 0.75).requires_grad_()
    zd = torch.where(tm.pair_mask, zc.detach(), 0.25).requires_grad_()
    ec = atm_energy(tm, uc, gc, (zc, 6.0))
    ed = atm_energy(tm, ud, gd, (zd, 6.0))
    _close(ed, ec)
    gd_s = autograd.grad(ed.sum(), (ud, gd, zd))
    gc_s = autograd.grad(ec.sum(), (uc, gc, zc))
    for a, b in zip(gd_s, gc_s):
        assert torch.isfinite(a).all() and (a[~tm.pair_mask] == 0).all()
        _close(a, b)
    td, u2, g2, z2 = tile_case(_cluster_with_disconnected(2, device=CUDA))
    e2 = atm_energy(td, u2, g2, (z2, 6.0))
    wo = torch.tensor([0.0, 0.0, 1.0, 1.5, 2.0, 2.5], **DD64_GPU)
    wb = wo.clone()
    wb[0], wb[1] = float("nan"), float("inf")
    gb = autograd.grad(e2, (u2, g2, z2), wb, retain_graph=True)
    go = autograd.grad(e2, (u2, g2, z2), wo)
    for a, b in zip(gb, go):
        assert torch.isfinite(a).all()
        _close(a, b)


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_triton_float32(kind: str) -> None:
    """Single-precision Triton kernels accumulate energy in float64."""
    idx, u, g, z = _gpu_case(kind, dtype=torch.float32)
    e = atm_energy(idx, u, g, (z, 6.0))
    exact = _ref_gpu(idx, u.double(), g.double(), (z.double(), 6.0))
    assert e.dtype == torch.float32
    assert (e.double() - exact).abs().max() < 1e-6 * exact.abs().max()
    gs = tuple(t.double() for t in autograd.grad(e.sum(), (u, g, z)))
    ref = _ref_gpu(idx, u, g, (z, 6.0))
    want = tuple(t.double() for t in autograd.grad(ref.sum(), (u, g, z)))
    _assert_grads_close(gs, want, g, 1e-4, 1e-4)


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_triton_empty_and_steps_aside(kind: str) -> None:
    """CUDA Triton handles empty inputs and steps aside for transforms."""

    def run_empty(
        i: Triangles | TileTriangles, a: Tensor, b: Tensor, c: Tensor
    ) -> Tensor:
        assert runs_natively(i, a, b, c)
        return atm_energy(i, a, b, (c, 6.0))

    _check_empty(run_empty, DD64_GPU, kind == "tile_triangles")
    idx, u0, g0, z0 = _gpu_case(kind, small=True)
    u, g, z = u0.detach(), g0.detach(), z0.detach()
    x = u.clone().requires_grad_()
    e_h = atm_energy(idx, x, g, (z, 6.0)).sum()
    r_h = _ref_gpu(idx, x, g, (z, 6.0)).sum()
    (gt,) = autograd.grad(e_h, x, create_graph=True)
    (gr,) = autograd.grad(r_h, x, create_graph=True)
    _close(autograd.grad(gt.sum(), x)[0], autograd.grad(gr.sum(), x)[0])

    def ref_u(u_in: Tensor) -> Tensor:
        return _ref_gpu(idx, u_in, g, (z, 6.0))

    _check_transforms_step_aside(idx, (u, g, z), ref_u)


@pytest.mark.triton
@requires_compile
@pytest.mark.usefixtures("reset_dynamo", "nondeterministic")
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_triton_compile(kind: str) -> None:
    """``torch.compile(fullgraph=True)`` steps aside from CUDA Triton kernels."""
    idx, u, g, z = _gpu_case(kind, small=True)

    def eval_c(u_in: Tensor, g_in: Tensor, z_in: Tensor) -> Tensor:
        assert not runs_natively(idx, u_in, g_in, z_in)
        return atm_energy(idx, u_in, g_in, (z_in, 6.0))

    e, ref = compile_fullgraph(eval_c)(u, g, z), _ref_gpu(idx, u, g, (z, 6.0))
    _close(e, ref)
    got = autograd.grad(e.sum(), (u, g, z))
    want = autograd.grad(ref.sum(), (u, g, z))
    _assert_grads_close(got, want, g, 1e-12, 1e-12)


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_cuda_deterministic_fallback_and_mixed_devices(kind: str) -> None:
    """Determinism disables Triton and CPU/CUDA mismatch raises ``ValueError``."""
    with _deterministic(True):
        idx, u, g, z = _gpu_case(kind, "cell")
        assert not runs_natively(idx, u, g, z) and not runs_natively(
            None, u, g, z
        )
        w = torch.linspace(0.5, 1.5, idx.n_point, **DD64_GPU)

        def run() -> tuple[Tensor, ...]:
            e = atm_energy(idx, u, g, (z, 6.0))
            return (e, *autograd.grad(e, (u, g, z), w))

        first, second = run(), run()
        assert all(torch.equal(a, b) for a, b in zip(first, second))
        if isinstance(idx, Triangles):
            ref = _atm_torch(idx, u, g, (z, 6.0))
            _close(first[0], ref)
            want = autograd.grad(ref, (u, g, z), w)
            _assert_grads_close(first[1:], want, g, 1e-12, 1e-12)
        cpu_idx = idx.to(device=torch.device("cpu"))
        assert not runs_natively(cpu_idx, u, g, z)
        with pytest.raises(ValueError, match="index is on cpu"):
            atm_energy(cpu_idx, u, g, (z, 6.0))


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize("damped", [True, False])
def test_triton_tile_partially_dead_lane_no_nan_bleed(damped: bool) -> None:
    """Partially-dead `~ok` lanes with extreme `z` or `u == 0` on live pairs
    never bleed `NaN` onto live triangles in any kernel mode."""
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.7, 0.0],
            [20.0, 0.0, 0.0],
            [22.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=CUDA,
    )
    s = Structure(
        numbers=torch.full((5,), 6, dtype=torch.long, device=CUDA),
        positions=pos,
    )
    tiles = TileTriangles.build(s, 5.0, materialize_triples=True)
    assert tiles.n_tile_pairs == 1

    # Map original atom index -> cluster slot inside the single 8-atom tile.
    slot_of = {
        int(tiles.cluster_atoms[0, k]): k
        for k in range(8)
        if bool(tiles.cluster_valid[0, k])
    }

    def pair_slot(a: int, b: int) -> tuple[int, int]:
        sa, sb = slot_of[a], slot_of[b]
        return (sb, sa) if sa < sb else (sa, sb)

    u0 = tiles.distance_squared(pos, fill=1.0).to(torch.float32)
    g0 = torch.where(tiles.pair_mask, 1.0 / (u0 * u0.sqrt()), 0.0)
    z0 = torch.where(tiles.pair_mask, 0.5 / u0.sqrt(), 0.0)
    p34 = pair_slot(3, 4)

    # Case 1: self-tile `z` overflow (`z1 * z2 = inf`, dead closing side `z3 = 0`).
    # Case 2: coincident active pair `u == 0` closing no triangle (`inv_u = inf`).
    # Case 3: `g1 * g2` overflow (`g = 1.2e19` on `p34`) and `ll` overflow (`u = 1e14`).
    scenarios = []
    if damped:
        z_ovf = z0.clone()
        z_ovf[0, p34[0], p34[1]] = 1.2e19
        scenarios.append((u0.clone(), g0.clone(), z_ovf))
    u_zero = u0.clone()
    u_zero[0, p34[0], p34[1]] = 0.0
    scenarios.append((u_zero, g0.clone(), z0.clone()))
    g_ovf = g0.clone()
    g_ovf[0, p34[0], p34[1]] = 1.2e19
    scenarios.append((u0.clone(), g_ovf, z0.clone()))
    u_huge = u0.clone()
    u_huge[0, p34[0], p34[1]] = 1e14
    scenarios.append((u_huge, g0.clone(), z0.clone()))

    w = torch.tensor(
        [1.0, 1.5, 2.0, 0.5, 0.7], dtype=torch.float32, device=CUDA
    )
    ref_e = _ref_gpu(tiles, u0, g0, (z0, 6.0) if damped else None)
    for u_in, g_in, z_in in scenarios:
        u = u_in.detach().requires_grad_()
        g = g_in.detach().requires_grad_()
        z = z_in.detach().requires_grad_()
        damp = (z, 6.0) if damped else None
        facs = (u, g, z) if damped else (u, g)

        with torch.no_grad():
            e_nograd = atm_energy(tiles, u, g, damp)
        e = atm_energy(tiles, u, g, damp)
        assert torch.isfinite(e_nograd).all() and torch.isfinite(e).all()
        torch.testing.assert_close(
            e_nograd[:3], ref_e[:3], rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(e[:3], ref_e[:3], rtol=1e-5, atol=1e-6)

        for grad_w in (torch.ones_like(w), w):
            grads = autograd.grad(e, facs, grad_w, retain_graph=True)
            for t in grads:
                assert torch.isfinite(t).all()


@pytest.mark.triton
@pytest.mark.usefixtures("nondeterministic")
@pytest.mark.parametrize(
    ("dtype", "u_val", "z_val"),
    [
        (torch.float32, 1e-14, 1e5),
        (torch.float64, 1e-103, 1e30),
    ],
)
def test_triton_tile_extreme_damped_inv_du_no_overflow(
    dtype: torch.dtype, u_val: float, z_val: float
) -> None:
    """Extreme damped triangles do not overflow `inv_du` in `MODE != 0` and
    match `MODE == 0`."""
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.866, 0.0]],
        dtype=dtype,
        device=CUDA,
    )
    s = Structure(
        numbers=torch.full((3,), 6, dtype=torch.long, device=CUDA),
        positions=pos,
    )
    tiles = TileTriangles.build(s, 3.0, materialize_triples=True)

    u = torch.where(
        tiles.pair_mask,
        torch.tensor(u_val, dtype=dtype, device=CUDA),
        torch.tensor(1.0, dtype=dtype, device=CUDA),
    ).requires_grad_()
    g = torch.where(
        tiles.pair_mask,
        torch.tensor(1.0, dtype=dtype, device=CUDA),
        torch.tensor(0.0, dtype=dtype, device=CUDA),
    ).requires_grad_()
    z = torch.where(
        tiles.pair_mask,
        torch.tensor(z_val, dtype=dtype, device=CUDA),
        torch.tensor(0.0, dtype=dtype, device=CUDA),
    ).requires_grad_()
    w = torch.tensor([1.0, 1.5, 2.0], dtype=dtype, device=CUDA)

    with torch.no_grad():
        e_nograd = atm_energy(tiles, u, g, (z, 1.0))
    e = atm_energy(tiles, u, g, (z, 1.0))
    assert torch.isfinite(e_nograd).all() and torch.isfinite(e).all()
    torch.testing.assert_close(e, e_nograd, rtol=1e-6, atol=0.0)

    for grad_w in (torch.ones_like(w), w):
        grads = autograd.grad(e, (u, g, z), grad_w, retain_graph=True)
        for t in grads:
            assert torch.isfinite(t).all()

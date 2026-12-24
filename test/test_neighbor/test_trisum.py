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
"""Test :mod:`tad_mctc.neighbor.trisum` on ``Triangles`` and ``TileTriangles``."""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import autograd, func
from torch.utils import _pytree as pytree

from tad_mctc._version import __tversion__
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor import _trisum_walkers
from tad_mctc.neighbor.atm import atm_angular
from tad_mctc.neighbor.list import (
    NeighborList,
    build_neighborlist,
    split_by_system,
)
from tad_mctc.neighbor.pairs import PairGeometry
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.neighbor.trisum import (
    _TriangleReduce,
    triangle_sum,
    triangle_sum_vjp,
)
from tad_mctc.tools.compile import is_compile_supported
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..utils import compile_fullgraph, hydrogens
from .test_atm import _assert_close_to_scale, _random_positions, _skewed_cell
from .test_tile_triangles import _tri_pair_u

CPU = torch.device("cpu")
DD64: DD = {"device": CPU, "dtype": torch.float64}
FILL = (1.0, 0.0, 0.0)


@functools.cache
def _structure(name: str) -> Structure:
    """Skewed periodic cell, molecule, small molecule, or flat two-mol batch."""
    if name == "cell":
        return _skewed_cell()
    if name in ("molecule", "small"):
        return hydrogens(_random_positions(10 if name == "small" else 24, 1))
    mols = [hydrogens(_random_positions(n, seed=n)) for n in (10, 16)]
    return pack_structures(mols)


@functools.cache
def _csr_pair(name: str, cutoff: float = 7.0) -> tuple[NeighborList, Triangles]:
    nbl = build_neighborlist(_structure(name), cutoff)
    return nbl, Triangles.build(nbl)


def _csr_values(
    index: Triangles, seed: int = 7, dd: DD = DD64
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Entry values `(u, g, r)` (every fifth `g` zero), point `p`, param `b`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, m = index.slot.shape[-1], index.n_point
    u = (torch.rand(n, generator=gen, **DD64) * 30.0 + 2.0).to(**dd)
    g = torch.rand(n, generator=gen, **DD64).to(**dd)
    g[::5] = 0.0
    r = (torch.rand(n, generator=gen, **DD64) + 0.05).to(**dd)
    p = (torch.rand(m, generator=gen, **DD64) + 0.5).to(**dd)
    b = torch.tensor(6.0, **dd)
    return tuple(t.requires_grad_() for t in (u, g, r, p, b))  # type: ignore[return-value]


def _geom_factors(
    u_raw: Tensor, live: Tensor, cutoff: float
) -> tuple[Tensor, Tensor, Tensor]:
    u = torch.where(live, u_raw, 1.0)
    dist, rc2 = u.sqrt(), cutoff * cutoff
    g = torch.where(
        live & (u < rc2), 3.0 * (1.0 - (u / rc2) ** 4) / (u * dist), 0.0
    )
    return u, g, torch.where(live, (2.2 / dist) ** 2, 0.0)


def _pos_factors(
    idx: Triangles | TileTriangles,
    nbl: NeighborList,
    s: Structure,
    pos: Tensor,
    cutoff: float,
) -> tuple[Tensor, Tensor, Tensor]:
    if isinstance(idx, TileTriangles):
        u_raw = idx.distance_squared(
            pos, lattice=s.lattice, periodic=s.periodic, fill=1.0
        )
        return _geom_factors(u_raw, idx.pair_mask, cutoff)
    geom = PairGeometry.from_structure(
        s.replace(positions=pos), pad_phantom=True
    )
    u_raw, live = _tri_pair_u(nbl, idx, geom)
    return _geom_factors(u_raw, live, cutoff)


def _fn(sides: Any, vertices: Any, params: Any) -> Tensor:
    """ATM-like three-body formula using entry, point, and global values."""
    (u1, g1, r1), (u2, g2, r2), (u3, g3, r3) = sides
    (p1,), (p2,), (p3,) = vertices
    (b,) = params
    damp = 1.0 / (1.0 + b * (r1 * r2 * r3))
    return (g1 * g2 * g3) * atm_angular(u1, u2, u3) * damp * (p1 * p2 * p3)


def _ours(
    index: Triangles | TileTriangles, *values: Tensor, chunk: int | None = 97
) -> Tensor:
    u, g, r, p, b = values
    return triangle_sum(
        index, _fn, (u, g, r), (p,), (b,), fill=FILL, chunk=chunk
    )


def _reference(index: Triangles, *values: Tensor) -> Tensor:
    """Plain PyTorch sum over all triangles at once (small systems)."""
    u, g, r, p, b = values
    tri = index.chunk(0, index.capacity, compact=True)
    sides = tuple(
        tuple(x.index_select(0, s) for x in (u, g, r))
        for s in (tri.side_cj, tri.side_ck, tri.side_jk)
    )
    verts = tuple(
        (p.index_select(0, i),) for i in (tri.idx_c, tri.idx_j, tri.idx_k)
    )
    e = _fn(sides, verts, (b,))
    out = p.new_zeros(index.n_point)
    for i in (tri.idx_c, tri.idx_j, tri.idx_k):
        out = out.index_add(0, i, e)
    return out


def _geom_case(
    kind: str,
    name: str,
    cutoff: float = 7.0,
    *,
    materialize: bool = False,
    device: torch.device = CPU,
) -> tuple[
    Triangles | TileTriangles,
    tuple[Tensor, Tensor, Tensor],
    Callable[..., Tensor],
    Callable[..., Tensor],
]:
    """Build `(index, (pos, p, b), eval_ours, eval_ref)` for either layout."""
    s = _structure(name).to(device=device)
    if device.type == "cpu":
        nbl, tri = _csr_pair(name, cutoff)
    else:
        nbl = build_neighborlist(s, cutoff)
        tri = Triangles.build(nbl)
    idx: Triangles | TileTriangles = (
        TileTriangles.build(s, cutoff, materialize_triples=materialize)
        if kind == "tile_triangles"
        else tri
    )
    dd: DD = {"device": device, "dtype": torch.float64}
    gen = torch.Generator(device="cpu").manual_seed(7)
    p0 = (torch.rand(tri.n_point, generator=gen, **DD64) + 0.5).to(**dd)
    leaves = (
        s.positions.detach().clone().requires_grad_(),
        p0.requires_grad_(),
        torch.tensor(6.0, **dd, requires_grad=True),
    )
    # several chunks each; the cell has far more tile triples than the others
    ch0 = 97 if kind == "triangles" else (8192 if name == "cell" else 512)

    def eval_ours(
        pos: Tensor, p: Tensor, b: Tensor, chunk: int | None = ch0
    ) -> Tensor:
        return _ours(
            idx, *_pos_factors(idx, nbl, s, pos, cutoff), p, b, chunk=chunk
        )

    def eval_ref(pos: Tensor, p: Tensor, b: Tensor) -> Tensor:
        return _reference(tri, *_pos_factors(tri, nbl, s, pos, cutoff), p, b)

    return idx, leaves, eval_ours, eval_ref


def _close(got: Tensor, ref: Tensor) -> None:
    _assert_close_to_scale(
        got, ref, rtol=1e-11, atol_scale=1e-13, min_scale=1.0
    )


@pytest.fixture(name="decode", params=["python", "native"])
def fixture_decode(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Decode CSR candidates in Python (env var) or native C++."""
    if request.param == "python":
        monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
        return "python"
    from tad_mctc.neighbor._backends import native as _native

    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    if not _native.is_available():
        pytest.skip("native extension not available")
    return "native"


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
@pytest.mark.parametrize("name", ["cell", "molecule", "batch"])
def test_matches_reference_to_third_order(kind: str, name: str) -> None:
    """Energies and 1st/2nd/3rd derivatives match plain PyTorch across CSR and
    multi-chunk TileTriangles for cell, molecule, and flat batch."""
    idx, leaves, eval_ours, eval_ref = _geom_case(kind, name)
    if isinstance(idx, TileTriangles) and name == "molecule":
        tt = idx.materialize_triples().triples
        assert tt is not None and tt.ab.shape[0] > 2  # forces multi-chunk walk
    ours, ref = eval_ours(*leaves), eval_ref(*leaves)
    assert ref.abs().sum() > 0
    _close(ours, ref)
    gen = torch.Generator(device="cpu").manual_seed(3)
    w = torch.rand(idx.n_point, generator=gen, **DD64)
    d1 = autograd.grad(ours, leaves, w, create_graph=True)
    d0 = autograd.grad(ref, leaves, w, create_graph=True)
    for got, want in zip(d1, d0):
        _close(got, want)
    v = torch.rand_like(leaves[0])
    h1 = autograd.grad((d1[0] * v).sum(), leaves, create_graph=True)
    h0 = autograd.grad((d0[0] * v).sum(), leaves, create_graph=True)
    for got, want in zip(h1, h0):
        _close(got, want)
    _close(
        autograd.grad((h1[0] * v).sum(), leaves[2])[0],
        autograd.grad((h0[0] * v).sum(), leaves[2])[0],
    )


def test_csr_native_decode_matches_reference(decode: str) -> None:
    """CSR Python and native candidate decoding match on direct entry values."""
    del decode
    _, index = _csr_pair("molecule")
    values = _csr_values(index)
    ours, ref = _ours(index, *values), _reference(index, *values)
    _close(ours, ref)
    w = torch.linspace(0.5, 1.5, index.n_point, **DD64)
    for a, b in zip(
        autograd.grad(ours, values, w), autograd.grad(ref, values, w)
    ):
        _close(a, b)


def test_gradcheck() -> None:
    """Finite-difference 1st and 2nd order check on small chunked CSR index."""
    index = Triangles.build(
        build_neighborlist(hydrogens(_random_positions(6, seed=2)), 4.0)
    )
    assert 0 < int(index.first[-1]) < 200
    u, g, r, p, b = _csr_values(index)
    args = (u, (g.detach() + 0.1).requires_grad_(), r, p, b)

    def f(*x: Tensor) -> Tensor:
        return _ours(index, *x, chunk=64)

    assert autograd.gradcheck(f, args, fast_mode=True)
    assert autograd.gradgradcheck(f, args, fast_mode=True)


def test_forward_mode() -> None:
    """Forward mode (``jvp``, ``jacfwd``, ``hessian``, nested ``jvp``/``jacfwd``,
    eager ``forward_ad``, all-``None`` tangents) on CSR and ``TileTriangles``.
    """
    _, index = _csr_pair("molecule")
    u, g, r, p, b = (t.detach() for t in _csr_values(index))
    tangent = torch.rand_like(u)

    def of_u(x: Tensor) -> Tensor:
        return _ours(index, x, g, r, p, b)

    def ref_of_u(x: Tensor) -> Tensor:
        return _reference(index, x, g, r, p, b)

    def sum_u(x: Tensor) -> Tensor:
        return of_u(x).sum()

    def ref_sum_u(x: Tensor) -> Tensor:
        return ref_of_u(x).sum()

    def of_head(h: Tensor) -> Tensor:
        return of_u(torch.cat([h, u[4:]])).sum()

    def ref_head(h: Tensor) -> Tensor:
        return ref_of_u(torch.cat([h, u[4:]])).sum()

    def jvp_of_u(x: Tensor) -> Tensor:
        return func.jvp(of_u, (x,), (tangent,))[1]

    def ref_jvp_u(x: Tensor) -> Tensor:
        return func.jvp(ref_of_u, (x,), (tangent,))[1]

    _, jvp_got = func.jvp(of_u, (u,), (tangent,))  # type: ignore[misc]
    _, jvp_want = func.jvp(ref_of_u, (u,), (tangent,))  # type: ignore[misc]
    _close(jvp_got, jvp_want)
    _close(func.jacfwd(of_u)(u), func.jacrev(of_u)(u))
    _close(func.hessian(sum_u)(u), func.hessian(ref_sum_u)(u))
    _close(
        func.jacfwd(func.jacfwd(of_head))(u[:4]),
        func.jacrev(func.jacrev(ref_head))(u[:4]),
    )
    _, jvp2 = func.jvp(jvp_of_u, (u,), (tangent,))  # type: ignore[misc]
    _, want2 = func.jvp(ref_jvp_u, (u,), (tangent,))  # type: ignore[misc]
    _close(jvp2, want2)
    fad = autograd.forward_ad
    with fad.dual_level():
        out_tan = fad.unpack_dual(of_u(fad.make_dual(u, tangent))).tangent
        assert fad.unpack_dual(of_u(u)).tangent is None  # all-None `_shapes`
    assert out_tan is not None
    _close(out_tan, jvp_want)

    _, (pos0, p0, b0), eval_t, eval_r = _geom_case(
        "tile_triangles", "small", 7.5, materialize=True
    )
    pos, p_t, b_t = pos0.detach(), p0.detach(), b0.detach()

    def tile_of_pos(x: Tensor) -> Tensor:
        return eval_t(x, p_t, b_t)

    def ref_of_pos(x: Tensor) -> Tensor:
        return eval_r(x, p_t, b_t)

    dp = torch.rand_like(pos)
    _, t_jvp = func.jvp(tile_of_pos, (pos,), (dp,))  # type: ignore[misc]
    _, r_jvp = func.jvp(ref_of_pos, (pos,), (dp,))  # type: ignore[misc]
    _close(t_jvp, r_jvp)
    _close(func.jacfwd(tile_of_pos)(pos), func.jacrev(ref_of_pos)(pos))
    with fad.dual_level():
        t_tan = fad.unpack_dual(tile_of_pos(fad.make_dual(pos, dp))).tangent
        assert fad.unpack_dual(tile_of_pos(pos)).tangent is None
    assert t_tan is not None
    _close(t_tan, r_jvp)


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_vmap_and_eager_transformed_backward(kind: str) -> None:
    """``vmap`` over values and eager forward with vectorized/vmapped/forward-AD
    backward (``create_graph`` False & True) match reference on both layouts."""
    _, (pos0, p0, b0), eval_ours, eval_ref = _geom_case(
        kind, "small", 7.5, materialize=True
    )
    pos, p, b = pos0.detach(), p0.detach(), b0.detach()

    def of_pos(x: Tensor) -> Tensor:
        return eval_ours(x, p, b)

    def ref_pos(x: Tensor) -> Tensor:
        return eval_ref(x, p, b)

    ps = torch.stack([pos, pos + 0.05])
    _close(func.vmap(of_pos)(ps), torch.stack([ref_pos(x) for x in ps]))
    jac_ref = func.jacrev(ref_pos)(pos)
    nat = pos.shape[0]
    ones = torch.ones(nat, **DD64)
    ws = torch.stack([ones, torch.linspace(0.5, 1.5, nat, **DD64)])
    dw = torch.linspace(0.2, 1.4, nat, **DD64)
    exp_vmap = torch.einsum("bn,nmd->bmd", ws, jac_ref)
    exp_tan = torch.einsum("n,nmd->md", dw, jac_ref)
    for cg in (False, True):
        jv = autograd.functional.jacobian(
            of_pos, pos, create_graph=cg, vectorize=True
        )
        assert isinstance(jv, Tensor)
        _close(jv, jac_ref)
        pl = pos.clone().requires_grad_()
        e = of_pos(pl)

        def vjp_w(w: Tensor) -> Tensor:
            return autograd.grad(e, pl, w, retain_graph=True, create_graph=cg)[
                0
            ]

        _close(func.vmap(vjp_w)(ws), exp_vmap)
        with autograd.forward_ad.dual_level():
            wd = autograd.forward_ad.make_dual(ones, dw)
            (gd,) = autograd.grad(e, pl, wd, retain_graph=True, create_graph=cg)
            tan = autograd.forward_ad.unpack_dual(gd).tangent
        assert tan is not None
        _close(tan, exp_tan)


@pytest.mark.parametrize("kind", ["molecules", "cells"])
def test_vmap_over_stacked_systems(kind: str, decode: str) -> None:
    """``vmap`` over stacked CSR indices of a batch matches per-system sums."""
    del decode
    if kind == "molecules":
        mols = [hydrogens(_random_positions(n, seed=n)) for n in (12, 20)]
    else:
        lat = 6.0 * torch.eye(3, **DD64)
        mols = [
            hydrogens(_random_positions(4, 1) % 6.0, lattice=lat),
            hydrogens(_random_positions(7, 2) % 7.8, lattice=1.3 * lat),
        ]
    stacked = Triangles.build(
        split_by_system(build_neighborlist(pack_structures(mols), 7.1))
    )
    ns, n_slot = stacked.slot.shape
    gen = torch.Generator(device="cpu").manual_seed(5)
    us = torch.rand(ns, n_slot, generator=gen, **DD64) * 20.0 + 2.0
    gs = torch.rand(ns, n_slot, generator=gen, **DD64)
    rs = torch.rand(ns, n_slot, generator=gen, **DD64) + 0.05
    ps, b = torch.ones(ns, stacked.n_point, **DD64), torch.tensor(6.0, **DD64)

    def energy(
        tri: Triangles, u: Tensor, g: Tensor, r: Tensor, p: Tensor
    ) -> Tensor:
        return _ours(tri, u, g, r, p, b)

    def energy_sum(
        tri: Triangles, u: Tensor, g: Tensor, r: Tensor, p: Tensor
    ) -> Tensor:
        return energy(tri, u, g, r, p).sum()

    got = func.vmap(energy)(stacked, us, gs, rs, ps)
    grad = func.vmap(func.grad(energy_sum, argnums=1))(stacked, us, gs, rs, ps)
    for i in range(ns):
        mine = pytree.tree_map(lambda t, i=i: t[i], stacked)
        u = us[i].clone().requires_grad_()
        want = _reference(mine, u, gs[i], rs[i], ps[i], b)
        assert want.abs().sum() > 0
        _close(got[i], want)
        _close(grad[i], autograd.grad(want.sum(), u)[0])


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_chunks_fused_partial_grad_and_tail(kind: str) -> None:
    """Multi-chunk parity, fused forces, partial ``requires_grad``, ``None``
    cotangent ``_shapes``, broadcast ``NaN``, and trailing dims on both layouts.
    """
    idx, (pos0, p0, b0), eval_ours, eval_ref = _geom_case(kind, "molecule")
    pos = pos0.detach().clone().requires_grad_()
    p, b = p0.detach().clone(), b0.detach().clone().requires_grad_()
    with torch.no_grad():
        plain = eval_ours(pos, p, b)
    ref = eval_ref(pos, p, b)
    for chunk in (1, 1_000_000):
        e = eval_ours(pos, p, b, chunk)
        _close(e, plain)
        _close(e, ref)

    e, n = eval_ours(pos, p, b), idx.n_point
    for w in (
        torch.full((n,), 2.5, **DD64),
        torch.tensor(2.5, **DD64).expand(n),
        torch.linspace(0.1, 1.0, n, **DD64),
    ):
        for a, c in zip(
            autograd.grad(e, (pos, b), w, retain_graph=True),
            autograd.grad(ref, (pos, b), w, retain_graph=True),
        ):
            _close(a, c)

    # Multi-output 2nd-order backward with unused `_d_b` exercises `_shapes`.
    d_pos, _d_b = autograd.grad(e.sum(), (pos, b), create_graph=True)
    r_pos, _r_b = autograd.grad(ref.sum(), (pos, b), create_graph=True)
    _close(autograd.grad(d_pos.sum(), b)[0], autograd.grad(r_pos.sum(), b)[0])

    nan_w = torch.tensor(float("nan"), **DD64).expand(n)
    assert nan_w.stride(0) == 0
    (dn,) = autograd.grad(eval_ours(pos, p, b), pos, nan_w)
    (rn,) = autograd.grad(eval_ref(pos, p, b), pos, nan_w)
    assert torch.equal(torch.isnan(dn), torch.isnan(rn))

    def vec_fn(sides: Any, vertices: Any, params: Any) -> Tensor:
        del params
        (s1,), (s2,), (s3,) = sides
        (v1,), (v2,), (v3,) = vertices
        return ((s1 * s2 * s3) * (v1 + v2 + v3)).sum(dim=-1)

    s, (nbl, tri) = _structure("molecule"), _csr_pair("molecule")
    v_pt = torch.stack(
        [p0.detach(), 0.5 * p0.detach()], dim=-1
    ).requires_grad_()
    _, g_c, _ = _pos_factors(tri, nbl, s, pos0.detach(), 7.0)
    ev_ref = triangle_sum(
        tri, vec_fn, (torch.stack([g_c, 0.3 * g_c], dim=-1),), (v_pt,), fill=0.0
    )
    if isinstance(idx, TileTriangles):
        _, g_t, _ = _pos_factors(idx, nbl, s, pos0.detach(), 7.0)
        e_in = torch.stack([g_t, 0.3 * g_t], dim=-1).requires_grad_()
        ev = triangle_sum(idx, vec_fn, (e_in,), (v_pt,), fill=0.0, chunk=512)
        _close(ev, ev_ref)
        assert autograd.grad(ev.sum(), e_in)[0].shape == e_in.shape
    else:
        assert autograd.grad(ev_ref.sum(), v_pt)[0].shape == v_pt.shape


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_vjp(kind: str) -> None:
    """:func:`triangle_sum_vjp` is differentiable and matches reference on CSR
    and multi-chunk ``TileTriangles``."""
    s, (nbl, _) = _structure("molecule"), _csr_pair("molecule")
    idx, (pos, p, b), _, eval_ref = _geom_case(kind, "molecule")
    w = torch.linspace(0.5, 1.5, idx.n_point, **DD64)
    facs = _pos_factors(idx, nbl, s, pos, 7.0)
    d_e, d_p, d_b = triangle_sum_vjp(
        idx, _fn, facs, (p,), (b,), w, fill=FILL, chunk=512
    )
    (d_pos,) = autograd.grad(facs, pos, d_e, create_graph=True)
    want = autograd.grad(eval_ref(pos, p, b), (pos, p, b), w, create_graph=True)
    for got, ref in zip((d_pos, d_p[0], d_b[0]), want):
        _close(got, ref)
    _close(autograd.grad(d_pos.sum(), b)[0], autograd.grad(want[0].sum(), b)[0])


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_integer_inputs(kind: str) -> None:
    """Integers reach the formula as such, e.g. to look up parameters, and have
    no derivative."""
    idx = _geom_case(kind, "small")[0]
    entry = torch.randint(3, idx.entry_shape, device=CPU)
    point = torch.arange(idx.n_point, device=CPU) % 3
    table = torch.tensor([0.5, 1.5, 2.5], **DD64, requires_grad=True)

    def product(sides: Any, vertices: Any, params: Any) -> Tensor:
        del params
        (e1,), (e2,), (e3,) = sides
        (p1,), (p2,), (p3,) = vertices
        return e1 * e2 * e3 * p1 * p2 * p3

    def look_up(sides: Any, vertices: Any, params: Any) -> Tensor:
        (values,) = params
        return product(
            [(values[t],) for (t,) in sides],
            [(values[t],) for (t,) in vertices],
            (),
        )

    ref = triangle_sum(idx, product, (table[entry],), (table[point],))
    out = triangle_sum(idx, look_up, (entry,), (point,), (table,))
    assert ref.sum() > 0
    _close(out, ref)

    d_entry, d_point, (d_table,) = triangle_sum_vjp(
        idx, look_up, (entry,), (point,), (table,), torch.ones_like(ref)
    )
    assert d_entry == d_point == (None,)
    assert d_table is not None
    _close(d_table, autograd.grad(ref.sum(), table)[0])


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_empty_and_meta(kind: str) -> None:
    """Empty (0 atoms, 0 pairs, 0 triangles) and ``meta`` indices with point
    and parameter inputs return zero-shaped / ``meta`` tensors cleanly."""
    for pos in (
        torch.empty((0, 3), **DD64),
        torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], **DD64),
        torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD64),
    ):
        s = hydrogens(pos)
        idx: Triangles | TileTriangles = (
            TileTriangles.build(s, 5.0)
            if kind == "tile_triangles"
            else Triangles.build(build_neighborlist(s, 5.0))
        )
        sh = idx.entry_shape
        u, g, r = (torch.ones(sh, **DD64).requires_grad_() for _ in range(3))
        p = torch.ones(pos.shape[0], **DD64).requires_grad_()
        b = torch.tensor(6.0, **DD64, requires_grad=True)
        e = _ours(idx, u, g, r, p, b)
        assert e.shape == (pos.shape[0],) and (e == 0).all()
        grads = autograd.grad(e.sum(), (u, g, r, p, b), allow_unused=True)
        assert all(d is None or d.abs().sum() == 0 for d in grads)

    base = _geom_case(kind, "small")[0]
    if isinstance(base, TileTriangles):
        assert base.triples is None
    m_dd: DD = {"device": torch.device("meta"), "dtype": torch.float64}
    mu, mg, mr = (torch.empty(base.entry_shape, **m_dd) for _ in range(3))
    mp, mb = torch.empty(base.n_point, **m_dd), torch.empty((), **m_dd)
    me = _ours(base.to(device=torch.device("meta")), mu, mg, mr, mp, mb)
    assert me.device.type == "meta" and me.shape == (base.n_point,)


@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
def test_arguments_and_unmaterialized(kind: str) -> None:
    """Scalar ``fill``, error validation (``fill``, ``chunk``, mixed device,
    tile shape), and unmaterialized ``TileTriangles`` transform errors."""
    idx = _geom_case(kind, "small")[0]
    sh = idx.entry_shape
    u, g, r = (torch.full(sh, v, **DD64) for v in (5.0, 0.2, 0.5))
    p, b = torch.ones(idx.n_point, **DD64), torch.tensor(6.0, **DD64)
    out = triangle_sum(idx, _fn, (u, g, r), (p,), (b,), fill=1.0)
    assert out.shape == (idx.n_point,)
    with pytest.raises(ValueError, match="fill values"):
        triangle_sum(idx, _fn, (u, g, r), (p,), (b,), fill=(1.0, 0.0))
    with pytest.raises(ValueError, match="at least one candidate"):
        triangle_sum(idx, _fn, (u, g, r), (p,), (b,), chunk=0)
    with pytest.raises(ValueError, match="index is on"):
        triangle_sum(idx, _fn, (u.to("meta"), g, r), (p,), (b,))
    if isinstance(idx, TileTriangles):
        with pytest.raises(ValueError, match="leading shape"):
            triangle_sum(idx, _fn, (u[:, 0, 0], g, r), (p,), (b,))

        def unmat(x: Tensor) -> Tensor:
            return triangle_sum(idx, _fn, (x, g, r), (p,), (b,), fill=FILL)

        with pytest.raises(RuntimeError, match="materialize_triples"):
            func.jacrev(unmat)(u)
        with pytest.raises(RuntimeError, match="materialize_triples"):
            func.vmap(unmat)(torch.stack([u, u]))
        if is_compile_supported():
            torch._dynamo.reset()
            compile_match = (
                "materialize_triples"
                if __tversion__ >= "2.9.0"
                else "materialize_triples|Observed exception"
            )
            try:
                with pytest.raises(RuntimeError, match=compile_match):
                    torch.compile(unmat, backend="eager", fullgraph=True)(u)
            finally:
                torch._dynamo.reset()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_compile(kind: str, device: str) -> None:
    """``torch.compile(fullgraph=True)`` forward + backward on CSR and
    ``TileTriangles`` (CPU and CUDA)."""
    _, leaves, eval_ours, _ = _geom_case(
        kind, "small", 7.5, materialize=True, device=torch.device(device)
    )

    def energy_fn(pos: Tensor, p: Tensor, b: Tensor) -> Tensor:
        return eval_ours(pos, p, b, chunk=None)

    e_c, e_r = compile_fullgraph(energy_fn)(*leaves), energy_fn(*leaves)
    _close(e_c, e_r)
    for a, c in zip(
        autograd.grad(e_c.sum(), leaves), autograd.grad(e_r.sum(), leaves)
    ):
        _close(a, c)


def _directional_hessian(f: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Hessian-vector product, reverse mode over reverse mode."""
    v = torch.cos(torch.arange(x.numel(), **DD64)).reshape(x.shape)
    return func.grad(lambda y: (func.grad(f)(y) * v).sum())(x)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("kind", ["triangles", "tile_triangles"])
@pytest.mark.parametrize(
    "evaluate",
    [
        pytest.param(lambda f, x: func.grad(f)(x), id="gradient"),
        pytest.param(_directional_hessian, id="reverse-reverse"),
        pytest.param(
            lambda f, x: func.jvp(func.grad(f), (x,), (x,))[1],
            id="forward-reverse",
        ),
        pytest.param(
            lambda f, x: func.vmap(func.grad(f))(torch.stack((x, 1.01 * x))),
            id="vmap",
        ),
    ],
)
def test_compiled_transforms(
    kind: str, evaluate: Callable[[Callable[[Tensor], Tensor], Tensor], Tensor]
) -> None:
    """Derivatives taken inside of compiled code, also nested ones and over
    several chunks, match eager mode."""
    index, (pos, p, b), eval_ours, _ = _geom_case(
        kind, "small", 7.5, materialize=True
    )
    weights = torch.linspace(0.5, 1.5, index.n_point, **DD64)

    def energy(x: Tensor) -> Tensor:
        return (eval_ours(x, p.detach(), b.detach(), 40) * weights).sum()

    def result(x: Tensor) -> Tensor:
        return evaluate(energy, x)

    x = pos.detach()
    _close(compile_fullgraph(result)(x), result(x))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "kind",
    [
        "triangles",
        pytest.param("triangles", marks=pytest.mark.native, id="native"),
        "tile_triangles",
    ],
)
def test_compiled_graph_is_shared_by_index_sizes(kind: str) -> None:
    """One symbolic graph serves every index size after the first, also with
    the triangles decoded by the native extension."""
    from torch._dynamo.testing import CompileCounter

    s = hydrogens(_random_positions(40, seed=1))
    weights = torch.linspace(0.5, 1.5, 40, **DD64)

    def product(sides: Any, vertices: Any, params: Any) -> Tensor:
        del sides, params
        (w1,), (w2,), (w3,) = vertices
        return w1 * w2 * w3

    def energy(index: Triangles | TileTriangles, w: Tensor) -> Tensor:
        return triangle_sum(index, product, point=(w,))

    counter = CompileCounter()
    compiled = torch.compile(energy, backend=counter, fullgraph=True)
    sizes = set()
    for cutoff in (2.0, 3.0, 4.0, 5.0):
        index: Triangles | TileTriangles
        if kind == "triangles":
            index = Triangles.build(build_neighborlist(s, cutoff))
            sizes.add(index.capacity)
        else:
            index = TileTriangles.build(s, cutoff).materialize_triples()
            assert index.triples is not None
            sizes.add(index.triples.ab.shape[0])
        _close(compiled(index, weights), energy(index, weights))

    assert len(sizes) == 4, "test needs an index of another size each time"
    assert counter.frame_count == 2


@pytest.mark.cuda
def test_memory_at_second_order() -> None:
    """On a GPU, the second order needs about one chunk, not the triangles."""
    dd: DD = {"device": torch.device("cuda"), "dtype": torch.float64}
    s = hydrogens(_random_positions(300, seed=3, dd=dd))
    index = Triangles.build(build_neighborlist(s, 8.0))
    assert int(index.first[-1]) > 200_000, "too few candidates"

    def peak(chunked: bool) -> int:
        u, g, r, p, b = _csr_values(index, dd=dd)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        e = (
            _ours(index, u, g, r, p, b, chunk=8192)
            if chunked
            else _reference(index, u, g, r, p, b)
        )
        (du,) = autograd.grad(e.sum(), u, create_graph=True)
        autograd.grad(du.sum(), b)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    ours, plain = peak(True), peak(False)
    assert ours < plain / 3, (ours, plain)


@pytest.mark.parametrize("bad_v0", [0.0, float("nan")])
def test_tile_trisum_disconnected_singular_vertex_no_nan_leak(
    bad_v0: float,
) -> None:
    """Partial-tile ``TileTriangles`` ``triangle_sum`` keeps all real-atom
    gradients finite when disconnected ``cluster_atoms[0, 0]`` holds ``0`` or
    ``NaN`` under a vertex-singular formula."""
    pos = torch.tensor(
        [
            [50.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.8],
        ],
        **DD64,
    )
    s = hydrogens(pos)
    cutoff = 5.0
    nbl = build_neighborlist(s, cutoff)
    tri = Triangles.build(nbl)
    tiles = TileTriangles.build(s, cutoff, materialize_triples=True)
    assert int(tiles.cluster_atoms[0, 0]) == 0
    assert not bool(tiles.cluster_valid[0, -1])

    def vsing(sides: Any, vertices: Any, params: Any) -> Tensor:
        del params
        (u1, g1), (u2, g2), (u3, g3) = sides
        (v1,), (v2,), (v3,) = vertices
        return (g1 * g2 * g3) * atm_angular(u1, u2, u3) / (v1 * v2 * v3)

    u_t, g_t, _ = _pos_factors(tiles, nbl, s, pos, cutoff)
    u_c, g_c, _ = _pos_factors(tri, nbl, s, pos, cutoff)
    v_base = torch.tensor([bad_v0, 1.0, 1.2, 1.3, 1.4, 1.5], **DD64)

    v_tile = v_base.clone().requires_grad_()
    v_csr = v_base.clone().requires_grad_()
    e_tile = triangle_sum(tiles, vsing, (u_t, g_t), (v_tile,), fill=(1.0, 0.0))
    e_csr = triangle_sum(tri, vsing, (u_c, g_c), (v_csr,), fill=(1.0, 0.0))
    (g_tile,) = autograd.grad(e_tile.sum(), v_tile)
    (g_csr,) = autograd.grad(e_csr.sum(), v_csr)

    assert torch.isfinite(e_tile).all() and torch.isfinite(g_tile).all()
    _close(e_tile, e_csr)
    _close(g_tile, g_csr)
    assert g_tile[0].item() == 0.0

    def tile_sum(v_in: Tensor) -> Tensor:
        return triangle_sum(
            tiles, vsing, (u_t, g_t), (v_in,), fill=(1.0, 0.0)
        ).sum()

    jac_tile = func.jacrev(tile_sum)(v_base)
    assert torch.isfinite(jac_tile).all()
    _close(jac_tile, g_csr)


def test_tile_unmaterialized_eager_forward_ad_and_legacy_vmap() -> None:
    """Unmaterialized ``TileTriangles`` lazily materializes under eager
    ``forward_ad.dual_level()`` and legacy ``VmapMode``
    (``jacobian(..., vectorize=True)`` / ``is_grads_batched=True``)."""
    s = _structure("small")
    cutoff = 7.5
    nbl = build_neighborlist(s, cutoff)
    tiles_mat = TileTriangles.build(s, cutoff, materialize_triples=True)
    u0, g0, r0 = _pos_factors(tiles_mat, nbl, s, s.positions, cutoff)
    p0 = torch.linspace(0.5, 1.5, tiles_mat.n_point, **DD64)
    b0 = torch.tensor(6.0, **DD64)

    def eval_mat(u_in: Tensor) -> Tensor:
        return triangle_sum(
            tiles_mat, _fn, (u_in, g0, r0), (p0,), (b0,), fill=FILL
        )

    # 1. Eager forward-AD on unmaterialized TileTriangles.
    tiles_fad = TileTriangles.build(s, cutoff)
    assert tiles_fad.triples is None
    tang = torch.ones_like(u0)
    jvp_ref = func.jvp(eval_mat, (u0,), (tang,))
    ref_val, ref_jvp = jvp_ref[0], jvp_ref[1]
    fad = autograd.forward_ad
    with fad.dual_level():
        u_dual = fad.make_dual(u0, tang)
        out_dual = triangle_sum(
            tiles_fad, _fn, (u_dual, g0, r0), (p0,), (b0,), fill=FILL
        )
        got_val, got_jvp = fad.unpack_dual(out_dual)
    assert got_jvp is not None
    _close(got_val, ref_val)
    _close(got_jvp, ref_jvp)

    # 2. Legacy VmapMode via `jacobian(..., vectorize=True)` and
    #    `autograd.grad(..., is_grads_batched=True)`.
    ref_jac = func.jacrev(eval_mat)(u0)
    tiles_jac = TileTriangles.build(s, cutoff)
    assert tiles_jac.triples is None
    got_jac = autograd.functional.jacobian(
        lambda x: triangle_sum(
            tiles_jac, _fn, (x, g0, r0), (p0,), (b0,), fill=FILL
        ),
        u0,
        vectorize=True,
    )
    _close(got_jac, ref_jac)

    tiles_bat = TileTriangles.build(s, cutoff)
    assert tiles_bat.triples is None
    u_req = u0.detach().clone().requires_grad_()
    e_bat = triangle_sum(
        tiles_bat, _fn, (u_req, g0, r0), (p0,), (b0,), fill=FILL
    )
    (got_bat,) = autograd.grad(
        e_bat,
        u_req,
        torch.eye(tiles_bat.n_point, **DD64),
        is_grads_batched=True,
    )
    _close(got_bat, ref_jac)


def test_formula_without_differentiable_inputs() -> None:
    """A formula that ignores its inputs has zero derivatives."""
    idx = _geom_case("triangles", "small")[0]
    u = torch.full(idx.entry_shape, 5.0, **DD64).requires_grad_()

    def count(sides: Any, vertices: Any, params: Any) -> Tensor:
        del vertices, params
        return torch.ones_like(sides[0][0]).detach()

    out = triangle_sum(idx, count, (u,), fill=1.0)
    assert out.sum() > 0
    (grad,) = autograd.grad(out.sum(), u)
    assert torch.equal(grad, torch.zeros_like(u))


def test_global_derivative_over_chunks_in_transform() -> None:
    """Sums for a global parameter accumulate over chunks out of place inside
    a transform, as in place outside."""
    idx, (pos, p, b), eval_ours, _ = _geom_case("triangles", "molecule")
    del idx
    pos, p = pos.detach(), p.detach()

    def energy(b: Tensor) -> Tensor:
        return eval_ours(pos, p, b).sum()

    (want,) = autograd.grad(energy(b), b)
    _close(func.grad(energy)(b.detach()), want)
    _close(
        func.jacfwd(func.grad(energy))(b.detach()),
        func.hessian(energy)(b.detach()),
    )


def test_default_chunk_while_compiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default chunk while compiling has its own size; a given one is
    kept."""
    cpu = torch.device("cpu")
    monkeypatch.setattr(_trisum_walkers, "is_compiling", lambda: True)
    assert (
        _trisum_walkers._resolve_chunk(cpu, None)
        == _trisum_walkers._CHUNK_COMPILED
    )
    assert _trisum_walkers._resolve_chunk(cpu, 7) == 7


def test_reduction_without_active_inputs() -> None:
    """The derivative rules return zeros and ``None`` if no input takes part,
    without walking the index."""
    idx = _geom_case("triangles", "small")[0]
    u = torch.full(idx.entry_shape, 5.0, **DD64).requires_grad_()

    def product(sides: Any, vertices: Any, params: Any) -> Tensor:
        del vertices, params
        return sides[0][0] * sides[1][0] * sides[2][0]

    # The saved tensors of the node are freed together with its output.
    energy = triangle_sum(idx, product, (u,), fill=1.0)
    node: Any = energy.grad_fn
    n_input = len(node.needs_input_grad)

    out = _TriangleReduce.jvp(node, *[None] * n_input)
    assert torch.equal(out, torch.zeros(idx.n_point, **DD64))

    ctx = SimpleNamespace(
        spec=node.spec,
        _tad_saved=node._tad_saved,
        saved_tensors=node.saved_tensors,
        needs_input_grad=(False,) * n_input,
    )
    grads = _TriangleReduce.backward(ctx, torch.ones(idx.n_point, **DD64))
    assert grads == (None,) * n_input

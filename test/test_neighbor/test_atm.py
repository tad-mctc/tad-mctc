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
"""Test :mod:`tad_mctc.neighbor.atm`: seam orchestration, native CPU, fallbacks."""

from __future__ import annotations

import functools
from collections.abc import Callable, Generator
from typing import Any

import pytest
import torch
from torch import autograd, func

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor._backends import atm_backend as _atm_backend
from tad_mctc.neighbor._backends import native_atm as _native_atm
from tad_mctc.neighbor._backends.atm_backend import ATMBackend, ATMSums
from tad_mctc.neighbor.atm import _eval_with_backend, atm_energy, runs_natively
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..utils import compile_fullgraph, hydrogens

CPU = torch.device("cpu")
DD64: DD = {"device": CPU, "dtype": torch.float64}
_CHUNK = 65_536


def _atm_torch(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
) -> Tensor:
    """Reference ATM sum in plain PyTorch, chunked over compact triangles."""
    z, coeff = (None, 0.0) if damping is None else damping
    energy = u.new_zeros(triangles.n_point)
    total = int(triangles.first[-1].item())
    for start in range(0, total, _CHUNK):
        tri = triangles.chunk(start, min(_CHUNK, total - start), compact=True)
        u1, u2, u3 = (u.index_select(0, s) for s in tri[3:6])
        g1, g2, g3 = (g.index_select(0, s) for s in tri[3:6])
        denom: Tensor | float = 1.0
        if z is not None:
            z1, z2, z3 = (z.index_select(0, s) for s in tri[3:6])
            denom = 1.0 + coeff * (z1 * z2 * z3)
        ang = (u1 + u2 - u3) * (u1 - u2 + u3) * (u2 + u3 - u1)
        e = (g1 * g2 * g3) * (1.0 + 0.375 * ang / (u1 * u2 * u3)) / denom
        for idx in (tri.idx_c, tri.idx_j, tri.idx_k):
            energy = energy.index_add(0, idx, e)
    return energy


def _random_positions(nat: int, seed: int, dd: DD = DD64) -> Tensor:
    """Deterministic random Cartesian coordinates in a fixed-density box."""
    edge = (nat / 0.05) ** (1.0 / 3.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand(nat, 3, generator=gen, **DD64) * edge).to(**dd)


def _skewed_cell(
    dtype: torch.dtype = torch.float64, device: torch.device = CPU
) -> Structure:
    """Skewed 2-atom triclinic cell with self-image triangles."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], dtype=dtype, device=device
    )
    lattice = torch.tensor(
        [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]],
        dtype=dtype,
        device=device,
    )
    return hydrogens(positions, lattice=lattice)


@functools.cache
def _index(name: str, cutoff: float = 9.0) -> Triangles:
    """Skewed cell, molecule, small molecule, or flat two-molecule batch."""
    if name == "cell":
        s = _skewed_cell()
    elif name in ("molecule", "small"):
        s = hydrogens(_random_positions(10 if name == "small" else 30, 1))
    else:
        s = pack_structures(
            [hydrogens(_random_positions(n, n)) for n in (12, 20)]
        )
    return Triangles.build(build_neighborlist(s, cutoff))


def _factors(
    index: Triangles, dtype: torch.dtype = torch.float64
) -> tuple[Tensor, Tensor, Tensor]:
    """Entry factors `(u, g, z)` with every fifth `g` zero (inactive pair)."""
    n, gen = index.slot.shape[-1], torch.Generator().manual_seed(7)
    u = torch.rand(n, generator=gen, **DD64) * 30.0 + 2.0
    g = torch.rand(n, generator=gen, **DD64)
    g[::5] = 0.0
    z = torch.rand(n, generator=gen, **DD64) + 0.05
    return tuple(t.to(dtype).requires_grad_() for t in (u, g, z))  # type: ignore[return-value]


def _assert_close_to_scale(
    got: Tensor,
    ref: Tensor,
    *,
    rtol: float = 1e-12,
    atol_scale: float = 1e-13,
    min_scale: float = 0.0,
) -> None:
    """Compare tensors with an absolute tolerance scaled to `ref`."""
    scale = max(float(ref.detach().abs().max()), min_scale)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol_scale * scale)


def _assert_grads_close(
    grads: tuple[Tensor, ...],
    want: tuple[Tensor, ...],
    g: Tensor,
    rtol: float = 1e-12,
    atol_scale: float = 1e-13,
) -> None:
    """Compare factor gradients (`g` on live entries only)."""
    live = g.detach() != 0
    for i, (got, ref) in enumerate(zip(grads, want)):
        a, b = (got[live], ref[live]) if i == 1 else (got, ref)
        _assert_close_to_scale(a, b, rtol=rtol, atol_scale=atol_scale)


def _check_empty(
    fn: Callable[..., Tensor], dd: DD = DD64, tiled: bool = False
) -> None:
    far = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], **dd)
    for pos in (torch.empty((0, 3), **dd), far):
        s = hydrogens(pos)
        idx: Triangles | TileTriangles = (
            TileTriangles.build(s, 5.0)
            if tiled
            else Triangles.build(build_neighborlist(s, 5.0))
        )
        sh = idx.entry_shape
        u, g, z = (torch.empty(sh, **dd).requires_grad_() for _ in range(3))
        e = fn(idx, u, g, z)
        w = torch.linspace(1.0, 2.0, pos.shape[0], **dd)
        assert e.shape == (pos.shape[0],) and (e == 0).all()
        assert all(d.shape == sh for d in autograd.grad(e, (u, g, z), w))


def _check_parity(
    idx: Triangles, u: Tensor, g: Tensor, z: Tensor, coeff: float | None
) -> Tensor:
    damp = None if coeff is None else (z, coeff)
    facs = (u, g) if damp is None else (u, g, z)
    e, ref = atm_energy(idx, u, g, damp), _atm_torch(idx, u, g, damp)
    assert ref.abs().sum() > 0
    _assert_close_to_scale(e, ref, rtol=1e-13, atol_scale=1e-15)
    w = torch.linspace(0.5, 1.5, idx.n_point, **DD64)
    gs = autograd.grad(e, facs, w)
    _assert_grads_close(gs, autograd.grad(ref, facs, w), g)
    assert (gs[1][g.detach() == 0] == 0).all()
    return e


def _check_transforms_step_aside(
    idx: Triangles | TileTriangles,
    facs: tuple[Tensor, Tensor, Tensor],
    ref_fn: Callable[[Tensor], Tensor],
) -> None:
    """Verify ``runs_natively`` steps aside under transforms and float16/mixed."""
    u, g, z = facs

    def eval_u(x: Tensor) -> Tensor:
        assert not runs_natively(idx, x, g, z)
        assert not (isinstance(idx, Triangles) and runs_natively(None, x))
        return atm_energy(idx, x, g, (z, 6.0))

    jr = func.jacrev(ref_fn)(u)
    for got in (func.jacrev(eval_u)(u), func.jacfwd(eval_u)(u)):
        _assert_close_to_scale(got, jr, atol_scale=1e-12, min_scale=1e-3)
    vm = func.vmap(eval_u)(torch.stack([u, 1.05 * u]))
    assert vm.shape == (2, idx.n_point)
    fad = autograd.forward_ad
    with fad.dual_level():
        ud = fad.make_dual(u, torch.ones_like(u))
        assert not runs_natively(idx, ud, g, z)
        dual = fad.unpack_dual(atm_energy(idx, ud, g, (z, 6.0)))
        assert dual.tangent is not None
    assert not runs_natively(idx, u.half(), g.half(), z.half())
    assert not runs_natively(idx, u.float(), g, z)


@pytest.fixture(name="restore_torch_state")
def fixture_restore_torch_state() -> Generator[None, None, None]:
    """Restore thread count and deterministic-algorithm flag after a test."""
    threads = torch.get_num_threads()
    det = torch.are_deterministic_algorithms_enabled()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(det)


class _FakeATMBackend:
    """Minimal :class:`ATMBackend` recording pass calls for CPU seam tests."""

    def __init__(self, *, allow_fuse: bool = True) -> None:
        self.allow_fuse, self.calls = allow_fuse, list[str]()

    def _sum(self, u: Tensor, g: Tensor, z: Tensor | None, v: float) -> ATMSums:
        return (
            torch.full_like(u, v),
            g.detach() * v,
            None if z is None else z.detach() * v,
        )

    def forward(
        self,
        idx: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        _c: float,
        *,
        fuse: bool,
    ) -> tuple[Tensor, ATMSums | None]:
        fused = fuse and self.allow_fuse
        self.calls.append("fused" if fused else "forward")
        sums = self._sum(u, g, z, 1.0) if fused else None
        return u.new_zeros(idx.n_point), sums

    def backward(
        self,
        _idx: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        _c: float,
        _grad: Tensor,
    ) -> ATMSums:
        self.calls.append("backward")
        return self._sum(u, g, z, 2.0)


def test_atm_seam_routing() -> None:
    """``_ATM`` routes no-grad, fused scaling, non-finite weights, and empty."""
    idx = _index("batch")
    u, g, z = _factors(idx)
    live, be = (g.detach() != 0).to(u.dtype), _FakeATMBackend()
    _: ATMBackend[Triangles] = be
    with torch.no_grad():
        _eval_with_backend(idx, u, g, z, 6.0, be)
    e = _eval_with_backend(idx, u, g, z, 6.0, be)
    assert be.calls == ["forward", "fused"]
    n, two = idx.n_point, torch.full_like(u, 2.0)
    ones, ps = torch.ones(n, **DD64), torch.ones(n, **DD64)
    ps[n // 2 :] = 2.5
    lin = torch.linspace(0.5, 1.5, n, **DD64)
    nan = torch.tensor(float("nan"), **DD64).expand(n)
    inf = torch.full((n,), float("inf"), **DD64)
    for w, walk, scale in (
        (ones, False, torch.ones_like(u)),
        (ones * 2.5, False, torch.full_like(u, 2.5)),
        (ps, False, ps.index_select(0, idx.centre)),
        (lin, True, two),
        (nan, True, two),
        (inf, True, two),
    ):
        be.calls.clear()
        gs = autograd.grad(e, (u, g, z), w, retain_graph=True)
        assert be.calls == (["backward"] if walk else [])
        for got, want in zip(gs, (scale, scale * live, -scale)):
            torch.testing.assert_close(got, want)
        if w is ones:
            gs[0].zero_()  # must not mutate saved `ctx.ones`
    unfused = _FakeATMBackend(allow_fuse=False)
    eu = _eval_with_backend(idx, u, g, z, 6.0, unfused)
    gs_u = autograd.grad(eu.sum(), (u, g, z))
    assert unfused.calls == ["forward", "backward"]
    for got, want in zip(gs_u, (two, two * live, -two)):
        torch.testing.assert_close(got, want)
    _check_empty(lambda i, a, b, c: _eval_with_backend(i, a, b, c, 6.0, be))


def test_atm_seam_fallbacks() -> None:
    """``_ATM`` handles ``needs_input_grad``, ``create_graph``, and Batched."""
    small = _index("small", 4.5)
    u, g, z = _factors(small)
    u0, g0, z0 = u.detach(), g.detach(), z.detach()
    live, ones_u = (g0 != 0).to(u0.dtype), torch.ones_like(u0)
    base, be = (u0, g0, z0), _FakeATMBackend()
    for i, c, want in (
        (0, 6.0, ones_u),
        (1, 6.0, live),
        (2, 6.0, -ones_u),
        (0, None, ones_u),
    ):
        fs = [t.clone().requires_grad_(j == i) for j, t in enumerate(base)]
        zb = fs[2] if c else None
        e = _eval_with_backend(small, fs[0], fs[1], zb, c or 0.0, be)
        torch.testing.assert_close(autograd.grad(e.sum(), fs[i])[0], want)
    for c in (6.0, None):
        be.calls.clear()
        e = _eval_with_backend(small, u, g, z if c else None, c or 0.0, be)
        ref = _atm_torch(small, u, g, (z, c) if c else None)
        g1 = autograd.grad(e.sum(), u, create_graph=True)[0]
        gr = autograd.grad(ref.sum(), u, create_graph=True)[0]
        d1, dr = autograd.grad(g1.sum(), u)[0], autograd.grad(gr.sum(), u)[0]
        _assert_close_to_scale(d1, dr)
        assert be.calls == ["fused"]

    def eval_u(x: Tensor) -> Tensor:
        return _eval_with_backend(small, x, g0, z0, 6.0, be)

    def ref_u(x: Tensor) -> Tensor:
        return _atm_torch(small, x, g0, (z0, 6.0))

    be.calls.clear()
    jv = autograd.functional.jacobian(eval_u, u0, vectorize=True)
    assert isinstance(jv, Tensor) and be.calls == ["fused"]
    _assert_close_to_scale(jv, func.jacrev(ref_u)(u0))


def test_pair_weights_and_helpers() -> None:
    """``cbrt_scale`` and ``_pair_weights`` cover padding, mismatch, non-finite."""
    for c in (6.0, -0.4, 0.0):
        assert _atm_backend.cbrt_scale(c) ** 3 == pytest.approx(c)
    sb = pack_structures([hydrogens(_random_positions(m, m)) for m in (11, 17)])
    tiles = TileTriangles.build(sb, 8.0)
    wt = torch.ones(tiles.n_point, **DD64)
    wt[tiles.n_point // 2 :] = 2.5
    wt[int((sb.numbers.reshape(-1) == 0).nonzero()[0])] = float("nan")
    tpw = tiles._pair_weights(wt)
    a0 = tiles.cluster_atoms[tiles.tp_a.long(), 0].long()
    assert tpw is not None and tpw.shape == (tiles.n_tile_pairs, 1, 1)
    assert torch.equal(tpw.reshape(-1), wt[a0])
    t0, t1 = int(tiles.cluster_atoms[0, 0]), int(tiles.cluster_atoms[0, 1])
    for i, v in ((t1, 9.0), (t0, float("nan")), (t0, float("inf"))):
        wb = wt.clone()
        wb[i] = v
        assert tiles._pair_weights(wb) is None
    tb = int(tiles.tp_b[int((tiles.tp_a != tiles.tp_b).nonzero()[0])])
    wc = wt.clone()
    wc[tiles.cluster_atoms[tb][tiles.cluster_valid[tb]].long()] = 7.5
    assert tiles._pair_weights(wc) is None
    far = hydrogens(torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], **DD64))
    w2 = torch.tensor([1.0, 2.0], **DD64)
    tpw0 = TileTriangles.build(far, 5.0)._pair_weights(w2)
    assert tpw0 is not None and tpw0.shape == (0, 1, 1)


def test_general_sum_without_native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without native ATM, ``atm_energy`` uses ``trisum`` and validates shapes."""
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    s = hydrogens(_random_positions(14, seed=2))
    tri = Triangles.build(build_neighborlist(s, 8.0))
    u, g, z = _factors(tri)
    assert not runs_natively(tri, u, g, z) and not runs_natively(None, u, g, z)
    with pytest.raises(ValueError, match="shape"):
        atm_energy(tri, u[:-1], g)
    for coeff in (6.0, None):
        _check_parity(tri, u, g, z, coeff)
    tiles = TileTriangles.build(s, 8.0)
    ut = torch.ones(tiles.entry_shape, **DD64)
    assert not runs_natively(tiles, ut, ut)
    with pytest.raises(ValueError, match="shape"):
        atm_energy(tiles, ut[..., 0], ut)


@pytest.mark.native
@pytest.mark.usefixtures("restore_torch_state")
@pytest.mark.parametrize(
    ("name", "coeff"),
    [
        ("cell", 6.0),
        ("molecule", 6.0),
        ("batch", 6.0),
        ("molecule", -0.4),
        ("molecule", None),
    ],
)
def test_native_matches_pytorch(name: str, coeff: float | None) -> None:
    """Native CPU kernel matches PyTorch across geometries and damping modes."""
    idx = _index(name)
    u, g, z = _factors(idx)
    torch.set_num_threads(1)
    with torch.no_grad():
        plain = atm_energy(idx, u, g, None if coeff is None else (z, coeff))
    assert torch.equal(_check_parity(idx, u, g, z, coeff), plain)


@pytest.mark.native
def test_native_float32() -> None:
    """Float32 native ATM accumulates in double within single-precision error."""
    idx = _index("molecule")
    u, g, z = (t.detach() for t in _factors(idx, torch.float32))
    e = atm_energy(idx, u, g, (z, 6.0))
    exact = _atm_torch(idx, u.double(), g.double(), (z.double(), 6.0))
    err = (e.double() - exact).abs().max()
    assert e.dtype == torch.float32 and err < 1e-6 * exact.abs().max()
    assert err <= (_atm_torch(idx, u, g, (z, 6.0)).double() - exact).abs().max()


@pytest.mark.native
@pytest.mark.usefixtures("restore_torch_state")
def test_native_threads_and_determinism() -> None:
    """OpenMP multi-thread matches 1-thread and honors deterministic fusion."""
    idx = _index("cell", cutoff=11.0)
    assert int(idx.first[-1]) > 4 * 16384
    u, g, z = _factors(idx)
    be = _native_atm.atm_backend((), (u,))
    assert be is not None

    def run(threads: int, det: bool) -> tuple[Tensor, ...]:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(det)
        e = atm_energy(idx, u, g, (z, 6.0))
        return (e, *autograd.grad(e.sum(), (u, g, z)))

    one = run(1, True)
    assert be.forward(idx, u, g, z, 6.0, fuse=True)[1] is not None
    for a, b in zip(one, run(4, False)):
        torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-15)
    assert all(torch.equal(a, b) for a, b in zip(run(4, True), run(4, True)))
    assert be.forward(idx, u, g, z, 6.0, fuse=True)[1] is None


@pytest.mark.native
def test_native_gradcheck_and_empty() -> None:
    """Second-order ``gradcheck``/``gradgradcheck`` and empty inputs on native."""
    small = _index("small", 4.5)
    u, g, z = _factors(small)
    facs = (u, (g.detach() + 0.1).requires_grad_(), z)

    def energy(u_in: Tensor, g_in: Tensor, z_in: Tensor) -> Tensor:
        return atm_energy(small, u_in, g_in, (z_in, 6.0))

    assert autograd.gradcheck(energy, facs)
    assert autograd.gradgradcheck(energy, facs)
    _check_empty(lambda i, a, b, c: atm_energy(i, a, b, (c, 6.0)))


@pytest.mark.native
def test_native_steps_aside() -> None:
    """Native ATM steps aside for transforms, float16/mixed, and meta device."""
    idx = _index("molecule")
    u, g, z = (t.detach() for t in _factors(idx))
    assert runs_natively(idx, u, g, z) and runs_natively(None, u, g, z)

    def ref_atm(x: Tensor) -> Tensor:
        return _atm_torch(idx, x, g, (z, 6.0))

    _check_transforms_step_aside(idx, (u, g, z), ref_atm)
    m_idx = idx.to(device=torch.device("meta"))
    m = [t.to("meta") for t in (u, g, z)]
    assert not runs_natively(m_idx, *m) and not runs_natively(idx, *m)
    assert atm_energy(m_idx, m[0], m[1], (m[2], 6.0)).device.type == "meta"


@pytest.mark.native
@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_native_compile() -> None:
    """``torch.compile(fullgraph=True)`` steps aside from native ATM."""
    idx = _index("molecule")
    u, g, z = _factors(idx)

    def eval_c(u_in: Tensor, g_in: Tensor, z_in: Tensor) -> Tensor:
        assert not runs_natively(idx, u_in, g_in, z_in)
        return atm_energy(idx, u_in, g_in, (z_in, 6.0))

    e, ref = compile_fullgraph(eval_c)(u, g, z), _atm_torch(idx, u, g, (z, 6.0))
    _assert_close_to_scale(e, ref)
    got = autograd.grad(e.sum(), (u, g, z))
    want = autograd.grad(ref.sum(), (u, g, z))
    _assert_grads_close(got, want, g)


def test_tile_atm_unmaterialized_forward_ad_and_legacy_vmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmaterialized ``TileTriangles`` works in ``atm_energy`` under eager
    ``forward_ad.dual_level()`` and legacy ``VmapMode`` (including when
    forward ran through a custom backend without populating ``_lazy_triples``).
    """
    import tad_mctc.neighbor.atm as atm_mod

    cutoff = 6.0
    pos = _random_positions(12, seed=7)
    s = hydrogens(pos)
    tiles_ref = TileTriangles.build(s, cutoff, materialize_triples=True)
    u0 = tiles_ref.distance_squared(pos)
    g0 = torch.where(tiles_ref.pair_mask, 0.25, 0.0)
    z0 = torch.where(tiles_ref.pair_mask, 0.4, 0.0)

    def eval_ref(u_in: Tensor) -> Tensor:
        return atm_energy(tiles_ref, u_in, g0, (z0, 6.0))

    # 1. Eager forward-AD on unmaterialized TileTriangles.
    tiles_fad = TileTriangles.build(s, cutoff)
    assert tiles_fad.triples is None
    tang = torch.ones_like(u0)
    jvp_ref = func.jvp(eval_ref, (u0,), (tang,))
    ref_val, ref_jvp = jvp_ref[0], jvp_ref[1]
    fad = autograd.forward_ad
    with fad.dual_level():
        u_dual = fad.make_dual(u0, tang)
        got_val, got_jvp = fad.unpack_dual(
            atm_energy(tiles_fad, u_dual, g0, (z0, 6.0))
        )
    assert got_jvp is not None
    _assert_close_to_scale(got_val, ref_val)
    _assert_close_to_scale(got_jvp, ref_jvp)

    # 2. Simulated CUDA Triton-forward path: forward runs via custom backend
    #    leaving `tiles._lazy_triples` unpopulated, then backward enters
    #    legacy `VmapMode` (`is_grads_batched=True` / `jacobian(vectorize=True)`).
    ref_jac = func.jacrev(eval_ref)(u0)

    class _NoLazyBackend:
        def forward(
            self,
            idx: TileTriangles,
            u: Tensor,
            g: Tensor,
            z: Tensor | None,
            coeff: float,
            *,
            fuse: bool,
        ) -> tuple[Tensor, ATMSums | None]:
            del idx, fuse
            with torch.no_grad():
                e_val = atm_energy(
                    tiles_ref, u, g, None if z is None else (z, coeff)
                )
            return e_val, None

        def backward(
            self,
            _idx: TileTriangles,
            _u: Tensor,
            _g: Tensor,
            _z: Tensor | None,
            _coeff: float,
            _grad: Tensor,
        ) -> ATMSums:
            raise AssertionError(
                "VmapMode backward should use triangle_sum_vjp"
            )

    backend = _NoLazyBackend()
    monkeypatch.setattr(
        atm_mod,
        "_select_backend",
        lambda idx, *_facs: None if idx is tiles_ref else backend,
    )

    tiles_bat = TileTriangles.build(s, cutoff)
    assert tiles_bat.triples is None
    u_req = u0.detach().clone().requires_grad_()
    e_bat = atm_energy(tiles_bat, u_req, g0, (z0, 6.0))
    assert "_lazy_triples" not in tiles_bat.__dict__
    (got_bat,) = autograd.grad(
        e_bat,
        u_req,
        torch.eye(tiles_bat.n_point, **DD64),
        is_grads_batched=True,
    )
    _assert_close_to_scale(got_bat, ref_jac)

    tiles_jac = TileTriangles.build(s, cutoff)
    assert tiles_jac.triples is None
    got_jac = autograd.functional.jacobian(
        lambda x: atm_energy(tiles_jac, x, g0, (z0, 6.0)),
        u0,
        vectorize=True,
    )
    _assert_close_to_scale(got_jac, ref_jac)


@pytest.mark.parametrize("damped", [True, False])
def test_triton_adapters_map_the_kernel_passes(
    damped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Triton adapters launch the forward (0), backward (1) and fused (2)
    pass and hand on its sums; the kernel launch itself needs CUDA."""
    from tad_mctc.neighbor._backends import triton_atm, triton_tile_atm

    u, g, z = (torch.full((4,), v, **DD64) for v in (4.0, 0.5, 2.0))
    factors = (u, g, z if damped else None, 6.0)
    grad, energy = torch.ones(3, **DD64), torch.arange(3.0, **DD64)
    n_sums = 3 if damped else 2
    columns = torch.arange(4.0 * n_sums, **DD64).reshape(4, n_sums)
    want = (*columns.unbind(-1), *(() if damped else (None,)))
    launched: list[tuple[int, bool]] = []

    def run_csr(
        mode: int, _idx: Any, packed: Tensor, w: Tensor | None, damp: bool
    ) -> tuple[Tensor | None, Tensor | None]:
        assert packed.shape[0] == 4 and damp is damped
        launched.append((mode, w is grad))
        return energy if mode != 1 else None, columns if mode != 0 else None

    def run_tile(mode: int, _idx: Any, *args: Any) -> tuple[Tensor | None, Any]:
        launched.append((mode, args[-1] is grad))
        return energy if mode != 1 else None, want if mode != 0 else None

    monkeypatch.setattr(triton_atm, "_run", run_csr)
    monkeypatch.setattr(triton_tile_atm, "_run", run_tile)
    index: Any = None
    backends: tuple[ATMBackend[Any], ...] = (
        triton_atm._TRITON_BACKEND,
        triton_tile_atm._TRITON_TILE_BACKEND,
    )
    for backend in backends:
        launched.clear()
        assert backend.forward(index, *factors, fuse=False) == (energy, None)
        e, fused = backend.forward(index, *factors, fuse=True)
        sums = backend.backward(index, *factors, grad)
        assert e is energy and fused is not None
        assert launched == [(0, False), (2, False), (1, True)]
        for got in (fused, sums):
            for x, y in zip(got, want):
                assert (x is None and y is None) or torch.equal(x, y)


def test_triton_tile_factors_are_safe_on_dead_slots() -> None:
    """Slots outside the pair mask or with ``g == 0`` cannot bring ``NaN``
    into the kernel, whatever their factors hold."""
    from tad_mctc.neighbor._backends.triton_tile_atm import _prepare_factors

    nan = float("nan")
    u = torch.tensor([4.0, nan, 0.0], **DD64)
    g = torch.tensor([0.5, nan, 0.0], **DD64)
    z = torch.tensor([3.0, nan, nan], **DD64)
    mask = torch.tensor([True, False, True])

    got = _prepare_factors(u, g, z, mask, 8.0, need_inv_u=True)
    want = ([4.0, 1.0, 1.0], [0.5, 0.0, 0.0], [6.0, 0.0, 0.0], [0.25, 1.0, 1.0])
    for x, y in zip(got, want):
        torch.testing.assert_close(x, torch.tensor(y, **DD64))

    # Undamped and without a backward pass, `u` stands in for both.
    u_safe, _, z_scaled, inv_u = _prepare_factors(
        u, g, None, mask, 0.0, need_inv_u=False
    )
    assert z_scaled is u_safe and inv_u is u_safe

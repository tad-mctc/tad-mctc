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
Test :func:`tad_mctc.neighbor.trisum.triangle_sum`: the sum of a formula
over the triangles of an index is the plain PyTorch sum, with its
derivatives to third order by entry, point and global values, in forward
mode, under ``vmap`` (also over stacked systems) and ``torch.compile``, in
chunks of any size, at a memory that does not grow with the triangles.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.utils import _pytree as pytree

from tad_mctc.io.structure import pack_structures
from tad_mctc.neighbor.atm import atm_angular
from tad_mctc.neighbor.list import build_neighborlist, split_by_system
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.neighbor.trisum import triangle_sum, triangle_sum_vjp
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..utils import compile_fullgraph, hydrogens
from .test_atm import _assert_close_to_scale, _atm_torch, _random_positions

CPU = torch.device("cpu")
DD64: DD = {"device": CPU, "dtype": torch.float64}


@functools.lru_cache(maxsize=None)
def _index(name: str, cutoff: float = 7.0) -> Triangles:
    """A skewed cell of two atoms with many images, a molecule, and a flat
    batch of two molecules with padding."""
    if name == "cell":
        positions = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], **DD64)
        lattice = torch.tensor(
            [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]], **DD64
        )
        structure = hydrogens(positions, lattice=lattice)
    elif name == "molecule":
        structure = hydrogens(_random_positions(24, seed=1, dd=DD64))
    else:
        structure = pack_structures(
            [hydrogens(_random_positions(n, seed=n, dd=DD64)) for n in (10, 16)]
        )
    return Triangles.build(build_neighborlist(structure, cutoff))


def _values(
    index: Triangles, seed: int = 7, dd: DD = DD64
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Entry values `u`, `g`, `r` (every fifth `g` zero), point values `p`
    and a parameter `b`, all needing a gradient."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape: int) -> Tensor:
        x = torch.rand(*shape, generator=gen, dtype=torch.float64, device="cpu")
        return x.to(**dd)

    n, m = index.slot.shape[-1], index.n_point
    u = rand(n) * 30.0 + 2.0
    g = rand(n)
    g[::5] = 0.0
    r = rand(n) + 0.05
    p = rand(m) + 0.5
    b = torch.tensor(6.0, **dd)
    return tuple(t.requires_grad_() for t in (u, g, r, p, b))  # type: ignore[return-value]


def _fn(sides: Any, vertices: Any, params: Any) -> Tensor:
    """An ATM term with a zero damping by `r`, a coefficient `b` and a
    factor per point."""
    (u1, g1, r1), (u2, g2, r2), (u3, g3, r3) = sides
    (p1,), (p2,), (p3,) = vertices
    (b,) = params
    damp = 1.0 / (1.0 + b * (r1 * r2 * r3))
    return (g1 * g2 * g3) * atm_angular(u1, u2, u3) * damp * (p1 * p2 * p3)


FILL = (1.0, 0.0, 0.0)


def _ours(index: Triangles, *values: Tensor, chunk: int | None = 97) -> Tensor:
    u, g, r, p, b = values
    return triangle_sum(
        index, _fn, (u, g, r), (p,), (b,), fill=FILL, chunk=chunk
    )


def _reference(index: Triangles, *values: Tensor) -> Tensor:
    """The plain PyTorch sum over all triangles at once (small systems)."""
    u, g, r, p, b = values
    tri = index.chunk(0, index.capacity, compact=True)
    sides = tuple(
        tuple(x.index_select(0, s) for x in (u, g, r))
        for s in (tri.side_cj, tri.side_ck, tri.side_jk)
    )
    vertices = tuple(
        (p.index_select(0, i),) for i in (tri.idx_c, tri.idx_j, tri.idx_k)
    )
    e = _fn(sides, vertices, (b,))
    out = p.new_zeros(index.n_point)
    for i in (tri.idx_c, tri.idx_j, tri.idx_k):
        out = out.index_add(0, i, e)
    return out


def _close(got: Tensor, ref: Tensor) -> None:
    _assert_close_to_scale(
        got, ref, rtol=1e-11, atol_scale=1e-13, min_scale=1.0
    )


@pytest.fixture(name="decode", params=["python", "native"])
def fixture_decode(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Decode the candidates in Python, or by the native extension (skipped
    where it does not compile)."""
    from tad_mctc.neighbor import _native

    if request.param == "native":
        monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
        if not _native.is_available():
            pytest.skip("native extension not available")
    else:
        monkeypatch.setattr(_native, "is_available", lambda: False)
        monkeypatch.setattr(_native, "triangles_native", lambda *_, **__: None)
    return request.param


@pytest.mark.parametrize("name", ["cell", "molecule", "batch"])
def test_matches_reference_to_third_order(name: str, decode: str) -> None:
    """Energies, first, second and third derivatives by entry, point and
    global values."""
    del decode
    index = _index(name)
    values = _values(index)
    ours, ref = _ours(index, *values), _reference(index, *values)
    assert ref.abs().sum() > 0
    _close(ours, ref)

    gen = torch.Generator(device="cpu").manual_seed(3)
    w = torch.rand(index.n_point, generator=gen, **DD64)
    d1 = torch.autograd.grad(ours, values, w, create_graph=True)
    d0 = torch.autograd.grad(ref, values, w, create_graph=True)
    for got, want in zip(d1, d0):
        _close(got, want)

    v = torch.rand(values[0].shape[0], generator=gen, **DD64)
    h1 = torch.autograd.grad((d1[0] * v).sum(), values, create_graph=True)
    h0 = torch.autograd.grad((d0[0] * v).sum(), values, create_graph=True)
    for got, want in zip(h1, h0):
        _close(got, want)

    (t1,) = torch.autograd.grad((h1[0] * v).sum(), values[4])
    (t0,) = torch.autograd.grad((h0[0] * v).sum(), values[4])
    _close(t1, t0)


def test_gradcheck() -> None:
    """Against finite differences, to second order (all `g` non-zero), in
    chunks smaller than the candidates."""
    structure = hydrogens(_random_positions(6, seed=2))
    index = Triangles.build(build_neighborlist(structure, 4.0))
    assert 0 < int(index.first[-1]) < 200
    u, g, r, p, b = _values(index)
    g = (g.detach() + 0.1).requires_grad_()

    def f(*x: Tensor) -> Tensor:
        return _ours(index, *x, chunk=64)

    args = (u, g, r, p, b)
    assert torch.autograd.gradcheck(f, args, fast_mode=True)
    assert torch.autograd.gradgradcheck(f, args, fast_mode=True)


def test_forward_mode() -> None:
    """``jvp``, ``jacfwd`` against ``jacrev``, and the Hessian."""
    index = _index("molecule")
    u, g, r, p, b = (t.detach() for t in _values(index))

    def of_u(x: Tensor) -> Tensor:
        return _ours(index, x, g, r, p, b)

    def ref_of_u(x: Tensor) -> Tensor:
        return _reference(index, x, g, r, p, b)

    tangent = torch.rand_like(u)
    _, jvp = torch.func.jvp(of_u, (u,), (tangent,))  # type: ignore[misc]
    _, want = torch.func.jvp(ref_of_u, (u,), (tangent,))  # type: ignore[misc]
    _close(jvp, want)

    _close(torch.func.jacfwd(of_u)(u), torch.func.jacrev(of_u)(u))
    _close(
        torch.func.hessian(lambda x: of_u(x).sum())(u),
        torch.func.hessian(lambda x: ref_of_u(x).sum())(u),
    )

    # Nested forward mode: `jvp(jvp)` over all entries and `jacfwd(jacfwd)`
    # over a 4-entry slice (full `jacfwd(jacfwd)` would double-vmap N^2 lanes).
    def of_head(head: Tensor) -> Tensor:
        return of_u(torch.cat([head, u[4:]])).sum()

    def ref_head(head: Tensor) -> Tensor:
        return ref_of_u(torch.cat([head, u[4:]])).sum()

    _close(
        torch.func.jacfwd(torch.func.jacfwd(of_head))(u[:4]),
        torch.func.jacrev(torch.func.jacrev(ref_head))(u[:4]),
    )
    _, jvp2 = torch.func.jvp(
        lambda x: torch.func.jvp(of_u, (x,), (tangent,))[1],
        (u,),
        (tangent,),
    )  # type: ignore[misc]
    _, want2 = torch.func.jvp(
        lambda x: torch.func.jvp(ref_of_u, (x,), (tangent,))[1],
        (u,),
        (tangent,),
    )  # type: ignore[misc]
    _close(jvp2, want2)

    # an eager forward-AD level, which `torch.func.jvp` cannot nest
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(u, tangent)
        out = torch.autograd.forward_ad.unpack_dual(of_u(dual)).tangent
    _close(out, want)


def test_vmap_over_values() -> None:
    """``vmap`` over the values, the index shared."""
    index = _index("cell")
    u, g, r, p, b = (t.detach() for t in _values(index))
    us = torch.stack([u, 1.3 * u, 0.8 * u])
    got = torch.func.vmap(lambda x: _ours(index, x, g, r, p, b))(us)
    want = torch.stack([_reference(index, x, g, r, p, b) for x in us])
    _close(got, want)


@pytest.mark.parametrize("kind", ["molecules", "cells"])
def test_vmap_over_stacked_systems(kind: str, decode: str) -> None:
    """``vmap`` over stacked indices of the systems of a batch, energies and
    gradients, as each system on its own."""
    del decode
    if kind == "molecules":
        batch = pack_structures(
            [hydrogens(_random_positions(n, seed=n)) for n in (12, 20)]
        )
    else:
        lattice = 6.0 * torch.eye(3, **DD64)
        batch = pack_structures(
            [
                hydrogens(_random_positions(4, 1) % 6.0, lattice=lattice),
                hydrogens(_random_positions(7, 2) % 7.8, lattice=1.3 * lattice),
            ]
        )
    split = split_by_system(build_neighborlist(batch, 7.1))
    stacked = Triangles.build(split)
    n_system, n_slot = stacked.slot.shape
    gen = torch.Generator(device="cpu").manual_seed(5)
    us = torch.rand(n_system, n_slot, generator=gen, **DD64) * 20.0 + 2.0
    gs = torch.rand(n_system, n_slot, generator=gen, **DD64)
    rs = torch.rand(n_system, n_slot, generator=gen, **DD64) + 0.05
    ps = torch.ones(n_system, stacked.n_point, **DD64)
    b = torch.tensor(6.0, **DD64)

    def energy(
        tri: Triangles, u: Tensor, g: Tensor, r: Tensor, p: Tensor
    ) -> Tensor:
        return _ours(tri, u, g, r, p, b)

    got = torch.func.vmap(energy)(stacked, us, gs, rs, ps)
    grad = torch.func.vmap(
        torch.func.grad(lambda *x: energy(*x).sum(), argnums=1)
    )(stacked, us, gs, rs, ps)
    for i in range(n_system):
        mine = pytree.tree_map(lambda t, i=i: t[i], stacked)
        u = us[i].clone().requires_grad_()
        want = _reference(mine, u, gs[i], rs[i], ps[i], b)
        assert want.abs().sum() > 0
        _close(got[i], want)
        _close(grad[i], torch.autograd.grad(want.sum(), u)[0])


@pytest.mark.parametrize("chunk", [1, 13, 1_000_000])
def test_chunks(chunk: int) -> None:
    """The same sum in chunks of any size."""
    index = _index("cell")
    values = _values(index)
    ours = _ours(index, *values, chunk=chunk)
    _close(ours, _reference(index, *values))
    (du,) = torch.autograd.grad(ours.sum(), values[0])
    (want,) = torch.autograd.grad(_reference(index, *values).sum(), values[0])
    _close(du, want)


def test_fused_forces() -> None:
    """Needing a gradient, the forward pass also forms the backward sums for
    uniform cotangents, which the backward pass scales: the same as the
    walk for other cotangents, and the energies are those without."""
    index = _index("molecule")
    values = _values(index)
    with torch.no_grad():
        plain = _ours(index, *values)
    energy = _ours(index, *values)
    _close(energy, plain)

    ref = _reference(index, *values)
    for w in (
        torch.full((index.n_point,), 2.5, **DD64),
        torch.tensor(2.5, **DD64).expand(index.n_point),
        torch.linspace(0.1, 1.0, index.n_point, **DD64),
    ):
        got = torch.autograd.grad(energy, values, w, retain_graph=True)
        want = torch.autograd.grad(ref, values, w, retain_graph=True)
        for a, c in zip(got, want):
            _close(a, c)


def test_vjp() -> None:
    """:func:`triangle_sum_vjp` is the backward pass, differentiable."""
    index = _index("cell")
    u, g, r, p, b = values = _values(index)
    w = torch.linspace(0.5, 1.5, index.n_point, **DD64)
    d_entry, d_point, d_params = triangle_sum_vjp(
        index, _fn, (u, g, r), (p,), (b,), w, fill=FILL
    )
    want = torch.autograd.grad(
        _reference(index, *values), values, w, create_graph=True
    )
    for got, ref in zip((*d_entry, *d_point, *d_params), want):
        _close(got, ref)
    (h,) = torch.autograd.grad(d_entry[0].sum(), b)
    (h0,) = torch.autograd.grad(want[0].sum(), b)
    _close(h, h0)


def test_empty_index() -> None:
    """No pairs: zero energies and derivatives of the right shapes."""
    structure = hydrogens(torch.empty((0, 3), **DD64))
    index = Triangles.build(build_neighborlist(structure, 5.0))
    u, g, r = (torch.empty(0, **DD64).requires_grad_() for _ in range(3))
    p = torch.empty(0, **DD64).requires_grad_()
    b = torch.tensor(6.0, **DD64, requires_grad=True)
    energy = _ours(index, u, g, r, p, b)
    assert energy.shape == (0,)
    grads = torch.autograd.grad(
        energy.sum(), (u, g, r, p, b), allow_unused=True
    )
    assert all(d is None or d.abs().sum() == 0 for d in grads)


def test_arguments() -> None:
    """Fill values per entry input, a positive chunk, one device."""
    index = _index("molecule")
    u, g, r, p, b = _values(index)
    with pytest.raises(ValueError, match="fill values"):
        triangle_sum(index, _fn, (u, g, r), (p,), (b,), fill=(1.0, 0.0))
    with pytest.raises(ValueError, match="at least one candidate"):
        triangle_sum(index, _fn, (u, g, r), (p,), (b,), chunk=0)
    with pytest.raises(ValueError, match="index is on"):
        triangle_sum(index, _fn, (u.to("meta"), g, r), (p,), (b,))


def test_matches_atm_reference() -> None:
    """The zero-damped ATM term matches the plain PyTorch reference (as the
    general path of `atm_energy` uses it)."""
    index = _index("cell")
    u, g, r, _, _ = _values(index)

    def fn(sides: Any, vertices: Any, params: Any) -> Tensor:
        (u1, g1, z1), (u2, g2, z2), (u3, g3, z3) = sides
        damp = 1.0 + 6.0 * z1 * z2 * z3
        return (g1 * g2 * g3) * atm_angular(u1, u2, u3) / damp

    ours = triangle_sum(index, fn, (u, g, r), fill=FILL)
    _close(ours, _atm_torch(index, u, g, (r, 6.0)))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile() -> None:
    """``torch.compile(fullgraph=True)``: energies, and the gradients of a
    compiled forward pass."""
    index = _index("molecule")
    values = [t.detach() for t in _values(index)]
    want = _reference(index, *values)

    energy = compile_fullgraph(lambda *x: _ours(index, *x, chunk=None))
    with torch.no_grad():
        _close(energy(*values), want)

    leaves = [t.clone().requires_grad_() for t in values]
    got = torch.autograd.grad(energy(*leaves).sum(), leaves)
    ref = torch.autograd.grad(_reference(index, *leaves).sum(), leaves)
    for a, c in zip(got, ref):
        _close(a, c)


def test_partial_requires_grad_and_broadcast_nan() -> None:
    """Partial `requires_grad` skips inactive inputs across fused, non-uniform,
    and second-order mixed derivatives; a broadcast NaN cotangent is not
    misclassified as a uniform finite scale."""
    index = _index("molecule")
    u, g, r, p, b = (t.detach().clone() for t in _values(index))
    u.requires_grad_()
    b.requires_grad_()

    # Fused first-order (uniform cotangent) and non-uniform cotangent
    energy = _ours(index, u, g, r, p, b)
    ref = _reference(index, u, g, r, p, b)
    got_u, got_b = torch.autograd.grad(energy.sum(), (u, b), retain_graph=True)
    ref_u, ref_b = torch.autograd.grad(ref.sum(), (u, b), retain_graph=True)
    _close(got_u, ref_u)
    _close(got_b, ref_b)

    weights = torch.linspace(0.5, 1.5, index.n_point, **DD64)
    got_u, got_b = torch.autograd.grad(
        energy, (u, b), weights, retain_graph=True
    )
    ref_u, ref_b = torch.autograd.grad(ref, (u, b), weights, retain_graph=True)
    _close(got_u, ref_u)
    _close(got_b, ref_b)

    # Second-order mixed derivative where inner active leaf (`u`) differs
    # from outer active leaf (`b`)
    (du,) = torch.autograd.grad(energy.sum(), u, create_graph=True)
    (d2_b,) = torch.autograd.grad(du.sum(), b)
    (ref_du,) = torch.autograd.grad(ref.sum(), u, create_graph=True)
    (ref_d2_b,) = torch.autograd.grad(ref_du.sum(), b)
    _close(d2_b, ref_d2_b)

    # Broadcast NaN cotangent (stride 0) must not use the uniform fast path
    nan_cot = torch.tensor(float("nan"), **DD64).expand(index.n_point)
    assert nan_cot.stride(0) == 0
    (du_nan,) = torch.autograd.grad(_ours(index, u, g, r, p, b), u, nan_cot)
    (ref_nan,) = torch.autograd.grad(
        _reference(index, u, g, r, p, b), u, nan_cot
    )
    assert torch.equal(torch.isnan(du_nan), torch.isnan(ref_nan))


@pytest.mark.cuda
def test_memory_at_second_order() -> None:
    """On a GPU, the second order needs about one chunk, not the triangles:
    a fraction of the plain autograd graph."""
    dd: DD = {"device": torch.device("cuda"), "dtype": torch.float64}
    structure = hydrogens(_random_positions(300, seed=3, dd=dd))
    index = Triangles.build(build_neighborlist(structure, 8.0))
    assert int(index.first[-1]) > 200_000, "too few candidates"

    def peak(sum_fn: Callable[..., Tensor]) -> int:
        u, g, r, p, b = _values(index, dd=dd)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        energy = sum_fn(index, u, g, r, p, b)
        (du,) = torch.autograd.grad(energy.sum(), u, create_graph=True)
        torch.autograd.grad(du.sum(), b)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    ours = peak(lambda *x: _ours(x[0], *x[1:], chunk=8192))
    plain = peak(_reference)
    assert ours < plain / 3, (ours, plain)

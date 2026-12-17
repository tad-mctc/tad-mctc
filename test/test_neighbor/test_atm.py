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
Test :mod:`tad_mctc.neighbor.atm`: the native three-body sum over the
triangles of an index is the PyTorch sum, with its derivatives by the
factors, on one thread and on several, and it steps aside where it does not
run.
"""

from __future__ import annotations

import functools
from collections.abc import Generator

import pytest
import torch

from tad_mctc.io.structure import pack_structures
from tad_mctc.neighbor import _native
from tad_mctc.neighbor.atm import ATMBackend, atm_energy, runs_natively
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.typing import DD, Tensor

from ..utils import hydrogens

DD64: DD = {"device": torch.device("cpu"), "dtype": torch.float64}

_CHUNK = 65_536


def _atm_torch(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
) -> Tensor:
    """Reference ATM sum in plain PyTorch, chunked over compact triangles."""
    z, coefficient = (None, 0.0) if damping is None else damping
    energy = u.new_zeros(triangles.n_point)
    total = int(triangles.first[-1].item())
    for start in range(0, total, _CHUNK):
        tri = triangles.chunk(start, min(_CHUNK, total - start), compact=True)
        sides = tri[3:6]
        u1, u2, u3 = (u.index_select(0, s) for s in sides)
        g1, g2, g3 = (g.index_select(0, s) for s in sides)
        if z is None:
            big_d: Tensor | float = 1.0
        else:
            z1, z2, z3 = (z.index_select(0, s) for s in sides)
            big_d = 1.0 + coefficient * (z1 * z2 * z3)

        angular = (u1 + u2 - u3) * (u1 - u2 + u3) * (u2 + u3 - u1)
        e = (g1 * g2 * g3) * (1.0 + 0.375 * angular / (u1 * u2 * u3)) / big_d
        energy = energy.index_add(0, tri.idx_c, e)
        energy = energy.index_add(0, tri.idx_j, e)
        energy = energy.index_add(0, tri.idx_k, e)
    return energy


def _random_positions(nat: int, seed: int, dd: DD = DD64) -> Tensor:
    edge = (nat / 0.05) ** (1.0 / 3.0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.rand(nat, 3, generator=generator, **DD64) * edge
    return pos.to(**dd)


@functools.cache
def _index(name: str, cutoff: float = 9.0) -> Triangles:
    """A cell of two atoms, skewed, with many images of each (also closing
    sides between images of one atom); a molecule; and a flat batch of two
    molecules, with padding."""
    if name == "cell":
        positions = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], **DD64)
        lattice = torch.tensor(
            [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]], **DD64
        )
        structure = hydrogens(positions, lattice=lattice)
    elif name == "molecule":
        structure = hydrogens(_random_positions(30, seed=1))
    else:
        structure = pack_structures(
            [hydrogens(_random_positions(n, seed=n)) for n in (12, 20)]
        )
    return Triangles.build(build_neighborlist(structure, cutoff))


def _factors(
    index: Triangles, dtype: torch.dtype = torch.float64
) -> tuple[Tensor, Tensor, Tensor]:
    """Factors of the entries: every fifth `g` zero, as of a pair that is
    not live."""
    n = index.slot.shape[-1]
    generator = torch.Generator().manual_seed(7)

    def rand() -> Tensor:
        return torch.rand(n, generator=generator, **DD64)

    u = rand() * 30.0 + 2.0
    g = rand()
    g[::5] = 0.0
    z = rand() + 0.05
    return tuple(t.to(dtype).requires_grad_() for t in (u, g, z))  # type: ignore[return-value]


def _damping(
    z: Tensor, coefficient: float | None
) -> tuple[Tensor, float] | None:
    """The damping by `z` with `coefficient`, ``None`` for none."""
    return None if coefficient is None else (z, coefficient)


# the averaged zero damping of D3 and D4, a negative coefficient (whose cube
# root the native sum folds into `z`), and none
COEFFICIENTS = [6.0, -0.4, None]


def _assert_close_to_scale(
    got: Tensor,
    ref: Tensor,
    *,
    rtol: float = 1e-12,
    atol_scale: float = 1e-13,
    min_scale: float = 0.0,
) -> None:
    """Compare tensors with an absolute tolerance scaled to `ref`'s magnitude.

    The terms of an ATM derivative carry both signs (through `L`), so a small
    entry is off by the rounding of its largest terms.
    """
    scale = max(float(ref.detach().abs().max()), min_scale)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol_scale * scale)


def _assert_grads_close(
    grads: tuple[Tensor, ...],
    want: tuple[Tensor, ...],
    g: Tensor,
    *,
    rtol: float = 1e-12,
    atol_scale: float = 1e-13,
    cast_double: bool = False,
) -> None:
    """Compare factor gradients on all entries (`g` only on live entries)."""
    live = g.detach() != 0
    keeps: tuple[slice | Tensor, ...] = (slice(None), live, slice(None))
    for got, ref, keep in zip(grads, want, keeps):
        a, b = got[keep], ref[keep]
        if cast_double:
            a, b = a.double(), b.double()
        _assert_close_to_scale(a, b, rtol=rtol, atol_scale=atol_scale)


@pytest.fixture(name="restore_torch_state")
def fixture_restore_torch_state() -> Generator[None, None, None]:
    """Restore thread count and deterministic-algorithm flag after a test."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


@pytest.mark.native
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
@pytest.mark.parametrize("name", ["cell", "molecule", "batch"])
def test_matches_pytorch(name: str, coefficient: float | None) -> None:
    """The energies of the points, and the derivatives of their weighted sum
    by the factors (by `g` where it is not zero, see `atm_energy`)."""
    index = _index(name)
    u, g, z = _factors(index)
    generator = torch.Generator().manual_seed(11)
    weight = torch.rand(index.n_point, generator=generator, **DD64)
    damping = _damping(z, coefficient)

    energy = atm_energy(index, u, g, damping)
    expected = _atm_torch(index, u, g, damping)
    assert expected.abs().sum() > 0
    torch.testing.assert_close(energy, expected, rtol=1e-13, atol=1e-15)

    factors = (u, g) if damping is None else (u, g, z)
    grads = torch.autograd.grad(energy, factors, weight)
    want = torch.autograd.grad(expected, factors, weight)
    _assert_grads_close(grads, want, g)
    assert (grads[1][g.detach() == 0] == 0).all()


@pytest.mark.native
def test_float32() -> None:
    """In single precision, accumulated in double: no further from the sum
    in double precision than the PyTorch sum in single precision."""
    index = _index("molecule")
    u, g, z = (t.detach() for t in _factors(index, torch.float32))
    energy = atm_energy(index, u, g, (z, 6.0))
    assert energy.dtype == torch.float32
    exact = _atm_torch(index, u.double(), g.double(), (z.double(), 6.0))
    single = _atm_torch(index, u, g, (z, 6.0))
    error = (energy.double() - exact).abs().max()
    assert error <= (single.double() - exact).abs().max()
    assert error < 1e-6 * exact.abs().max()


@pytest.mark.native
@pytest.mark.parametrize("coefficient", [6.0, None], ids=["damped", "undamped"])
def test_threads(coefficient: float | None, restore_torch_state: None) -> None:
    """On several threads, each taking whole centres, the sums are those of
    one thread up to their order; with deterministic algorithms, the
    backward pass takes one thread, and two runs give the same bits."""
    index = _index("cell", cutoff=11.0)
    assert int(index.first[-1]) > 4 * 16384, "too few for four threads"
    u, g, z = _factors(index)
    damping = _damping(z, coefficient)
    factors = (u, g) if damping is None else (u, g, z)

    def run() -> tuple[Tensor, ...]:
        energy = atm_energy(index, u, g, damping)
        return (energy, *torch.autograd.grad(energy.sum(), factors))

    torch.set_num_threads(1)
    one = run()
    torch.set_num_threads(4)
    several = run()
    torch.use_deterministic_algorithms(True)
    first, second = run(), run()

    for a, b in zip(one, several):
        torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-15)
    for a, b in zip(first, second):
        assert torch.equal(a, b)


@pytest.mark.native
def test_derivatives_to_second_order() -> None:
    """First derivatives by the extension, second ones by PyTorch, against
    finite differences (all `g` non-zero, so that the derivative by each is
    the full one)."""
    structure = hydrogens(_random_positions(10, seed=1))
    index = Triangles.build(build_neighborlist(structure, 4.5, capacity=48))
    u, g, z = _factors(index)
    g = (g.detach() + 0.1).requires_grad_()

    def energy(u: Tensor, g: Tensor, z: Tensor) -> Tensor:
        return atm_energy(index, u, g, (z, 6.0))

    assert torch.autograd.gradcheck(energy, (u, g, z))
    assert torch.autograd.gradgradcheck(energy, (u, g, z))


@pytest.mark.native
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
def test_second_order_of_dependent_factors(coefficient: float | None) -> None:
    """Factors that depend on each other, as a consumer's do (`g` and `z`
    on the distance): the second derivatives through the native sum, by
    PyTorch, are those of the PyTorch sum."""
    index = _index("molecule")
    n = index.slot.shape[-1]
    generator = torch.Generator().manual_seed(11)
    x = (torch.rand(n, generator=generator, **DD64) + 1.0).requires_grad_()
    vector = torch.rand(n, generator=generator, **DD64)
    dead = torch.arange(n, device=DD64["device"]) % 5 == 0

    def hvp(native: bool) -> Tensor:
        u = 3.0 * x + 2.0
        g = torch.where(dead, 0.0, 1.0 / u)
        z = 0.3 * u.sqrt()
        damping = _damping(z, coefficient)
        energy = (
            atm_energy(index, u, g, damping)
            if native
            else _atm_torch(index, u, g, damping)
        )
        (grad,) = torch.autograd.grad(energy.sum(), x, create_graph=True)
        (product,) = torch.autograd.grad((grad * vector).sum(), x)
        return product

    _assert_close_to_scale(hvp(True), hvp(False))


class _Recorder:
    """An :class:`ATMBackend` wrapper recording which passes are invoked."""

    def __init__(self, backend: ATMBackend) -> None:
        self.backend = backend
        self.calls: list[str] = []

    def forward(
        self, triangles: Triangles, factors: Tensor, *, damped: bool
    ) -> Tensor:
        self.calls.append("forward")
        return self.backend.forward(triangles, factors, damped=damped)

    def fused(
        self, triangles: Triangles, factors: Tensor, *, damped: bool
    ) -> tuple[Tensor, Tensor]:
        self.calls.append("fused")
        return self.backend.fused(triangles, factors, damped=damped)

    def backward(
        self,
        triangles: Triangles,
        factors: Tensor,
        grad: Tensor,
        *,
        damped: bool,
    ) -> Tensor:
        self.calls.append("backward")
        return self.backend.backward(
            triangles,
            factors,
            grad,
            damped=damped,
        )

    def can_fuse(self) -> bool:
        return self.backend.can_fuse()


@pytest.fixture(name="recorder")
def fixture_recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    orig = _native.atm_backend
    backend = orig((), (torch.empty(0, **DD64),))
    assert backend is not None
    recorder = _Recorder(backend)
    monkeypatch.setattr(
        _native,
        "atm_backend",
        lambda index, factors: (
            recorder if orig(index, factors) is not None else None
        ),
    )
    return recorder


@pytest.mark.native
def test_one_pass_for_equal_weights(
    recorder: _Recorder, restore_torch_state: None
) -> None:
    """Needing a gradient, the forward pass forms the energies to the same
    bits as without, and the sums of the backward pass; for uniform weights
    or weights equal within each system of a batch, the backward pass scales
    them without walking again; for other weights on the same graph, it
    walks."""
    index = _index("batch")
    u, g, z = _factors(index)
    torch.set_num_threads(1)

    with torch.no_grad():
        plain = atm_energy(index, u, g, (z, 6.0))
    energy = atm_energy(index, u, g, (z, 6.0))
    assert torch.equal(energy, plain)
    assert recorder.calls == ["forward", "fused"]

    expected = _atm_torch(index, u, g, (z, 6.0))
    uniform = torch.full((index.n_point,), 2.5, **DD64)
    per_system = torch.ones(index.n_point, **DD64)
    per_system[index.n_point // 2 :] = 2.5
    generator = torch.Generator().manual_seed(11)
    other = torch.rand(index.n_point, generator=generator, **DD64)

    for weight, walk in ((uniform, False), (per_system, False), (other, True)):
        recorder.calls.clear()
        grads = torch.autograd.grad(
            energy, (u, g, z), weight, retain_graph=True
        )
        assert recorder.calls == (["backward"] if walk else [])
        want = torch.autograd.grad(
            expected, (u, g, z), weight, retain_graph=True
        )
        _assert_grads_close(grads, want, g)

    # A broadcast NaN weight must not take the uniform-scale shortcut.
    recorder.calls.clear()
    nan_weight = torch.tensor(float("nan"), **DD64).expand(index.n_point)
    torch.autograd.grad(energy, (u, g, z), nan_weight, retain_graph=True)
    assert recorder.calls == ["backward"]


@pytest.mark.native
def test_partial_requires_grad() -> None:
    """Backward computes only the requested factor gradients when some
    factors do not require grad."""
    index = _index("molecule")
    u, g, z = (t.detach() for t in _factors(index))
    u = u.requires_grad_()

    energy = atm_energy(index, u, g, (z, 6.0))
    expected = _atm_torch(index, u, g, (z, 6.0))
    (du,) = torch.autograd.grad(energy.sum(), (u,))
    (want_du,) = torch.autograd.grad(expected.sum(), (u,))
    _assert_close_to_scale(du, want_du)


@pytest.mark.native
def test_one_pass_on_threads(
    recorder: _Recorder, restore_torch_state: None
) -> None:
    """On several threads, without deterministic algorithms, one pass too,
    with the energies to the same bits as without a gradient."""
    index = _index("cell", cutoff=11.0)
    u, g, z = _factors(index)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(False)

    with torch.no_grad():
        plain = atm_energy(index, u, g, (z, 6.0))
    energy = atm_energy(index, u, g, (z, 6.0))
    assert torch.equal(energy, plain)
    assert recorder.calls == ["forward", "fused"]


@pytest.mark.native
def test_deterministic_threads_walk_twice(
    recorder: _Recorder, restore_torch_state: None
) -> None:
    """With deterministic algorithms on several threads, the forward pass
    keeps its threads and the backward pass walks on one, whose sums are
    the same in every run."""
    index = _index("molecule")
    u, g, z = _factors(index)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    energy = atm_energy(index, u, g, (z, 6.0))
    torch.autograd.grad(energy.sum(), (u, g, z))
    assert recorder.calls == ["forward", "backward"]


@pytest.mark.native
def test_empty_index() -> None:
    """An index with no pairs returns zero energies and empty gradients."""
    structure = hydrogens(torch.empty((0, 3), **DD64))
    index = Triangles.build(build_neighborlist(structure, 5.0))
    u = torch.empty((0,), **DD64).requires_grad_()
    g = torch.empty((0,), **DD64).requires_grad_()
    z = torch.empty((0,), **DD64).requires_grad_()

    energy = atm_energy(index, u, g, (z, 6.0))
    assert energy.shape == (0,)
    grads = torch.autograd.grad(energy.sum(), (u, g, z))
    assert all(grad.shape == (0,) for grad in grads)


def test_general_sum_without_the_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the extension, the general sum of :mod:`.trisum` (as
    :func:`runs_natively` tells): the PyTorch sum and its derivatives."""
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    index = _index("molecule")
    u, g, z = _factors(index)
    assert not runs_natively(index, u, g, z)
    assert not runs_natively(None, u, g, z)
    energy = atm_energy(index, u, g, (z, 6.0))
    expected = _atm_torch(index, u, g, (z, 6.0))
    _assert_close_to_scale(energy, expected)
    weight = torch.rand(
        index.n_point, generator=torch.Generator().manual_seed(3), **DD64
    )
    grads = torch.autograd.grad(energy, (u, g, z), weight)
    want = torch.autograd.grad(expected, (u, g, z), weight)
    _assert_grads_close(grads, want, g)
    assert (grads[1][g.detach() == 0] == 0).all()


@pytest.mark.native
def test_general_sum_under_transforms() -> None:
    """Under ``vmap``, ``jacrev``, and eager ``forward_ad``, the general sum
    of :mod:`.trisum`, not the extension (as :func:`runs_natively` tells),
    with the values and derivatives of the PyTorch sum."""
    index = _index("molecule")
    u, g, z = (t.detach() for t in _factors(index))
    natively: list[bool] = []

    def eval_atm(x: Tensor) -> Tensor:
        native = runs_natively(index, x)
        assert runs_natively(None, x) == native
        natively.append(native)
        return atm_energy(index, x, g, (z, 6.0))

    def reference(x: Tensor) -> Tensor:
        return _atm_torch(index, x, g, (z, 6.0))

    stacked = torch.stack([u, 1.1 * u])
    batched = torch.func.vmap(eval_atm)(stacked)
    _assert_close_to_scale(
        batched, torch.stack([reference(x) for x in stacked])
    )
    jac = torch.func.jacrev(eval_atm)(u)
    _assert_close_to_scale(jac, torch.func.jacrev(reference)(u))

    tangent = torch.ones_like(u)
    with torch.autograd.forward_ad.dual_level():
        u_dual = torch.autograd.forward_ad.make_dual(u, tangent)
        natively.append(runs_natively(index, u_dual, g, z))
        out = torch.autograd.forward_ad.unpack_dual(
            atm_energy(index, u_dual, g, (z, 6.0))
        ).tangent
    _, want = torch.func.jvp(reference, (u,), (tangent,))  # type: ignore[misc]
    _assert_close_to_scale(out, want)

    assert natively and not any(natively)
    assert runs_natively(index, u, g, z)
    assert runs_natively(None, u, g, z)


@pytest.mark.native
def test_general_sum_for_other_dtypes() -> None:
    """Other or mixed factor dtypes take the general sum."""
    index = _index("molecule")
    u, g, z = (t.detach() for t in _factors(index))

    for uu, gg, zz in ((u.half(), g.half(), z.half()), (u.float(), g, z)):
        assert not runs_natively(index, uu, gg, zz)
        assert not runs_natively(None, uu, gg, zz)
        energy = atm_energy(index, uu, gg, (zz, 6.0))
        expected = _atm_torch(index, u, g, (z, 6.0))
        torch.testing.assert_close(
            energy.double(),
            expected,
            rtol=1e-2,
            atol=1e-2 * float(expected.abs().max()),
        )


@pytest.mark.native
def test_general_sum_on_other_devices() -> None:
    """On the meta device, the general sum, of the right shape."""
    index = _index("molecule")
    u, g, z = (t.detach() for t in _factors(index))
    meta_index = index.to(device=torch.device("meta"))
    meta = [t.to("meta") for t in (u, g, z)]

    assert not runs_natively(meta_index, *meta)
    assert not runs_natively(index, *meta)
    assert not runs_natively(None, *meta)
    energy = atm_energy(meta_index, meta[0], meta[1], (meta[2], 6.0))
    assert energy.device.type == "meta"
    assert energy.shape == (index.n_point,)

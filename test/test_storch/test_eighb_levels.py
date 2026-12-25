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
Test the derivatives of `eighb` and `matrix_function` for degenerate levels.

The oracles do not contain eigenvectors: contour integrals of the resolvent
yield the projector onto a level, and `torch.matrix_exp` is a matrix function.
Finite differences are no alternative, since they split the levels.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import pytest
import torch
from torch.func import vjp, vmap

from tad_mctc.batch import pack
from tad_mctc.convert import symmetrize
from tad_mctc.exceptions import DtypeError
from tad_mctc.storch import eighb, inv_cholesky_factor, matrix_function
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Callable, Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, nest_jac

DD: dict[str, Any] = {"dtype": torch.double, "device": DEVICE}

LEVELS = [-1.0, -1.0, -1.0, 0.3, 0.5, 0.5, 2.0]
"""Eigenvalues with a threefold, a single, a twofold, and a single level."""


def _split(gap: float) -> list[float]:
    """`LEVELS` with a splitting of the degenerate levels."""
    return [-1.0 - gap, -1.0, -1.0 + gap, 0.3, 0.5, 0.5 + gap, 2.0]


def _randn(*shape: int, seed: int) -> Tensor:
    """Random numbers that do not depend on the device."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.double).to(DEVICE)


WEIGHTS = symmetrize(_randn(7, 7, seed=7), force=True)
"""Symmetric matrix that turns a matrix into a number."""


def _path(levels: list[float], seed: int = 0) -> Callable[[Tensor], Tensor]:
    """
    Symmetric matrix ``A(t)`` with the eigenvalues ``levels`` at ``t = 0`` and
    generic first and second derivatives by the two elements of ``t``.
    """
    n = len(levels)
    q = torch.linalg.qr(_randn(n, n, seed=seed))[0]
    a = symmetrize((q * torch.tensor(levels, **DD)) @ q.mT, force=True)
    slope = 0.4 * symmetrize(_randn(2, n, n, seed=seed + 1), force=True)
    curvature = 0.2 * symmetrize(_randn(2, 2, n, n, seed=seed + 2), force=True)

    def path(t: Tensor) -> Tensor:
        first = torch.einsum("i,ijk->jk", t, slope)
        return a + first + torch.einsum("i,j,ijkl->kl", t, t, curvature)

    return path


def _projector(
    a: Tensor, center: float, radius: float, metric: Tensor | None = None
) -> Tensor:
    r"""
    Projector :math:`\sum_i v_i v_i^T` onto the eigenvalues within a circle.

    The trapezoidal rule converges exponentially for the contour integral
    :math:`\oint (z S - A)^{-1} dz / (2 \pi i)`.
    """
    if metric is None:
        metric = torch.eye(a.shape[-1], **DD)

    npoints = 64
    angle = 2 * math.pi * (torch.arange(npoints, **DD) + 0.5) / npoints
    step = radius * torch.polar(torch.ones_like(angle), angle)
    z = (center + step)[:, None, None]
    resolvent = torch.linalg.inv(z * metric - a.to(z.dtype))

    return (step[:, None, None] / npoints * resolvent).sum(0).real


def _observable(w: Tensor, v: Tensor) -> Tensor:
    """
    Function of the whole first level and the single eigenvector of the second,
    for (a batch of) eigenvalues and eigenvectors.
    """
    c = WEIGHTS[: v.shape[-2], : v.shape[-2]]
    density = v[..., :3] @ v[..., :3].mT
    energy = w[..., :3].sum(-1) * w[..., 3]
    single = (v[..., 3] ** 4 * c[0]).sum(-1)

    return (density * c).sum((-1, -2)) ** 2 + energy + single


def _observable_ref(a: Tensor, metric: Tensor | None = None) -> Tensor:
    """The same function of a single matrix, from contour integrals."""
    c = WEIGHTS[: a.shape[-1], : a.shape[-1]]
    density = _projector(a, -1.0, 0.6, metric)
    second = _projector(a, 0.3, 0.1, metric)
    energy = (density * a).sum() * (second * a).sum()
    single = (torch.diagonal(second) ** 2 * c[0]).sum()

    return (density * c).sum() ** 2 + energy + single


def _assert_all_nestings(
    fn: Callable[[Tensor], Tensor],
    ref: Callable[[Tensor], Tensor],
    rtol: float,
) -> None:
    """Every nesting of forward and reverse mode through third order."""
    t = torch.zeros(2, **DD)
    for order in (1, 2, 3):
        expected = nest_jac(ref, "r" * order)(t)
        atol = rtol * expected.abs().max().item()

        for modes in itertools.product("rf", repeat=order):
            got = nest_jac(fn, "".join(modes))(t)
            torch.testing.assert_close(got, expected, atol=atol, rtol=0)


@pytest.mark.parametrize(
    "method, gap, factor, rtol",
    [
        ("cond", 0.0, 1e-12, 1e-11),
        ("cond", 1e-14, 1e-12, 1e-11),
        # nearly degenerate: exact if the factor joins the level
        ("cond", 1e-7, 1e-6, 1e-11),
        # the broadening of the other gaps limits the accuracy
        ("lorn", 0.0, 1e-12, 1e-8),
        ("lorn", 1e-7, 1e-12, 1e-8),
        # only for distinct eigenvalues
        (None, 0.05, 1e-12, 1e-11),
    ],
)
def test_all_nestings(
    method: Literal["cond", "lorn"] | None,
    gap: float,
    factor: float,
    rtol: float,
) -> None:
    """Functions of whole levels have exact derivatives through third order."""
    a = _path(_split(gap))

    def fn(t: Tensor) -> Tensor:
        return _observable(
            *eighb(a(t), broadening_method=method, factor=factor)
        )

    def ref(t: Tensor) -> Tensor:
        return _observable_ref(a(t))

    _assert_all_nestings(fn, ref, rtol)


def test_without_broadening() -> None:
    """The derivatives of the eigenvectors of equal eigenvalues are not finite,
    those of the eigenvalues are."""
    a = torch.diag(torch.tensor(LEVELS, **DD))

    def density(x: Tensor) -> Tensor:
        v = eighb(a + x * WEIGHTS, broadening_method=None)[1]
        return (v[:, :3] @ v[:, :3].mT * WEIGHTS).sum()

    def energy(x: Tensor) -> Tensor:
        return eighb(a + x * WEIGHTS, broadening_method=None)[0][:3].sum()

    zero = torch.tensor(0.0, **DD)
    ref = torch.diagonal(WEIGHTS)[:3].sum()
    for mode in "rf":
        assert not nest_jac(density, mode)(zero).isfinite()
        torch.testing.assert_close(nest_jac(energy, mode)(zero), ref)


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("modes", ["rr", "ff", "rfr"])
def test_batch(mapped: bool, modes: str) -> None:
    """Every matrix of a batch has its own levels and broadening factor."""
    paths = [
        _path(LEVELS),
        _path(_split(1e-7), seed=3),
        _path([-1.1, -1.0, -0.8, 0.3, 0.6, 1.5, 2.0], seed=6),
        _path([-1.0, -1.0, -1.0, 0.3, 2.0, 2.0, 2.0], seed=9),
    ]
    factor = torch.tensor([1e-12, 1e-6, 1e-12, 1e-12], **DD)

    def batch(t: Tensor) -> Tensor:
        a = torch.stack([path(t) for path in paths])
        if not mapped:
            return _observable(*eighb(a, factor=factor[:, None, None]))

        def single(a: Tensor, factor: Tensor) -> Tensor:
            return _observable(*eighb(a, factor=factor))

        return vmap(single)(a, factor)

    def ref(t: Tensor) -> Tensor:
        return torch.stack([_observable_ref(path(t)) for path in paths])

    t = torch.zeros(2, **DD)
    expected = nest_jac(ref, "r" * len(modes))(t)
    got = nest_jac(batch, modes)(t)
    torch.testing.assert_close(got, expected, atol=1e-10, rtol=1e-10)


def test_mapped_factor_of_shared_matrix() -> None:
    """One matrix with a batch of factors: only the larger one joins the level."""
    a = _path(_split(1e-4))
    t = torch.zeros(2, **DD)
    c = _randn(7, seed=1)

    def first_vector(t: Tensor, factor: Tensor) -> Tensor:
        """Not a function of the whole level, so it depends on the factor."""
        v = eighb(a(t), factor=factor)[1]
        return (v[:, 0] ** 2 * c).sum()

    factors = torch.tensor([1e-12, 1e-3], **DD)
    grad = nest_jac(first_vector, "r")
    got = vmap(grad, in_dims=(None, 0))(t, factors)
    torch.testing.assert_close(got[0], grad(t, factors[0]))
    torch.testing.assert_close(got[1], grad(t, factors[1]))
    assert (got[0] - got[1]).abs().max() > 1.0


@pytest.mark.parametrize("method", [None, "cond"])
def test_hermitian(method: Literal["cond"] | None) -> None:
    """Complex matrices do not get the derivatives of real ones."""
    a = torch.complex(_randn(4, 4, seed=1), _randn(4, 4, seed=2))
    b = torch.complex(_randn(4, 4, seed=3), _randn(4, 4, seed=4))
    a, b = a + a.mH, b + b.mH

    def fn(x: Tensor) -> Tensor:
        v = eighb(a + x * b, broadening_method=method, aux=False)[1]
        return (v[:, :2] @ v[:, :2].mH * b.conj()).sum().real

    def ref(x: Tensor) -> Tensor:
        v = torch.linalg.eigh(a + x * b)[1]
        return (v[:, :2] @ v[:, :2].mH * b.conj()).sum().real

    zero = torch.tensor(0.0, **DD)
    torch.testing.assert_close(
        nest_jac(fn, "r")(zero), nest_jac(ref, "r")(zero)
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_factor_has_no_derivatives() -> None:
    """The gradient depends on the broadening, but has no derivatives by it,
    neither in eager mode nor in compiled code."""
    a = _path(LEVELS)(torch.zeros(2, **DD))

    def fn(x: Tensor, factor: Tensor) -> Tensor:
        v = eighb(a + x * WEIGHTS, broadening_method="lorn", factor=factor)[1]
        return (v[:, 3] ** 4).sum()

    x, factor = torch.tensor(0.0, **DD), torch.tensor(1e-4, **DD)
    grad = nest_jac(fn, "r")
    assert grad(x, factor) != grad(x, 10 * factor)

    mixed = nest_jac(grad, "r", argnums=1)
    assert mixed(x, factor) == 0
    assert compile_fullgraph(mixed)(x, factor) == 0


@pytest.mark.parametrize("modes", ["rr", "ff"])
def test_padded_batch(modes: str) -> None:
    """The zero-padding is separated from the degenerate levels."""
    paths = [_path(LEVELS), _path([-1.0, -1.0, -1.0, 0.3, 2.0], seed=3)]
    sizes = [7, 5]

    def fn(t: Tensor) -> Tensor:
        w, v = eighb(pack([path(t) for path in paths]))
        values = [
            _observable(w[i, :n], v[i, :n, :n]) for i, n in enumerate(sizes)
        ]
        return torch.stack(values)

    def ref(t: Tensor) -> Tensor:
        return torch.stack([_observable_ref(path(t)) for path in paths])

    t = torch.zeros(2, **DD)
    expected = nest_jac(ref, "rr")(t)
    torch.testing.assert_close(
        nest_jac(fn, modes)(t), expected, atol=1e-10, rtol=1e-10
    )


@pytest.mark.parametrize("scheme", ["chol", "lowd", "l_inv"])
def test_generalised(scheme: Literal["chol", "lowd", "l_inv"]) -> None:
    """Degenerate levels of the matrix pencil and of the metric itself."""
    s = _path([0.8, 0.8, 1.0, 1.3, 1.3, 1.3, 1.6], seed=11)
    chol = torch.linalg.cholesky(s(torch.zeros(2, **DD)))
    path = _path(LEVELS)

    def a(t: Tensor) -> Tensor:
        return chol @ path(t) @ chol.mT

    def fn(t: Tensor) -> Tensor:
        if scheme == "l_inv":
            return _observable(*eighb(a(t), l_inv=inv_cholesky_factor(s(t))))
        return _observable(*eighb(a(t), s(t), scheme=scheme))

    def ref(t: Tensor) -> Tensor:
        return _observable_ref(a(t), s(t))

    _assert_all_nestings(fn, ref, rtol=1e-10)


def test_single_precision() -> None:
    """The rounding error decides on the levels in single precision, too."""
    a = _path(LEVELS)

    def fn(t: Tensor) -> Tensor:
        return _observable(*eighb(a(t).float()))

    def ref(t: Tensor) -> Tensor:
        return _observable_ref(a(t))

    t = torch.zeros(2, **DD)
    expected = nest_jac(ref, "rr")(t)
    got = nest_jac(fn, "rr")(t)
    atol = 1e-4 * expected.abs().max().item()
    torch.testing.assert_close(got, expected, atol=atol, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "modes, mapped",
    [("f", False), ("rf", False), ("rrr", False), ("rr", True)],
)
def test_compile(modes: str, mapped: bool) -> None:
    """Transforms inside of compiled code have the same derivatives."""
    paths = [_path(LEVELS), _path(LEVELS, seed=3)]
    t = torch.zeros(2, **DD)

    # The derivatives by `t` at zero, given the matrices and their slopes
    a = torch.stack([path(t) for path in paths])
    slope = torch.stack([nest_jac(path, "r")(t)[..., 0] for path in paths])

    def fn(x: Tensor, a: Tensor, slope: Tensor) -> Tensor:
        return _observable(*eighb(a + x * slope))

    def ref(x: Tensor, a: Tensor, slope: Tensor) -> Tensor:
        return _observable_ref(a + x * slope)

    zero = torch.tensor(0.0, **DD)
    derivative = nest_jac(fn, modes)
    expected = nest_jac(ref, "r" * len(modes))
    if mapped:
        got = compile_fullgraph(vmap(derivative, in_dims=(None, 0, 0)))(
            zero, a, slope
        )
        refs = [expected(zero, *args) for args in zip(a, slope)]
        torch.testing.assert_close(got, torch.stack(refs), atol=0, rtol=1e-9)
    else:
        got = compile_fullgraph(derivative)(zero, a[0], slope[0])
        torch.testing.assert_close(
            got, expected(zero, a[0], slope[0]), atol=0, rtol=1e-9
        )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "backend, modes, order",
    [("eager", "", 3), ("eager", "r", 2), ("aot_eager", "f", 2)],
)
def test_derivatives_of_compiled_code(
    backend: str, modes: str, order: int
) -> None:
    """Transforms and backward passes outside of compiled code."""
    a = _path(LEVELS)(torch.zeros(2, **DD))

    def fn(x: Tensor) -> Tensor:
        return _observable(*eighb(a + x * WEIGHTS))

    def ref(x: Tensor) -> Tensor:
        return _observable_ref(a + x * WEIGHTS)

    x = torch.tensor(0.0, **DD, requires_grad=True)
    got = nest_jac(torch.compile(fn, backend=backend), modes)(x)
    for _ in range(order):
        (got,) = torch.autograd.grad(got, x, create_graph=True)

    expected = nest_jac(ref, modes + "r" * order)(x.detach())
    torch.testing.assert_close(got, expected, atol=0, rtol=1e-9)


################################################################################


@pytest.mark.parametrize(
    "gap, options",
    [
        (0.0, {}),
        (1e-14, {}),
        (1e-8, {}),
        (0.05, {}),
        # nearly degenerate: exact if the factor joins the level
        (1e-4, {"factor": 1e-3}),
        # the order is the highest one of the exact derivatives
        (0.0, {"order": 3}),
    ],
)
def test_matrix_function(gap: float, options: dict[str, Any]) -> None:
    """
    Weights that depend on the eigenvalue, and on a variable that is captured by
    the function, have exact derivatives through third order.
    """
    a = _path(_split(gap))

    def fn(t: Tensor) -> Tensor:
        scale = 1 + t.sum()

        def weight(x: Tensor) -> Tensor:
            return torch.exp(scale * x)

        f = matrix_function(a(t), weight, **options)
        return (f * WEIGHTS).sum() + f.trace() ** 2

    def ref(t: Tensor) -> Tensor:
        f = torch.matrix_exp((1 + t.sum()) * a(t))
        return (f * WEIGHTS).sum() + f.trace() ** 2

    _assert_all_nestings(fn, ref, rtol=1e-10)


def test_matrix_function_wide_level() -> None:
    """A short series for a wide level only affects the derivatives."""
    a = _path(LEVELS)
    t = torch.zeros(2, **DD)

    def fn(t: Tensor) -> Tensor:
        return matrix_function(a(t), torch.exp, factor=10.0, order=1)

    def ref(t: Tensor) -> Tensor:
        return torch.matrix_exp(a(t))

    value, pullback = vjp(fn, t)
    expected, pullback_ref = vjp(ref, t)
    torch.testing.assert_close(value, expected, atol=1e-13, rtol=1e-13)
    error = pullback(WEIGHTS)[0] - pullback_ref(WEIGHTS)[0]
    assert error.abs().max() > 1e-3


@pytest.mark.parametrize("mapped", [False, True])
def test_matrix_function_batch(mapped: bool) -> None:
    """A batch with a variable for each matrix, e.g. the chemical potential."""
    paths = [
        _path(LEVELS),
        _path([-1.1, -1.0, -0.8, 0.3, 0.6, 1.5, 2.0], seed=3),
    ]

    def single(a: Tensor, mu: Tensor) -> Tensor:
        def weight(x: Tensor) -> Tensor:
            return torch.exp(mu - x)

        return matrix_function(a, weight)

    def fn(t: Tensor) -> Tensor:
        a = torch.stack([path(t) for path in paths])
        mu = torch.stack((t[0], 2 * t[1]))
        f = vmap(single)(a, mu) if mapped else single(a, mu.unsqueeze(-1))
        return (f * WEIGHTS).sum((-1, -2))

    def ref(t: Tensor) -> Tensor:
        exps = [torch.matrix_exp(-path(t)) for path in paths]
        mu = torch.stack((t[0], 2 * t[1]))
        f = torch.exp(mu)[:, None, None] * torch.stack(exps)
        return (f * WEIGHTS).sum((-1, -2))

    t = torch.zeros(2, **DD)
    expected = nest_jac(ref, "rr")(t)
    for modes in ("rr", "ff", "rf"):
        torch.testing.assert_close(
            nest_jac(fn, modes)(t), expected, atol=1e-11, rtol=1e-11
        )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_matrix_function_compile() -> None:
    """A compiled Hessian and a backward pass through compiled code."""
    path = _path(LEVELS)
    a0 = path(torch.zeros(2, **DD))
    zero = torch.tensor(0.0, **DD)

    def fn(x: Tensor) -> Tensor:
        f = matrix_function(a0 + x * WEIGHTS, torch.exp, order=2)
        return (f * WEIGHTS).sum()

    def ref(x: Tensor) -> Tensor:
        return (torch.matrix_exp(a0 + x * WEIGHTS) * WEIGHTS).sum()

    hessian = compile_fullgraph(nest_jac(fn, "rr"))(zero)
    torch.testing.assert_close(
        hessian, nest_jac(ref, "rr")(zero), atol=0, rtol=1e-10
    )

    x = zero.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(compile_fullgraph(fn)(x), x)
    torch.testing.assert_close(
        grad, nest_jac(ref, "r")(zero), atol=0, rtol=1e-10
    )


def test_matrix_function_value() -> None:
    """The value does not need finite derivatives of the function."""
    a = torch.diag(torch.tensor([0.0, 0.0, 0.25, 0.25, 4.0], **DD))
    ref = torch.diag(torch.tensor([0.0, 0.0, 0.5, 0.5, 2.0], **DD))
    torch.testing.assert_close(matrix_function(a, torch.sqrt), ref)


def test_matrix_function_rejects_complex() -> None:
    """The derivatives are only those of real matrices."""
    a = torch.eye(2, dtype=torch.cdouble, device=DEVICE)
    with pytest.raises(DtypeError, match="real"):
        matrix_function(a, torch.exp)


def test_matrix_function_empty() -> None:
    """Matrices of size zero."""
    a = torch.zeros((2, 0, 0), **DD)
    assert matrix_function(a, torch.exp).shape == a.shape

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
Test `dense_solve`: LU solve with exact derivatives of every order.

The oracle is `inv(A) @ B`, whose derivatives are exact in every nesting and
under `vmap` (unlike `torch.linalg.solve` and `lu_solve`).
"""

from __future__ import annotations

import itertools

import pytest
import torch
from torch.func import jacfwd, jacrev, jvp, vmap

from tad_mctc.exceptions import DtypeError
from tad_mctc.storch.linsolve import dense_solve
from tad_mctc.storch.linsolve.dense import (
    Method,
    _DenseSolve,
    _lu_factor_op,
)
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import NATIVE_BACKEND

DD = {"dtype": torch.double, "device": DEVICE}


def _system(n: int = 4, symmetric: bool = False, seed: int = 0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randn(
        3, n, n, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)
    c = torch.randn(
        3, n, n, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)
    m = torch.randn(
        3, n, 2, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)
    if symmetric:
        a0 = s @ s.mT + n * torch.eye(n, **DD)
        c = c + c.mT
    else:
        a0 = s + 2 * n**0.5 * torch.eye(n, **DD)
    return a0, c, m


def _f(solve, vector: bool):
    def f(t: Tensor, a0: Tensor, c: Tensor, m: Tensor) -> Tensor:
        a = a0 + t * c
        b = m[..., 0] * (1 + t) if vector else m * (1 + t)
        return (solve(a, b) ** 2).sum()

    return f


def _inv(a: Tensor, b: Tensor) -> Tensor:
    if b.ndim == a.ndim - 1:
        return (torch.linalg.inv(a) @ b.unsqueeze(-1)).squeeze(-1)
    return torch.linalg.inv(a) @ b


def _nest(f, modes: str):
    for mode in modes:
        f = (jacrev if mode == "r" else jacfwd)(f, argnums=0)
    return f


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_all_nestings(symmetric: bool, vector: bool, order: int) -> None:
    a0, c, m = _system(symmetric=symmetric)
    args = (a0[0], c[0], m[0])
    t = torch.tensor(0.1, **DD)
    for modes in itertools.product("rf", repeat=order):
        ref = _nest(_f(_inv, vector), modes)(t, *args)
        got = _nest(_f(dense_solve, vector), modes)(t, *args)
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("modes", ["r", "rr", "fr", "rf", "ff", "fff", "rrr"])
def test_vmap(modes: str) -> None:
    a0, c, m = _system()
    t = torch.tensor(0.1, **DD)
    g = _nest(_f(dense_solve, False), modes)
    batched = vmap(g, in_dims=(None, 0, 0, 0))(t, a0, c, m)
    looped = torch.stack(
        [_nest(_f(_inv, False), modes)(t, a0[i], c[i], m[i]) for i in range(3)]
    )
    torch.testing.assert_close(batched, looped, atol=1e-12, rtol=1e-10)


def test_value_and_shapes() -> None:
    a0, _, m = _system()
    # Depending on the version of PyTorch, equal or different by rounding
    atol, rtol = 1e-15, 1e-13
    ref = torch.linalg.solve(a0, m)
    torch.testing.assert_close(dense_solve(a0, m), ref, atol=atol, rtol=rtol)
    v = m[..., 0]
    ref = torch.linalg.solve(a0, v)
    torch.testing.assert_close(dense_solve(a0, v), ref, atol=atol, rtol=rtol)
    # broadcast: one matrix, batch of right-hand sides and vice versa
    out = dense_solve(a0[0], m)
    assert out.shape == m.shape
    torch.testing.assert_close(
        out, torch.linalg.solve(a0[0], m), atol=1e-12, rtol=1e-6
    )
    out = dense_solve(a0, m[0])
    assert out.shape == m.shape
    torch.testing.assert_close(
        out, torch.linalg.solve(a0, m[0]), atol=1e-12, rtol=1e-6
    )


@pytest.mark.usefixtures("restore_torch_state")
@pytest.mark.parametrize("mapped", [False, True])
def test_large_batch_with_several_threads(mapped: bool) -> None:
    """
    Several threads solve a batch of large matrices, also one of `vmap`. The
    CPU would return wrong pivots for the whole batch (pytorch/pytorch#142815).
    """
    a0, _, m = _system(n=160)
    ref = torch.stack([torch.linalg.solve(a, b) for a, b in zip(a0, m)])

    torch.set_num_threads(4)
    solve = vmap(dense_solve) if mapped else dense_solve
    torch.testing.assert_close(solve(a0, m), ref, atol=1e-12, rtol=1e-6)


@requires_compile
@pytest.mark.usefixtures("restore_torch_state", "reset_dynamo")
@pytest.mark.parametrize("mapped", [False, True])
def test_compile_large_batch_with_several_threads(mapped: bool) -> None:
    """The same in compiled code, where `vmap` hides the batch, too."""
    a0, _, m = _system(n=160)
    ref = torch.stack([torch.linalg.solve(a, b) for a, b in zip(a0, m)])

    torch.set_num_threads(4)
    solve = _compile(vmap(dense_solve) if mapped else dense_solve)
    torch.testing.assert_close(solve(a0, m), ref, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("batch", [(), (1,), (2, 3)])
def test_lu_operator(batch: tuple[int, ...]) -> None:
    """Checks of PyTorch for operators, e.g. that compiled code knows the
    memory layout of the factors."""
    a0, _, _ = _system(n=5)
    a = a0[0].expand(*batch, 5, 5).mT
    results = torch.library.opcheck(_lu_factor_op, (a, True))
    assert set(results.values()) == {"SUCCESS"}


def test_ill_conditioned() -> None:
    """`tanh(Y) = (E + I)^-1 (E - I)` with `E = exp(2Y)`, `|E| ~ 1e7`."""
    gen = torch.Generator(device="cpu").manual_seed(1)
    q, _ = torch.linalg.qr(
        torch.randn(4, 4, generator=gen, dtype=torch.double, device="cpu")
    )
    q = q.to(DEVICE)
    y = torch.tensor([-1.0, 0.1, 5.0, 8.0], **DD)
    e = q @ torch.diag(torch.exp(2 * y)) @ q.mT
    eye = torch.eye(4, **DD)
    tanh = q @ torch.diag(torch.tanh(y)) @ q.mT

    got = dense_solve(e + eye, e - eye)
    assert (got - tanh).abs().max() < 1e-8


def test_gradcheck() -> None:
    a0, _, m = _system(n=3)
    a = a0[0].clone().requires_grad_(True)
    b = m[0].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(dense_solve, (a, b))
    assert torch.autograd.gradgradcheck(dense_solve, (a, b))
    assert torch.autograd.gradcheck(dense_solve, (a, b), check_forward_ad=True)


def test_singular_raises() -> None:
    a = torch.zeros(3, 3, **DD)
    with pytest.raises(RuntimeError):
        dense_solve(a, torch.ones(3, **DD))


@pytest.mark.parametrize("lead", [False, True])
@pytest.mark.parametrize("outer", [jacrev, jacfwd])
def test_hessian_vector_parameter(lead: bool, outer) -> None:
    """
    Hessians in a vector parameter `vmap` the backward over cotangents; with a
    leading singleton batch dimension, `torch.linalg.solve` mixes the `vmap`
    dimension into the broadcast batch unless the batch shapes are equal.
    """
    a0, c, m = _system(symmetric=True)
    x = torch.tensor([0.1, -0.2, 0.05], **DD)

    def make(solve):
        def f(x: Tensor) -> Tensor:
            a = a0[0] + torch.einsum("i,ijk->jk", x, c)
            b = m[0] * (1 + x.sum())
            if lead:
                a, b = a[None], b[None]
            return (solve(a, b) ** 2).sum()

        return f

    ref = outer(jacrev(make(_inv)))(x)
    torch.testing.assert_close(
        outer(jacrev(make(dense_solve)))(x),
        ref,
        atol=1e-12,
        rtol=1e-10,
    )


def _compile(f, backend: str = "aot_eager"):
    return torch.compile(f, fullgraph=True, backend=backend)


@requires_compile
def test_compile_backward() -> None:
    a0, c, m = _system(n=3)
    t = torch.tensor(0.1, **DD, requires_grad=True)
    f = _f(dense_solve, False)
    (grad,) = torch.autograd.grad(_compile(f)(t, a0[0], c[0], m[0]), t)
    ref = jacrev(_f(_inv, False))(t.detach(), a0[0], c[0], m[0])
    torch.testing.assert_close(grad, ref, atol=0, rtol=1e-10)


@requires_compile
def test_compile_jacrev() -> None:
    a0, c, m = _system(n=3)
    t = torch.tensor(0.1, **DD)
    got = _compile(jacrev(_f(dense_solve, False)))(t, a0[0], c[0], m[0])
    ref = jacrev(_f(_inv, False))(t, a0[0], c[0], m[0])
    torch.testing.assert_close(got, ref, atol=0, rtol=1e-10)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "method, modes",
    [
        ("lu", "f"),
        ("lu", "rf"),
        ("lu", "rrr"),
        ("cholesky", "f"),
        ("cholesky", "rr"),
    ],
)
def test_compile_nested_derivatives(method: Method, modes: str) -> None:
    """Transforms inside of compiled code are exact to every order."""
    a0, c, m = _system(n=3, symmetric=True)
    args = (torch.tensor(0.1, **DD), a0[0], c[0], m[0])

    def solve(a: Tensor, b: Tensor) -> Tensor:
        return dense_solve(a, b, method=method)

    got = _compile(_nest(_f(solve, False), modes))(*args)
    ref = _nest(_f(_inv, False), modes)(*args)
    torch.testing.assert_close(got, ref, atol=0, rtol=1e-10)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "method, modes", [("lu", "rr"), ("lu", "f"), ("cholesky", "f")]
)
def test_compile_vmap(method: Method, modes: str) -> None:
    """Derivatives of a mapped solution inside of compiled code."""
    a0, c, m = _system(n=3, symmetric=True)
    t = torch.tensor(0.1, **DD)

    def solve(a: Tensor, b: Tensor) -> Tensor:
        return dense_solve(a, b, method=method)

    mapped = vmap(_nest(_f(solve, False), modes), in_dims=(None, 0, 0, 0))
    ref = vmap(_nest(_f(_inv, False), modes), in_dims=(None, 0, 0, 0))
    torch.testing.assert_close(
        _compile(mapped)(t, a0, c, m), ref(t, a0, c, m), atol=0, rtol=1e-10
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_native_vmap() -> None:
    """
    With a single tangent, native code solves with the factors of the right
    system, although it chooses the memory layout of intermediate results.
    """
    a0, c, m = _system(n=3)
    t = torch.tensor(0.1, **DD)

    mapped = vmap(jacfwd(_f(dense_solve, False)), in_dims=(None, 0, 0, 0))
    ref = vmap(jacfwd(_f(_inv, False)), in_dims=(None, 0, 0, 0))
    torch.testing.assert_close(
        _compile(mapped, NATIVE_BACKEND)(t, a0, c, m),
        ref(t, a0, c, m),
        atol=0,
        rtol=1e-10,
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_backward_through_gradient() -> None:
    """A backward pass through a compiled gradient is a second derivative."""
    a0, c, m = _system(n=3)
    t = torch.tensor(0.1, **DD, requires_grad=True)
    gradient = _compile(jacrev(_f(dense_solve, False)))
    (got,) = torch.autograd.grad(gradient(t, a0[0], c[0], m[0]), t)
    ref = _nest(_f(_inv, False), "rr")(t.detach(), a0[0], c[0], m[0])
    torch.testing.assert_close(got, ref, atol=0, rtol=1e-10)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "backend, modes, order",
    [
        ("eager", "", 3),
        ("eager", "r", 2),
        ("eager", "f", 1),
        ("aot_eager", "f", 2),
    ],
)
@pytest.mark.parametrize("method", ["lu", "cholesky"])
def test_derivatives_of_compiled_code(
    method: Method, backend: str, modes: str, order: int
) -> None:
    """Backward passes through transforms, all outside of compiled code. Only
    the backend ``"eager"`` allows several of them without a transform."""
    a0, c, m = _system(n=3, symmetric=True)

    def solve(a: Tensor, b: Tensor) -> Tensor:
        return dense_solve(a, b, method=method)

    t = torch.tensor(0.1, **DD, requires_grad=True)
    compiled = torch.compile(_f(solve, False), backend=backend)
    got = _nest(compiled, modes)(t, a0[0], c[0], m[0])
    for _ in range(order):
        (got,) = torch.autograd.grad(got, t, create_graph=True)

    exact = _nest(_f(_inv, False), modes + "r" * order)
    ref = exact(t.detach(), a0[0], c[0], m[0])
    torch.testing.assert_close(got, ref, atol=0, rtol=1e-10)


@pytest.mark.parametrize("transpose", [False, True])
def test_series(transpose: bool) -> None:
    """The series for compiled code, also that of the transposed system."""
    a0, c, m = _system()
    args = (torch.tensor(0.0, **DD), a0[0], c[0], m[0])
    factor, pivots = torch.linalg.lu_factor(a0[0])

    def solve(a: Tensor, b: Tensor) -> Tensor:
        return _DenseSolve.series(2, a, b, factor, pivots, transpose)

    def solve_ref(a: Tensor, b: Tensor) -> Tensor:
        return _inv(a.mT if transpose else a, b)

    got = _nest(_f(solve, False), "rr")(*args)
    ref = _nest(_f(solve_ref, False), "rr")(*args)
    torch.testing.assert_close(got, ref, atol=0, rtol=1e-10)


def _cholesky(a: Tensor, b: Tensor) -> Tensor:
    return dense_solve(a, b, method="cholesky")


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_cholesky_gradient_is_symmetric() -> None:
    """Only symmetric perturbations of `A` count in compiled code, too."""
    a0, _, m = _system(n=3, symmetric=True)

    def total(a: Tensor) -> Tensor:
        return _cholesky(a, m[0]).sum()

    got = _compile(jacrev(total))(a0[0])
    torch.testing.assert_close(got, jacrev(total)(a0[0]), atol=0, rtol=1e-10)
    torch.testing.assert_close(got, got.mT, atol=0, rtol=1e-10)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_cholesky_all_nestings(vector: bool, order: int) -> None:
    a0, c, m = _system(symmetric=True)
    args = (a0[0], c[0], m[0])
    t = torch.tensor(0.1, **DD)
    for modes in itertools.product("rf", repeat=order):
        ref = _nest(_f(_inv, vector), modes)(t, *args)
        got = _nest(_f(_cholesky, vector), modes)(t, *args)
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("modes", ["r", "rr", "fr", "fff"])
def test_cholesky_vmap(modes: str) -> None:
    a0, c, m = _system(symmetric=True)
    t = torch.tensor(0.1, **DD)
    g = _nest(_f(_cholesky, False), modes)
    batched = vmap(g, in_dims=(None, 0, 0, 0))(t, a0, c, m)
    looped = torch.stack(
        [_nest(_f(_inv, False), modes)(t, a0[i], c[i], m[i]) for i in range(3)]
    )
    torch.testing.assert_close(batched, looped, atol=1e-12, rtol=1e-10)


def test_cholesky_gradient_is_symmetric() -> None:
    """Only symmetric perturbations of `A` count, as for `cholesky`."""
    a0, _, m = _system(symmetric=True)
    a = a0[0].clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(_cholesky(a, m[0]).sum(), a)
    (ref,) = torch.autograd.grad(_inv(a, m[0]).sum(), a)
    torch.testing.assert_close(
        grad, 0.5 * (ref + ref.mT), atol=1e-12, rtol=1e-6
    )

    s = a0[0].clone().requires_grad_(True)
    sym = lambda s: _cholesky(0.5 * (s + s.mT), m[0])  # noqa: E731
    assert torch.autograd.gradcheck(sym, (s,))
    assert torch.autograd.gradgradcheck(sym, (s,))


def test_cholesky_value() -> None:
    a0, _, m = _system(symmetric=True)
    ref = torch.cholesky_solve(m, torch.linalg.cholesky(a0))
    assert torch.equal(_cholesky(a0, m), ref)


@pytest.mark.parametrize("n", [3, 160])
@pytest.mark.parametrize("method", ["lu", "cholesky"])
@pytest.mark.parametrize("mapped", [False, True])
def test_without_check_of_errors(n: int, method: Method, mapped: bool) -> None:
    """A singular matrix only invalidates its own solution."""
    a0, _, m = _system(n=n, symmetric=True)
    a = a0.clone()
    a[1] = 0.0

    def solve(a: Tensor, b: Tensor) -> Tensor:
        return dense_solve(a, b, method=method, check_errors=False)

    with pytest.raises(RuntimeError):
        dense_solve(a, m, method=method)

    x = (vmap(solve) if mapped else solve)(a, m)
    assert not x[1].isfinite().any()
    ref = torch.linalg.solve(a0[[0]], m[[0]])
    torch.testing.assert_close(x[[0]], ref, atol=1e-12, rtol=1e-10)
    ref = torch.linalg.solve(a0[[2]], m[[2]])
    torch.testing.assert_close(x[[2]], ref, atol=1e-12, rtol=1e-10)


def test_cholesky_not_positive_definite() -> None:
    """The incomplete factor of an indefinite matrix is not used."""
    a = torch.diag(torch.tensor([1.0, -1.0, 2.0], **DD))
    b = torch.ones(3, **DD)
    with pytest.raises(RuntimeError):
        _cholesky(a, b)

    x = dense_solve(a, b, method="cholesky", check_errors=False)
    assert x.isnan().all()


def test_unknown_method() -> None:
    a0, _, m = _system()
    with pytest.raises(ValueError, match="Unknown method"):
        dense_solve(a0, m, method="qr")  # type: ignore[arg-type]


# Shapes as `torch.linalg.solve`: (shape of a, shape of b); `None` raises
SHAPES = [
    ((3, 3), (3,)),
    ((3, 3), (3, 2)),
    ((2, 3, 3), (3,)),
    ((2, 3, 3), (2, 3)),
    ((2, 3, 3), (1, 3)),
    ((2, 3, 3), (3, 2)),
    ((2, 3, 3), (2, 3, 2)),
    ((2, 3, 3), (1, 3, 2)),
    ((1, 3, 3), (2, 3)),
    ((1, 3, 3), (4, 3, 2)),
    ((2, 1, 3, 3), (4, 3, 1)),
    ((2, 3, 3), (4, 5, 2, 3, 2)),
    ((2, 1, 3, 3), (3, 3)),
]


@pytest.mark.parametrize("method", ["lu", "cholesky"])
@pytest.mark.parametrize("shapes", SHAPES)
def test_shapes_as_linalg_solve(method, shapes) -> None:
    shape_a, shape_b = shapes
    gen = torch.Generator(device="cpu").manual_seed(1)
    s = torch.randn(
        *shape_a, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)
    a = s @ s.mT + 3 * torch.eye(3, **DD)
    b = torch.randn(
        *shape_b, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)
    try:
        ref = torch.linalg.solve(a, b)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            dense_solve(a, b, method=method)
        return

    got = dense_solve(a, b, method=method)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)


def test_vmap_shared_vector() -> None:
    a0, c, m = _system()
    b = m[0, :, 0]
    got = vmap(dense_solve, in_dims=(0, None))(a0, b)
    torch.testing.assert_close(
        got, torch.linalg.solve(a0, b), atol=1e-12, rtol=1e-6
    )

    # the matrix gradient through the shared vector
    f = lambda a: dense_solve(a, b).pow(2).sum()  # noqa: E731
    ref = jacrev(lambda a: _inv(a, b.expand(3, -1)).pow(2).sum())(a0)
    torch.testing.assert_close(jacrev(f)(a0), ref, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.cdouble, torch.int64])
def test_rejects_non_real(dtype: torch.dtype) -> None:
    a = torch.eye(2, dtype=dtype, device=DEVICE)
    with pytest.raises(DtypeError, match="matrix"):
        dense_solve(a, torch.ones(2, **DD))
    with pytest.raises(DtypeError, match="right-hand side"):
        dense_solve(torch.eye(2, **DD), torch.ones(2, dtype=dtype))


@pytest.mark.parametrize("method", ["lu", "cholesky"])
def test_rhs_only_derivatives(method) -> None:
    """Derivatives with respect to the right-hand side alone."""
    a0, _, m = _system(symmetric=True)
    a, b = a0[0], m[0]
    inv = torch.linalg.inv(a)
    ones = torch.ones_like(b)

    _b = b.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(dense_solve(a, _b, method).sum(), _b)
    torch.testing.assert_close(grad, (inv.mT @ ones), atol=1e-12, rtol=1e-6)

    tangent = torch.func.jvp(lambda b: dense_solve(a, b, method), (b,), (ones,))
    torch.testing.assert_close(tangent[1], (inv @ ones), atol=1e-12, rtol=1e-6)


def test_factor_has_no_derivative() -> None:
    """The factorization only evaluates the solution: a tangent of it alone
    gives a zero tangent, the derivatives come from the matrix."""
    a0, _, m = _system(symmetric=True)
    a, b = a0[0], m[0]
    factor = torch.linalg.cholesky(a)

    def solve(chol: Tensor) -> Tensor:
        return _DenseSolve.apply(a, b, chol, None, False)

    x, x_dot = jvp(solve, (factor,), (torch.ones_like(factor),))
    torch.testing.assert_close(x, _inv(a, b))
    assert torch.equal(x_dot, torch.zeros_like(x))

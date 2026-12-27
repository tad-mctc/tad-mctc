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
Test implicit differentiation of roots, fixed points and minima.

Oracles: a fully converged Newton iteration (dense `inv`, whose derivatives
are exact in every nesting) differentiated by unrolling, and closed forms.
"""

from __future__ import annotations

import itertools
from functools import partial
from typing import Any

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc._version import __tversion__
from tad_mctc.exceptions import DtypeError
from tad_mctc.storch.implicit import (
    implicit_argmin,
    implicit_fixed_point,
    implicit_root,
)
from tad_mctc.storch.linsolve import gmres
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, nest_jac

DD = {"dtype": torch.double, "device": DEVICE}


def _randn(*shape: int, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        *shape, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)


def assert_close(x: Tensor, y: Tensor, tol: float = 1e-9) -> None:
    assert x.shape == y.shape
    torch.testing.assert_close(x, y.detach(), atol=tol, rtol=tol)


########################################################################
# A nonlinear system F(z, p) = A z + z^3 - p (A symmetric positive
# definite, so F_z = A + 3 diag(z^2) is too)

N = 4
A = _randn(N, N, seed=0)
A = A @ A.mT + N * torch.eye(N, **DD)


def residual(z: Tensor, p: Tensor) -> Tensor:
    # PyTorch cannot vectorize the forward derivative of the gradient of
    # `z @ A.mT` with `torch.autograd`.
    return (A @ z.unsqueeze(-1)).squeeze(-1) + z**3 - p


def newton(p: Tensor, steps: int = 30) -> Tensor:
    """Differentiable reference solve (unrolled Newton with `inv`)."""
    z = torch.zeros_like(p)
    for _ in range(steps):
        jac = A + torch.diag_embed(3 * z**2)
        z = z - (torch.linalg.inv(jac) @ residual(z, p).unsqueeze(-1)).squeeze(
            -1
        )
    return z


def root_solution(p: Tensor, **kwargs: Any) -> Tensor:
    return implicit_root(residual, newton(p.detach()), p, **kwargs)


def _root_sum(p: Tensor, **kwargs: Any) -> Tensor:
    return root_solution(p, **kwargs).sum()


def _newton_sum(p: Tensor) -> Tensor:
    return newton(p).sum()


P = _randn(N, seed=1)


@pytest.mark.parametrize("method", ["gmres", "cg"])
def test_root_first_order(method: str) -> None:
    f = partial(root_solution, method=method)
    assert_close(f(P), newton(P))
    assert_close(jacrev(f)(P), jacrev(newton)(P))
    assert_close(jacfwd(f)(P), jacrev(newton)(P))


@pytest.mark.parametrize("order", [2, 3])
def test_root_all_nestings(order: int) -> None:
    expected = nest_jac(_newton_sum, "r" * order)(P)
    for modes in itertools.product("rf", repeat=order):
        assert_close(nest_jac(_root_sum, "".join(modes))(P), expected)


@pytest.mark.parametrize("modes", ["r", "rr", "fr", "rf", "fff"])
def test_root_vmap(modes: str) -> None:
    p = torch.stack((P, 0.5 * P, -P))
    batched = vmap(nest_jac(_root_sum, modes))(p)
    looped = torch.stack([nest_jac(_newton_sum, modes)(pi) for pi in p])
    assert_close(batched, looped)


@pytest.mark.parametrize("strategy", ["reverse-mode", "forward-mode"])
def test_root_vectorized_autograd(strategy: str) -> None:
    """The vectorization of `torch.autograd` gives the same derivatives."""
    jac = torch.autograd.functional.jacobian(
        root_solution, P, vectorize=True, strategy=strategy
    )
    assert_close(jac, jacrev(newton)(P))

    hess = torch.autograd.functional.hessian(
        _root_sum, P, vectorize=True, outer_jacobian_strategy=strategy
    )
    assert_close(hess, nest_jac(_newton_sum, "rr")(P))


def test_root_vdims_batch() -> None:
    """Independent systems in the leading dimension of the root."""
    p = torch.stack((P, 0.5 * P, -P))

    def solve_batch(p_val: Tensor) -> Tensor:
        return implicit_root(residual, newton(p_val), p_val, vdims=1)

    assert_close(solve_batch(p), newton(p))
    assert_close(jacrev(solve_batch)(p), jacrev(newton)(p))


def test_root_static_and_container_params() -> None:
    def scaled(z: Tensor, params: tuple[Tensor, float], name: str) -> Tensor:
        assert name == "static"
        p, scale = params
        return residual(z, scale * p)

    def f(p: Tensor) -> Tensor:
        return implicit_root(scaled, newton(2.0 * p), (p, 2.0), "static")

    def ref(p: Tensor) -> Tensor:
        return newton(2.0 * p)

    assert_close(jacfwd(jacrev(f))(P), jacfwd(jacrev(ref))(P))

    # The derivative of the mapped root calls the mapped equation.
    batch = torch.stack((P, 1.1 * P))
    assert_close(jacrev(vmap(f))(batch), jacrev(vmap(ref))(batch))


def test_root_gradcheck() -> None:
    p = P.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(root_solution, (p,))
    assert torch.autograd.gradgradcheck(root_solution, (p,))
    assert torch.autograd.gradcheck(root_solution, (p,), check_forward_ad=True)


def test_root_method_options() -> None:
    f = partial(root_solution, method=partial(gmres, restart=2), maxiter=200)
    assert_close(jacrev(f)(P), jacrev(newton)(P))


def test_root_preconditioner() -> None:
    """Default `transpose_preconditioner` reuses `preconditioner` for adjoint
    solves, and an explicit distinct `transpose_preconditioner` overrides it."""
    calls = {"primal": 0, "transpose": 0}

    def jacobi(r: Tensor, z: Tensor, p: Tensor, *, key: str) -> Tensor:
        del p
        calls[key] += 1
        return r / (A.diagonal() + 3 * z**2)

    prec = partial(jacobi, key="primal")
    tprec = partial(jacobi, key="transpose")
    assert_close(
        jacrev(partial(_root_sum, preconditioner=prec))(P),
        jacrev(_newton_sum)(P),
    )
    assert calls["primal"] > 0

    calls["primal"] = calls["transpose"] = 0
    both = partial(
        _root_sum, preconditioner=prec, transpose_preconditioner=tprec
    )
    assert_close(jacfwd(jacrev(both))(P), jacfwd(jacrev(_newton_sum))(P))
    assert calls["primal"] > 0 and calls["transpose"] > 0


def test_root_scalar() -> None:
    def cube(z: Tensor, p: Tensor) -> Tensor:
        return z**3 - p

    def f(p_val: Tensor) -> Tensor:
        return implicit_root(cube, p_val.detach() ** (1 / 3), p_val)

    def f_vdims_1(p_val: Tensor) -> Tensor:
        return implicit_root(cube, p_val.detach() ** (1 / 3), p_val, vdims=1)

    def ref(p_val: Tensor) -> Tensor:
        return p_val ** (1 / 3)

    p = torch.tensor(8.0, **DD)
    assert f(p).shape == ()
    for modes in ("r", "f", "rf", "fff", "rrr"):
        assert_close(nest_jac(f, modes)(p), nest_jac(ref, modes)(p))

    # Explicit `vdims=1` on a 0-D scalar root succeeds and matches exact grad;
    # out-of-range `vdims` raises eagerly.
    assert f_vdims_1(p).shape == ()
    assert_close(f_vdims_1(p), ref(p))
    assert_close(jacrev(f_vdims_1)(p), jacrev(ref)(p))
    assert_close(jacfwd(f_vdims_1)(p), jacrev(ref)(p))

    for bad_vdims in (0, -1, 2):
        with pytest.raises(ValueError, match="vector dimensions"):
            implicit_root(cube, p.detach() ** (1 / 3), p, vdims=bad_vdims)


def test_root_singular_jacobian_is_nan() -> None:
    """Fail-closed: a singular F_z gives NaN derivatives at 1st and 2nd order."""

    def square(z: Tensor, p: Tensor) -> Tensor:
        return z**2 - p

    def fn(p_val: Tensor) -> Tensor:
        return implicit_root(square, torch.zeros(2, **DD), p_val)

    def scalar_fn(p_val: Tensor) -> Tensor:
        return fn(p_val).sum()

    p = torch.zeros(2, **DD)
    assert torch.isnan(jacrev(fn)(p)).all()
    assert torch.isnan(jacfwd(fn)(p)).all()
    for modes in ("rr", "ff", "rf", "fr"):
        assert torch.isnan(nest_jac(scalar_fn, modes)(p)).all(), modes


@pytest.mark.parametrize("modes", ["r", "f", "rr", "ff", "rf", "fr"])
def test_root_unconverged_response_is_nan_at_second_order(modes: str) -> None:
    """An unconverged response solve (`maxiter=0`) stays NaN at 2nd order."""
    assert torch.isnan(nest_jac(partial(_root_sum, maxiter=0), modes)(P)).all()


def test_root_batched_singular_does_not_poison_converged_lane() -> None:
    """With independent systems (`vdims=1`), a singular lane fails closed to
    NaN while a converged lane keeps exact 1st and 2nd derivatives."""

    def square(z: Tensor, p: Tensor) -> Tensor:
        return z**2 - p

    p = torch.tensor([[4.0], [0.0]], **DD)
    z0 = torch.tensor([[2.0], [0.0]], **DD)

    def solve_one(p_i: Tensor, z_i: Tensor) -> Tensor:
        return implicit_root(square, z_i, p_i, vdims=1).sum()

    def ref_sqrt_sum(x: Tensor) -> Tensor:
        return x.sqrt().sum()

    for modes in ("r", "f", "rr", "ff", "rf", "fr"):
        out = vmap(nest_jac(solve_one, modes))(p, z0)
        assert_close(out[0], nest_jac(ref_sqrt_sum, modes)(p[0]))
        assert torch.isnan(out[1]).all(), modes


def test_root_no_differentiable_params() -> None:
    z = implicit_root(residual, newton(P), P.detach())
    assert not z.requires_grad
    assert_close(z, newton(P))


########################################################################
# Fixed points


def test_fixed_point_all_nestings() -> None:
    def g(x: Tensor, a: Tensor) -> Tensor:
        return torch.cos(a * x)

    def unrolled(a: Tensor) -> Tensor:
        x = torch.tensor(0.7, **DD)
        for _ in range(400):
            x = torch.cos(a * x)
        return x

    def f(a: Tensor) -> Tensor:
        return implicit_fixed_point(g, unrolled(a.detach()), a)

    a = torch.tensor(1.0, **DD)
    for order in (1, 2, 3):
        expected = nest_jac(unrolled, "r" * order)(a)
        for modes in itertools.product("rf", repeat=order):
            assert_close(nest_jac(f, "".join(modes))(a), expected)


def test_fixed_point_not_contractive() -> None:
    """Only I - G_x must be invertible: G_x = -2 is not a contraction."""

    def g(x: Tensor, b: Tensor) -> Tensor:  # x = -2 x + b, x* = b / 3
        return -2.0 * x + b

    def solve_fp(b_val: Tensor) -> Tensor:
        return implicit_fixed_point(g, b_val.detach() / 3, b_val)

    b = torch.tensor([3.0, 6.0], **DD)
    assert_close(jacrev(solve_fp)(b), torch.eye(2, **DD) / 3)


########################################################################
# Minima: ridge regression, z*(lam, y) = (X^T X + lam I)^-1 X^T y

X = _randn(7, N, seed=2)
Y = _randn(7, seed=3)


def ridge_objective(z: Tensor, lam: Tensor, y: Tensor) -> Tensor:
    return 0.5 * ((X @ z - y) ** 2).sum() + 0.5 * lam * (z**2).sum()


def ridge_closed(lam: Tensor, y: Tensor) -> Tensor:
    h = X.mT @ X + lam * torch.eye(N, **DD)
    return torch.linalg.inv(h) @ (X.mT @ y)


@pytest.mark.parametrize("method", ["cg", "gmres"])
def test_argmin_all_nestings(method: str) -> None:
    lam = torch.tensor(0.3, **DD)

    def f(lam: Tensor) -> Tensor:
        z = implicit_argmin(
            ridge_objective,
            ridge_closed(lam, Y).detach(),
            lam,
            Y,
            method=method,
        )
        return z.sum()

    def ref(lam: Tensor) -> Tensor:
        return ridge_closed(lam, Y).sum()

    for order in (1, 2, 3):
        expected = nest_jac(ref, "r" * order)(lam)
        for modes in itertools.product("rf", repeat=order):
            assert_close(nest_jac(f, "".join(modes))(lam), expected)


def test_argmin_data_gradient() -> None:
    lam = torch.tensor(0.3, **DD)

    def f(y: Tensor) -> Tensor:
        return implicit_argmin(
            ridge_objective, ridge_closed(lam, y).detach(), lam, y
        )

    assert_close(jacrev(f)(Y), jacrev(partial(ridge_closed, lam))(Y))


def test_argmin_vmap() -> None:
    lam = torch.tensor([0.1, 0.3, 1.0], **DD)

    def f(lam_i: Tensor) -> Tensor:
        return implicit_argmin(
            ridge_objective, ridge_closed(lam_i, Y).detach(), lam_i, Y
        ).sum()

    def ref_sum(lam_i: Tensor) -> Tensor:
        return ridge_closed(lam_i, Y).sum()

    batched = vmap(jacfwd(jacrev(f)))(lam)
    looped = torch.stack([jacfwd(jacrev(ref_sum))(li) for li in lam])
    assert_close(batched, looped)


########################################################################
# torch.compile: first derivatives only (see `implicit_solve`)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_jacrev_backward_and_forward_reject() -> None:
    """Compiled `jacrev` (>=2.11) and backward match eager; compiled `jacfwd`
    fails closed."""
    # solved outside, so that only `implicit_root` is compiled
    root = newton(P)

    def root_of_p(p: Tensor) -> Tensor:
        return implicit_root(residual, root, p, maxiter=N)

    def root_sum(p: Tensor) -> Tensor:
        return root_of_p(p).sum()

    compiled_rev = torch.compile(
        jacrev(root_of_p), fullgraph=True, backend="aot_eager"
    )
    if __tversion__ < (2, 11, 0):
        with pytest.raises(Exception):
            compiled_rev(P)
    else:
        assert_close(compiled_rev(P), jacrev(newton)(P))

    p = P.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(
        torch.compile(root_sum, backend="aot_eager")(p), p
    )
    assert_close(grad, jacrev(_newton_sum)(P))

    pattern = (
        "Forward-mode derivatives.*'implicit_root'"
        if __tversion__ >= "2.10.0"
        else "Forward-mode derivatives|NotImplementedError"
    )
    with pytest.raises(Exception, match=pattern):
        compile_fullgraph(jacfwd(root_sum), backend="aot_eager")(P)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_no_grad_variadic_params() -> None:
    """No-grad `torch.compile` works for 0 and 2 residual parameters."""

    def res0(z: Tensor) -> Tensor:
        return residual(z, P)

    def res2(z: Tensor, p_: Tensor, q_: Tensor) -> Tensor:
        return residual(z, p_ + 0.0 * q_)

    # solved outside, so that only `implicit_root` is compiled
    root = newton(P)

    def solve0() -> Tensor:
        return implicit_root(res0, root)

    def solve2(p: Tensor, q: Tensor) -> Tensor:
        return implicit_root(res2, root, p, q)

    with torch.no_grad():
        assert_close(compile_fullgraph(solve0, backend="aot_eager")(), root)
        assert_close(compile_fullgraph(solve2, backend="aot_eager")(P, P), root)


def test_root_vmap_unbatched_root() -> None:
    """A root shared by all `vmap` lanes (only an unrelated input varies)."""

    def shifted(z: Tensor, p: Tensor, q: Tensor) -> Tensor:
        return residual(z, p) + 0.0 * q

    z0 = newton(P)

    def scaled_root(q_i: Tensor) -> Tensor:
        return implicit_root(shifted, z0, P, q_i) * q_i

    q = torch.tensor([1.0, 2.0, 3.0], **DD)
    assert_close(vmap(scaled_root)(q), q.unsqueeze(-1) * z0)


def test_root_forward_without_parameter_tangent() -> None:
    z0 = newton(P)

    def scaled(t_val: Tensor) -> Tensor:
        return implicit_root(residual, z0, P) * t_val

    assert_close(jacfwd(scaled)(torch.tensor(2.0, **DD)), z0)


def test_root_vmap_preconditioner() -> None:
    """
    The preconditioner sees one system at a time, also when the derivative
    is taken outside of `vmap` (the batched problem solves the response).
    """

    def jacobi(r: Tensor, z: Tensor, p: Tensor) -> Tensor:
        assert r.ndim == 1 and z.ndim == 1 and p.ndim == 1
        return r / (A.diagonal() + 3 * z**2)

    def solve(p: Tensor) -> Tensor:
        return implicit_root(
            residual, newton(p.detach()), p, preconditioner=jacobi
        )

    def mapped_sum(p_all: Tensor) -> Tensor:
        return vmap(solve)(p_all).sum(-1)

    def ref_sum(p_all: Tensor) -> Tensor:
        return newton(p_all).sum(-1)

    p = torch.stack((P, 0.5 * P, -P))
    for outer in (jacrev, jacfwd):
        assert_close(outer(mapped_sum)(p), jacrev(ref_sum)(p))

    leaf = p.clone().requires_grad_(True)
    vmap(solve)(leaf).sum().backward()
    assert leaf.grad is not None
    assert_close(leaf.grad, jacrev(_newton_sum)(p))


def test_package_namespace_and_validation() -> None:
    """Namespace wiring and dtype validation on root, params, and residual."""
    import tad_mctc.storch as storch
    import tad_mctc.storch.implicit.root as root

    assert storch.implicit.implicit_root is root.implicit_root
    assert storch.implicit_fixed_point is root.implicit_fixed_point
    assert not hasattr(storch, "krylov")

    for dtype in (torch.cdouble, torch.int64):
        with pytest.raises(DtypeError, match="root"):
            implicit_root(residual, torch.zeros(N, dtype=dtype), P)

    with pytest.raises(DtypeError, match="Parameter 0"):
        implicit_root(residual, newton(P), P.to(torch.cdouble))

    for bad_vdims in (0, -1, 2):
        with pytest.raises(ValueError, match="vector dimensions"):
            implicit_root(residual, newton(P), P, vdims=bad_vdims)

    def single(z: Tensor, p: Tensor) -> Tensor:
        return residual(z, p).float()

    p = P.clone().requires_grad_(True)
    with pytest.raises(DtypeError, match="residual"):
        implicit_root(single, newton(P), p).sum().backward()

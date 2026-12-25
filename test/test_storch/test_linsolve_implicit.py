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
Test the implicit derivatives of the iterative linear solve.

The derivatives are compared with dense direct solves differentiated by
autograd. The dense oracles are `cholesky_solve` (SPD) and `lu_solve`
(general), because the forward-mode rule of `torch.linalg.solve` is not
differentiable: derivatives taken over it (`jacrev(jacfwd(f))`,
`jacfwd(jacfwd(f))`) are wrong (PyTorch 2.7 to 2.14).

SPD matrices are parametrized as ``A = S S^T + n I``, so that a perturbation
of the parameters never leaves the domain of CG.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property, partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck
from torch.func import jacfwd, jacrev, jvp, vmap

from tad_mctc._version import __tversion__
from tad_mctc.exceptions import DtypeError
from tad_mctc.storch.linsolve import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    LinearSolveResult,
    cg,
    gmres,
    implicit_solve,
    mask_converged,
)
from tad_mctc.storch.linsolve import implicit as implicit_module
from tad_mctc.storch.linsolve.implicit import attach_implicit
from tad_mctc.tools.testing import requires_compile
from tad_mctc.tree import Node, child
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import (
    TRACE_BACKEND,
    assert_compiled_matches_eager,
    compile_fullgraph,
    nest_jac,
)

METHODS = ["cg", "gmres"]


def matvec(x: Tensor, a: Tensor) -> Tensor:
    return torch.einsum("...ij,...j->...i", a, x)


def jacobi(r: Tensor, a: Tensor) -> Tensor:
    return r / a.diagonal(dim1=-2, dim2=-1)


def _randn(*shape: int, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        *shape, generator=gen, dtype=torch.double, device="cpu"
    ).to(DEVICE)


def build(method: str, s: Tensor) -> Tensor:
    """Operator from free parameters: SPD for CG, general otherwise."""
    n = s.shape[-1]
    eye = torch.eye(n, dtype=s.dtype, device=s.device)
    if method == "cg":
        return s @ s.mT + n * eye
    return s + 2 * n**0.5 * eye


def oracle(method: str, a: Tensor, b: Tensor) -> Tensor:
    """Dense solve whose autograd derivatives are correct to any order."""
    if method == "cg":
        chol = torch.linalg.cholesky(a)
        return torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)
    lu, pivots = torch.linalg.lu_factor(a)
    return torch.linalg.lu_solve(lu, pivots, b.unsqueeze(-1)).squeeze(-1)


def implicit(method: str, a: Tensor, b: Tensor, **kwargs: Any) -> Tensor:
    return implicit_solve(matvec, b, a, method=method, **kwargs).solution  # type: ignore[arg-type]


def data(n: int = 4, seed: int = 0) -> tuple[Tensor, Tensor]:
    return _randn(n, n, seed=seed), _randn(n, seed=seed + 1)


def assert_close(x: Any, y: Any, tol: float = 1e-10) -> None:
    if isinstance(x, tuple):
        for xi, yi in zip(x, y):
            assert_close(xi, yi, tol)
        return
    assert x.shape == y.shape
    torch.testing.assert_close(x, y, atol=tol, rtol=tol)


def _solve_vec(
    solver: Callable[..., Tensor], method: str, s: Tensor, b: Tensor
) -> Tensor:
    return solver(method, build(method, s), b)


def _sq_loss(
    solver: Callable[..., Tensor], method: str, s: Tensor, b: Tensor
) -> Tensor:
    return (_solve_vec(solver, method, s, b) ** 2).sum()


def _cube_loss(
    solver: Callable[..., Tensor], method: str, s: Tensor, b: Tensor
) -> Tensor:
    return (_solve_vec(solver, method, s, b) ** 3).sum()


########################################################################
# Derivatives against dense oracles


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("transform", [jacrev, jacfwd])
def test_first_order(method: str, transform: Callable[..., Any]) -> None:
    s, b = data()
    imp = partial(_solve_vec, implicit, method)
    ref = partial(_solve_vec, oracle, method)
    assert_close(
        transform(imp, argnums=(0, 1))(s, b),
        transform(ref, argnums=(0, 1))(s, b),
    )


@pytest.mark.parametrize("method", METHODS)
def test_first_order_matrix(method: str) -> None:
    """Gradient w.r.t. the matrix itself is ``-lambda x^T`` (unsymmetrized)."""
    s, b = data()
    a = build(method, s)

    def solve_lu(mat: Tensor) -> Tensor:
        return torch.linalg.lu_solve(*torch.linalg.lu_factor(mat), b[:, None])

    assert_close(
        jacrev(partial(implicit, method, b=b))(a),
        jacrev(solve_lu)(a).squeeze(1),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("modes", ["rr", "fr", "rf", "ff"])
def test_second_order(method: str, modes: str) -> None:
    s, b = data()
    assert_close(
        nest_jac(partial(_sq_loss, implicit, method, b=b), modes)(s),
        nest_jac(partial(_sq_loss, oracle, method, b=b), modes)(s),
    )


@pytest.mark.parametrize("method", METHODS)
def test_second_order_mixed(method: str) -> None:
    """Mixed matrix/rhs second derivatives."""
    s, b = data()
    imp = partial(_cube_loss, implicit, method)
    ref = partial(_cube_loss, oracle, method)
    for t in (jacrev, jacfwd):
        assert_close(
            t(jacrev(imp, argnums=0), argnums=1)(s, b),
            t(jacrev(ref, argnums=0), argnums=1)(s, b),
        )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("modes", ["rrr", "frr", "rfr", "fff"])
def test_third_order(method: str, modes: str) -> None:
    s, b = data(3)
    assert_close(
        nest_jac(partial(_sq_loss, implicit, method, b=b), modes)(s),
        nest_jac(partial(_sq_loss, oracle, method, b=b), modes)(s),
        tol=1e-9,
    )


@pytest.mark.parametrize("method", METHODS)
def test_gradcheck(method: str) -> None:
    s, b = data(3)
    s.requires_grad_(True)
    b.requires_grad_(True)

    def f(s: Tensor, b: Tensor) -> Tensor:
        return implicit(method, build(method, s), b)

    assert gradcheck(f, (s, b))
    assert gradgradcheck(f, (s, b))
    assert gradcheck(f, (s, b), check_forward_ad=True, check_backward_ad=False)


@pytest.mark.parametrize("method", METHODS)
def test_autograd_double_backward(method: str) -> None:
    """Plain autograd with `create_graph=True`."""
    s, b = data()

    grads = []
    for solver in (implicit, oracle):
        _s = s.clone().requires_grad_(True)
        _b = b.clone().requires_grad_(True)
        x = solver(method, build(method, _s), _b)
        (g,) = torch.autograd.grad((x**2).sum(), _s, create_graph=True)
        (gg,) = torch.autograd.grad(g.sum(), _b)
        grads.append((g.detach(), gg))

    assert_close(grads[0], grads[1])


@pytest.mark.parametrize("method", METHODS)
def test_vdims(method: str) -> None:
    """Derivatives of a matrix-valued unknown."""
    s, b = data(6)
    b = b.reshape(2, 3)

    def op(x: Tensor, a: Tensor) -> Tensor:
        return matvec(x.flatten(-2), a).unflatten(-1, (2, 3))

    def f(s: Tensor) -> Tensor:
        a = build(method, s)
        return implicit_solve(op, b, a, method=method, vdims=2).solution  # type: ignore[arg-type]

    def ref(s: Tensor) -> Tensor:
        a = build(method, s)
        return oracle(method, a, b.flatten()).unflatten(-1, (2, 3))

    assert_close(jacrev(f)(s), jacrev(ref)(s))
    assert_close(jacfwd(f)(s), jacrev(ref)(s))


def test_matrix_free_parameters() -> None:
    """
    A matrix-free operator ``A(p) x = p * x + K x`` with a parameter vector
    and a fixed matrix passed as a parameter without derivatives.
    """
    k, b = data(5)
    k = k @ k.mT
    p = 1.0 + _randn(5, seed=7).abs()

    def op(x: Tensor, p: Tensor, k: Tensor) -> Tensor:
        return p * x + k @ x

    def f(p: Tensor, b: Tensor) -> Tensor:
        return implicit_solve(op, b, p, k).solution

    def ref(p: Tensor, b: Tensor) -> Tensor:
        return oracle("cg", torch.diag(p) + k, b)

    for t in (jacrev, jacfwd):
        assert_close(t(f, argnums=(0, 1))(p, b), t(ref, argnums=(0, 1))(p, b))
    assert_close(jacfwd(jacrev(f))(p, b), jacfwd(jacrev(ref))(p, b))


def test_static_parameters() -> None:
    """Non-tensor and integer parameters are passed through untouched."""
    s, b = data(4)
    mask = torch.tensor([1, 1, 0, 1], device=DEVICE)

    def op(x: Tensor, a: Tensor, scale: float, mask: Tensor) -> Tensor:
        return scale * matvec(x, a) + (1 - mask) * x

    def f(s: Tensor) -> Tensor:
        a = build("cg", s) * mask.unsqueeze(-1) * mask.unsqueeze(-2)
        return implicit_solve(op, b, a, 2.0, mask).solution

    def ref(s: Tensor) -> Tensor:
        a = build("cg", s) * mask.unsqueeze(-1) * mask.unsqueeze(-2)
        dense = 2.0 * a + torch.diag(1.0 - mask.double())
        return oracle("cg", dense, b)

    assert_close(f(s), ref(s))
    assert_close(jacrev(f)(s), jacrev(ref)(s))
    assert_close(jacfwd(f)(s), jacfwd(ref)(s))


def test_container_parameters() -> None:
    """
    Tensors inside of containers receive the same derivatives. The operator
    and a custom method get the containers themselves, which are restored only
    once for a solve and can thus cache their values.
    """
    s, b = data(4)
    n_built = 0

    class System(Node):
        s: Tensor = child()

        @cached_property
        def matrix(self) -> Tensor:
            nonlocal n_built
            n_built += 1
            return build("cg", self.s)

    def op(x: Tensor, params: dict[str, Any], system: System) -> Tensor:
        return params["scale"] * matvec(x, system.matrix)

    def method(
        op: Callable[..., Tensor],
        rhs: Tensor,
        params: dict[str, Any],
        system: System,
        **kwargs: Any,
    ) -> LinearSolveResult:
        assert params["constant"].is_complex()
        return cg(op, rhs, params, system, **kwargs)

    def f(s: Tensor) -> Tensor:
        params = {"scale": 2.0, "constant": torch.tensor(1j)}
        return implicit_solve(
            op, b, params, System(s=s), method=method, symmetric=True
        ).solution

    def ref(s: Tensor) -> Tensor:
        return oracle("cg", 2.0 * build("cg", s), b)

    assert_close(f(s), ref(s))
    assert n_built == 1

    # The derivative of the mapped solve calls the mapped operator.
    batch = torch.stack((s, 1.1 * s))
    assert_close(jacrev(vmap(f))(batch), jacrev(vmap(ref))(batch))
    assert_close(vmap(jacfwd(f))(batch), vmap(jacfwd(ref))(batch))


def test_rmatvec_and_custom_or_unknown_method() -> None:
    """Explicit `rmatvec`, custom callable method, and unknown method error."""
    s, b = data()

    def rop(v: Tensor, a: Tensor) -> Tensor:
        return matvec(v, a.mT)

    def f_rmatvec(
        s_val: Tensor, rmatvec: Callable[..., Tensor] | None
    ) -> Tensor:
        return implicit_solve(
            matvec, b, build("gmres", s_val), method="gmres", rmatvec=rmatvec
        ).solution

    assert_close(
        jacrev(partial(f_rmatvec, rmatvec=rop))(s),
        jacrev(partial(f_rmatvec, rmatvec=None))(s),
    )

    def f_custom(s_val: Tensor) -> Tensor:
        return implicit_solve(
            matvec, b, build("cg", s_val), method=gmres
        ).solution

    assert_close(
        jacrev(f_custom)(s), jacrev(partial(_solve_vec, oracle, "cg", b=b))(s)
    )
    with pytest.raises(ValueError, match="Unknown method"):
        implicit_solve(matvec, b, s, method="gmresx")  # type: ignore[arg-type]


########################################################################
# Independence of the numerical solve


@pytest.mark.parametrize("method", METHODS)
def test_independent_of_solver_settings(method: str) -> None:
    """Derivatives do not depend on preconditioner, initial guess, or maxiter."""
    s, b = data(6)

    def f(s_val: Tensor, **kwargs: Any) -> Tensor:
        return (implicit(method, build(method, s_val), b, **kwargs) ** 2).sum()

    x_ref = oracle(method, build(method, s), b)
    settings: list[dict[str, Any]] = [
        {"preconditioner": jacobi},
        {"x0": x_ref + 1e-6},
        {"rtol": 1e-14, "maxiter": 100},
    ]
    ref = jacrev(jacrev(f))(s)
    for kwargs in settings:
        fn = partial(f, **kwargs)
        assert_close(jacrev(jacrev(fn))(s), ref)
        assert_close(jacfwd(jacrev(fn))(s), ref)


def test_independent_of_method() -> None:
    """CG and GMRES give the same derivatives for an SPD operator."""
    s, b = data(5)

    def f(s_val: Tensor, method: str) -> Tensor:
        return (implicit(method, build("cg", s_val), b) ** 2).sum()

    assert_close(
        jacrev(jacrev(partial(f, method="cg")))(s),
        jacrev(jacrev(partial(f, method="gmres")))(s),
    )


def test_unrolled_differs() -> None:
    """Loosely converged unrolled CG differs from the exact implicit derivative."""
    s, b = data(12)

    def unrolled(s_val: Tensor) -> Tensor:
        return cg(
            matvec, b, build("cg", s_val), rtol=1e-3, atol=0
        ).solution.sum()

    def implicit_loose(s_val: Tensor) -> Tensor:
        return implicit("cg", build("cg", s_val), b, rtol=1e-3, atol=0).sum()

    def ref_fn(s_val: Tensor) -> Tensor:
        return oracle("cg", build("cg", s_val), b).sum()

    ref = jacrev(ref_fn)(s)
    assert (jacrev(implicit_loose)(s) - ref).abs().max() < (
        jacrev(unrolled)(s) - ref
    ).abs().max()


########################################################################
# Failures and transforms


@pytest.mark.parametrize("method", METHODS)
def test_vmap(method: str) -> None:
    """`vmap` over systems that need different numbers of iterations."""
    s = _randn(3, 5, 5, seed=3)
    s[1] = s[1] * 1e-3  # almost a multiple of the identity
    b = _randn(3, 5, seed=4)
    imp = partial(_sq_loss, implicit, method)
    ref = partial(_sq_loss, oracle, method)

    def loop(transform: Callable[..., Any]) -> Any:
        out = [transform(ref)(s[i], b[i]) for i in range(3)]
        if isinstance(out[0], tuple):
            return tuple(torch.stack(o) for o in zip(*out))
        return torch.stack(out)

    for t in (jacrev, jacfwd):
        assert_close(
            vmap(t(imp, argnums=(0, 1)))(s, b),
            loop(partial(t, argnums=(0, 1))),
        )
    assert_close(
        vmap(jacfwd(jacrev(imp)))(s, b), loop(partial(nest_jac, modes="rf"))
    )


def test_failed_derivative_is_nan() -> None:
    """
    A derivative solve that fails yields NaN instead of a finite partial
    iterate, also for a single lane under `vmap`; other lanes are intact.
    """
    a = torch.eye(3, dtype=torch.double, device=DEVICE).repeat(2, 1, 1)
    a[1, 2, 2] = -1.0  # indefinite: CG breaks down
    b = torch.ones(2, 3, dtype=torch.double, device=DEVICE)

    def f(a: Tensor, b: Tensor) -> Tensor:
        return implicit_solve(matvec, b, a).solution.sum()

    grad = vmap(jacrev(f, argnums=(0, 1)))(a, b)
    for g in grad:
        assert torch.isfinite(g[0]).all()
        assert torch.isnan(g[1]).all()

    def jvp_b(a_i: Tensor, b_i: Tensor) -> Tensor:
        return jvp(partial(f, a_i), (b_i,), (b_i,))[1]

    tangent = vmap(jvp_b)(a, b)
    assert torch.isfinite(tangent[0])
    assert torch.isnan(tangent[1])

    # eager
    _b = b.clone().requires_grad_(True)
    result = implicit_solve(matvec, _b, a)
    assert result.status.tolist()[0] == STATUS_CONVERGED
    assert result.status.tolist()[1] != STATUS_CONVERGED
    result.solution.sum().backward()
    assert _b.grad is not None
    assert torch.isfinite(_b.grad[0]).all()
    assert torch.isnan(_b.grad[1]).all()


def test_result() -> None:
    s, b = data()
    a = build("cg", s).requires_grad_(True)
    res = implicit_solve(matvec, b, a)
    assert isinstance(res, LinearSolveResult) and res.converged.item()
    assert res.solution.requires_grad and not res.residual.requires_grad
    assert not implicit_solve(matvec, b, a.detach()).solution.requires_grad


@pytest.mark.parametrize("method", METHODS)
def test_float32(method: str) -> None:
    s, b = data(5)
    s, b = s.float(), b.float()
    imp = partial(_sq_loss, implicit, method, b=b)
    ref = partial(_sq_loss, oracle, method, b=b)
    assert_close(jacrev(imp)(s), jacrev(ref)(s), tol=1e-4)
    assert_close(jacfwd(imp)(s), jacrev(ref)(s), tol=1e-4)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("method", METHODS)
def test_compile(method: str) -> None:
    """
    Compiled forward and reverse mode. A 2x2 system converges in two
    iterations, which keeps the unrolled loop, and with it the compile time,
    small.
    """
    s, b = data(2)

    def f(s: Tensor) -> tuple[Tensor, Tensor]:
        result = implicit_solve(
            matvec, b, build(method, s), method=method, maxiter=2  # type: ignore[arg-type]
        )
        return (result.solution**2).sum(), result.status

    def loss_only(s: Tensor) -> Tensor:
        return f(s)[0]

    grad = jacrev(loss_only)
    if __tversion__ >= (2, 11, 0):
        assert_close(compile_fullgraph(grad, backend=TRACE_BACKEND)(s), grad(s))

    _s = s.clone().requires_grad_(True)
    loss, status = compile_fullgraph(f)(_s)
    assert_close(loss.detach(), loss_only(s))
    assert status.item() == STATUS_CONVERGED
    loss.backward()
    assert _s.grad is not None
    assert_close(_s.grad, grad(s))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_forward_mode_raises() -> None:
    """Dynamo would ignore the `jvp` rule and return wrong tangents."""
    s, b = data(4)

    def f(s: Tensor) -> Tensor:
        a = build("cg", s)
        return (implicit_solve(matvec, b, a, maxiter=8).solution ** 2).sum()

    pattern = (
        "Forward-mode derivatives.*'implicit_solve'"
        if __tversion__ >= "2.10.0"
        else "Forward-mode derivatives|NotImplementedError"
    )
    with pytest.raises(Exception, match=pattern):
        compile_fullgraph(jacfwd(f))(s)

    # Arbitrary custom `compile_name` on a spec is reported without a registry.
    from dataclasses import replace

    from tad_mctc.storch.linsolve.implicit import (
        SolveOptions,
        attach_implicit,
        build_linear_system,
    )

    custom_spec = replace(
        build_linear_system(
            matvec, method="cg", options=SolveOptions(1e-10, 1e-12, 8)
        ),
        compile_name="custom_implicit_op",
    )

    def f_custom_name(rhs_val: Tensor) -> Tensor:
        sol = rhs_val.detach().clone()
        return attach_implicit(sol, custom_spec, (build("cg", s),), rhs=rhs_val)

    custom_pattern = (
        "Forward-mode derivatives.*'custom_implicit_op'"
        if __tversion__ >= "2.10.0"
        else "Forward-mode derivatives|NotImplementedError"
    )
    with pytest.raises(Exception, match=custom_pattern):
        compile_fullgraph(jacfwd(f_custom_name))(b)


def test_rhs_only_tangent() -> None:
    """Forward mode with a tangent of the right-hand side alone."""
    s, b = data(4)
    a = build("cg", s)
    v = torch.ones_like(b)

    def solve_b(rhs: Tensor) -> Tensor:
        return implicit_solve(matvec, rhs, a).solution

    assert_close(jvp(solve_b, (b,), (v,))[1], torch.linalg.solve(a, v))

    def scaled(x: Tensor, k: Tensor) -> Tensor:
        return 2.0**k * x

    k = torch.tensor(1)

    def solve_scaled(rhs: Tensor) -> Tensor:
        return implicit_solve(scaled, rhs, k).solution

    assert_close(jvp(solve_scaled, (b,), (v,))[1], v / 2)


def test_vmap_unused_param() -> None:
    """A `vmap`-ped parameter that the operator ignores: unbatched solution."""
    s, b = data(4)
    a = build("cg", s)
    q = torch.arange(3.0, dtype=b.dtype)

    def ignore_q(x: Tensor, mat: Tensor, unused: Tensor) -> Tensor:
        del unused
        return matvec(x, mat)

    def f(q_val: Tensor) -> Tensor:
        return implicit_solve(ignore_q, b, a, q_val).solution

    def mapped_sum(q_all: Tensor) -> Tensor:
        return vmap(f)(q_all).sum()

    ref = torch.linalg.solve(a, b)
    assert_close(vmap(f)(q), ref.expand(3, -1))
    assert_close(jacrev(mapped_sum)(q), torch.zeros_like(q))


def test_rejects_non_real_and_complex_operator() -> None:
    """Reject non-real rhs/x0 and complex operator parameters/outputs."""
    a_d = torch.eye(2, dtype=torch.double)
    a_c = torch.eye(2, dtype=torch.cdouble)
    b = torch.ones(2, dtype=torch.double)

    for dtype in (torch.cdouble, torch.int64):
        with pytest.raises(DtypeError, match="right-hand side"):
            implicit_solve(matvec, torch.ones(2, dtype=dtype), a_d)
        with pytest.raises(DtypeError, match="initial guess"):
            implicit_solve(matvec, b, a_d, x0=torch.ones(2, dtype=dtype))

    def complex_matvec(x: Tensor, mat: Tensor) -> Tensor:
        return mat @ x

    def complex_out(x: Tensor) -> Tensor:
        return a_c @ x.to(a_c.dtype)

    with pytest.raises(DtypeError, match="Parameter 0"):
        implicit_solve(complex_matvec, b, a_c)
    with pytest.raises(DtypeError, match="requires gradients"):
        implicit_solve(complex_matvec, b, [a_c.clone().requires_grad_()])
    with pytest.raises(DtypeError, match="operator output"):
        implicit_solve(complex_out, b)


########################################################################
# Linearization


def test_linearize() -> None:
    """
    A cached linearization replaces the operator in the iterations of all
    solves with that operator, but never in the derivatives.
    """
    s, b = data(5)
    calls = {"matvec": 0, "linearize": 0, "operator": 0}

    def counting_matvec(x: Tensor, a: Tensor) -> Tensor:
        calls["matvec"] += 1
        return matvec(x, a.mT)

    def rop(v: Tensor, a: Tensor) -> Tensor:
        return matvec(v, a)

    def linearize(a: Tensor) -> Callable[[Tensor], Tensor]:
        calls["linearize"] += 1
        at = a.mT.clone()

        def operator(x: Tensor) -> Tensor:
            calls["operator"] += 1
            return matvec(x, at)

        return operator

    def f(s: Tensor, **kwargs: Any) -> Tensor:
        a = build("gmres", s)
        x = implicit_solve(
            counting_matvec, b, a, method="gmres", rmatvec=rop, **kwargs
        ).solution
        return (x**2).sum()

    # Cached numerical products replace the original operator in the
    # primal solve. Derivative products must still use the original.
    f(s, linearize=linearize)
    assert calls["linearize"] == 1
    assert calls["operator"] > 0
    assert calls["matvec"] == 0

    ref = jacfwd(jacrev(f))(s)
    calls.update(matvec=0, linearize=0, operator=0)

    hess = jacfwd(jacrev(partial(f, linearize=linearize)))(s)
    assert_close(hess, ref)
    assert calls["linearize"] > 0
    assert calls["operator"] > 0
    assert calls["matvec"] > 0

    def sym_lin(mat: Tensor) -> Callable[[Tensor], Tensor]:
        return partial(matvec, a=mat)

    out = implicit_solve(matvec, b, build("cg", s), linearize=sym_lin)
    assert_close(out.solution, oracle("cg", build("cg", s), b))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.skipif(
    __tversion__ < (2, 11, 0), reason="Dynamo rejects `jacrev` before 2.11"
)
def test_compile_direct_inputs() -> None:
    """
    The matrix and the right-hand side as direct inputs of the compiled
    function: without a view in between, `jacrev` inside compiled code
    returns zero gradients for them (PyTorch 2.7 to 2.14).
    """
    s, b = data(2)
    a = build("cg", s)

    def f(a: Tensor, b: Tensor) -> Tensor:
        x = implicit_solve(matvec, b, a, maxiter=2).solution
        return (x**2).sum()

    grad = jacrev(f, argnums=(0, 1))
    compiled = compile_fullgraph(grad, backend="aot_eager")(a, b)
    ref = grad(a, b)
    assert ref[0].abs().max() > 1e-3
    assert_close(compiled, ref)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_hessian_raises() -> None:
    """Only first derivatives are supported under `torch.compile`."""
    s, b = data(2)

    def f(s: Tensor) -> Tensor:
        x = implicit_solve(matvec, b, build("cg", s), maxiter=2).solution
        return (x**2).sum()

    hessian = compile_fullgraph(jacrev(jacrev(f)), backend=TRACE_BACKEND)
    with pytest.raises(Exception, match="Nested derivatives|NotImplemented"):
        hessian(s)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("n_params", [0, 2])
def test_compile_variadic_params(n_params: int) -> None:
    """Compiled forward, backward, and jacrev work for arbitrary arities, also
    if a container holds the same tensor several times."""
    s, b = data(2)
    a = build("cg", s)
    shifts = tuple(
        torch.tensor(0.1 * (i + 1), dtype=torch.double, device=DEVICE)
        for i in range(max(n_params - 1, 0))
    )
    orders = [torch.arange(2, device=DEVICE)] * n_params

    def op(x: Tensor, orders: list[Tensor], *ps: Tensor) -> Tensor:
        for order in orders:
            x = x[order]

        if not ps:
            return 2.0 * x

        mat, *extra = ps
        return matvec(x, mat) + sum(extra) * x

    def fn(rhs: Tensor, *ps: Tensor) -> Tensor:
        res = implicit_solve(op, rhs, orders, *ps, symmetric=True, maxiter=2)
        return (res.solution**2).sum()

    args = (b,) if n_params == 0 else (b, a, *shifts)
    assert_compiled_matches_eager(fn, *args, backend="aot_eager")


@pytest.mark.parametrize("transform_kind", ["jacrev", "jacfwd", "hessian"])
def test_derivative_rtol_overrides_primal(transform_kind: str) -> None:
    """`derivative_rtol` overrides only derivative solves, not the primal."""
    s, b = data(6)
    a = build("cg", s)
    seen_rtols: list[float] = []

    def spy_cg(
        op: Callable[..., Tensor], rhs: Tensor, *params: Any, **options: Any
    ) -> LinearSolveResult:
        seen_rtols.append(float(options["rtol"]))
        return cg(op, rhs, *params, **options)

    def f_loss(mat: Tensor) -> Tensor:
        res = implicit_solve(
            matvec,
            b,
            mat,
            method=spy_cg,
            symmetric=True,
            rtol=1e-13,
            derivative_rtol=1e-9,
        )
        return (res.solution**2).sum()

    modes = {"jacrev": "r", "jacfwd": "f", "hessian": "rr"}[transform_kind]
    nest_jac(f_loss, modes)(a)
    assert seen_rtols[0] == 1e-13 and len(seen_rtols) > 1
    assert all(r == 1e-9 for r in seen_rtols[1:])


def test_derivative_maxiter_overrides_primal() -> None:
    """`derivative_maxiter=0` fails derivative solves while primal converges."""
    s, b = data(6)
    a = build("cg", s)

    def f_bad_deriv(rhs: Tensor) -> Tensor:
        res = implicit_solve(
            matvec, b + rhs, a, rtol=1e-12, derivative_maxiter=0
        )
        assert res.converged.item()
        return res.solution.sum()

    assert torch.isnan(jacrev(f_bad_deriv)(torch.zeros_like(b))).all()


@pytest.mark.parametrize(
    "transform", [jacrev, jacfwd], ids=["jacrev", "jacfwd"]
)
def test_nonfinite_failed_iterate_sanitized_for_shared_params(
    transform: Callable[..., Any],
) -> None:
    """A failed lane's NaN iterate cannot poison a valid lane's shared grad."""
    base = build("cg", _randn(4, 4, seed=11))
    b = _randn(2, 4, seed=12)
    scale = torch.tensor(1.5, dtype=torch.double, device=DEVICE)

    def cg_nan_on_fail(
        op: Callable[..., Tensor], rhs: Tensor, *params: Any, **options: Any
    ) -> LinearSolveResult:
        res = cg(op, rhs, *params, **options)
        bad = torch.where(
            (res.status == STATUS_CONVERGED).unsqueeze(-1),
            res.solution,
            torch.nan,
        )
        return res._replace(solution=bad)

    def solve_batch(s_val: Tensor) -> LinearSolveResult:
        a_batch = torch.stack((s_val * base, -s_val * base))
        return implicit_solve(
            matvec, b, a_batch, method=cg_nan_on_fail, symmetric=True
        )

    primal = solve_batch(scale)
    assert primal.status.tolist() == [STATUS_CONVERGED, STATUS_BREAKDOWN]
    assert torch.isfinite(primal.solution).all()

    def batch_system(s_val: Tensor) -> tuple[Tensor, Tensor]:
        res = solve_batch(s_val)
        ok = res.status == STATUS_CONVERGED
        return (
            mask_converged(res.solution, ok.unsqueeze(-1)),
            mask_converged((res.solution**2).sum(dim=-1), ok),
        )

    def ref_good(s_val: Tensor) -> tuple[Tensor, Tensor]:
        x = oracle("cg", s_val * base, b[0])
        return x, (x**2).sum()

    full, ref = transform(batch_system)(scale), transform(ref_good)(scale)
    assert_close((full[0][0], full[1][0]), ref)
    assert torch.isnan(full[0][1]).all() and torch.isnan(full[1][1]).all()


def test_transpose_preconditioner() -> None:
    """Explicit `transpose_preconditioner` is used by the adjoint solve."""
    s, b = data(6)
    a = build("gmres", s)
    calls = {"primal": 0, "transpose": 0}

    def counted_prec(r: Tensor, mat: Tensor, *, key: str) -> Tensor:
        calls[key] += 1
        return jacobi(r, mat)

    def solve_loss(mat: Tensor, rhs: Tensor) -> Tensor:
        res = implicit_solve(
            matvec,
            rhs,
            mat,
            method="gmres",
            preconditioner=partial(counted_prec, key="primal"),
            transpose_preconditioner=partial(counted_prec, key="transpose"),
            rtol=1e-12,
        )
        return (res.solution**2).sum()

    def ref_loss(mat: Tensor, rhs: Tensor) -> Tensor:
        return (oracle("gmres", mat, rhs) ** 2).sum()

    got = jacrev(solve_loss, argnums=(0, 1))(a, b)
    ref = jacrev(ref_loss, argnums=(0, 1))(a, b)
    assert calls["primal"] > 0 and calls["transpose"] > 0
    assert_close(got, ref)


def test_attach_implicit_ignores_solution_tangent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The equation alone defines the solution: a tangent of the detached
    primal gives zero. While compiling, forward mode is rejected by name."""
    s, b = data(4)
    a = build("cg", s)
    x = torch.linalg.solve(a, b)
    spec: Any = SimpleNamespace(compile_name="my_solver", residual=matvec)

    def attach(solution: Tensor) -> Tensor:
        return attach_implicit(solution, spec, (a,), rhs=b)

    value, tangent = jvp(attach, (x,), (torch.ones_like(x),))
    assert torch.equal(value, x)
    assert torch.equal(tangent, torch.zeros_like(x))

    monkeypatch.setattr(implicit_module, "is_compiling", lambda: True)
    assert torch.equal(attach(x), x)
    with pytest.raises(NotImplementedError, match="my_solver"):
        jvp(attach, (x,), (torch.ones_like(x),))

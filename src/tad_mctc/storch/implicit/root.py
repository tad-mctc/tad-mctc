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
Implicit Differentiation: Roots, Fixed Points and Minima
========================================================

Derivatives of the solution :math:`z^*(p)` of a nonlinear equation by the
implicit function theorem, independent of the solver that found it.

For a root of :math:`F(z, p) = 0` with invertible Jacobian :math:`F_z`,

- forward mode: :math:`F_z \\dot z = -F_p \\dot p`,
- reverse mode: :math:`F_z^T \\lambda = \\bar z`, :math:`\\bar p =
  -F_p^T \\lambda`.

Both linear systems are solved matrix-free with
:func:`~tad_mctc.storch.linsolve.implicit_solve`, whose operator depends on
:math:`z^*` and :math:`p`. Nested derivatives are therefore derivatives of
these linear systems (another linear solve), never of the iterations of
the nonlinear or the linear solver, so the derivatives exist to any order
in forward, reverse and mixed mode and under ``vmap``.

The Krylov iterations reuse one recorded pullback of :math:`F` (the
tangent operator as the pullback of the pullback), so they do not
re-evaluate :math:`F`.

A derivative system that does not converge gives NaN (fail-closed), never
a silently wrong derivative.

Only real floating point tensors are supported.

Under ``torch.compile``, the forward pass and first derivatives through
``Tensor.backward`` / ``torch.autograd.grad`` work, and
``torch.compile(jacrev(f))`` works from PyTorch 2.11 on (earlier versions
raise). Forward-mode transforms and nested derivatives inside compiled code
are rejected (see :func:`~tad_mctc.autograd.reject_forward_mode` and
:func:`~tad_mctc.autograd.reject_nested_derivatives`).

The formulation follows ``jaxopt.implicit_diff`` (``custom_root``,
``custom_fixed_point``) and ``torchopt.diff.implicit``
(``custom_root``), Apache-2.0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch

from ...autograd._function import jvp_tangent
from ...typing import Tensor
from ..linsolve._common import (
    Unflatten,
    flatten_params,
    require_like,
    require_real,
    require_real_params,
)
from ..linsolve.implicit import (
    Method,
    SolveOptions,
    attach_implicit,
    build_linear_system,
    vmapped,
    vmapped_optional,
)
from ..linsolve.result import LinearSolveResult

__all__ = ["implicit_root", "implicit_fixed_point", "implicit_argmin"]


Residual = Callable[..., Tensor]
"""Residual ``F(z, *params)`` with the shape of ``z``."""


@dataclass(frozen=True)
class _Root:
    """
    Static description of the root problem and its response solves.

    ``unflatten`` restores the arguments ``(z, *params)`` of ``function``
    from their leaves.
    """

    function: Residual
    symmetric: bool
    method: Method | Callable[..., LinearSolveResult]
    preconditioner: Callable[..., Tensor] | None
    transpose_preconditioner: Callable[..., Tensor] | None
    options: SolveOptions
    unflatten: Unflatten
    compile_name: str = "implicit_root"

    def residual(self, solution: Tensor, /, *params: Any) -> Tensor:
        """``F(z, *params)`` for :class:`_ImplicitSpec`."""
        return self.function(*self.unflatten((solution, *params)))

    def batched(self, dims: tuple[Any, ...], /) -> _Root:
        """The problem for a leading batch dimension of the root."""
        # function(z, *p); preconditioners (r, z, *p)
        dims = self.unflatten((0, *dims))
        return replace(
            self,
            function=vmapped(self.function, dims[1:]),
            preconditioner=vmapped_optional(self.preconditioner, dims),
            transpose_preconditioner=vmapped_optional(
                self.transpose_preconditioner, dims
            ),
        )

    # Operators of the response equations, as functions of the vector `v`,
    # the root `z` and the parameters. `implicit_solve` differentiates them
    # with respect to `z` and the parameters for nested derivatives.

    def _f(self, params: tuple[Any, ...]) -> Callable[[Tensor], Tensor]:
        """``F`` as a function of the root alone."""

        def residual_at(z: Tensor) -> Tensor:
            return self.function(z, *params)

        return residual_at

    def tangent(self, v: Tensor, z: Tensor, *params: Any) -> Tensor:
        """``F_z v``."""
        return jvp_tangent(self._f(params), (z,), (v,))

    def adjoint(self, v: Tensor, z: Tensor, *params: Any) -> Tensor:
        """``F_z^T v``."""
        return torch.func.vjp(self._f(params), z)[1](v)[0]

    def adjoint_linearization(
        self, z: Tensor, *params: Any
    ) -> Callable[[Tensor], Tensor]:
        """``v -> F_z^T v`` for a fixed root, from one recorded pullback."""
        recorded = torch.func.vjp(self._f(params), z)
        out, pullback = recorded[0], recorded[1]
        require_like("residual", out, "root", z)

        def adjoint_product(v: Tensor) -> Tensor:
            return pullback(v)[0]

        return adjoint_product

    def tangent_linearization(
        self, z: Tensor, *params: Any
    ) -> Callable[[Tensor], Tensor]:
        """``v -> F_z v`` for a fixed root."""
        # The pullback is linear in the cotangent, so its own pullback is the
        # JVP. Both are recorded once; no product re-evaluates `F`.
        adjoint_product = self.adjoint_linearization(z, *params)
        pushforward = torch.func.vjp(adjoint_product, torch.zeros_like(z))[1]

        def tangent_product(v: Tensor) -> Tensor:
            return pushforward(v)[0]

        return tangent_product

    def solve(
        self, rhs: Tensor, z: Tensor, params: tuple[Any, ...], adjoint: bool
    ) -> Tensor:
        """
        Solve ``F_z x = rhs`` (or ``F_z^T x = rhs``); NaN for systems that
        did not converge.
        """
        if self.symmetric:
            op = self.adjoint
            lin = self.adjoint_linearization
            ops = (op, op)
            lins = (lin, lin)
        else:
            ops = (self.tangent, self.adjoint)
            lins = (self.tangent_linearization, self.adjoint_linearization)

        precs = (self.preconditioner, self.transpose_preconditioner)
        if adjoint:
            ops, lins, precs = ops[::-1], lins[::-1], precs[::-1]

        return build_linear_system(
            ops[0],
            method=self.method,
            rmatvec=ops[1],
            symmetric=self.symmetric,
            preconditioner=precs[0],
            transpose_preconditioner=precs[1],
            linearize=lins[0],
            rlinearize=lins[1],
            options=self.options,
            unflatten=self.unflatten,
        ).derivative(rhs, (z, *params))

    def solve_adjoint(
        self, grad: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """Solve ``F_z^T lambda = grad`` for :class:`_ImplicitSpec`."""
        return self.solve(grad, solution, params, adjoint=True)

    def solve_tangent(
        self, rhs: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """Solve ``F_z z_dot = rhs`` for :class:`_ImplicitSpec`."""
        return self.solve(rhs, solution, params, adjoint=False)


def implicit_root(
    residual: Residual,
    root: Tensor,
    *params: Any,
    method: Method | Callable[..., LinearSolveResult] = "gmres",
    symmetric: bool = False,
    preconditioner: Callable[..., Tensor] | None = None,
    transpose_preconditioner: Callable[..., Tensor] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    vdims: int | None = None,
) -> Tensor:
    r"""
    Attach implicit derivatives to a root of :math:`F(z, p) = 0`.

    ``root`` is a solution found by any (non-differentiable) solver. The
    returned tensor has the value of ``root`` and the derivatives of the
    exact solution :math:`z^*(p)` with respect to every floating point
    tensor in ``params``, in reverse and forward mode, to any order and
    under ``vmap`` (see module docstring). The derivatives are exact if
    ``root`` is an accurate root and :math:`F_z` is invertible there. The
    caller is responsible for the convergence of ``root``: the derivatives
    are evaluated at the given point, so an inaccurate root gives finite,
    inaccurate derivatives. Validate the residual before calling this.

    Parameters
    ----------
    residual : Callable[..., Tensor]
        Residual ``F(z, *params)``, returning a tensor of the shape of
        ``z``. It must be differentiable with ``torch.func``.
    root : Tensor
        The root :math:`z^*`. It is detached.
    *params : Any
        Arguments of ``residual``. Floating point tensors receive
        derivatives, also in containers (see
        :func:`~tad_mctc.storch.linsolve.implicit_solve`); other arguments are
        passed through.
    method : {"gmres", "cg"} | Callable, optional
        Krylov method for the response equations with :math:`F_z` and
        :math:`F_z^T` (see :func:`~tad_mctc.storch.linsolve.implicit_solve`).
        Defaults to ``"gmres"``; ``"cg"`` requires a symmetric positive
        definite :math:`F_z`.
    symmetric : bool, optional
        Whether :math:`F_z` is symmetric (e.g. a Hessian), which saves the
        tangent operator. Defaults to ``False``.
    preconditioner : Callable[..., Tensor] | None, optional
        Preconditioner of :math:`F_z`, ``preconditioner(r, z, *params)``.
    transpose_preconditioner : Callable[..., Tensor] | None, optional
        Preconditioner of :math:`F_z^T`. Defaults to ``preconditioner``.
    rtol, atol : float, optional
        Tolerances of the response equations. Defaults to ``1e-10`` and
        ``1e-12``.
    maxiter : int | None, optional
        Iteration limit of the response equations. Defaults to twice the
        vector size.
    vdims : int | None, optional
        Number of trailing dimensions of ``root`` forming one system. The
        leading dimensions are independent systems, which requires that
        :math:`F` does not couple them. Defaults to all dimensions (one
        system).

    Returns
    -------
    Tensor
        ``root`` with implicit derivatives. A derivative whose response
        equation did not converge is NaN.

    Raises
    ------
    DtypeError
        ``root`` is not real floating point.
    ValueError
        ``vdims`` is outside ``1..max(root.ndim, 1)``, or ``maxiter`` is
        negative.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.implicit import implicit_root
    >>> def residual(z, p):  # z**3 = p
    ...     return z**3 - p
    >>> p = torch.tensor(8.0, dtype=torch.double, requires_grad=True)
    >>> z = implicit_root(residual, p.detach() ** (1 / 3), p)
    >>> (dz,) = torch.autograd.grad(z, p)
    >>> print(z.item(), round(dz.item(), 6))  # 1 / (3 z**2)
    2.0 0.083333
    """
    require_real("root", root)
    require_real_params(params)
    (_, *leaves), unflatten = flatten_params((root, *params))

    max_vdims = max(root.ndim, 1)
    if vdims is None:
        vdims = max_vdims
    elif vdims < 1 or vdims > max_vdims:
        raise ValueError(
            f"The number of vector dimensions ({vdims}) must be between 1 "
            f"and the number of dimensions of the root ({max_vdims})."
        )
    squeeze = root.ndim == 0

    if squeeze:
        # a scalar root is a vector of one element
        scalar_residual = residual

        def residual(z: Tensor, *p: Any) -> Tensor:
            return scalar_residual(z.squeeze(-1), *p).unsqueeze(-1)

        root = root.unsqueeze(-1)

    if transpose_preconditioner is None:
        transpose_preconditioner = preconditioner

    problem = _Root(
        function=residual,
        symmetric=symmetric,
        method=method,
        preconditioner=preconditioner,
        transpose_preconditioner=transpose_preconditioner,
        options=SolveOptions(
            rtol=rtol, atol=atol, maxiter=maxiter, vdims=vdims
        ),
        unflatten=unflatten,
    )
    out = attach_implicit(root.detach(), problem, tuple(leaves))
    return out.squeeze(-1) if squeeze else out


def implicit_fixed_point(
    fixed_point_map: Residual,
    fixed_point: Tensor,
    *params: Any,
    method: Method | Callable[..., LinearSolveResult] = "gmres",
    preconditioner: Callable[..., Tensor] | None = None,
    transpose_preconditioner: Callable[..., Tensor] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    vdims: int | None = None,
) -> Tensor:
    r"""
    Attach implicit derivatives to a fixed point :math:`x = G(x, p)`.

    The root of :math:`F(x, p) = x - G(x, p)` (see :func:`implicit_root`):
    the response equations are :math:`(I - G_x)\,\dot x = G_p \dot p` and
    :math:`(I - G_x)^T \lambda = \bar x`, :math:`\bar p = G_p^T \lambda`.
    They require :math:`I - G_x` to be invertible, not :math:`G` to be a
    contraction. This is the formulation of deep equilibrium models and of
    self-consistent field iterations.

    Parameters
    ----------
    fixed_point_map : Callable[..., Tensor]
        Map ``G(x, *params)`` with the shape of ``x``.
    fixed_point : Tensor
        The fixed point :math:`x^*`, found by any solver. It is detached.
    *params : Any
        Arguments of ``fixed_point_map``.
    method : {"gmres", "cg"} | Callable[..., LinearSolveResult], optional
        Solver of the response equations, see :func:`implicit_root`. Defaults
        to ``"gmres"``.
    preconditioner : Callable[..., Tensor] | None, optional
        Approximation of :math:`(I - G_x)^{-1}`, see :func:`implicit_root`.
    transpose_preconditioner : Callable[..., Tensor] | None, optional
        Approximation of :math:`(I - G_x)^{-T}`, see :func:`implicit_root`.
    rtol : float, optional
        Relative tolerance. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance. Defaults to ``1e-12``.
    maxiter : int | None, optional
        Iteration limit, see :func:`implicit_root`.
    vdims : int | None, optional
        Number of trailing dimensions forming the vector, see
        :func:`implicit_root`.

    Returns
    -------
    Tensor
        ``fixed_point`` with implicit derivatives (NaN where a response
        equation did not converge).

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.implicit import implicit_fixed_point
    >>> def g(x, a, b):  # x = a x + b, x* = b / (1 - a)
    ...     return a * x + b
    >>> a = torch.tensor(0.5, dtype=torch.double, requires_grad=True)
    >>> b = torch.tensor(1.0, dtype=torch.double)
    >>> x = implicit_fixed_point(g, torch.tensor(2.0).double(), a, b)
    >>> (da,) = torch.autograd.grad(x, a)
    >>> print(x.item(), da.item())  # b / (1 - a)**2
    2.0 4.0
    """

    def residual(x: Tensor, *p: Any) -> Tensor:
        return x - fixed_point_map(x, *p)

    return implicit_root(
        residual,
        fixed_point,
        *params,
        method=method,
        preconditioner=preconditioner,
        transpose_preconditioner=transpose_preconditioner,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        vdims=vdims,
    )


def implicit_argmin(
    objective: Callable[..., Tensor],
    minimum: Tensor,
    *params: Any,
    method: Method | Callable[..., LinearSolveResult] = "cg",
    preconditioner: Callable[..., Tensor] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    vdims: int | None = None,
) -> Tensor:
    r"""
    Attach implicit derivatives to a minimizer of :math:`f(z, p)`.

    The root of the optimality condition :math:`\nabla_z f(z, p) = 0` (see
    :func:`implicit_root`). Its Jacobian is the Hessian
    :math:`\nabla^2_{zz} f`, which is symmetric. The derivatives require a
    nondegenerate minimum, i.e., a positive definite Hessian (a strict
    minimum is not enough: :math:`f(z) = z^4` has a singular Hessian at
    :math:`z = 0`); CG, the default, relies on it as well. For
    nondegenerate saddle points or maxima, use ``method="gmres"``.

    Parameters
    ----------
    objective : Callable[..., Tensor]
        Objective ``f(z, *params)``. A scalar, or one value per independent
        system (leading dimensions of ``z`` when ``vdims`` is given); the
        values are summed before taking the gradient.
    minimum : Tensor
        The minimizer :math:`z^*`, found by any optimizer. It is detached.
    *params : Any
        Arguments of ``objective``.
    method : {"gmres", "cg"} | Callable[..., LinearSolveResult], optional
        Solver of the response equations, see :func:`implicit_root`. Defaults
        to ``"cg"``.
    preconditioner : Callable[..., Tensor] | None, optional
        Approximation of the inverse Hessian, see :func:`implicit_root`.
    rtol : float, optional
        Relative tolerance. Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance. Defaults to ``1e-12``.
    maxiter : int | None, optional
        Iteration limit, see :func:`implicit_root`.
    vdims : int | None, optional
        Number of trailing dimensions forming the vector, see
        :func:`implicit_root`.

    Returns
    -------
    Tensor
        ``minimum`` with implicit derivatives (NaN where a response
        equation did not converge).

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.implicit import implicit_argmin
    >>> def f(z, p):  # ridge: (z - p)^2 + 0.5 z^2, z* = 2 p / 3
    ...     return ((z - p) ** 2 + 0.5 * z**2).sum()
    >>> p = torch.tensor([3.0, 6.0], dtype=torch.double, requires_grad=True)
    >>> z = implicit_argmin(f, 2 * p.detach() / 3, p)
    >>> (dp,) = torch.autograd.grad(z.sum(), p)
    >>> print(z.tolist(), [round(v, 4) for v in dp.tolist()])
    [2.0, 4.0] [0.6667, 0.6667]
    """

    def residual(z: Tensor, *p: Any) -> Tensor:
        def total(z: Tensor) -> Tensor:
            return objective(z, *p).sum()

        return torch.func.grad(total)(z)

    return implicit_root(
        residual,
        minimum,
        *params,
        method=method,
        symmetric=True,
        preconditioner=preconditioner,
        transpose_preconditioner=preconditioner,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        vdims=vdims,
    )

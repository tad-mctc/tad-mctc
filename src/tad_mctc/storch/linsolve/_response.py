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
Linear Solve: Shared Implicit Response-Solve Seam
=================================================

Internal machinery shared by :func:`.implicit.implicit_solve`,
:func:`.constrained.constrained_solve`, and
:func:`~tad_mctc.storch.implicit.implicit_root`:

* :class:`SolveOptions`, :class:`Solver`, :class:`KrylovSolver`, and
  :class:`LinearSystem`: static descriptions of an implicitly differentiated
  linear system and its detached numerical solver.
* :class:`_ImplicitLinearSolve`: custom autograd attachment for reverse,
  forward, nested, and ``vmap`` differentiation.
* :func:`solve_response`: solves a linear response system and masks
  unconverged lanes fail-closed with :func:`._mask.mask_converged` so
  higher-order derivatives stay NaN for failed systems.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import torch

from ...autograd._function import (
    CustomFunction,
    differentiable_grad_indices,
    param_jvp,
    param_vjp,
    vmap_to_front,
)
from ...typing import Tensor
from ._common import Operator, converged_mask
from ._mask import mask_converged
from .krylov import cg, gmres
from .result import LinearSolveResult

__all__ = [
    "KrylovSolver",
    "LinearSystem",
    "Linearization",
    "Method",
    "SolveOptions",
    "Solver",
    "_ImplicitLinearSolve",
    "build_linear_system",
    "detach_value",
    "solve_response",
    "vmapped",
    "vmapped_optional",
]

Method = Literal["cg", "gmres"]
"""Iterative method used by :func:`.implicit.implicit_solve` and
:func:`~tad_mctc.storch.implicit.implicit_root`."""

Linearization = Callable[..., Callable[[Tensor], Tensor]]
"""
``linearize(*params) -> (x -> A x)``: the operator for fixed arguments,
which may reuse work between products (e.g. a cached pullback).
"""

_METHODS: dict[str, Callable[..., LinearSolveResult]] = {
    "cg": cg,
    "gmres": gmres,
}


@dataclass(frozen=True)
class SolveOptions:
    """Static numerical options for a linear solve."""

    rtol: float
    atol: float
    maxiter: int | None
    vdims: int = 1
    early_exit: bool | None = None

    def __post_init__(self) -> None:
        if self.maxiter is not None and self.maxiter < 0:
            raise ValueError(
                f"The iteration limit ({self.maxiter}) is negative."
            )

    def for_derivative(
        self,
        rtol: float | None,
        atol: float | None,
        maxiter: int | None,
    ) -> SolveOptions | None:
        """Return overridden options for derivative solves, or ``None``."""
        if maxiter is not None and maxiter < 0:
            raise ValueError(
                f"The derivative iteration limit ({maxiter}) is negative."
            )

        if rtol is None and atol is None and maxiter is None:
            return None

        return replace(
            self,
            rtol=self.rtol if rtol is None else rtol,
            atol=self.atol if atol is None else atol,
            maxiter=self.maxiter if maxiter is None else maxiter,
        )


def _transpose(matvec: Operator) -> Operator:
    """
    Transposed operator ``v -> A^T v`` of the linear operator ``matvec``,
    as the pullback of ``matvec`` with respect to its first argument.
    """

    def rmatvec(v: Tensor, *params: Any) -> Tensor:
        def apply_matvec(x: Tensor) -> Tensor:
            return matvec(x, *params)

        # `matvec` is linear in `x`, so the pullback at any point is A^T.
        pullback = torch.func.vjp(apply_matvec, torch.zeros_like(v))[1]
        return pullback(v)[0]

    return rmatvec


def vmapped(fn: Operator, dims: tuple[Any, ...]) -> Operator:
    """Operator acting on a leading ``vmap`` dimension of its arguments."""
    return torch.vmap(fn, in_dims=(0, *dims))


def vmapped_optional(
    fn: Operator | None, dims: tuple[Any, ...]
) -> Operator | None:
    """Map an optional operator over ``dims``, preserving ``None``."""
    if fn is None:
        return None

    return vmapped(fn, dims)


def _batched_linearization(
    factory: Linearization | None, dims: tuple[Any, ...]
) -> Linearization | None:
    """Reuse a shared numerical cache without batching a Python closure."""
    if factory is None or any(dim is not None for dim in dims):
        return None

    def linearize(*params: Any) -> Callable[[Tensor], Tensor]:
        operator = factory(*params)
        return torch.vmap(operator)

    return linearize


def detach_value(value: Any) -> Any:
    """Detach tensor arguments while leaving static non-tensor values intact."""
    return value.detach() if isinstance(value, Tensor) else value


class Solver(Protocol):
    """Numerical solver strategy for :class:`LinearSystem`."""

    def solve(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: SolveOptions,
    ) -> LinearSolveResult:
        """Run the detached numerical solve."""

    def batched(self, dims: tuple[Any, ...]) -> Solver:
        """Return a solver whose operators are ``vmap``-ped over ``dims``."""


@dataclass(frozen=True)
class KrylovSolver:
    """Krylov numerical solver strategy for :class:`LinearSystem`."""

    matvec: Operator
    method: Callable[..., LinearSolveResult]
    preconditioner: Operator | None
    linearize: Linearization | None

    def solve(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: SolveOptions,
    ) -> LinearSolveResult:
        op = self.matvec
        if self.linearize is not None:
            cached = self.linearize(*params)

            def op(x: Tensor, *_: Any) -> Tensor:
                return cached(x)

        return self.method(
            op,
            rhs,
            *params,
            x0=x0,
            preconditioner=self.preconditioner,
            rtol=options.rtol,
            atol=options.atol,
            maxiter=options.maxiter,
            vdims=options.vdims,
            early_exit=options.early_exit,
        )

    def batched(self, dims: tuple[Any, ...]) -> KrylovSolver:
        """Return a solver with its operators ``vmap``-ped over ``dims``."""
        matvec = vmapped(self.matvec, dims)
        preconditioner = vmapped_optional(self.preconditioner, dims)

        # A shared factory can run once on ordinary arguments. A mapped
        # factory would return per-system Python closures, which cannot
        # cross the public vmap output boundary.
        linearize = _batched_linearization(self.linearize, dims)
        return replace(
            self,
            matvec=matvec,
            preconditioner=preconditioner,
            linearize=linearize,
        )


@dataclass(frozen=True)
class LinearSystem:
    """Static (non-tensor) description of a linear system and its solver."""

    matvec: Operator
    rmatvec: Operator
    solver: Solver
    transpose_solver: Solver
    options: SolveOptions
    derivative_options: SolveOptions | None = None

    def transposed(self) -> LinearSystem:
        """The system with the transposed operator."""
        return replace(
            self,
            matvec=self.rmatvec,
            rmatvec=self.matvec,
            solver=self.transpose_solver,
            transpose_solver=self.solver,
        )

    def batched(self, dims: tuple[Any, ...]) -> LinearSystem:
        """
        The system for a leading batch dimension of the vectors and the
        given batch dimensions (or ``None``) of the operator arguments.
        """
        solver = self.solver.batched(dims)
        transpose_solver = (
            solver
            if self.transpose_solver is self.solver
            else self.transpose_solver.batched(dims)
        )
        return replace(
            self,
            matvec=vmapped(self.matvec, dims),
            rmatvec=vmapped(self.rmatvec, dims),
            solver=solver,
            transpose_solver=transpose_solver,
        )

    def attach_result(
        self,
        result: LinearSolveResult,
        rhs: Tensor,
        params: tuple[Any, ...],
    ) -> LinearSolveResult:
        """Sanitize non-finite failed lanes and attach implicit derivatives."""
        with torch.no_grad():
            # Replace non-finite iterates of failed lanes with zero before
            # saving/returning the primal solution so a failed lane's raw
            # NaN/inf iterate cannot produce `0 * NaN` in shared-parameter
            # pullbacks or downstream pre-mask ops. Finite partial iterates
            # and all diagnostics remain untouched.
            converged = converged_mask(result.status, self.options.vdims)
            safe_solution = torch.where(
                converged | torch.isfinite(result.solution),
                result.solution,
                0.0,
            )

        # Not `result._replace`, which Dynamo (PyTorch 2.7) does not trace
        return LinearSolveResult(
            solution=self.attach(safe_solution, rhs, params),
            residual=result.residual,
            target=result.target,
            iterations=result.iterations,
            status=result.status,
        )

    def solve(
        self, rhs: Tensor, params: tuple[Any, ...], x0: Tensor | None = None
    ) -> LinearSolveResult:
        """Solve on detached inputs and attach the implicit derivatives."""
        with torch.no_grad():
            detached = tuple(detach_value(p) for p in params)
            initial = None if x0 is None else x0.detach()
            result = self.solver.solve(
                rhs.detach(), detached, initial, self.options
            )

        return self.attach_result(result, rhs, params)

    def attach(
        self, solution: Tensor, rhs: Tensor, params: tuple[Any, ...]
    ) -> Tensor:
        """Attach the implicit derivatives to a (detached) solution."""
        return _ImplicitLinearSolve.apply(solution, rhs, self, *params)

    def derivative(self, rhs: Tensor, params: tuple[Any, ...]) -> Tensor:
        """
        Solution of a derivative/response system, fail-closed NaN (with
        derivative-aware :func:`mask_converged`) for systems that did not
        converge.
        """
        solver = (
            self
            if self.derivative_options is None
            else replace(self, options=self.derivative_options)
        )
        result = solver.solve(rhs, params)
        converged = converged_mask(result.status, solver.options.vdims)
        return mask_converged(result.solution, converged)


class _ImplicitLinearSolve(CustomFunction):
    """
    Attach implicit reverse- and forward-mode derivatives to the (detached)
    solution of a linear system. The forward is the identity on the solution.
    """

    compile_name = "implicit_solve"

    @staticmethod
    def forward(
        solution: Tensor,
        rhs: Tensor,
        system: LinearSystem,
        *params: Any,
    ) -> Tensor:
        del rhs, system, params
        return solution.clone()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        _, _, system, *params = inputs
        ctx.set_materialize_grads(False)
        ctx.system = system
        CustomFunction.save(ctx, output, tuple(params))

    @staticmethod
    def backward(ctx: Any, grad: Tensor | None) -> tuple[Any, ...]:
        solution, params = CustomFunction.saved(ctx)
        if grad is None:
            return (None, None, None, *([None] * len(params)))

        system: LinearSystem = ctx.system

        # A^T lambda = grad
        adjoint = system.transposed().derivative(grad, params)

        # grad_p = -(d(A x)/dp)^T lambda
        index = differentiable_grad_indices(params, ctx.needs_input_grad, 3)
        grads = param_vjp(
            system.matvec, solution, params, index, adjoint, negate=True
        )
        return (None, adjoint, None, *grads)

    @staticmethod
    def jvp(
        ctx: Any,
        solution_dot: Tensor | None,
        rhs_dot: Tensor | None,
        system_dot: None,
        *params_dot: Tensor | None,
    ) -> Tensor:
        # The tangent of the detached primal solution is meaningless; the
        # solution is defined by the linear system alone.
        del solution_dot, system_dot

        solution, params = CustomFunction.saved(ctx)
        return _tangent(ctx.system, solution, params, rhs_dot, params_dot)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[Any, ...],
        solution: Tensor,
        rhs: Tensor,
        system: LinearSystem,
        *params: Any,
    ) -> tuple[Tensor, int]:
        # The `vmap` dimension becomes a leading batch dimension of the
        # vectors, and the operator is `vmap`-ped over it.
        solution = vmap_to_front(solution, in_dims[0], info.batch_size)
        rhs = vmap_to_front(rhs, in_dims[1], info.batch_size)
        batched = system.batched(tuple(in_dims[3:]))
        return batched.attach(solution, rhs, params), 0


def _tangent(
    system: LinearSystem,
    solution: Tensor,
    params: tuple[Any, ...],
    rhs_dot: Tensor | None,
    params_dot: tuple[Tensor | None, ...],
) -> Tensor:
    """Tangent of the solution, ``A x_dot = b_dot - A_dot x``."""
    dp = param_jvp(system.matvec, solution, params, params_dot)
    if rhs_dot is None and dp is None:
        return torch.zeros_like(solution)

    if rhs_dot is None:
        assert dp is not None
        tangent = -dp
    else:
        tangent = rhs_dot.expand_as(solution)
        if dp is not None:
            tangent = tangent - dp

    return system.derivative(tangent, params)


def build_linear_system(
    matvec: Operator,
    *,
    method: Method | Callable[..., LinearSolveResult] = "cg",
    rmatvec: Operator | None = None,
    symmetric: bool | None = None,
    preconditioner: Operator | None = None,
    transpose_preconditioner: Operator | None = None,
    linearize: Linearization | None = None,
    rlinearize: Linearization | None = None,
    options: SolveOptions,
    derivative_options: SolveOptions | None = None,
) -> LinearSystem:
    """Assemble a :class:`LinearSystem` from user operator and Krylov specs."""
    if isinstance(method, str):
        if method not in _METHODS:
            raise ValueError(
                f"Unknown method '{method}'. Choose from {list(_METHODS)}."
            )

        if symmetric is None:
            symmetric = method == "cg"

        method = _METHODS[method]
    elif symmetric is None:
        symmetric = False

    if rmatvec is None:
        rmatvec = matvec if symmetric else _transpose(matvec)

    if transpose_preconditioner is None:
        transpose_preconditioner = preconditioner

    if rlinearize is None and symmetric:
        rlinearize = linearize

    solver = KrylovSolver(matvec, method, preconditioner, linearize)
    if (
        rmatvec is matvec
        and transpose_preconditioner is preconditioner
        and rlinearize is linearize
    ):
        transpose_solver = solver
    else:
        transpose_solver = KrylovSolver(
            rmatvec, method, transpose_preconditioner, rlinearize
        )

    return LinearSystem(
        matvec=matvec,
        rmatvec=rmatvec,
        solver=solver,
        transpose_solver=transpose_solver,
        options=options,
        derivative_options=derivative_options,
    )


def solve_response(
    matvec: Operator,
    rhs: Tensor,
    params: tuple[Any, ...],
    *,
    method: Method | Callable[..., LinearSolveResult] = "gmres",
    rmatvec: Operator | None = None,
    symmetric: bool = False,
    preconditioner: Operator | None = None,
    transpose_preconditioner: Operator | None = None,
    linearize: Linearization | None = None,
    rlinearize: Linearization | None = None,
    options: SolveOptions,
) -> Tensor:
    """
    Solve a linear response equation ``A(params) x = rhs`` with implicit
    differentiation and fail-closed :func:`._mask.mask_converged` masking.

    Shared by :func:`~tad_mctc.storch.implicit.implicit_root` and
    :class:`LinearSystem.derivative` so failed response systems yield NaN
    at every derivative order.
    """
    system = build_linear_system(
        matvec,
        method=method,
        rmatvec=rmatvec,
        symmetric=symmetric,
        preconditioner=preconditioner,
        transpose_preconditioner=transpose_preconditioner,
        linearize=linearize,
        rlinearize=rlinearize,
        options=options,
    )
    return system.derivative(rhs, params)

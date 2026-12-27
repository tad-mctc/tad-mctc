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
r"""
Linear Solve: Implicit Differentiation
======================================

Derivatives of the solution of :math:`A(p)\,x = b` that are defined by the
linear system, not by the iterations of the solver.

For a tangent :math:`(\dot b, \dot p)`, the solution changes by

.. math::

    A \dot x = \dot b - \dot A x, \qquad \dot A x = \partial_p (A(p) x) \dot p,

and for a cotangent :math:`\bar x`, the adjoint :math:`\lambda` solves

.. math::

    A^T \lambda = \bar x, \qquad \bar b = \lambda, \qquad
    \bar p = -\partial_p (A(p) x)^T \lambda.

Both derivative solves are again implicit linear solves, so higher-order
derivatives (``jacrev(jacrev(f))``, ``jacfwd(jacfwd(f))``, ...) are
derivatives of linear systems as well and never differentiate a Krylov
iteration. This mirrors ``jax.lax.custom_linear_solve`` as used by
`JAXopt <https://github.com/google/jaxopt>`__ (Apache-2.0).

The primal solve runs on detached inputs and only selects the value of the
solution. Consequently, the derivatives do not depend on the method, the
initial guess, the preconditioner or the iteration count, as long as every
solve converges. A derivative solve that does not converge returns NaN
(fail-closed), since its status cannot be raised inside ``torch.func``
transforms.

Implementation notes
--------------------
The derivatives are attached by a :class:`~tad_mctc.autograd._function.CustomFunction`
(:class:`_ImplicitAttach`) whose forward is the identity on the detached
solution (shared with :func:`~tad_mctc.storch.implicit.implicit_root`).

- ``vmap``: Krylov loops stop early directly under ``vmap`` by reading
  convergence masks through the batching wrappers. Public
  ``torch.autograd.Function.vmap`` rules move mapped dimensions to
  ordinary leading batch dimensions before attaching implicit derivatives
  and running derivative solves, while operators retain their per-system
  shapes through ``vmap``. Compiled execution keeps the fixed-budget path.
- ``jvp``: PyTorch hides a custom ``jvp`` from enclosing forward-mode
  transforms, see :func:`~tad_mctc.autograd.nested_jvp`, which fixes it.
  With the batching rule above, every nesting of ``jacfwd`` is correct.
- ``torch.compile``: only first derivatives in reverse mode are supported:

  - ``torch.compile(f)`` with ``Tensor.backward`` / ``torch.autograd.grad``;
  - ``torch.compile(jacrev(f))`` (PyTorch >= 2.11; earlier versions raise).

  Forward mode inside compiled code (``torch.compile(jacfwd(f))``) raises:
  Dynamo would ignore the ``jvp`` rule and return wrong tangents, see
  :func:`~tad_mctc.autograd.reject_forward_mode`. **Higher derivatives of
  compiled code and derivatives of a compiled ``vmap`` are not supported**:
  Dynamo loses the dependence of the ``backward`` of a Function on its saved
  tensors and cotangents, and all of its rules under ``vmap``.
  ``torch.compile(jacrev(jacrev(f)))``, ``torch.compile(jacrev(vmap(f)))``
  and a backward pass through ``torch.compile(jacrev(f))`` raise, see
  :func:`~tad_mctc.autograd.reject_nested_derivatives`, also for the
  cases that remain silently wrong, as a second backward pass through compiled
  code (``create_graph=True``). With AOTAutograd backends, transforms of a
  compiled function (``jacrev(torch.compile(f))``) run its solves in eager
  mode. Take higher derivatives in eager mode.
  Inputs of the compiled function are passed through a view, without which
  ``jacrev`` inside compiled code returns zero gradients for them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, TypeVar

import torch
from torch.utils import _pytree as pytree

from ...autograd._function import (
    CustomFunction,
    is_differentiable,
    jvp_tangent,
    reject_forward_mode,
    reject_nested_derivatives,
    vmap_to_front,
)
from ...autograd._runtime import is_legacy_batched
from ...autograd.checks import in_transform
from ...tools.compile import is_compiling
from ...typing import Tensor
from ._common import (
    Operator,
    Unflatten,
    flatten_params,
    keep_params,
    require_real,
    require_real_params,
)
from ._mask import mask_converged
from .krylov import cg, gmres
from .result import LinearSolveResult, converged_mask

__all__ = ["implicit_solve"]

_AuxT = TypeVar("_AuxT")

Method = Literal["cg", "gmres"]
"""
Iterative method used by :func:`implicit_solve` and
:func:`~tad_mctc.storch.implicit.implicit_root`.
"""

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
        """
        Options of the derivative solves.

        Every argument that is ``None`` keeps the option of the primal solve.

        Parameters
        ----------
        rtol : float | None
            Relative tolerance.
        atol : float | None
            Absolute tolerance.
        maxiter : int | None
            Limit of the number of iterations.

        Returns
        -------
        SolveOptions | None
            The overridden options, or ``None`` if nothing is overridden.

        Raises
        ------
        ValueError
            The iteration limit is negative.
        """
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
    """
    Operator acting on a leading ``vmap`` dimension of its arguments.

    Parameters
    ----------
    fn : Operator
        Operator ``fn(x, *params)``.
    dims : tuple[Any, ...]
        Batch dimension of each parameter, ``None`` for unmapped ones. Those of
        a container are in the same container.

    Returns
    -------
    Operator
        The operator mapped over the leading dimension of ``x``.
    """
    return torch.vmap(fn, in_dims=(0, *dims))


def vmapped_optional(
    fn: Operator | None, dims: tuple[Any, ...]
) -> Operator | None:
    """
    Map an optional operator over ``dims``, preserving ``None``.

    Parameters
    ----------
    fn : Operator | None
        Operator ``fn(x, *params)``, or ``None``.
    dims : tuple[Any, ...]
        Batch dimension of each parameter, ``None`` for unmapped ones.

    Returns
    -------
    Operator | None
        The mapped operator, or ``None`` if there is none.
    """
    if fn is None:
        return None

    return vmapped(fn, dims)


def _batched_linearization(
    factory: Linearization | None, dims: tuple[Any, ...]
) -> Linearization | None:
    """Reuse a shared numerical cache without batching a Python closure."""
    if factory is None or any(
        dim is not None for dim in pytree.tree_leaves(dims)
    ):
        return None

    def linearize(*params: Any) -> Callable[[Tensor], Tensor]:
        operator = factory(*params)
        return torch.vmap(operator)

    return linearize


def _detach_value(value: Any) -> Any:
    """
    Detach tensor arguments while leaving static non-tensor values intact.

    The legacy ``vmap`` of ``torch.autograd`` has no rule for ``detach``. Its
    tensors are returned as they are, since all callers disable gradients.
    """
    if not isinstance(value, Tensor):
        return value

    if not is_compiling() and is_legacy_batched(value):
        return value

    return value.detach()


def _detach_args(
    rhs: Tensor, params: tuple[Any, ...], x0: Tensor | None
) -> tuple[Tensor, tuple[Any, ...], Tensor | None]:
    """Detach ``rhs``, ``params``, and optional ``x0`` for primal solves."""
    return (
        _detach_value(rhs),
        tuple(_detach_value(p) for p in params),
        _detach_value(x0),
    )


def _has_grad_input(rhs: Tensor, params: tuple[Any, ...]) -> bool:
    """Whether ``rhs`` or any tensor parameter tracks gradients."""
    return rhs.requires_grad or any(
        isinstance(p, Tensor) and p.requires_grad for p in params
    )


class Solver(Protocol):
    """Monomorphic numerical solver strategy for :class:`LinearSystem`."""

    def solve(
        self,
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None,
        options: SolveOptions,
    ) -> LinearSolveResult:
        """
        Run the detached numerical solve.

        Parameters
        ----------
        rhs : Tensor
            Right-hand side.
        params : tuple[Any, ...]
            Additional arguments of the operator, in their containers.
        x0 : Tensor | None
            Initial guess, ``None`` for the default of the method.
        options : SolveOptions
            Numerical options.

        Returns
        -------
        LinearSolveResult
            Solution and diagnostics, without derivatives.
        """

    def batched(self, dims: tuple[Any, ...]) -> Solver:
        """
        Return a solver whose operators are ``vmap``-ped over ``dims``.

        Parameters
        ----------
        dims : tuple[Any, ...]
            Batch dimension of each parameter, ``None`` for unmapped ones. Those
            of a container are in the same container.

        Returns
        -------
        Solver
            The mapped solver.
        """


class _ImplicitSpec(Protocol):
    """
    Static implicit-equation problem backed by :class:`_ImplicitAttach`.

    The parameters of all methods are the leaves of those of the user, see
    :func:`flatten_params`.
    """

    @property
    def compile_name(self) -> str:
        """Function name reported in the errors of compiled transforms."""

    def residual(self, solution: Tensor, /, *params: Any) -> Tensor:
        """Equation residual / operator ``F(solution, *params)``."""

    def solve_adjoint(
        self, grad: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """Solve the adjoint response equation for cotangent ``grad``."""

    def solve_tangent(
        self, rhs: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """Solve the tangent response equation for right-hand side ``rhs``."""

    def batched(self, dims: tuple[Any, ...], /) -> _ImplicitSpec:
        """Return the problem mapped over a leading batch dimension."""


def _replace_at(
    params: Sequence[Any], index: Sequence[int], values: Sequence[Tensor]
) -> tuple[Any, ...]:
    """Return ``params`` with entries at ``index`` replaced by ``values``."""
    full = list(params)
    for i, value in zip(index, values):
        full[i] = value
    return tuple(full)


def _differentiable_grad_indices(
    params: Sequence[Any], needs_input_grad: Sequence[bool], offset: int
) -> list[int]:
    """Return indices of differentiable parameter tensors that need gradients."""
    return [
        i
        for i, p in enumerate(params)
        if is_differentiable(p) and needs_input_grad[offset + i]
    ]


def _param_vjp(
    fn: Callable[..., Tensor],
    fixed: Tensor,
    params: tuple[Any, ...],
    index: Sequence[int],
    cotangent: Tensor,
    *,
    negate: bool = False,
) -> list[Tensor | None]:
    """
    Pull ``cotangent`` back through ``fn(fixed, *params)`` into ``params``
    at ``index``.
    """
    grads: list[Tensor | None] = [None] * len(params)
    if len(index) == 0:
        return grads

    def fn_params(*values: Tensor) -> Tensor:
        return fn(fixed, *_replace_at(params, index, values))

    pullback = torch.func.vjp(fn_params, *(params[i] for i in index))[1]
    for i, grad in zip(index, pullback(cotangent)):
        grads[i] = -grad if negate else grad
    return grads


def _param_jvp(
    fn: Callable[..., Tensor],
    fixed: Tensor,
    params: tuple[Any, ...],
    params_dot: tuple[Tensor | None, ...],
) -> Tensor | None:
    """
    Directional derivative of ``fn(fixed, *params)`` along ``params_dot``,
    or ``None`` when no differentiable parameter carries a tangent.
    """
    active = [
        (i, p, t)
        for i, (p, t) in enumerate(zip(params, params_dot))
        if is_differentiable(p) and t is not None
    ]
    if len(active) == 0:
        return None

    index = [i for i, _, _ in active]
    primals = tuple(p for _, p, _ in active)
    tangents = tuple(t for _, _, t in active)

    def fn_params(*values: Tensor) -> Tensor:
        return fn(fixed, *_replace_at(params, index, values))

    return jvp_tangent(fn_params, primals, tangents)


class _ImplicitAttach(CustomFunction):
    """
    Attach implicit reverse- and forward-mode derivatives to a detached
    solution of a linear system ``A(p) x = b`` or nonlinear equation
    ``F(z, p) = 0``. The forward pass is the identity on the solution.
    """

    compile_name = "implicit_solve"

    @staticmethod
    def forward(
        solution: Tensor,
        rhs: Tensor | None,
        spec: _ImplicitSpec,
        *params: Any,
    ) -> Tensor:
        del rhs, spec, params
        return solution.clone()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        _, _, spec, *params = inputs
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        CustomFunction.save(ctx, output, tuple(params))

    @staticmethod
    def backward(ctx: Any, grad: Tensor | None) -> tuple[Any, ...]:
        solution, params = CustomFunction.saved(ctx)
        need_rhs = ctx.needs_input_grad[1]
        index = _differentiable_grad_indices(params, ctx.needs_input_grad, 3)
        if grad is None or (not need_rhs and not index):
            return (None, None, None, *([None] * len(params)))

        spec: _ImplicitSpec = ctx.spec

        # Linear system:
        #   A^T lambda = grad, grad_b = lambda, grad_p = -(d(A x)/dp)^T lambda
        # Nonlinear equation:
        #   F_z^T lambda = grad, grad_p = -F_p^T lambda
        adjoint = spec.solve_adjoint(grad, solution, params)
        grads = _param_vjp(
            spec.residual, solution, params, index, adjoint, negate=True
        )
        rhs_grad = adjoint if need_rhs else None
        return (None, rhs_grad, None, *grads)

    @staticmethod
    def jvp(
        ctx: Any,
        solution_dot: Tensor | None,
        rhs_dot: Tensor | None,
        spec_dot: None,
        *params_dot: Tensor | None,
    ) -> Tensor:
        # The tangent of the detached primal solution is meaningless; the
        # solution is defined by the implicit equation alone.
        del solution_dot, spec_dot

        solution, params = CustomFunction.saved(ctx)
        spec: _ImplicitSpec = ctx.spec

        # Linear system:
        #   A x_dot = b_dot - (d(A x)/dp) p_dot
        # Nonlinear equation:
        #   F_z z_dot = -F_p p_dot
        dp = _param_jvp(spec.residual, solution, params, params_dot)
        if rhs_dot is None and dp is None:
            return torch.zeros_like(solution)

        if rhs_dot is None:
            assert dp is not None
            tangent = -dp
        else:
            tangent = rhs_dot.expand_as(solution)
            if dp is not None:
                tangent = tangent - dp

        return spec.solve_tangent(tangent, solution, params)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[Any, ...],
        solution: Tensor,
        rhs: Tensor | None,
        spec: _ImplicitSpec,
        *params: Any,
    ) -> tuple[Tensor, int]:
        # Move mapped dimensions to leading axis 0 and map the equation over
        # that batch dimension.
        solution = vmap_to_front(solution, in_dims[0], info.batch_size)
        if rhs is not None:
            rhs = vmap_to_front(rhs, in_dims[1], info.batch_size)

        dims = tuple(in_dims[3:])
        params = tuple(
            p.movedim(d, 0) if d is not None else p
            for p, d in zip(params, dims)
        )
        dims = tuple(None if d is None else 0 for d in dims)
        return (
            attach_implicit(solution, spec.batched(dims), params, rhs=rhs),
            0,
        )


def attach_implicit(
    solution: Tensor,
    spec: _ImplicitSpec,
    params: tuple[Any, ...],
    *,
    rhs: Tensor | None = None,
) -> Tensor:
    """
    Attach implicit derivatives to a detached solution.

    Parameters
    ----------
    solution : Tensor
        Solution of the equation, found by any solver.
    spec : _ImplicitSpec
        The equation and the solvers of its response equations.
    params : tuple[Any, ...]
        Arguments of the equation.
    rhs : Tensor | None, optional
        Right-hand side of a linear system. Defaults to ``None`` for a nonlinear
        equation.

    Returns
    -------
    Tensor
        ``solution`` with derivatives with respect to ``params`` and ``rhs``.

    Raises
    ------
    NotImplementedError
        A compiled call is differentiated in forward mode, more than once, or
        under ``vmap``.
    """
    if is_compiling():
        reject_forward_mode(spec.compile_name, solution, rhs, *params)
        reject_nested_derivatives(spec.compile_name, solution, rhs, *params)

    return _ImplicitAttach.apply(solution, rhs, spec, *params)


@dataclass(frozen=True)
class _KrylovSolver:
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

    def batched(self, dims: tuple[Any, ...]) -> _KrylovSolver:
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
    """
    Static (non-tensor) description of a linear system and its solver.

    The methods take the leaves of the parameters, which autograd tracks. The
    operators and the solvers get the parameters themselves, which are restored
    only once for each solve. Anything that a container caches (such as a
    ``cached_property`` of a :class:`~tad_mctc.tree.Node`) is thus computed only
    once.
    """

    matvec: Operator
    rmatvec: Operator
    solver: Solver
    transpose_solver: Solver
    options: SolveOptions
    derivative_options: SolveOptions | None = None
    compile_name: str = "implicit_solve"
    unflatten: Unflatten = keep_params

    def residual(self, solution: Tensor, /, *params: Any) -> Tensor:
        """Linear operator ``A(params) x`` for :class:`_ImplicitSpec`."""
        return self.matvec(solution, *self.unflatten(params))

    def transposed(self) -> LinearSystem:
        """
        The system with the transposed operator.

        Returns
        -------
        LinearSystem
            The system ``A^T x = b``.
        """
        return replace(
            self,
            matvec=self.rmatvec,
            rmatvec=self.matvec,
            solver=self.transpose_solver,
            transpose_solver=self.solver,
        )

    def batched(self, dims: tuple[Any, ...], /) -> LinearSystem:
        """
        The system for a leading batch dimension of the vectors.

        Parameters
        ----------
        dims : tuple[Any, ...]
            Batch dimension of each parameter, ``None`` for unmapped ones.

        Returns
        -------
        LinearSystem
            The system with mapped operators and solvers.
        """
        dims = self.unflatten(dims)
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

    def _attach_result(
        self,
        result: LinearSolveResult,
        rhs: Tensor,
        params: tuple[Any, ...],
        *,
        converged: Tensor | None = None,
    ) -> LinearSolveResult:
        """Sanitize non-finite failed lanes and attach implicit derivatives."""
        with torch.no_grad():
            # Replace non-finite iterates of failed lanes with zero before
            # saving/returning the primal solution so a failed lane's raw
            # NaN/inf iterate cannot produce `0 * NaN` in shared-parameter
            # pullbacks or downstream pre-mask ops. Finite partial iterates
            # and all diagnostics remain untouched.
            if converged is None:
                converged = converged_mask(result.status, self.options.vdims)
            safe_solution = torch.where(
                converged | torch.isfinite(result.solution),
                result.solution,
                0.0,
            )

        if in_transform() or (
            torch.is_grad_enabled() and _has_grad_input(rhs, params)
        ):
            solution = attach_implicit(safe_solution, self, params, rhs=rhs)
        else:
            solution = safe_solution

        return result._replace(solution=solution)

    def solve_with(
        self,
        primal_fn: Callable[
            [Tensor, tuple[Any, ...], Tensor | None, SolveOptions],
            tuple[LinearSolveResult, _AuxT],
        ],
        rhs: Tensor,
        params: tuple[Any, ...],
        x0: Tensor | None = None,
    ) -> tuple[LinearSolveResult, _AuxT]:
        """
        Solve with a custom solver and attach the implicit derivatives.

        The solver runs on detached inputs, and its auxiliary diagnostics are
        preserved.

        Parameters
        ----------
        primal_fn : Callable[..., tuple[LinearSolveResult, _AuxT]]
            Solver ``primal_fn(rhs, params, x0, options)``, which returns the
            result and its auxiliary diagnostics.
        rhs : Tensor
            Right-hand side.
        params : tuple[Any, ...]
            Additional arguments of the operator.
        x0 : Tensor | None, optional
            Initial guess. Defaults to ``None``, i.e., that of the solver.

        Returns
        -------
        tuple[LinearSolveResult, _AuxT]
            The result with derivatives, and the auxiliary diagnostics.
        """
        with torch.no_grad():
            detached_rhs, detached_params, initial = _detach_args(
                rhs, params, x0
            )
            raw, aux = primal_fn(
                detached_rhs,
                self.unflatten(detached_params),
                initial,
                self.options,
            )

        return self._attach_result(raw, rhs, params), aux

    def solve(
        self, rhs: Tensor, params: tuple[Any, ...], x0: Tensor | None = None
    ) -> LinearSolveResult:
        """
        Solve on detached inputs and attach the implicit derivatives.

        Parameters
        ----------
        rhs : Tensor
            Right-hand side.
        params : tuple[Any, ...]
            Additional arguments of the operator.
        x0 : Tensor | None, optional
            Initial guess. Defaults to ``None``, i.e., that of the solver.

        Returns
        -------
        LinearSolveResult
            Solution with derivatives, and diagnostics.
        """
        with torch.no_grad():
            detached_rhs, detached_params, initial = _detach_args(
                rhs, params, x0
            )
            raw = self.solver.solve(
                detached_rhs,
                self.unflatten(detached_params),
                initial,
                self.options,
            )

        return self._attach_result(raw, rhs, params)

    def derivative(self, rhs: Tensor, params: tuple[Any, ...]) -> Tensor:
        """
        Solve a derivative (response) system.

        Systems that did not converge fail closed: their solution is NaN (with
        the derivative-aware :func:`mask_converged`).

        Parameters
        ----------
        rhs : Tensor
            Right-hand side.
        params : tuple[Any, ...]
            Additional arguments of the operator.

        Returns
        -------
        Tensor
            The solution.
        """
        solver = (
            self
            if self.derivative_options is None
            else replace(self, options=self.derivative_options)
        )
        need_attach = in_transform() or (
            torch.is_grad_enabled() and _has_grad_input(rhs, params)
        )
        with torch.no_grad():
            detached_rhs, detached_params, _ = _detach_args(rhs, params, None)
            raw = solver.solver.solve(
                detached_rhs,
                self.unflatten(detached_params),
                None,
                solver.options,
            )
            converged = converged_mask(raw.status, solver.options.vdims)
            if not need_attach:
                return torch.where(converged, raw.solution, torch.nan)

        attached = solver._attach_result(raw, rhs, params, converged=converged)
        return mask_converged(attached.solution, converged)

    def solve_adjoint(
        self, grad: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """
        Solve ``A^T lambda = grad`` for :class:`_ImplicitSpec`.

        Parameters
        ----------
        grad : Tensor
            Cotangent of the solution.
        solution : Tensor
            Primal solution, which a linear system does not need.
        params : tuple[Any, ...]
            Additional arguments of the operator.

        Returns
        -------
        Tensor
            The adjoint ``lambda``.
        """
        del solution
        return self.transposed().derivative(grad, params)

    def solve_tangent(
        self, rhs: Tensor, solution: Tensor, params: tuple[Any, ...], /
    ) -> Tensor:
        """
        Solve ``A x_dot = rhs`` for :class:`_ImplicitSpec`.

        Parameters
        ----------
        rhs : Tensor
            Right-hand side of the tangent equation.
        solution : Tensor
            Primal solution, which a linear system does not need.
        params : tuple[Any, ...]
            Additional arguments of the operator.

        Returns
        -------
        Tensor
            The tangent ``x_dot``.
        """
        del solution
        return self.derivative(rhs, params)


def build_linear_system(
    matvec: Operator,
    *,
    method: Method | Callable[..., LinearSolveResult] = "gmres",
    rmatvec: Operator | None = None,
    symmetric: bool | None = None,
    preconditioner: Operator | None = None,
    transpose_preconditioner: Operator | None = None,
    linearize: Linearization | None = None,
    rlinearize: Linearization | None = None,
    options: SolveOptions,
    derivative_options: SolveOptions | None = None,
    unflatten: Unflatten = keep_params,
) -> LinearSystem:
    """
    Assemble a :class:`LinearSystem` from Krylov operator specifications.

    Parameters
    ----------
    matvec : Operator
        Linear operator, ``matvec(x, *params) -> A x``.
    method : Method | Callable[..., LinearSolveResult], optional
        Name of a Krylov method, or a solver with the same signature. Defaults
        to ``"gmres"``.
    rmatvec : Operator | None, optional
        Transposed operator. Defaults to ``None``, i.e., derived from
        ``matvec``.
    symmetric : bool | None, optional
        Whether the operator is symmetric. Defaults to ``None``, i.e., only for
        ``method="cg"``.
    preconditioner : Operator | None, optional
        Approximation of the inverse operator. Defaults to ``None``, i.e., no
        preconditioning.
    transpose_preconditioner : Operator | None, optional
        Preconditioner of the transposed system. Defaults to ``None``, i.e.,
        ``preconditioner``.
    linearize : Linearization | None, optional
        Factory of the operator for fixed arguments, see :data:`Linearization`.
        Defaults to ``None``.
    rlinearize : Linearization | None, optional
        Factory of the transposed operator for fixed arguments. Defaults to
        ``None``, i.e., ``linearize`` for a symmetric operator.
    options : SolveOptions
        Options of the primal solve.
    derivative_options : SolveOptions | None, optional
        Options of the derivative solves. Defaults to ``None``, i.e., those of
        the primal solve.
    unflatten : Unflatten, optional
        Restores the parameters of the operators from their leaves, see
        :func:`flatten_params`. Defaults to parameters without containers.

    Returns
    -------
    LinearSystem
        The assembled system.

    Raises
    ------
    ValueError
        The method is unknown.
    """
    if isinstance(method, str):
        if method not in _METHODS:
            raise ValueError(
                f"Unknown method '{method}'. Choose from {list(_METHODS)}."
            )

        if symmetric is None:
            symmetric = method == "cg"

        method_fn = _METHODS[method]
    else:
        if symmetric is None:
            symmetric = False
        method_fn = method

    if rmatvec is None:
        rmatvec = matvec if symmetric else _transpose(matvec)

    if transpose_preconditioner is None:
        transpose_preconditioner = preconditioner

    if rlinearize is None and symmetric:
        rlinearize = linearize

    return LinearSystem(
        matvec=matvec,
        rmatvec=rmatvec,
        solver=_KrylovSolver(matvec, method_fn, preconditioner, linearize),
        transpose_solver=_KrylovSolver(
            rmatvec, method_fn, transpose_preconditioner, rlinearize
        ),
        options=options,
        derivative_options=derivative_options,
        unflatten=unflatten,
    )


def implicit_solve(
    matvec: Operator,
    rhs: Tensor,
    *params: Any,
    method: Method | Callable[..., LinearSolveResult] = "cg",
    rmatvec: Operator | None = None,
    symmetric: bool | None = None,
    preconditioner: Operator | None = None,
    transpose_preconditioner: Operator | None = None,
    linearize: Linearization | None = None,
    rlinearize: Linearization | None = None,
    x0: Tensor | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    derivative_rtol: float | None = None,
    derivative_atol: float | None = None,
    derivative_maxiter: int | None = None,
    vdims: int = 1,
    early_exit: bool | None = None,
) -> LinearSolveResult:
    r"""
    Solve :math:`A(p)\,x = b` with implicitly defined derivatives.

    The solution is differentiable with respect to ``rhs`` and every tensor
    in ``params`` in reverse and forward mode and to any order, under
    ``torch.func.vmap``, ``jacrev`` and ``jacfwd``, and with the vectorization
    of ``torch.autograd`` (``is_grads_batched=True``, ``vectorize=True``). The
    derivatives are those of the exact solution (see module docstring);
    differentiating through the iterations is avoided.

    Parameters
    ----------
    matvec : Callable[..., Tensor]
        Linear operator ``matvec(x, *params) -> A x``. It must be a pure
        function of its arguments: tensors that require derivatives must be
        passed via ``params`` and not be captured in a closure.
    rhs : Tensor
        Right-hand side ``b``. The trailing ``vdims`` dimensions form the
        vector, leading dimensions are batch dimensions.
    *params : Any
        Arguments of the operator. Floating point tensors receive gradients,
        also those in tuples, lists, dictionaries and
        :class:`~tad_mctc.tree.Node` objects such as a ``Structure``. Tensors
        inside of any other object are constants.
    method : {"cg", "gmres"} | Callable[..., LinearSolveResult], optional
        Iterative method, or a solver with the signature of
        :func:`~tad_mctc.storch.linsolve.cg`. Defaults to ``"cg"``, which
        requires a symmetric positive definite operator. Method-specific
        options are set with ``functools.partial``, e.g.
        ``method=partial(gmres, restart=40)``. A callable is also used for
        the transposed systems of the derivatives, so it must solve with the
        operator it is given (as the Krylov methods do).
    rmatvec : Callable[..., Tensor] | None, optional
        Transposed operator ``rmatvec(v, *params) -> A^T v``. Defaults to
        the operator itself for symmetric operators and to the pullback of
        ``matvec`` otherwise.
    symmetric : bool | None, optional
        Whether the operator is symmetric. Defaults to ``True`` for CG and
        ``False`` otherwise.
    preconditioner : Callable[..., Tensor] | None, optional
        Preconditioner ``preconditioner(r, *params) -> M r`` of the
        operator. It is evaluated on detached inputs and affects only the
        convergence of the solves, never the derivatives.
    transpose_preconditioner : Callable[..., Tensor] | None, optional
        Preconditioner of the transposed operator, used by the adjoint
        solves. Defaults to ``preconditioner``, which is correct for
        symmetric preconditioners such as Jacobi.
    linearize : Callable[..., Callable[[Tensor], Tensor]] | None, optional
        ``linearize(*params)`` returns the operator ``x -> A x`` for fixed
        arguments. If given, the iterations of all solves with :math:`A` use
        it instead of ``matvec``, so that work shared by all products is done
        once per solve, e.g. the forward pass of a pullback
        (``torch.func.vjp``). It is called on detached arguments; the
        derivatives always use ``matvec``. Must agree with ``matvec``.
        Mapped solves preserve per-system caches and stop early once every
        system is inactive; implicit derivatives still use ``matvec``.
    rlinearize : Callable[..., Callable[[Tensor], Tensor]] | None, optional
        As ``linearize``, for the transposed operator. Defaults to
        ``linearize`` for symmetric operators.
    x0 : Tensor | None, optional
        Initial guess of the primal solve. Defaults to zero.
    rtol : float, optional
        Relative tolerance of the primal solve (and of derivative solves
        unless overridden by ``derivative_rtol``). Defaults to ``1e-10``.
    atol : float, optional
        Absolute tolerance of the primal solve (and of derivative solves
        unless overridden by ``derivative_atol``). Defaults to ``1e-12``.
    maxiter : int | None, optional
        Iteration limit of the primal solve (and of derivative solves unless
        overridden by ``derivative_maxiter``). Defaults to twice the vector
        size.
    derivative_rtol : float | None, optional
        Relative tolerance for reverse-mode adjoint and forward-mode tangent
        solves (at every derivative order). ``None`` (default) inherits
        ``rtol``.
    derivative_atol : float | None, optional
        Absolute tolerance for derivative solves. ``None`` (default) inherits
        ``atol``.
    derivative_maxiter : int | None, optional
        Iteration limit for derivative solves. ``None`` (default) inherits
        ``maxiter``.
    vdims : int, optional
        Number of trailing dimensions forming the vector. Defaults to ``1``.
    early_exit : bool | None, optional
        Loop exit policy, see :func:`~tad_mctc.storch.linsolve.cg`. Stops
        early once every system is inactive, including under ``vmap``;
        compilation retains fixed-budget execution.

    Returns
    -------
    LinearSolveResult
        Differentiable solution and the diagnostics of the primal solve.
        The primal solution is returned as is, also if it did not converge,
        and its derivatives are then those at this inaccurate solution;
        check :attr:`~LinearSolveResult.status` or call
        :func:`~tad_mctc.storch.linsolve.require_convergence`. Derivative
        solves that do not converge yield NaN.

    Raises
    ------
    ValueError
        Unknown method.
    DtypeError
        ``rhs`` or ``x0`` is not real floating point.
    NotImplementedError
        Forward-mode derivatives or gradients through a ``vmap`` inside
        ``torch.compile``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.storch.linsolve import implicit_solve
    >>> a = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.double,
    ...                  requires_grad=True)
    >>> b = torch.tensor([1.0, 2.0], dtype=torch.double, requires_grad=True)
    >>> x = implicit_solve(lambda x, a: a @ x, b, a).solution
    >>> x.sum().backward()
    >>> torch.allclose(b.grad, torch.linalg.solve(a.T, torch.ones(2).double()))
    True
    """
    require_real("right-hand side", rhs)
    require_real("initial guess", x0)
    require_real_params(params)
    params, unflatten = flatten_params(params)

    options = SolveOptions(rtol, atol, maxiter, vdims, early_exit)
    derivative_options = options.for_derivative(
        derivative_rtol, derivative_atol, derivative_maxiter
    )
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
        derivative_options=derivative_options,
        unflatten=unflatten,
    )
    return system.solve(rhs, params, x0=x0)

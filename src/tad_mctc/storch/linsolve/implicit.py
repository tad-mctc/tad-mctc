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
The derivatives are attached by a ``torch.autograd.Function`` whose forward
is the identity on the detached solution (as dxtb's implicit SCF root).

- ``vmap``: public ``torch.autograd.Function.vmap`` rules move mapped
  dimensions to ordinary leading batch dimensions before the detached
  numerical solve and before attaching implicit derivatives. Operators
  retain their per-system shapes through ``vmap``. Krylov, refinement and
  fallback decisions can stop once all systems in that batch are inactive;
  individual systems keep their original acceptance checks and diagnostics.
  Nested maps are promoted one level at a time, without private unwrapping.
  Compiled execution keeps the fixed-budget path.
- ``jvp``: PyTorch hides a custom ``jvp`` from enclosing forward-mode
  transforms, see :func:`~tad_mctc.autograd.nested_jvp`, which fixes it.
  With the batching rule above, every nesting of ``jacfwd`` is correct.
- ``torch.compile``: only first derivatives in reverse mode are supported:

  - ``torch.compile(f)`` with ``Tensor.backward`` / ``torch.autograd.grad``;
  - ``torch.compile(jacrev(f))`` (PyTorch >= 2.11; earlier versions raise).

  Forward mode inside compiled code (``torch.compile(jacfwd(f))``) raises:
  Dynamo would ignore the ``jvp`` rule and return wrong tangents, see
  :func:`~tad_mctc.tools.reject_forward_mode`. Transforms of a compiled
  function (``jacrev(torch.compile(f))``, ``jacfwd(...)``) and double
  backward raise in Dynamo or AOTAutograd. **Higher derivatives inside
  compiled code are not supported** and cannot be rejected reliably: a
  nested derivative of a Function misses the dependence of its
  ``backward`` on saved intermediate tensors, so from PyTorch 2.11 on,
  ``torch.compile(jacrev(jacrev(f)))`` is silently wrong (earlier versions
  raise). Take higher derivatives in eager mode.
  Inputs of the compiled function are passed through a view, without which
  ``jacrev`` inside compiled code returns zero gradients for them.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from torch._C._functorch import (  # pylint: disable=no-name-in-module
    peek_interpreter_stack,
)

from ...autograd.checks import is_vmapped
from ...autograd.nested import nested_jvp
from ...tools.compile import is_compiling, reject_forward_mode
from ...typing import Tensor
from ._mask import mask_converged
from .krylov import Operator, _exit_early, bicgstab, cg, gmres
from .result import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    STATUS_STAGNATED,
    LinearSolveResult,
    convergence_target,
    finalize,
    require_real,
    require_real_params,
    vnorm,
)

__all__ = ["implicit_solve"]


Method = Literal["cg", "bicgstab", "gmres"]
"""Iterative method used by :func:`implicit_solve`."""

Linearization = Callable[..., Callable[[Tensor], Tensor]]
"""
``linearize(*params) -> (x -> A x)``: the operator for fixed arguments,
which may reuse work between products (e.g. a cached pullback).
"""

_METHODS: dict[str, Callable[..., LinearSolveResult]] = {
    "cg": cg,
    "bicgstab": bicgstab,
    "gmres": gmres,
}


def _pack_options(
    rtol: float,
    atol: float,
    maxiter: int | None,
    vdims: int,
    early_exit: bool | None,
) -> tuple[tuple[str, Any], ...]:
    """Pack static solver options into a hashable key-value tuple."""
    return (
        ("rtol", rtol),
        ("atol", atol),
        ("maxiter", maxiter),
        ("vdims", vdims),
        ("early_exit", early_exit),
    )


def _unsqueeze_vdims(tensor: Tensor, vdims: int) -> Tensor:
    """Append ``vdims`` trailing size-1 dimensions to a batch-shaped tensor."""
    for _ in range(vdims):
        tensor = tensor.unsqueeze(-1)

    return tensor


def _converged_mask(status: Tensor, vdims: int) -> Tensor:
    """Convergence mask broadcastable to vector tensors (Dynamo-safe)."""
    # Avoid `LinearSolveResult.converged`, which Dynamo (PyTorch 2.7) does
    # not trace.
    return _unsqueeze_vdims(status == STATUS_CONVERGED, vdims)


def _transpose(matvec: Operator) -> Operator:
    """
    Transposed operator ``v -> A^T v`` of the linear operator ``matvec``,
    as the pullback of ``matvec`` with respect to its first argument.
    """

    def rmatvec(v: Tensor, *params: Any) -> Tensor:
        # `matvec` is linear in `x`, so the pullback at any point is A^T.
        pullback = torch.func.vjp(
            lambda x: matvec(x, *params), torch.zeros_like(v)
        )[1]
        return pullback(v)[0]

    return rmatvec


def _vmapped(fn: Operator, dims: tuple[Any, ...]) -> Operator:
    """Operator acting on a leading ``vmap`` dimension of its arguments."""
    return torch.vmap(fn, in_dims=(0, *dims))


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


@dataclass(frozen=True)
class _LinearSystem:
    """Static (non-tensor) description of a linear system and its solver."""

    matvec: Operator
    rmatvec: Operator
    method: Callable[..., LinearSolveResult]
    transpose_method: Callable[..., LinearSolveResult]
    preconditioner: Operator | None
    transpose_preconditioner: Operator | None
    linearize: Linearization | None
    rlinearize: Linearization | None
    options: tuple[tuple[str, Any], ...]
    derivative_options: tuple[tuple[str, Any], ...] | None = None
    fast_matvec: Operator | None = None
    fast_rmatvec: Operator | None = None
    refinement: tuple[float, int, bool] = (1e-5, 5, False)
    solver_matvec: Operator | None = None
    """
    Optional operator passed to ``method`` in place of ``matvec`` (kept for
    transposed solves, like ``operators``), so ``matvec`` can stay bordered
    for implicit differentiation and refinement residuals while the solver
    runs directly on the unbordered operator.
    """
    operators: tuple[tuple[str, Operator], ...] = ()
    """
    Further operators of the method, passed to it by keyword with the
    arguments of ``matvec`` and ``vmap``-ped like it. They are kept for the
    transposed systems, so they must be the same for the transposed
    operator: e.g. the ``residual_scale`` of
    :func:`~tad_mctc.storch.linsolve.krylov.projected_cg`.
    """

    def transposed(self) -> _LinearSystem:
        """The system with the transposed operator."""
        return replace(
            self,
            matvec=self.rmatvec,
            rmatvec=self.matvec,
            method=self.transpose_method,
            transpose_method=self.method,
            preconditioner=self.transpose_preconditioner,
            transpose_preconditioner=self.preconditioner,
            linearize=self.rlinearize,
            rlinearize=self.linearize,
            fast_matvec=self.fast_rmatvec,
            fast_rmatvec=self.fast_matvec,
        )

    def batched(self, dims: tuple[Any, ...]) -> _LinearSystem:
        """
        The system for a leading batch dimension of the vectors and the
        given batch dimensions (or ``None``) of the operator arguments.
        """
        return replace(
            self,
            matvec=_vmapped(self.matvec, dims),
            rmatvec=_vmapped(self.rmatvec, dims),
            preconditioner=(
                None
                if self.preconditioner is None
                else _vmapped(self.preconditioner, dims)
            ),
            transpose_preconditioner=(
                None
                if self.transpose_preconditioner is None
                else _vmapped(self.transpose_preconditioner, dims)
            ),
            # A shared factory can run once on ordinary arguments. A
            # mapped factory would return per-system Python closures,
            # which cannot cross the public vmap output boundary.
            linearize=_batched_linearization(self.linearize, dims),
            rlinearize=_batched_linearization(self.rlinearize, dims),
            fast_matvec=(
                None
                if self.fast_matvec is None
                else _vmapped(self.fast_matvec, dims)
            ),
            fast_rmatvec=(
                None
                if self.fast_rmatvec is None
                else _vmapped(self.fast_rmatvec, dims)
            ),
            solver_matvec=(
                None
                if self.solver_matvec is None
                else _vmapped(self.solver_matvec, dims)
            ),
            operators=tuple(
                (name, _vmapped(op, dims)) for name, op in self.operators
            ),
        )

    def solve(
        self, rhs: Tensor, params: tuple[Any, ...], x0: Tensor | None = None
    ) -> LinearSolveResult:
        """Solve on detached inputs and attach the implicit derivatives."""
        with torch.no_grad():
            detached = tuple(_detach(p) for p in params)
            rhs_value = rhs.detach()
            initial = None if x0 is None else x0.detach()

            # Promote mapped dimensions before entering numerical control
            # flow. Compilation keeps the existing fixed-budget path.
            values = (rhs_value, initial, *detached)
            mapped = not is_compiling() and any(
                is_vmapped(value)
                for value in values
                if isinstance(value, Tensor)
            )
            # Keep the original mapped numerical path when promoting it
            # would discard a per-system cache. Fewer iterations can be
            # slower if every product must rebuild an expensive operator.
            preserve_cache = (
                mapped
                and self.linearize is not None
                and self.fast_matvec is None
                and any(
                    is_vmapped(value)
                    for value in detached
                    if isinstance(value, Tensor)
                )
            )
            if mapped and not preserve_cache:
                result = LinearSolveResult(
                    *_BatchedNumericalSolve.apply(
                        rhs_value, initial, self, *detached
                    )
                )
            else:
                result = self.numerical(rhs_value, detached, initial)

            # Replace non-finite iterates of failed lanes with zero before
            # saving/returning the primal solution so a failed lane's raw
            # NaN/inf iterate cannot produce `0 * NaN` in shared-parameter
            # pullbacks or downstream pre-mask ops. Finite partial iterates
            # and all diagnostics remain untouched.
            converged = _converged_mask(
                result.status, dict(self.options)["vdims"]
            )
            safe_solution = torch.where(
                converged | torch.isfinite(result.solution),
                result.solution,
                torch.zeros_like(result.solution),
            )

        # Not `result._replace`, which Dynamo (PyTorch 2.7) does not trace
        return LinearSolveResult(
            solution=self.attach(safe_solution, rhs, params),
            residual=result.residual,
            target=result.target,
            iterations=result.iterations,
            status=result.status,
            refinement_status=result.refinement_status,
            fallback_iterations=result.fallback_iterations,
        )

    def numerical(
        self, rhs: Tensor, params: tuple[Any, ...], x0: Tensor | None
    ) -> LinearSolveResult:
        """Evaluate the detached iteration without attaching derivatives."""
        matvec = self.matvec
        if self.linearize is not None:
            operator = self.linearize(*params)

            def matvec(x: Tensor, *_: Any) -> Tensor:
                return operator(x)

        if self.fast_matvec is not None:
            return _refine(self, matvec, rhs, params, x0)

        solve_op = matvec if self.solver_matvec is None else self.solver_matvec
        return self.method(
            solve_op,
            rhs,
            *params,
            x0=x0,
            preconditioner=self.preconditioner,
            **dict(self.options + self.operators),
        )

    def attach(
        self, solution: Tensor, rhs: Tensor, params: tuple[Any, ...]
    ) -> Tensor:
        """Attach the implicit derivatives to a (detached) solution."""
        if is_compiling():  # pragma: no cover - Dynamo-traced
            reject_forward_mode("implicit_solve", rhs, *params)
            # Under `torch.compile`, `jacrev` returns zero gradients for an
            # input of the compiled function that reaches the Function
            # directly and is unused by its `forward` (PyTorch 2.7 to 2.14).
            # A view avoids it.
            rhs = rhs.view_as(rhs)
            params = tuple(
                p.view_as(p) if isinstance(p, Tensor) else p for p in params
            )
            fn_cls = (
                _COMPILED_REVERSE_BY_ARITY[len(params)]
                if len(params) < len(_COMPILED_REVERSE_BY_ARITY)
                else _ImplicitLinearSolveReverse
            )
            return fn_cls.apply(solution, rhs, self, *params)

        return _ImplicitLinearSolve.apply(solution, rhs, self, *params)

    def derivative(self, rhs: Tensor, params: tuple[Any, ...]) -> Tensor:
        """
        Solution of a derivative system, NaN for systems that did not
        converge.
        """
        solver = (
            self
            if self.derivative_options is None
            else replace(self, options=self.derivative_options)
        )
        result = solver.solve(rhs, params)
        converged = _converged_mask(
            result.status, dict(solver.options)["vdims"]
        )
        return mask_converged(result.solution, converged)


class _BatchedNumericalSolve(torch.autograd.Function):
    """
    Move mapped numerical inputs into explicit solver batch dimensions.

    Only detached values cross this boundary. The public Function.vmap rule
    removes one mapping level at a time, including nested/non-leading maps;
    operators retain their original per-system shapes through vmap. Once
    the convergence masks are ordinary tensors, the unchanged Krylov and
    refinement loops can inspect them and stop when every lane is inactive.
    Implicit derivatives are attached separately by _LinearSystem.solve.
    """

    @staticmethod
    def forward(
        rhs: Tensor, x0: Tensor | None, system: _LinearSystem, *params: Any
    ) -> tuple[Tensor | None, ...]:
        return tuple(system.numerical(rhs, params, x0))

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor | None, ...]
    ) -> None:
        ctx.mark_non_differentiable(
            *(value for value in output if isinstance(value, Tensor))
        )

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[Any, ...],
        rhs: Tensor,
        x0: Tensor | None,
        system: _LinearSystem,
        *params: Any,
    ) -> tuple[tuple[Tensor | None, ...], tuple[int | None, ...]]:
        def front(value: Tensor, dim: int | None) -> Tensor:
            if dim is None:
                return value.expand(info.batch_size, *value.shape)
            return value.movedim(dim, 0)

        rhs = front(rhs, in_dims[0])
        initial = None if x0 is None else front(x0, in_dims[1])
        batched = system.batched(tuple(in_dims[3:]))
        result = _BatchedNumericalSolve.apply(rhs, initial, batched, *params)
        return result, tuple(
            0 if isinstance(value, Tensor) else None for value in result
        )


def _refine(
    system: _LinearSystem,
    matvec: Operator,
    rhs: Tensor,
    params: tuple[Any, ...],
    x0: Tensor | None,
) -> LinearSolveResult:
    """
    Iterative refinement: the corrections are solved with the fast
    operator to the inner tolerance, the residuals are those of
    ``matvec``, which decides convergence. A correction that does not
    reduce the residual is rejected and the system stops (stagnation; a
    breakdown if the inner solve broke down). With the fallback, the
    systems that did not converge are then solved with ``matvec``, from
    where the refinement stopped.
    """
    assert system.fast_matvec is not None
    options = dict(system.options)
    operators = dict(system.operators)
    vdims = options["vdims"]
    inner_rtol, steps, fallback = system.refinement

    x = torch.zeros_like(rhs) if x0 is None else x0
    residual = rhs if x0 is None else rhs - matvec(x, *params)
    norm = vnorm(residual, vdims)
    target = convergence_target(rhs, options["rtol"], options["atol"], vdims)

    active = norm > target
    breakdown = torch.zeros_like(active)
    stagnation = torch.zeros_like(active)
    iterations = torch.zeros_like(active, dtype=torch.int64)

    exit_early = _exit_early(active, options["early_exit"])
    for _ in range(steps + 1):
        if exit_early and not bool(active.any()):
            break

        inner = system.method(
            system.fast_matvec,
            residual,
            *params,
            x0=None,
            preconditioner=system.preconditioner,
            **{**options, **operators, "rtol": inner_rtol, "atol": 0.0},
        )
        trial = x + inner.solution
        trial_residual = rhs - matvec(trial, *params)
        trial_norm = vnorm(trial_residual, vdims)

        worse = active & ~(trial_norm < norm)
        failed = worse & _unsqueeze_vdims(
            inner.status == STATUS_BREAKDOWN, vdims
        )
        breakdown = breakdown | failed
        stagnation = stagnation | (worse & ~failed)
        accept = active & ~worse

        x = torch.where(accept, trial, x)
        residual = torch.where(accept, trial_residual, residual)
        norm = torch.where(accept, trial_norm, norm)
        iterations = iterations + torch.where(
            active, _unsqueeze_vdims(inner.iterations, vdims), 0
        )
        active = accept & (norm > target)

    refined = finalize(
        x, norm, target, iterations, breakdown, vdims, stagnation
    )
    extra = torch.zeros_like(iterations)
    retry = norm > target
    if fallback and (not exit_early or bool(retry.any())):
        solve_op = (
            matvec if system.solver_matvec is None else system.solver_matvec
        )
        exact = system.method(
            solve_op,
            rhs,
            *params,
            x0=x,
            preconditioner=system.preconditioner,
            **options,
            **operators,
        )
        x = torch.where(retry, exact.solution, x)
        norm = torch.where(retry, _unsqueeze_vdims(exact.residual, vdims), norm)
        extra = torch.where(retry, _unsqueeze_vdims(exact.iterations, vdims), 0)
        iterations = iterations + extra
        status = _unsqueeze_vdims(exact.status, vdims)
        breakdown = torch.where(retry, status == STATUS_BREAKDOWN, breakdown)
        stagnation = torch.where(retry, status == STATUS_STAGNATED, stagnation)

    result = finalize(x, norm, target, iterations, breakdown, vdims, stagnation)
    for _ in range(vdims):
        extra = extra.squeeze(-1)
    return LinearSolveResult(
        solution=result.solution,
        residual=result.residual,
        target=result.target,
        iterations=result.iterations,
        status=result.status,
        refinement_status=refined.status,
        fallback_iterations=extra,
    )


def _detach(value: Any) -> Any:
    return value.detach() if isinstance(value, Tensor) else value


def _unpack(ctx: Any) -> tuple[Tensor, tuple[Any, ...]]:
    """Saved solution and operator arguments of the Function context."""
    solution, *tensors = ctx.saved_tensors
    params = list(ctx.static_params)
    for i, tensor in zip(ctx.tensor_index, tensors):
        params[i] = tensor
    return solution, tuple(params)


def _is_differentiable(value: Any) -> bool:
    return isinstance(value, Tensor) and (
        value.is_floating_point() or value.is_complex()
    )


def _with_values(
    params: tuple[Any, ...], index: list[int], values: tuple[Any, ...]
) -> tuple[Any, ...]:
    """The operator arguments with the entries at `index` replaced."""
    full = list(params)
    for i, value in zip(index, values):
        full[i] = value
    return tuple(full)


class _ImplicitLinearSolveReverse(torch.autograd.Function):
    """
    Attach implicit reverse-mode derivatives to the (detached) solution of
    a linear system. The forward is the identity on the solution.
    """

    @staticmethod
    def forward(
        solution: Tensor, rhs: Tensor, system: _LinearSystem, *params: Any
    ) -> Tensor:
        return solution.clone()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        _, _, system, *params = inputs
        ctx.system = system

        # Tensors must be saved through `save_for_*`; other arguments are
        # static and kept on the context.
        ctx.tensor_index = [
            i for i, p in enumerate(params) if isinstance(p, Tensor)
        ]
        ctx.static_params = [
            None if isinstance(p, Tensor) else p for p in params
        ]
        tensors = [params[i] for i in ctx.tensor_index]

        # The output (not the detached input) is saved, so that higher
        # derivatives see the dependence of the solution on the inputs.
        ctx.save_for_backward(output, *tensors)
        ctx.save_for_forward(output, *tensors)

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad: Tensor
    ) -> tuple[Any, ...]:
        solution, params = _unpack(ctx)
        system: _LinearSystem = ctx.system

        # A^T lambda = grad
        adjoint = system.transposed().derivative(grad, params)

        # grad_p = -(d(A x)/dp)^T lambda
        index = [
            i
            for i, p in enumerate(params)
            if _is_differentiable(p) and ctx.needs_input_grad[3 + i]
        ]
        grads: list[Tensor | None] = [None] * len(params)
        if len(index) > 0:
            pullback = torch.func.vjp(
                lambda *v: system.matvec(
                    solution, *_with_values(params, index, v)
                ),
                *(params[i] for i in index),
            )[1]
            for i, g in zip(index, pullback(adjoint)):
                grads[i] = -g

        return (None, adjoint, None, *grads)

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[Any, ...],
        solution: Tensor,
        rhs: Tensor,
        system: _LinearSystem,
        *params: Any,
    ) -> tuple[Tensor, int]:
        # The `vmap` dimension becomes a leading batch dimension of the
        # vectors, and the operator is `vmap`-ped over it.
        def front(value: Tensor, dim: int | None) -> Tensor:
            if dim is None:
                return value.expand(info.batch_size, *value.shape)
            return value.movedim(dim, 0)

        solution = front(solution, in_dims[0])
        rhs = front(rhs, in_dims[1])
        batched = system.batched(tuple(in_dims[3:]))
        return batched.attach(solution, rhs, params), 0


class _ImplicitLinearSolve(_ImplicitLinearSolveReverse):
    """
    Attach implicit reverse- and forward-mode derivatives to the (detached)
    solution of a linear system.
    """

    @staticmethod
    @nested_jvp
    def jvp(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any,
        solution_dot: Tensor | None,
        rhs_dot: Tensor | None,
        system_dot: None,
        *params_dot: Tensor | None,
    ) -> Tensor:
        # The tangent of the detached primal solution is meaningless; the
        # solution is defined by the linear system alone.
        del solution_dot, system_dot

        solution, params = _unpack(ctx)
        return _tangent(ctx.system, solution, params, rhs_dot, params_dot)


# In PyTorch 2.7 to 2.14, Dynamo's no-grad `AutogradFunctionVariable.call_apply`
# decides whether to omit `ctx` via `len(args) - 1 == len(sig.parameters)`.
# A variadic `forward(solution, rhs, system, *params)` has 4 parameters and
# only matches `len(params) == 1`; for 0 or >= 2 params (including during
# `backward`'s own `derivative` solve), Dynamo passes `ctx` as `solution`.
# Fixed-arity subclasses built once at import time keep `len(sig.parameters)`
# equal to the exact argument count with zero dynamic tracing overhead.
def _make_compiled_reverse(arity: int) -> type[_ImplicitLinearSolveReverse]:
    def forward(solution: Tensor, *rest: Any) -> Tensor:
        del rest
        return solution.clone()

    names = ("solution", "rhs", "system", *(f"p{i}" for i in range(arity)))
    setattr(
        forward,
        "__signature__",
        inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in names
            ]
        ),
    )
    return type(
        f"_ImplicitLinearSolveReverse_{arity}",
        (_ImplicitLinearSolveReverse,),
        {"forward": staticmethod(forward)},
    )


_COMPILED_REVERSE_BY_ARITY: tuple[type[_ImplicitLinearSolveReverse], ...] = (
    tuple(_make_compiled_reverse(arity) for arity in range(9))
)


def _tangent(
    system: _LinearSystem,
    solution: Tensor,
    params: tuple[Any, ...],
    rhs_dot: Tensor | None,
    params_dot: tuple[Tensor | None, ...],
) -> Tensor:
    """Tangent of the solution, ``A x_dot = b_dot - A_dot x``."""
    tangent = (
        torch.zeros_like(solution)
        if rhs_dot is None
        else rhs_dot.expand_as(solution)
    )

    index = [
        i
        for i, (p, t) in enumerate(zip(params, params_dot))
        if _is_differentiable(p) and t is not None
    ]
    if len(index) > 0:
        primals = tuple(params[i] for i in index)
        tangents = tuple(params_dot[i] for i in index)

        def apply(*values: Tensor) -> Tensor:
            return system.matvec(solution, *_with_values(params, index, values))

        if peek_interpreter_stack() is None:
            # Inside `torch.autograd.forward_ad`, `torch.func.jvp` would be
            # nested forward-mode AD. The pullback is linear in the
            # cotangent; the pullback of the pullback is the JVP.
            out, pullback = torch.func.vjp(apply, *primals)[:2]
            double = torch.func.vjp(pullback, torch.zeros_like(out))[1]
            adot_x = double(tangents)[0]
        else:
            adot_x = torch.func.jvp(apply, primals, tangents)[1]
        tangent = tangent - adot_x

    return system.derivative(tangent, params)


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
    fast_matvec: Operator | None = None,
    fast_rmatvec: Operator | None = None,
    inner_rtol: float = 1e-5,
    refinements: int = 5,
    fallback: bool = False,
) -> LinearSolveResult:
    r"""
    Solve :math:`A(p)\,x = b` with implicitly defined derivatives.

    The solution is differentiable with respect to ``rhs`` and every tensor
    in ``params`` in reverse and forward mode and to any order, under
    ``torch.func.vmap``, ``jacrev`` and ``jacfwd``. The derivatives are
    those of the exact solution (see module docstring); differentiating
    through the iterations is avoided.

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
        Arguments of the operator. Floating point tensors receive gradients.
    method : {"cg", "bicgstab", "gmres"} | Callable[..., LinearSolveResult], optional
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
        Mapped solves retain shared-parameter caches. If operator
        parameters are mapped and no fast operator is given, the numerical
        solve keeps the original mapped execution and its fixed iteration
        budget to preserve the cache. With a fast operator, mapped factories
        are bypassed: public ``vmap`` cannot return per-system Python
        closures. Exact residual checks then use ``matvec``; benchmark
        expensive setup in that configuration. Implicit derivatives still
        use the original operator in every case.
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
        Loop exit policy, see :func:`~tad_mctc.storch.linsolve.cg`.
        Eager mapped numerical solves use ordinary batch dimensions, so
        the default can stop when every system is inactive. Compilation
        retains fixed-budget execution.
    fast_matvec : Callable[..., Tensor] | None, optional
        A cheaper approximation of the operator, e.g. one evaluated in
        float32 (:func:`~tad_mctc.storch.pairwise.pair_product` with
        ``dtype``). If given, every solve, including the derivative solves,
        is an iterative refinement: the method solves for corrections with
        ``fast_matvec`` to ``inner_rtol``, and the residuals and the
        convergence (``rtol``, ``atol``) are those of ``matvec``. The
        results therefore have the accuracy of ``matvec``, at one product
        of ``matvec`` per refinement step. A correction that does not
        reduce the residual stops the system as
        :data:`~tad_mctc.storch.linsolve.STATUS_STAGNATED` (the fast
        operator is too far from ``matvec``). The derivatives always use
        ``matvec``. Defaults to none.
    fast_rmatvec : Callable[..., Tensor] | None, optional
        Transposed fast operator. Defaults to ``fast_matvec`` for symmetric
        operators and to its pullback otherwise.
    inner_rtol : float, optional
        Relative tolerance of the solves with ``fast_matvec``. It must be
        attainable with the fast operator: about ``1e-5`` for float32
        products. Defaults to ``1e-5``.
    refinements : int, optional
        Maximum number of corrections after the first fast solve. Defaults
        to ``5``.
    fallback : bool, optional
        With ``fast_matvec``, solve the systems that the refinement does
        not converge with ``matvec``, from where it stopped, instead of
        reporting them (e.g. if the fast operator is not positive definite
        where ``matvec`` is). This applies to the derivative solves as well.
        It is a retry with the same method and preconditioner, not a
        guarantee: it fails as well where they do not suit ``matvec``. The
        status is that of the final solve; the result reports the status of
        the refinement and the iterations of the fallback separately
        (:attr:`~LinearSolveResult.refinement_status`,
        :attr:`~LinearSolveResult.fallback_iterations`). Where the solves
        cannot stop early (``early_exit=False`` or ``torch.compile``), the
        solve with ``matvec`` always runs, for ``maxiter`` products.
        Defaults to ``False``.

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
        Unknown method, or a negative number of refinements.
    DtypeError
        ``rhs`` or ``x0`` is not real floating point.
    NotImplementedError
        Forward-mode derivatives inside ``torch.compile``.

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
    return _implicit_solve(
        matvec,
        rhs,
        params,
        method=method,
        rmatvec=rmatvec,
        symmetric=symmetric,
        preconditioner=preconditioner,
        transpose_preconditioner=transpose_preconditioner,
        linearize=linearize,
        rlinearize=rlinearize,
        x0=x0,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        derivative_rtol=derivative_rtol,
        derivative_atol=derivative_atol,
        derivative_maxiter=derivative_maxiter,
        vdims=vdims,
        early_exit=early_exit,
        fast_matvec=fast_matvec,
        fast_rmatvec=fast_rmatvec,
        inner_rtol=inner_rtol,
        refinements=refinements,
        fallback=fallback,
    )


def _implicit_solve(
    matvec: Operator,
    rhs: Tensor,
    params: tuple[Any, ...],
    *,
    method: Method | Callable[..., LinearSolveResult],
    rmatvec: Operator | None,
    symmetric: bool | None,
    preconditioner: Operator | None,
    transpose_preconditioner: Operator | None,
    linearize: Linearization | None,
    rlinearize: Linearization | None,
    x0: Tensor | None,
    rtol: float,
    atol: float,
    maxiter: int | None,
    derivative_rtol: float | None,
    derivative_atol: float | None,
    derivative_maxiter: int | None,
    vdims: int,
    early_exit: bool | None,
    fast_matvec: Operator | None,
    fast_rmatvec: Operator | None,
    inner_rtol: float,
    refinements: int,
    fallback: bool,
    solver_matvec: Operator | None = None,
    operators: tuple[tuple[str, Operator], ...] = (),
) -> LinearSolveResult:
    """
    :func:`implicit_solve`, with further operators of the method (see
    :attr:`_LinearSystem.operators`).
    """
    require_real("right-hand side", rhs)
    require_real("initial guess", x0)
    require_real_params(params)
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
    if fast_matvec is not None and fast_rmatvec is None:
        fast_rmatvec = fast_matvec if symmetric else _transpose(fast_matvec)
    if refinements < 0:
        raise ValueError(
            f"The number of refinements ({refinements}) is negative."
        )

    derivative_options: tuple[tuple[str, Any], ...] | None = None
    if (
        derivative_rtol is not None
        or derivative_atol is not None
        or derivative_maxiter is not None
    ):
        derivative_options = _pack_options(
            rtol if derivative_rtol is None else derivative_rtol,
            atol if derivative_atol is None else derivative_atol,
            maxiter if derivative_maxiter is None else derivative_maxiter,
            vdims,
            early_exit,
        )

    system = _LinearSystem(
        matvec=matvec,
        rmatvec=rmatvec,
        method=method,
        transpose_method=method,
        preconditioner=preconditioner,
        transpose_preconditioner=transpose_preconditioner,
        linearize=linearize,
        rlinearize=rlinearize,
        options=_pack_options(rtol, atol, maxiter, vdims, early_exit),
        derivative_options=derivative_options,
        fast_matvec=fast_matvec,
        fast_rmatvec=fast_rmatvec,
        refinement=(inner_rtol, refinements, fallback),
        solver_matvec=solver_matvec,
        operators=operators,
    )
    return system.solve(rhs, params, x0=x0)

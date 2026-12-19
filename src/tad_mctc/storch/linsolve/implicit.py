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
  :func:`~tad_mctc.tools.reject_forward_mode`. **Higher derivatives of
  compiled code are not supported** and cannot be rejected reliably: a
  nested derivative of a Function misses the dependence of its
  ``backward`` on saved tensors. From PyTorch 2.11 on,
  ``torch.compile(jacrev(jacrev(f)))`` is silently wrong with every backend
  (earlier versions raise). With AOTAutograd backends, transforms of a
  compiled function (``jacrev(torch.compile(f))``) and double backward
  raise. With the ``"eager"`` backend, double backward is silently wrong
  (PyTorch 2.7 to 2.14), and so are nested transforms of a compiled
  function (``jacrev(jacrev(torch.compile(f)))``, from PyTorch 2.11 on;
  first order is exact). Take higher derivatives in eager mode.
  Inputs of the compiled function are passed through a view, without which
  ``jacrev`` inside compiled code returns zero gradients for them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ...typing import Tensor
from ._common import Operator, require_real, require_real_params
from ._response import (
    Linearization,
    Method,
    SolveOptions,
    build_linear_system,
)
from .result import LinearSolveResult

__all__ = ["implicit_solve"]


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
    require_real("right-hand side", rhs)
    require_real("initial guess", x0)
    require_real_params(params)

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
    )
    return system.solve(rhs, params, x0=x0)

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
Linear Solve: Result
====================

Structured result of a linear solve and the status codes it reports.

All diagnostics are tensors with the batch shape of the right-hand side, so
that a result can be returned from ``torch.func.vmap`` and from code compiled
with ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ...autograd.checks import is_vmapped
from ...exceptions import ConvergenceError
from ...typing import Tensor
from ._mask import mask_converged

__all__ = [
    "ConstrainedSolveResult",
    "LinearSolveResult",
    "require_convergence",
    "STATUS_CONVERGED",
    "STATUS_NOT_CONVERGED",
    "STATUS_BREAKDOWN",
    "STATUS_NONFINITE",
    "STATUS_STAGNATED",
]


STATUS_CONVERGED = 0
"""The true residual satisfies the requested tolerance."""

STATUS_NOT_CONVERGED = 1
"""The iteration limit was reached without satisfying the tolerance."""

STATUS_BREAKDOWN = 2
"""
The method broke down before satisfying the tolerance, e.g. CG found a
direction of non-positive curvature (the operator is not positive definite).
"""

STATUS_NONFINITE = 3
"""The residual is not finite (NaN or infinite input or iterate)."""

STATUS_STAGNATED = 4
r"""
The true residual stopped decreasing before satisfying the tolerance:
usually, the tolerance is below the attainable accuracy of the dtype
(about :math:`\epsilon \|A\| \|x\|`), or the operator is singular.
"""


class LinearSolveResult(NamedTuple):
    """
    Solution and diagnostics of a linear solve ``A x = b``.

    The batch shape is the shape of the right-hand side without its trailing
    vector dimensions (see ``vdims`` of the solvers).
    """

    solution: Tensor
    """Solution ``x``, same shape as the right-hand side."""

    residual: Tensor
    """
    Norm of the true residual ``b - A x``, recomputed after the
    iteration (batch shape).
    """

    target: Tensor
    """Residual norm required for convergence (batch shape)."""

    iterations: Tensor
    """Number of iterations each system took (batch shape, ``int64``)."""

    status: Tensor
    """
    Status code of each system (batch shape, ``int64``), one of
    :data:`STATUS_CONVERGED`, :data:`STATUS_NOT_CONVERGED`,
    :data:`STATUS_BREAKDOWN`, :data:`STATUS_NONFINITE` or
    :data:`STATUS_STAGNATED`.
    """

    @property
    def converged(self) -> Tensor:
        """
        Whether each system converged (batch shape, ``bool``).

        Under ``torch.compile`` with PyTorch < 2.8, compare
        :attr:`status` with :data:`STATUS_CONVERGED` instead, since Dynamo
        does not trace this property.
        """
        return self.status == STATUS_CONVERGED


class ConstrainedSolveResult(NamedTuple):
    """
    Solution, Lagrange multipliers and diagnostics of a linear solve with
    equality constraints, ``A x + C^T mu = b`` and ``C x = d`` (see
    :func:`~tad_mctc.storch.linsolve.constrained_solve`).

    The diagnostics are those of the bordered system; the batch shape is the
    shape of the right-hand side without its last dimension.
    """

    solution: Tensor
    """Solution ``x``, shape ``(..., n)``."""

    multiplier: Tensor
    """Lagrange multipliers ``mu`` of the constraints, shape ``(..., m)``."""

    residual: Tensor
    """Norm of the true residual of the bordered system (batch shape)."""

    target: Tensor
    """
    Combined norm of the stationarity and constraint block targets (batch
    shape); convergence requires each block to meet its own target.
    """

    iterations: Tensor
    """Number of iterations each system took (batch shape, ``int64``)."""

    status: Tensor
    """
    Status code of each system (batch shape, ``int64``), see
    :attr:`LinearSolveResult.status`.
    """

    constraint_residual: Tensor
    """
    Norm of the constraint violation ``C x - d`` (batch shape). It is
    part of :attr:`residual`, and on its own at the level of rounding (the
    iterates are feasible): e.g. a check of a total charge independent of
    the stationarity block.
    """

    @property
    def converged(self) -> Tensor:
        """Whether each system converged (batch shape, ``bool``)."""
        return self.status == STATUS_CONVERGED


_STATUS_NAMES = {
    STATUS_NOT_CONVERGED: "iteration limit reached",
    STATUS_BREAKDOWN: "breakdown (operator not positive definite?)",
    STATUS_NONFINITE: "non-finite residual",
    STATUS_STAGNATED: (
        "stagnation (tolerance below the attainable accuracy, or a "
        "singular operator?)"
    ),
}


def converged_mask(status: Tensor, vdims: int = 0) -> Tensor:
    """
    Convergence mask broadcastable to vector tensors (Dynamo-safe).

    Parameters
    ----------
    status : Tensor
        Status code of each system.
    vdims : int, optional
        Number of vector dimensions of size one to append. Defaults to ``0``.

    Returns
    -------
    Tensor
        Boolean mask, ``True`` for converged systems.
    """
    # Avoid `LinearSolveResult.converged`, which Dynamo (PyTorch 2.7) does
    # not trace.
    mask = status == STATUS_CONVERGED
    for _ in range(vdims):
        mask = mask.unsqueeze(-1)
    return mask


def require_convergence(
    result: LinearSolveResult | ConstrainedSolveResult,
    vdims: int = 1,
    name: str = "Linear solve",
) -> Tensor:
    """
    Solution of a linear solve that must have converged.

    Outside of ``torch.func.vmap`` and ``torch.compile``, a system that did
    not converge raises. Under these transforms, the status cannot be
    inspected in Python, and the solution of every such system is replaced
    by NaN instead (fail-closed), while the other systems are unaffected.
    The output uses :func:`~tad_mctc.storch.linsolve.mask_converged`, whose
    active failed-system derivatives are NaN. A constant NaN branch of
    ``torch.where`` alone would incorrectly give zero derivatives.

    Select accepted systems before nonlinear downstream operations: even
    first derivatives can be contaminated if, for example, a square runs
    on NaNs before selecting valid entries. The nonlinear backward can
    produce ``0 * NaN`` before its cotangent reaches this mask. Computing
    finite intermediates and masking only the final output is another safe
    pattern. See :func:`~tad_mctc.storch.linsolve.mask_converged` for an example.

    For higher derivatives with shared inputs, select accepted outputs
    first or use ``vmap`` over per-system derivatives.
    Joint higher derivatives including failed outputs can propagate NaNs
    through ordinary ``0 * NaN`` operations outside the convergence mask.
    Compiled first reverse derivatives support ordinary batched tensors.
    Compiling a ``vmap`` around the mask is unsupported: Dynamo can inline
    the custom Function's forward and lose its derivative rules. Compiled
    forward mode and higher derivatives are unsupported as for implicit_solve.

    Parameters
    ----------
    result : LinearSolveResult | ConstrainedSolveResult
        Result of the solve.
    vdims : int, optional
        Number of trailing dimensions of the solution forming the vector.
        Defaults to ``1``.
    name : str, optional
        Name of the solve for the error message.

    Returns
    -------
    Tensor
        The solution.

    Raises
    ------
    ConvergenceError
        A system did not converge (not under ``vmap`` or ``torch.compile``).
    """
    if is_vmapped(result.status):
        return mask_converged(
            result.solution, converged_mask(result.status, vdims)
        )

    converged = result.status == STATUS_CONVERGED
    if not bool(converged.all()):
        failed = result.status[~converged]
        reasons = sorted({_STATUS_NAMES[int(c)] for c in failed.unique()})

        # The system furthest from its own target (NaN counts as worst).
        ratio = (result.residual / result.target).nan_to_num(torch.inf)
        worst = torch.where(converged, -torch.inf, ratio).argmax()
        residual = result.residual.flatten()[worst].item()
        target = result.target.flatten()[worst].item()

        raise ConvergenceError(
            f"{name} did not converge for {failed.numel()} of "
            f"{converged.numel()} system(s): {', '.join(reasons)}. "
            f"Worst system: residual {residual:.3e}, target "
            f"{target:.3e}."
        )

    return result.solution

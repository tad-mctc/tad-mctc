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
Linear Solve: Shared Validation, Vector Ops, and Loop Helpers
=============================================================

Internal utilities shared across Krylov solvers, constrained solves, dense
solves, and implicit response differentiation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ...autograd.unwrap import unwrap_all, without_transforms
from ...exceptions import DeviceError, DtypeError
from ...tools.compile import is_compiling
from ...typing import Tensor
from .result import (
    STATUS_BREAKDOWN,
    STATUS_CONVERGED,
    STATUS_NONFINITE,
    STATUS_NOT_CONVERGED,
    STATUS_STAGNATED,
    LinearSolveResult,
)

__all__ = [
    "Operator",
    "_EPS_MULTIPLIER",
    "any2_host",
    "check_image",
    "converged_mask",
    "convergence_target",
    "exit_early",
    "finalize",
    "require_like",
    "require_real",
    "require_real_params",
    "safe_divide",
    "vdot",
    "vnorm",
]

Operator = Callable[..., Tensor]
"""Linear operator ``matvec(x, *params) -> A x``."""

_EPS_MULTIPLIER = 10.0
"""
A relative tolerance below roundoff rejects useful solutions in low
precision. The relative tolerance is therefore never smaller than this
multiple of the machine epsilon of the dtype.
"""


def require_real(name: str, tensor: Tensor | None) -> None:
    """
    Raise unless ``tensor`` is ``None`` or real floating point.

    The solvers use real inner products and transposes, not adjoints, so
    their values and derivatives are wrong for complex tensors.
    """
    if tensor is not None and not tensor.is_floating_point():
        raise DtypeError(
            f"The {name} must be a real floating point tensor, not "
            f"{tensor.dtype}."
        )


def require_real_params(params: tuple[Any, ...]) -> None:
    """
    Raise for complex tensors among the parameters of an operator.

    Integer and boolean tensors are allowed as structural arguments (e.g.
    indices); they receive no derivatives.
    """
    for i, param in enumerate(params):
        if isinstance(param, Tensor) and param.is_complex():
            raise DtypeError(
                f"Parameter {i} of the operator is complex ({param.dtype}); "
                "only real tensors are supported."
            )


def require_like(
    name: str, tensor: Tensor, reference_name: str, reference: Tensor
) -> None:
    """
    Raise unless ``tensor`` has the dtype and device of ``reference``.

    Catches operators that return complex or mixed-precision results, also
    from tensors captured in a closure, before any iteration.
    """
    if tensor.dtype != reference.dtype:
        raise DtypeError(
            f"The {name} has dtype {tensor.dtype}, but the {reference_name} "
            f"has dtype {reference.dtype}."
        )
    if tensor.device != reference.device:
        raise DeviceError(
            f"The {name} is on device {tensor.device}, but the "
            f"{reference_name} is on device {reference.device}."
        )


def check_image(image: Tensor, rhs: Tensor) -> None:
    """Validate the first product of a linear operator against ``rhs``."""
    require_like("operator output", image, "right-hand side", rhs)
    if image.shape != rhs.shape:
        raise ValueError(
            f"The operator maps the right-hand side shape {tuple(rhs.shape)} "
            f"to {tuple(image.shape)}; it must preserve the shape."
        )


def vdot(a: Tensor, b: Tensor, vdims: int) -> Tensor:
    """
    Real inner product over the trailing ``vdims`` dimensions.

    The vector dimensions are kept (with size one) so that the result
    broadcasts against the vectors.
    """
    return torch.sum(a * b, dim=tuple(range(-vdims, 0)), keepdim=True)


def vnorm(a: Tensor, vdims: int) -> Tensor:
    """Euclidean norm over the trailing ``vdims`` dimensions (kept)."""
    return torch.linalg.vector_norm(
        a, dim=tuple(range(-vdims, 0)), keepdim=True
    )


def safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """
    Division that replaces a vanishing denominator by one.

    The affected lanes are either inactive or reported as breakdown by the
    caller; the replacement only keeps their values finite.
    """
    tiny = torch.finfo(denominator.dtype).tiny
    safe = torch.where(denominator.abs() > tiny, denominator, 1.0)
    return numerator / safe


def converged_mask(status: Tensor, vdims: int) -> Tensor:
    """Convergence mask broadcastable to vector tensors (Dynamo-safe)."""
    # Avoid `LinearSolveResult.converged`, which Dynamo (PyTorch 2.7) does
    # not trace.
    mask = status == STATUS_CONVERGED
    for _ in range(vdims):
        mask = mask.unsqueeze(-1)

    return mask


def convergence_target(
    rhs: Tensor, rtol: float, atol: float, vdims: int
) -> Tensor:
    r"""
    Residual norm required for convergence.

    .. math::

        \|b - A x\| \leq \mathrm{atol} +
        \max(\mathrm{rtol}, 10 \epsilon) \, \|b\|

    with the machine epsilon :math:`\epsilon` of the dtype of ``rhs``.
    """
    effective_rtol = max(rtol, _EPS_MULTIPLIER * torch.finfo(rhs.dtype).eps)
    return atol + effective_rtol * vnorm(rhs, vdims)


def exit_early(active: Tensor, policy: bool | None) -> bool:
    """
    Whether an iterative loop may stop once all systems are inactive.

    Stopping requires inspecting a tensor in Python, which breaks the graph
    under ``torch.compile``. Under ``vmap``, the values are read through the
    batching wrappers (see :func:`~tad_mctc.autograd.unwrap.host_any`).
    """
    if policy is None:
        return not (is_compiling() or active.device.type == "meta")

    return policy


def any2_host(first: Tensor, second: Tensor) -> tuple[bool, bool]:
    """
    Whether each boolean mask has any element set, read in one host sync.
    """
    with without_transforms():
        flags = torch.stack(
            (unwrap_all(first).any(), unwrap_all(second).any())
        ).tolist()
        return bool(flags[0]), bool(flags[1])


def finalize(
    solution: Tensor,
    residual: Tensor,
    target: Tensor,
    iterations: Tensor,
    breakdown: Tensor,
    vdims: int,
    stagnation: Tensor,
    *,
    converged: Tensor | None = None,
    finite: Tensor | None = None,
) -> LinearSolveResult:
    """
    Assemble the result from the true residual and the iteration state.

    The status is decided by the true residual: a lane that satisfies the
    tolerance is converged, even if the method flagged a breakdown on the
    way (e.g. a vanishing denominator after the residual already became
    zero).
    """
    dims = tuple(range(-vdims, 0))
    residual = residual.squeeze(dims) if vdims > 0 else residual
    target = target.squeeze(dims) if vdims > 0 else target
    breakdown = breakdown.squeeze(dims) if vdims > 0 else breakdown
    stagnation = stagnation.squeeze(dims) if vdims > 0 else stagnation
    iterations = iterations.squeeze(dims) if vdims > 0 else iterations

    if finite is None:
        finite = torch.isfinite(residual) & torch.isfinite(target)
    else:
        finite = finite.squeeze(dims) if vdims > 0 else finite

    if converged is None:
        converged = finite & (residual <= target)
    else:
        converged = converged.squeeze(dims) if vdims > 0 else converged

    status = torch.where(stagnation, STATUS_STAGNATED, STATUS_NOT_CONVERGED)
    status = torch.where(breakdown, STATUS_BREAKDOWN, status)
    status = torch.where(converged, STATUS_CONVERGED, status)
    status = torch.where(~finite, STATUS_NONFINITE, status)

    return LinearSolveResult(
        solution=solution,
        residual=residual,
        target=target,
        iterations=iterations,
        status=status,
    )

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

import math
from collections.abc import Callable
from typing import Any

import torch
from torch.utils import _pytree as pytree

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
    "EPS_MULTIPLIER",
    "Operator",
    "Unflatten",
    "any2_host",
    "check_image",
    "convergence_target",
    "exit_early",
    "finalize",
    "flatten_params",
    "guarded_divide",
    "keep_params",
    "require_like",
    "require_real",
    "require_real_params",
    "unit_scale",
    "vdot",
    "vnorm",
    "within_target",
]

Operator = Callable[..., Tensor]
"""Linear operator ``matvec(x, *params) -> A x``."""

Unflatten = Callable[[tuple[Any, ...]], tuple[Any, ...]]
"""
Puts one value for each leaf of the parameters of an operator back into the
containers of these parameters, see :func:`flatten_params`.
"""

EPS_MULTIPLIER = 10.0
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

    Parameters
    ----------
    name : str
        Name of the tensor, for the error message.
    tensor : Tensor | None
        Tensor to check.

    Raises
    ------
    DtypeError
        The tensor is not real floating point.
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

    Parameters
    ----------
    params : tuple[Any, ...]
        Arguments of the operator.

    Raises
    ------
    DtypeError
        A tensor is complex.
    """
    for i, param in enumerate(params):
        if isinstance(param, Tensor) and param.is_complex():
            raise DtypeError(
                f"Parameter {i} of the operator is complex ({param.dtype}); "
                "only real tensors are supported."
            )


def keep_params(params: tuple[Any, ...]) -> tuple[Any, ...]:
    """
    The :data:`Unflatten` of parameters without containers.

    Parameters
    ----------
    params : tuple[Any, ...]
        Arguments of an operator.

    Returns
    -------
    tuple[Any, ...]
        The same arguments.
    """
    return params


def flatten_params(
    params: tuple[Any, ...],
) -> tuple[tuple[Any, ...], Unflatten]:
    """
    Replace the containers among the parameters of an operator by their leaves.

    A ``torch.autograd.Function`` only tracks tensors that are arguments
    themselves. Tensors inside of a container (a tuple, a dictionary, or a
    :class:`~tad_mctc.tree.Node`) would silently get no derivatives.

    Parameters
    ----------
    params : tuple[Any, ...]
        Arguments of the operator.

    Returns
    -------
    tuple[tuple[Any, ...], Unflatten]
        The leaves of the parameters, and the function that restores the
        parameters from them.

    Raises
    ------
    DtypeError
        A complex tensor in a container requires gradients. Without, it is a
        constant.
    """
    if all(isinstance(param, Tensor) for param in params):
        return params, keep_params

    leaves, spec = pytree.tree_flatten(params)

    for leaf in leaves:
        if (
            isinstance(leaf, Tensor)
            and leaf.is_complex()
            and leaf.requires_grad
        ):
            raise DtypeError(
                "A complex tensor in a parameter of the operator requires "
                "gradients; only real tensors receive them."
            )

    def unflatten(values: tuple[Any, ...]) -> tuple[Any, ...]:
        return pytree.tree_unflatten(values, spec)

    return tuple(leaves), unflatten


def require_like(
    name: str, tensor: Tensor, reference_name: str, reference: Tensor
) -> None:
    """
    Raise unless ``tensor`` has the dtype and device of ``reference``.

    Catches operators that return complex or mixed-precision results, also
    from tensors captured in a closure, before any iteration.

    Parameters
    ----------
    name : str
        Name of the tensor, for the error message.
    tensor : Tensor
        Tensor to check.
    reference_name : str
        Name of the reference, for the error message.
    reference : Tensor
        Tensor with the expected dtype and device.

    Raises
    ------
    DtypeError
        The dtypes differ.
    DeviceError
        The devices differ.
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
    """
    Validate the first product of a linear operator against ``rhs``.

    Parameters
    ----------
    image : Tensor
        Output of the operator.
    rhs : Tensor
        Right-hand side the operator was applied to.

    Raises
    ------
    ValueError
        The operator does not preserve the shape.
    DtypeError
        The operator changes the dtype.
    DeviceError
        The operator changes the device.
    """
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

    Parameters
    ----------
    a, b : Tensor
        Vectors of the same shape.
    vdims : int
        Number of trailing dimensions forming the vector.

    Returns
    -------
    Tensor
        Inner products, with the vector dimensions of size one.
    """
    return torch.sum(a * b, dim=tuple(range(-vdims, 0)), keepdim=True)


def vnorm(a: Tensor, vdims: int) -> Tensor:
    """
    Euclidean norm over the trailing ``vdims`` dimensions (kept).

    Parameters
    ----------
    a : Tensor
        Vectors.
    vdims : int
        Number of trailing dimensions forming the vector.

    Returns
    -------
    Tensor
        Norms, with the vector dimensions of size one.
    """
    return torch.linalg.vector_norm(
        a, dim=tuple(range(-vdims, 0)), keepdim=True
    )


def within_target(res_norm: Tensor, target: Tensor) -> Tensor:
    """
    Whether ``res_norm <= target`` with both values finite.

    Parameters
    ----------
    res_norm : Tensor
        Residual norms.
    target : Tensor
        Residual norms required for convergence.

    Returns
    -------
    Tensor
        Boolean mask of the converged systems.
    """
    # A norm below a finite target is finite, and comparisons with NaN are false.
    return (res_norm <= target) & (target < math.inf)


def guarded_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """
    Division that replaces a vanishing denominator by one.

    The affected lanes are either inactive or reported as breakdown by the
    caller; the replacement only keeps their values finite.

    Parameters
    ----------
    numerator : Tensor
        Dividend.
    denominator : Tensor
        Divisor, replaced by one where it vanishes.

    Returns
    -------
    Tensor
        The quotient.
    """
    tiny = torch.finfo(denominator.dtype).tiny
    safe = torch.where(denominator.abs() > tiny, denominator, 1.0)
    return numerator / safe


def unit_scale(
    rhs: Tensor, residual: Tensor, atol: float | Tensor, vdims: int
) -> Tensor:
    """
    Factor that brings the vectors of each system to a size of about one.

    The solvers multiply elements of the residual with each other. In single
    precision, these products lose digits for elements below about ``1e-19``,
    and they vanish below ``1e-23``. The right-hand side of a derivative can
    be that small, e.g. if an atom is far away from all others.

    The factor is a power of two, so that multiplying by it does not round.

    Parameters
    ----------
    rhs : Tensor
        Right-hand side.
    residual : Tensor
        Residual of the initial guess.
    atol : float | Tensor
        Absolute tolerance, or that of each system.
    vdims : int
        Number of trailing dimensions forming the vector.

    Returns
    -------
    Tensor
        Factor of each system, with the vector dimensions of size one.
    """
    dims = tuple(range(-vdims, 0))
    info = torch.finfo(rhs.dtype)

    with torch.no_grad():
        size = torch.maximum(rhs.abs(), residual.abs()).sum(dims, True) + atol

        # With the margin to the limits of the dtype, an initial guess that is
        # much larger than the right-hand side does not overflow.
        size = size.nan_to_num(nan=1.0).clamp(info.tiny**0.8, info.max**0.8)
        return torch.exp2(-torch.floor(torch.log2(size)))


def convergence_target(
    rhs: Tensor, rtol: float, atol: float | Tensor, vdims: int
) -> Tensor:
    r"""
    Residual norm required for convergence.

    .. math::

        \|b - A x\| \leq \mathrm{atol} +
        \max(\mathrm{rtol}, 10 \epsilon) \, \|b\|

    with the machine epsilon :math:`\epsilon` of the dtype of ``rhs``.

    Parameters
    ----------
    rhs : Tensor
        Right-hand side.
    rtol : float
        Relative tolerance.
    atol : float | Tensor
        Absolute tolerance, or that of each system.
    vdims : int
        Number of trailing dimensions forming the vector.

    Returns
    -------
    Tensor
        Target of each system, with the vector dimensions of size one.
    """
    effective_rtol = max(rtol, EPS_MULTIPLIER * torch.finfo(rhs.dtype).eps)
    return atol + effective_rtol * vnorm(rhs, vdims)


def exit_early(active: Tensor, policy: bool | None) -> bool:
    """
    Whether an iterative loop may stop once all systems are inactive.

    Stopping requires inspecting a tensor in Python, which breaks the graph
    under ``torch.compile``. Under ``vmap``, the values are read through the
    batching wrappers (see :func:`~tad_mctc.autograd.unwrap.host_any`).

    Parameters
    ----------
    active : Tensor
        Mask of the systems that still iterate.
    policy : bool | None
        Choice of the caller. ``None`` stops early unless compiling or on the
        meta device.

    Returns
    -------
    bool
        ``True`` if the loop may inspect ``active``.
    """
    if policy is None:
        return not (is_compiling() or active.device.type == "meta")

    return policy


def any2_host(first: Tensor, second: Tensor) -> tuple[bool, bool]:
    """
    Whether each of two boolean masks has any element set.

    Both are read in one host sync.

    Parameters
    ----------
    first, second : Tensor
        Boolean masks.

    Returns
    -------
    tuple[bool, bool]
        One flag per mask.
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
    scale: Tensor | None = None,
    converged: Tensor | None = None,
    finite: Tensor | None = None,
) -> LinearSolveResult:
    """
    Assemble the result from the true residual and the iteration state.

    The status is decided by the true residual: a lane that satisfies the
    tolerance is converged, even if the method flagged a breakdown on the
    way (e.g. a vanishing denominator after the residual already became
    zero).

    Parameters
    ----------
    solution : Tensor
        Final iterate.
    residual : Tensor
        Norm of the true residual.
    target : Tensor
        Residual norm required for convergence.
    iterations : Tensor
        Number of iterations of each system.
    breakdown : Tensor
        Mask of the systems whose method broke down.
    vdims : int
        Number of trailing vector dimensions, which are squeezed from all
        diagnostics.
    stagnation : Tensor
        Mask of the systems that made no more progress.
    scale : Tensor | None, optional
        Factor by which the solution, the residual and the target are divided
        (see :func:`unit_scale`). Defaults to ``None``, i.e., one.
    converged : Tensor | None, optional
        Mask of the converged systems. Defaults to ``None``, i.e., decided by
        ``residual`` and ``target``.
    finite : Tensor | None, optional
        Mask of the systems with finite values. Defaults to ``None``, i.e.,
        decided by ``residual`` and ``target``.

    Returns
    -------
    LinearSolveResult
        Solution and diagnostics.
    """
    dims = tuple(range(-vdims, 0))
    residual = residual.squeeze(dims)
    target = target.squeeze(dims)
    breakdown = breakdown.squeeze(dims)
    stagnation = stagnation.squeeze(dims)
    iterations = iterations.squeeze(dims)

    if finite is None:
        finite = torch.isfinite(residual) & torch.isfinite(target)
    else:
        finite = finite.squeeze(dims)

    if converged is None:
        converged = finite & (residual <= target)
    else:
        converged = converged.squeeze(dims)

    status = torch.where(stagnation, STATUS_STAGNATED, STATUS_NOT_CONVERGED)
    status = torch.where(breakdown, STATUS_BREAKDOWN, status)
    status = torch.where(converged, STATUS_CONVERGED, status)
    status = torch.where(~finite, STATUS_NONFINITE, status)

    if scale is not None:
        solution = solution / scale
        scale = scale.squeeze(dims)
        residual, target = residual / scale, target / scale

    return LinearSolveResult(
        solution=solution,
        residual=residual,
        target=target,
        iterations=iterations,
        status=status,
    )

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
Autograd Utility: Gradcheck
===========================

Collection of utility functions for testing.
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import torch
from torch.autograd.gradcheck import gradcheck, gradgradcheck
from torch.func import jacfwd, jacrev, vmap

from ..typing import Callable, Tensor, TensorOrTensors
from . import _runtime

if TYPE_CHECKING:
    from ..io.structure import Structure

__all__ = [
    "dgradcheck",
    "dgradgradcheck",
    "dgradgradgradcheck",
    "jacfwd_matches_jacrev",
    "jacrev_matches_finite_diff",
    "no_vmap_fallback",
    "numgrad",
    "positions_gradchecker",
    "vmap_matches_loop",
]


FAST_MODE = True
"""Default for fast_mode argument (True)."""


def _wrap_gradcheck(
    gradcheck_func: Callable[..., bool],
    func: Callable[..., TensorOrTensors],
    diffvars: TensorOrTensors,
    **kwargs: Any,
) -> bool:
    fast_mode = kwargs.pop("fast_mode", FAST_MODE)
    try:
        return gradcheck_func(func, diffvars, fast_mode=fast_mode, **kwargs)
    finally:
        if isinstance(diffvars, Tensor):
            diffvars.detach_()
        else:
            for diffvar in diffvars:
                if isinstance(diffvar, Tensor):
                    diffvar.detach_()


def dgradcheck(
    func: Callable[..., TensorOrTensors],
    diffvars: TensorOrTensors,
    **kwargs: Any,
) -> bool:
    """
    Wrapper for `torch.autograd.gradcheck` that detaches the differentiated
    variables after the check.

    Parameters
    ----------
    func : Callable[..., TensorOrTensors]
        Forward function.
    diffvars : TensorOrTensors
        Variables w.r.t. which we differentiate.
    **kwargs : Any
        Additional arguments of :func:`torch.autograd.gradcheck`.

    Returns
    -------
    bool
        Status of check.
    """
    return _wrap_gradcheck(gradcheck, func, diffvars, **kwargs)


def dgradgradcheck(
    func: Callable[..., TensorOrTensors],
    diffvars: TensorOrTensors,
    **kwargs: Any,
) -> bool:
    """
    Wrapper for `torch.autograd.gradgradcheck` that detaches the differentiated
    variables after the check.

    Parameters
    ----------
    func : Callable[..., TensorOrTensors]
        Forward function.
    diffvars : TensorOrTensors
        Variables w.r.t. which we differentiate.
    **kwargs : Any
        Additional arguments of :func:`torch.autograd.gradgradcheck`.

    Returns
    -------
    bool
        Status of check.
    """
    return _wrap_gradcheck(gradgradcheck, func, diffvars, **kwargs)


def dgradgradgradcheck(
    func: Callable[..., Tensor],
    diffvars: Tensor | tuple[Tensor, ...],
    **kwargs: Any,
) -> bool:
    """
    Third-order check: `dgradgradcheck` of the gradient of `func`.

    The gradient of ``func(*diffvars).sum()`` with respect to ``diffvars``
    is built with ``create_graph=True`` and then checked to second order.

    Parameters
    ----------
    func : Callable[..., Tensor]
        Forward function.
    diffvars : Tensor | tuple[Tensor, ...]
        Variables w.r.t. which we differentiate.
    **kwargs : Any
        Passed on to :func:`dgradgradcheck`.

    Returns
    -------
    bool
        Status of check.
    """
    inputs = (diffvars,) if isinstance(diffvars, Tensor) else tuple(diffvars)

    def grad_fn(*args: Tensor) -> tuple[Tensor, ...]:
        out = func(*args)
        return torch.autograd.grad(out.sum(), args, create_graph=True)

    return dgradgradcheck(grad_fn, inputs, **kwargs)


def jacfwd_matches_jacrev(
    f: Callable[[Tensor], Tensor],
    x: Tensor,
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> bool:
    """
    Check that forward- and reverse-mode Jacobians agree.

    Parameters
    ----------
    f : Callable[[Tensor], Tensor]
        Differentiable function of a single tensor argument.
    x : Tensor
        Point at which the Jacobians are evaluated.
    atol : float, optional
        Absolute tolerance passed to `torch.allclose`. Defaults to `1e-10`.
    rtol : float, optional
        Relative tolerance passed to `torch.allclose`. Defaults to `1e-8`.

    Returns
    -------
    bool
        Whether the two Jacobians agree within tolerance.
    """
    jf = jacfwd(f)(x)
    assert isinstance(jf, Tensor)

    jr = jacrev(f)(x)
    assert isinstance(jr, Tensor)

    return torch.allclose(jf, jr, atol=atol, rtol=rtol)


@contextlib.contextmanager
def no_vmap_fallback() -> Generator[None, None, None]:
    """
    Make `vmap` raise instead of silently looping when an operation has no
    batching rule.

    Yields
    ------
    None
        Within the context, the vmap fallback is disabled.
    """
    with _runtime.disable_vmap_fallback():
        yield


def jacrev_matches_finite_diff(
    f: Callable[[Tensor], Tensor],
    x: Tensor,
    *,
    eps: float = 1.0e-4,
    atol: float = 1e-5,
) -> bool:
    """
    Check a `jacrev` Jacobian against a central finite-difference Jacobian,
    perturbing `x` element-wise.

    A 0-d `x` (a scalar parameter) takes the single-iteration case; a
    higher-rank `x` (e.g. a 3x3 lattice) loops over every index in its
    shape.

    Parameters
    ----------
    f : Callable[[Tensor], Tensor]
        Differentiable function of a single tensor argument.
    x : Tensor
        Point at which the Jacobian is evaluated.
    eps : float, optional
        Finite-difference step size. Defaults to `1.0e-4`.
    atol : float, optional
        Absolute tolerance passed to `torch.allclose`. Defaults to `1e-5`.

    Returns
    -------
    bool
        Whether the two Jacobians agree within `atol`.
    """
    jacobian = jacrev(f)(x)
    assert isinstance(jacobian, Tensor)

    numeric = torch.zeros_like(jacobian)

    for idx in itertools.product(*(range(s) for s in x.shape)):
        # Two copies, since `f` may return a view of its argument
        right, left = x.clone(), x.clone()
        right[idx] += eps
        left[idx] -= eps
        numeric[(...,) + idx] = (f(right) - f(left)) / (2 * eps)

    return torch.allclose(jacobian, numeric, atol=atol)


def numgrad(
    function: Callable[[Structure], Tensor],
    structure: Structure,
) -> Tensor:
    """
    Central-difference Jacobian of a per-atom quantity w.r.t. positions.

    Only ``structure.positions`` is perturbed; every other field (e.g.
    ``lattice``, for a periodic structure) is carried through unchanged on
    each perturbed copy, built with `Structure.replace`.

    Parameters
    ----------
    function : Callable[[Structure], Tensor]
        Forward function of a `Structure`, returning a ``(..., nat)``-shaped
        per-atom quantity (e.g. a coordination number).
    structure : Structure
        Structure at which the Jacobian is evaluated.

    Returns
    -------
    Tensor
        Numerical gradient, ``(..., nat, nat, 3)``: the first ``nat`` axis
        indexes ``function``'s output, the second indexes the perturbed atom.
    """
    numbers = structure.numbers
    nat = numbers.shape[-1]
    pos = structure.positions

    gradient = torch.zeros(
        (*numbers.shape[:-1], nat, nat, 3), dtype=pos.dtype, device=pos.device
    )

    # Central-difference truncation error shrinks as `step**2`, rounding
    # error grows as `eps/step`; the classic balance of the two is
    # `step ~ eps**(1/3)` (Numerical Recipes, ch. 5.7). Deriving it from
    # `pos`'s own dtype -- rather than a single value tuned for
    # `float64` -- keeps a `float32` call from picking a step so far
    # below `float32`'s ~1e-7 relative precision that `pos + step`
    # silently rounds back to `pos`.
    step = torch.finfo(pos.dtype).eps ** (1.0 / 3.0)

    for i in range(nat):
        for j in range(3):
            # Two copies, since `function` may return a view of the positions
            right, left = pos.clone(), pos.clone()
            right[..., i, j] += step
            left[..., i, j] -= step

            cnr = function(structure.replace(positions=right))
            cnl = function(structure.replace(positions=left))
            gradient[..., :, i, j] = 0.5 * (cnr - cnl) / step

    return gradient


def positions_gradchecker(
    function: Callable[[Structure], Tensor],
    structure: Structure,
) -> tuple[Callable[[Tensor], Tensor], Tensor]:
    """
    Prepare a gradient check of ``function`` w.r.t. positions.

    Every other field of ``structure`` is carried through unchanged, as in
    :func:`numgrad`.

    Parameters
    ----------
    function : Callable[[Structure], Tensor]
        Forward function of a `Structure`.
    structure : Structure
        Structure at which the gradient is checked.

    Returns
    -------
    tuple[Callable[[Tensor], Tensor], Tensor]
        ``function`` as a function of the positions alone, and a detached
        copy of ``structure.positions`` that requires gradients, for
        :func:`dgradcheck` and :func:`dgradgradcheck`.
    """

    def func(pos: Tensor) -> Tensor:
        return function(structure.replace(positions=pos))

    positions = structure.positions.detach().clone().requires_grad_(True)
    return func, positions


def vmap_matches_loop(
    f: Callable[[Tensor], Tensor],
    batch: Tensor,
    *,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> bool:
    """
    Check that `vmap(f)` over `batch` matches a plain Python loop.

    Parameters
    ----------
    f : Callable[[Tensor], Tensor]
        Function of a single tensor argument, applied per batch element.
    batch : Tensor
        Batch of inputs, stacked along the leading dimension.
    atol : float, optional
        Absolute tolerance passed to `torch.testing.assert_close`. Defaults
        to `1e-12`.
    rtol : float, optional
        Relative tolerance passed to `torch.testing.assert_close`. Defaults
        to `0.0`.

    Returns
    -------
    bool
        Always `True`, so that `assert vmap_matches_loop(...)` reads as a
        check.

    Raises
    ------
    AssertionError
        If the vmapped and looped results differ beyond the tolerances. The
        message gives the number of mismatched elements and the largest
        absolute and relative difference.
    """
    batched: Tensor = vmap(f)(batch)
    looped = torch.stack([f(x) for x in batch])
    torch.testing.assert_close(batched, looped, atol=atol, rtol=rtol)
    return True

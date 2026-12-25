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
Neighbour search: Smooth cutoff switching
=========================================

Smooth :math:`C^2` switching functions for tapering pairwise and three-body
real-space interactions to zero at a cutoff radius.
"""

from __future__ import annotations

import torch

from ..typing import Tensor

__all__ = ["smooth_cutoff"]


def smooth_cutoff(distance: Tensor, cutoff: float, width: float) -> Tensor:
    r"""
    Quintic :math:`C^2` smooth switch-off of a contribution at a real-space
    ``cutoff``, matching ``s-dftd3``'s ``smooth_cutoff``: ``1`` for
    ``distance <= cutoff - width``, ``0`` for ``distance >= cutoff``, and

    .. math::

        s(r) = x^3 \left(10 - 15 x + 6 x^2\right), \qquad
        x = \operatorname{clamp}\!\left(
            \frac{R_{\mathrm{cut}} - r}{w},\, 0,\, 1
        \right)

    in between, with vanishing first and second derivatives at both edges.

    A ``width`` of zero, or of at least ``cutoff``, acts as a hard cutoff where
    the switch returns ``1`` everywhere; pairs beyond ``cutoff`` are masked by
    the caller. Because ``cutoff`` and ``width`` are plain floats, the branch
    is static under :func:`torch.compile` and :func:`torch.func.vmap`.

    Parameters
    ----------
    distance : Tensor
        Interatomic distances, in Bohr.
    cutoff : float
        Real-space cutoff, in Bohr.
    width : float
        Width of the switching region below ``cutoff``, in Bohr.

    Returns
    -------
    Tensor
        Switching weights of the same shape, dtype, and device as ``distance``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor import smooth_cutoff
    >>> r = torch.tensor([5.0, 8.0, 9.0, 10.0, 12.0], dtype=torch.double)
    >>> smooth_cutoff(r, cutoff=10.0, width=2.0).tolist()
    [1.0, 1.0, 0.5, 0.0, 0.0]
    """
    if width <= 0.0 or width >= cutoff:
        return torch.ones_like(distance)

    # Clamped, the polynomial is exactly the piecewise function: 1 for
    # `x >= 1` (inside the switching region) and 0 for `x <= 0`.
    x = torch.clamp((cutoff - distance) / width, min=0.0, max=1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))

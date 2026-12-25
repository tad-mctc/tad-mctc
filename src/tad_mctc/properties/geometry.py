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
Properties: Geometry
====================

Collection of utility functions for calculations related to the geometry of a
molecule. This includes:
- Bond angles
- Linear molecule detection
"""

from __future__ import annotations

import math

import torch

from .. import storch
from ..batch.mask import real_atoms, real_triples
from ..math import squared_norm
from ..typing import Tensor

__all__ = ["bond_angles", "is_linear"]


def bond_angles(numbers: Tensor, positions: Tensor) -> Tensor:
    """
    Calculate all bond angles. Also works for batched systems.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Tensor of bond angles of shape `(..., nat, nat, nat)`. The entry
        ``[..., i, j, k]`` is the angle at atom ``j`` in degrees, zero for
        padding and repeated atoms.
    """
    # masking utility to avoid NaN's
    mask = real_triples(numbers, mask_diagonal=True, mask_self=True)

    # Unit vectors from every central atom j to all atoms i
    vectors = positions.unsqueeze(-3) - positions.unsqueeze(-2)
    norm = storch.safe_sqrt(squared_norm(vectors))
    unit = storch.safe_divide(vectors, norm.unsqueeze(-1))
    # Shape: [..., N (j), N (i), 3]

    # Compute cos(theta) as dot product across the Cartesian axis, which takes
    # one matrix product per central atom: [..., N (j), N (i), N (k)]
    cos_theta = unit @ unit.mT

    # Handle potential numerical issues. The mask is the same for every order
    # of the three atoms.
    cos_theta = torch.where(mask, cos_theta, 0.0)
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)

    # Calculate bond angles in degrees and order them as (i, j, k)
    deg = torch.rad2deg(torch.acos(cos_theta))
    return torch.where(mask, deg, 0.0).transpose(-3, -2)


def is_linear(
    numbers: Tensor, positions: Tensor, atol: float = 1e-8, rtol: float = 1e-5
) -> Tensor:
    """
    Check if a molecule is linear, i.e. if all its atoms lie on one line.

    The line runs through the first atom and the atom farthest from it. All
    other atoms, seen from the first one, must lie in its direction (or in the
    opposite one) within a tolerance of ``atol + rtol * 180`` degrees.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    atol : float, optional
        Absolute tolerance for the angle in degrees. Defaults to 1e-8.
    rtol : float, optional
        Tolerance for the angle relative to 180 degrees. Defaults to 1e-5.

    Returns
    -------
    Tensor
        Boolean tensor of shape `(..., )` indicating if the molecule is linear.
    """
    real, positions = torch.broadcast_tensors(
        real_atoms(numbers).unsqueeze(-1), positions
    )

    # Without atoms, there is none that could be off the line.
    if real.shape[-2] == 0:
        return torch.ones_like(real[..., 0].all(dim=-1))

    # Vectors from the first real atom to all atoms, zero for padding
    first = real.to(torch.uint8).argmax(dim=-2, keepdim=True)
    vectors = torch.where(real, positions - positions.gather(-2, first), 0.0)
    dist_sq = squared_norm(vectors)

    # The line from the first atom to the one farthest from it
    far_sq, far = dist_sq.max(dim=-1, keepdim=True)
    line = vectors.gather(-2, far.unsqueeze(-1).expand_as(first))

    # |v x l| = |v| |l| sin(angle) is zero for angles of both 0 and 180
    # degrees. It is accurate for angles close to them, unlike their arc
    # cosine, which cannot resolve less than the square root of the precision.
    cross = torch.linalg.cross(vectors, line.expand_as(vectors))
    sin_tol = math.sin(math.radians(min(atol + rtol * 180.0, 90.0)))

    # Only if this holds for all atoms, the molecule is linear.
    return (squared_norm(cross) <= sin_tol**2 * dist_sq * far_sq).all(dim=-1)

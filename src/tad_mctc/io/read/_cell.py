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
I/O Read: Cell Parameters (internal)
=====================================

Shared periodic-cell construction helpers for structure readers:

- :func:`cell_to_lattice`: mctc-lib's ``cell_to_dlat``/``cell_to_dvol``,
  building triclinic lattice vectors from ``(a, b, c, alpha, beta, gamma)``
  with lengths in bohr and angles in degrees.
- :func:`periodic_mask`: boolean ``(3,)`` periodicity mask for 1D/2D/3D
  partial-periodicity formats (FHI-aims, Turbomole).
"""

from __future__ import annotations

import math

import torch

from ...exceptions import StructureError
from ...typing import DD, Tensor

__all__: list[str] = []


def cell_to_lattice(
    cellpar: tuple[float, float, float, float, float, float],
    dd: DD,
) -> Tensor:
    """
    Build lattice vectors from cell parameters.

    Follows mctc-lib's ``cell_to_dlat``/``cell_to_dvol``.

    Parameters
    ----------
    cellpar : tuple[float, float, float, float, float, float]
        Lengths ``(a, b, c)`` in bohr and angles ``(alpha, beta, gamma)`` in
        degrees.
    dd : DD
        Device and dtype of the lattice.

    Returns
    -------
    Tensor
        Lattice vectors as rows, shape ``(3, 3)``, in bohr.

    Raises
    ------
    StructureError
        A length or the angle gamma is zero.
    """
    a, b, c, alpha_deg, beta_deg, gamma_deg = cellpar
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sin_g = math.sin(gamma)

    if 0.0 in (a, b, c, sin_g):
        raise StructureError(
            f"The lengths {cellpar[:3]} (in bohr) and angles {cellpar[3:]} do "
            "not span a cell."
        )

    vol2 = 1.0 - cos_a**2 - cos_b**2 - cos_g**2 + 2.0 * cos_a * cos_b * cos_g
    dvol = math.sqrt(abs(vol2)) * a * b * c
    if vol2 < 0.0:
        # mctc-lib's own comment: "this should not happen, but who knows"
        dvol = -dvol

    v1 = (a, 0.0, 0.0)
    v2 = (b * cos_g, b * sin_g, 0.0)
    v3 = (
        c * cos_b,
        c * (cos_a - cos_b * cos_g) / sin_g,
        dvol / (a * b * sin_g),
    )
    return torch.tensor([v1, v2, v3], **dd)


def periodic_mask(periodic_dims: int, device: torch.device | None) -> Tensor:
    """
    Boolean ``(3,)`` mask with the first ``periodic_dims`` axes ``True``.

    Parameters
    ----------
    periodic_dims : int
        Number of periodic axes, from 0 to 3.
    device : torch.device | None
        Device to store the tensor on.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(3,)``.
    """
    mask = torch.zeros(3, dtype=torch.bool, device=device)
    mask[:periodic_dims] = True
    return mask

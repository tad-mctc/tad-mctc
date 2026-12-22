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
Data: Electronegativities
=========================

Pauling electronegativities, used for the covalent coordination number.
"""

from __future__ import annotations

import torch

from ..typing import Tensor
from .table import build_table

__all__ = ["PAULING", "EEQBC2025_EN"]

# fmt: off
_PAULING_TO_RN: tuple[float, ...] = (
    0.00,  # None
    2.20, 3.00,  # H,He
    0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 4.50,  # Li-Ne
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 3.50,  # Na-Ar
    0.82, 1.00,  # K,Ca
    1.36, 1.54, 1.63, 1.66, 1.55,  # Sc-
    1.83, 1.88, 1.91, 1.90, 1.65,  # -Zn
    1.81, 2.01, 2.18, 2.55, 2.96, 3.00,  # Ga-Kr
    0.82, 0.95,  # Rb,Sr
    1.22, 1.33, 1.60, 2.16, 1.90,  # Y-
    2.20, 2.28, 2.20, 1.93, 1.69,  # -Cd
    1.78, 1.96, 2.05, 2.10, 2.66, 2.60,  # In-Xe
    0.79, 0.89,  # Cs,Ba
    1.10, 1.12, 1.13, 1.14, 1.15, 1.17, 1.18,  # La-Eu
    1.20, 1.21, 1.22, 1.23, 1.24, 1.25, 1.26,  # Gd-Yb
    1.27, 1.30, 1.50, 2.36, 1.90,  # Lu-
    2.20, 2.20, 2.28, 2.54, 2.00,  # -Hg
    1.62, 2.33, 2.02, 2.00, 2.20, 2.20,  # Tl-Rn
)

_PAULING: tuple[float, ...] = _PAULING_TO_RN + (
    0.79, 0.90,  # Fr,Ra
    1.10, 1.30, 1.50, 1.38, 1.36, 1.28, 1.30,  # Ac-Am
    1.30, 1.30, 1.30, 1.30, 1.30, 1.30, 1.30,  # Cm-No
    1.30,  # Lr
    # only dummies below
    1.50, 1.50, 1.50, 1.50,  # Rf-
    1.50, 1.50, 1.50, 1.50, 1.50,  # -Cn
    1.50, 1.50, 1.50, 1.50, 1.50, 1.50,  # Nh-Og
)

_EEQBC2025_EN_NORM = 3.98  # Pauling electronegativity of fluorine (Z = 9)
_EEQBC2025_EN: tuple[float, ...] = tuple(
    v / _EEQBC2025_EN_NORM
    for v in (
        _PAULING_TO_RN
        + (
            0.80, 0.90,  # Fr,Ra
            1.00, 1.10, 1.10, 1.10, 1.20, 1.20, 1.10,  # Ac-Am
            1.30, 1.20, 1.30, 1.30, 1.30, 1.30, 1.30,  # Cm-No
            1.20,  # Lr
        )
    )
)
# fmt: on


def PAULING(
    device: torch.device | None = None,
    dtype: torch.dtype | None = torch.double,
) -> Tensor:
    """
    Pauling electronegativities, used for the covalent coordination number.

    Parameters
    ----------
    device : torch.device | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Floating point data type of the tensor. Defaults to ``torch.double``.

    Returns
    -------
    Tensor
        Electronegativities of shape ``(119,)``, indexed by atomic number (index
        0 is a dummy entry).
    """
    return build_table(_PAULING, device=device, dtype=dtype)


def EEQBC2025_EN(
    device: torch.device | None = None,
    dtype: torch.dtype | None = torch.double,
) -> Tensor:
    """
    Fluorine-normalized electronegativities shared by the EEQBC2025
    (:data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc2025_en`) and g-xTB EEQBC
    (:data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc_gxtb_en`) coordination numbers,
    covering ``Z = 1`` to ``103`` (H--Lr) with a dummy ``0.0`` entry at
    ``Z = 0``.

    Constructed from :func:`PAULING` in four steps: restrict to ``Z <= 103``,
    set Th--Lr (``Z = 90`` to ``103``) to ``1.30``, apply the ten overrides
    for Fr (``0.80``), Ac (``1.00``), Th/Pa/U/Am (``1.10``), and Np/Pu/Bk/Lr
    (``1.20``), and divide by fluorine's Pauling electronegativity (``3.98``).
    See :mod:`tad_mctc.ncoord.eeqbc` for a comparison of both EEQBC
    parametrizations.

    Parameters
    ----------
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Floating-point precision of the returned tensor. Defaults to
        ``torch.double``.

    Returns
    -------
    Tensor
        Normalized electronegativities, shape ``(104,)``.
    """
    return build_table(_EEQBC2025_EN, device=device, dtype=dtype)

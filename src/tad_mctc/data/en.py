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

from ..typing import Sequence, Tensor

__all__ = ["PAULING", "EEQBC2025_EN"]

# fmt: off
_PAULING: tuple[float, ...] = (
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
    0.79, 0.90,  # Fr,Ra
    1.10, 1.30, 1.50, 1.38, 1.36, 1.28, 1.30,  # Ac-Am
    1.30, 1.30, 1.30, 1.30, 1.30, 1.30, 1.30,  # Cm-No
    1.30,  # Lr
    # only dummies below
    1.50, 1.50, 1.50, 1.50,  # Rf-
    1.50, 1.50, 1.50, 1.50, 1.50,  # -Cn
    1.50, 1.50, 1.50, 1.50, 1.50, 1.50,  # Nh-Og
)
# fmt: on

_EEQBC2025_MAX_Z = 103
_EEQBC2025_ACTINIDE_Z_START = 90  # Th
_EEQBC2025_ACTINIDE_DEFAULT_EN = 1.30
_EEQBC2025_EN_NORM = 3.98  # Pauling electronegativity of fluorine (Z = 9)
_EEQBC2025_EN_OVERRIDES: dict[int, float] = {
    87: 0.80,  # Fr
    89: 1.00,  # Ac
    90: 1.10,  # Th
    91: 1.10,  # Pa
    92: 1.10,  # U
    93: 1.20,  # Np
    94: 1.20,  # Pu
    95: 1.10,  # Am
    97: 1.20,  # Bk
    103: 1.20,  # Lr
}


def _build_eeqbc2025_en(
    pauling: Sequence[float] = _PAULING,
) -> tuple[float, ...]:
    """Build the fluorine-normalized EN table shared by EEQBC2025 and g-xTB."""
    # 1. Restrict to supported elements (Z = 0 dummy + Z = 1..103, H-Lr) and
    # 2. explicitly fill Th-Lr (Z = 90..103) with the actinide default so the
    #    table is structurally independent of pauling[90:].
    values = list(pauling[:_EEQBC2025_ACTINIDE_Z_START]) + [
        _EEQBC2025_ACTINIDE_DEFAULT_EN
    ] * (_EEQBC2025_MAX_Z + 1 - _EEQBC2025_ACTINIDE_Z_START)

    # 3. Apply the 10 upstream element-specific overrides.
    for z, en_val in _EEQBC2025_EN_OVERRIDES.items():
        values[z] = en_val

    # 4. Normalize by fluorine's Pauling electronegativity (3.98).
    return tuple(en_val / _EEQBC2025_EN_NORM for en_val in values)


_EEQBC2025_EN: tuple[float, ...] = _build_eeqbc2025_en()


def PAULING(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
) -> Tensor:
    """
    Pauling electronegativities, used for the covalent coordination number.
    """
    return torch.tensor(
        _PAULING, dtype=dtype, device=device, requires_grad=False
    )


def EEQBC2025_EN(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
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

    Identical in both upstream constructors:
    ``grimme-lab/multicharge`` at ``21be57d94b46525eda7b978c8116020580a8d444``
    (`param.f90 <https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param.f90#L107-L115>`__)
    and ``thfroitzheim/multicharge`` (branch ``eeqbc-gxtb``) at
    ``cefa92a17c708315b222d387df15d751ac75adea``
    (`param.f90 <https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param.f90#L111-L119>`__).
    See :mod:`tad_mctc.ncoord.eeqbc` for a comparison of all three EEQBC
    parametrizations.

    Parameters
    ----------
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.
    dtype : torch.dtype, optional
        Floating-point precision of the returned tensor. Defaults to
        ``torch.double``.

    Returns
    -------
    Tensor
        Normalized electronegativities, shape ``(104,)``.
    """
    return torch.tensor(
        _EEQBC2025_EN, dtype=dtype, device=device, requires_grad=False
    )

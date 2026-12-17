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
Data: Getter Functions
======================

Convenience functions for gathering cached atomic constants for a given tensor
of atomic numbers.
"""

from __future__ import annotations

import torch

from ..typing import Tensor
from ..units import GMOL2AU
from .hardness import GAM
from .mass import ATOMIC_MASS
from .radii import ATOMIC_RADII, VDW_PAIRWISE
from .table import lookup_table
from .zeff import ECORE, ZVALENCE

__all__ = [
    "get_atomic_masses",
    "get_atomic_radii",
    "get_ecore",
    "get_hardness",
    "get_vdw_pairwise",
    "get_zvalence",
]


def get_atomic_masses(
    numbers: Tensor,
    atomic_units: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get isotope-averaged atomic masses for all ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    atomic_units : bool, optional
        Flag for unit conversion. If ``True`` (default), the atomic masses
        will be returned in atomic units. If ``False``, the unit remains g/mol.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.double`` is
        used.

    Returns
    -------
    Tensor
        Atomic masses of shape ``(..., nat)``.
    """
    m = lookup_table(ATOMIC_MASS, numbers, device=device, dtype=dtype)
    return m if atomic_units else m / GMOL2AU


def get_atomic_radii(
    numbers: Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get atomic radii for all ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.double`` is
        used.

    Returns
    -------
    Tensor
        Atomic radii of shape ``(..., nat)``.
    """
    return lookup_table(ATOMIC_RADII, numbers, device=device, dtype=dtype)


def get_zvalence(
    numbers: Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get charge of valence shell for all ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.int8`` is used.

    Returns
    -------
    Tensor
        Charges of valence shell of atoms of shape ``(..., nat)``.
    """
    return lookup_table(ZVALENCE, numbers, device=device, dtype=dtype)


def get_ecore(
    numbers: Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get number of core electrons for all ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.int8`` is used.

    Returns
    -------
    Tensor
        Number of core electrons of shape ``(..., nat)``.
    """
    return lookup_table(ECORE, numbers, device=device, dtype=dtype)


def get_hardness(
    numbers: Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get hardness for all ``numbers``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.double`` is
        used.

    Returns
    -------
    Tensor
        Hardness values of shape ``(..., nat)``.
    """
    return lookup_table(GAM, numbers, device=device, dtype=dtype)


def get_vdw_pairwise(
    numbers: Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Get pair-wise van-der-Waals radii.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    device : torch.device | str | None, optional
        Device to store the tensor. If ``None`` (default), ``numbers.device``
        is used.
    dtype : torch.dtype | None, optional
        Data type of the tensor. If ``None`` (default), ``torch.double`` is
        used.

    Returns
    -------
    Tensor
        Pair-wise van-der-Waals radii of shape ``(..., nat, nat)``.
    """
    return lookup_table(VDW_PAIRWISE, numbers, device=device, dtype=dtype)

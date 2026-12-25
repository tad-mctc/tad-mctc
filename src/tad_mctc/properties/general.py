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
Properties: General
===================

Collection of functions for the calculation of molecular properties.
"""

from __future__ import annotations

import torch

from .. import storch, units
from ..batch import real_pairs
from ..data import pse
from ..math import einsum
from ..typing import Tensor

__all__ = [
    "center_of_mass",
    "enn",
    "inertia_moment",
    "positions_rel_com",
    "rot_consts",
    "sum_formula",
]


def enn(
    numbers: Tensor,
    positions: Tensor,
    cutoff: Tensor | float | int = 25.0,
) -> Tensor:
    """
    Calculate the nuclear repulsion energy.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    cutoff : Tensor | float | int, optional
        Cutoff distance for the nuclear repulsion energy. Defaults to
        ``25.0``.

    Returns
    -------
    Tensor
        Nuclear repulsion energy.
    """
    mask = real_pairs(numbers, mask_diagonal=True)
    distances = storch.cdist(positions)

    charges = numbers.to(device=positions.device, dtype=positions.dtype)
    charge_products = charges.unsqueeze(-1) * charges.unsqueeze(-2)

    within_cutoff = mask & (distances <= cutoff)
    contributions = torch.where(
        within_cutoff, storch.safe_divide(charge_products, distances), 0.0
    )

    return 0.5 * contributions.sum(dim=(-2, -1))


def sum_formula(numbers: Tensor) -> str:
    """
    Calculate the sum formula from atomic numbers (ignoring zero-padding).

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(nat,)``.

    Returns
    -------
    str
        Sum formula.
    """
    formula = ""

    unique, counts = torch.unique(numbers, return_counts=True)
    for u, c in zip(unique, counts):
        z = int(u)
        if z == 0:
            continue
        formula += pse.Z2S[z]
        if c > 1:
            formula += f"{int(c)}"

    return formula


def center_of_mass(masses: Tensor, positions: Tensor) -> Tensor:
    """
    Calculate the center of mass from the atomic coordinates and masses.

    Parameters
    ----------
    masses : Tensor
        Atomic masses for all atoms in the system of shape ``(..., nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Cartesian coordinates of center of mass of shape ``(..., 3)``.
    """
    s = storch.safe_reciprocal(torch.sum(masses, dim=-1))
    return einsum("...z,...zx,...->...x", masses, positions, s)


def positions_rel_com(masses: Tensor, positions: Tensor) -> Tensor:
    """
    Calculate positions relative to the center of mass.

    Parameters
    ----------
    masses : Tensor
        Atomic masses for all atoms in the system (shape: ``(..., nat)``).
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Cartesian coordinates relative to center of mass (shape:
        ``(..., nat, 3)``).
    """
    com = center_of_mass(masses, positions)
    return positions - com.unsqueeze(-2)


def inertia_moment(
    masses: Tensor,
    positions: Tensor,
    center_pa: bool = True,
    pos_already_com: bool = False,
) -> Tensor:
    """
    Calculate the inertia tensor of the molecule.

    Parameters
    ----------
    masses : Tensor
        Atomic masses for all atoms in the system (shape: ``(..., nat)``).
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).
    center_pa : bool, optional
        If ``True``, the tensor is centered relative to the principal axes,
        which prepares for rotational analysis. Defaults to ``True``.
    pos_already_com : bool, optional
        If ``True``, the positions are already centered at the center of mass.
        Defaults to ``False``.

    Returns
    -------
    Tensor
        Inertia tensor of shape ``(..., 3, 3)``.
    """
    if pos_already_com is False:
        positions = positions_rel_com(masses, positions)

    im = einsum("...m,...mx,...my->...xy", masses, positions, positions)

    if center_pa is True:
        # trace(im) * identity - im
        ident = torch.eye(3, device=im.device, dtype=im.dtype)
        trace = torch.diagonal(im, dim1=-2, dim2=-1).sum(-1)
        return trace[..., None, None] * ident - im
    return im


def rot_consts(masses: Tensor, positions: Tensor) -> Tensor:
    r"""
    Calculate the rotational constants from the inertia tensor.

    .. math::

        B = \frac{h}{8 \pi^2 c I} = \frac{\hbar}{4 \pi c I}

    Parameters
    ----------
    masses : Tensor
        Atomic masses for all atoms in the system (shape: ``(..., nat)``).
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``(..., nat, 3)``).

    Returns
    -------
    Tensor
        Rotational constants of shape ``(..., 3)``, in inverse bohr
        (atomic units of inverse length). Multiply by
        ``units.METER2AU * 1e-2`` to convert to the spectroscopic cm\
        :sup:`-1` unit. Zero for an axis without a moment of inertia, i.e.
        the axis of a linear molecule and all axes of an atom.
    """
    im = inertia_moment(masses, positions, center_pa=True)

    # Eigendecomposition yields the principal moments of inertia (w)
    # and the principal axes of rotation (_) of a molecule.
    w, _ = storch.eighb(im)

    # A moment of zero is only zero within the numerical noise, which grows
    # with the largest moment. For a single atom, all moments are noise: even
    # that of H2 is far above the lower bound (about 2e3).
    noise = 100 * torch.finfo(w.dtype).eps * w.amax(dim=-1, keepdim=True)
    rotates = w > noise.clamp(min=1e-3)

    # rotational constant in atomic units (hbar = 1)
    w = torch.where(rotates, w, 1.0)
    b = 1.0 / (4 * torch.pi * units.CODATA.c_au * w)

    return torch.where(rotates, b, 0.0)

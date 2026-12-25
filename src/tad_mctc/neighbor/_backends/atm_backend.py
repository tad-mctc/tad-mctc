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
ATM backend seam and shared CSR helpers
=======================================

Leaf module defining the :class:`ATMBackend` adapter protocol consumed by
:mod:`tad_mctc.neighbor.atm` and plain helpers shared by the CPU native
(:mod:`.native_atm`) and CUDA Triton (:mod:`.triton_atm`,
:mod:`.triton_tile_atm`) adapters.
"""

from __future__ import annotations

import math
from typing import Protocol, TypeVar

import torch

from ...typing import Tensor

__all__ = [
    "ATMBackend",
    "ATMSums",
    "cbrt_scale",
    "pack_csr_factors",
    "unpack_csr_sums",
]

_IndexT = TypeVar("_IndexT", contravariant=True)

ATMSums = tuple[Tensor, Tensor, Tensor | None]
"""
Raw backward sums ``(du, we, wx)`` matching the shape of ``(u, g, z)``;
``wx`` is ``None`` when undamped.
"""


class ATMBackend(Protocol[_IndexT]):
    """Fast first-order ATM kernel adapter (CPU native or CUDA Triton)."""

    def forward(
        self,
        index: _IndexT,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        /,
        *,
        fuse: bool,
    ) -> tuple[Tensor, ATMSums | None]:
        """
        Compute per-point ATM energies and optional fused backward sums.

        Parameters
        ----------
        index : _IndexT
            Index of the triangles.
        u : Tensor
            Squared side length of each entry.
        g : Tensor
            Strength factor of each entry; triangles with a zero factor are
            skipped.
        z : Tensor | None
            Damping factor of each entry, ``None`` for no damping.
        coefficient : float
            Coefficient ``b`` of the damping ``1 / (1 + b z z z)``.
        fuse : bool
            Also form the sums of the backward pass for weights of one.

        Returns
        -------
        tuple[Tensor, ATMSums | None]
            Energy of every point, and the backward sums, or ``None`` if they
            were not requested or the backend cannot form them here.
        """

    def backward(
        self,
        index: _IndexT,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        grad: Tensor,
        /,
    ) -> ATMSums:
        """
        Compute per-entry backward sums for point weights ``grad``.

        Parameters
        ----------
        index : _IndexT
            Index of the triangles.
        u : Tensor
            Squared side length of each entry.
        g : Tensor
            Strength factor of each entry; triangles with a zero factor are
            skipped.
        z : Tensor | None
            Damping factor of each entry, ``None`` for no damping.
        coefficient : float
            Coefficient ``b`` of the damping ``1 / (1 + b z z z)``.
        grad : Tensor
            Weight of each point, i.e., the cotangent of its energy.

        Returns
        -------
        ATMSums
            The sums ``(du, we, wx)`` of each entry.
        """


def cbrt_scale(coefficient: float) -> float:
    """
    Real signed cube root of the damping coefficient ``b``.

    It is folded into ``z`` so kernels damp by ``1 / (1 + z z z)`` without a
    multiplication.

    Parameters
    ----------
    coefficient : float
        The damping coefficient ``b``.

    Returns
    -------
    float
        The scale of ``z``.
    """
    return math.copysign(abs(coefficient) ** (1.0 / 3.0), coefficient)


def pack_csr_factors(
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    coefficient: float,
    *,
    need_inv_u: bool = True,
) -> Tensor:
    """
    Pack the factors ``(u, g, z, 1 / u)`` of the CSR entries.

    CSR kernels thereby read a side from one place, with the damping coefficient
    folded into ``z``.

    Parameters
    ----------
    u : Tensor
        Squared side lengths of shape ``(n_entry,)``.
    g : Tensor
        Strength factors of shape ``(n_entry,)``.
    z : Tensor | None
        Damping factors of shape ``(n_entry,)``, ``None`` for no damping.
    coefficient : float
        Coefficient ``b`` of the damping.
    need_inv_u : bool, optional
        Whether the kernel reads ``1 / u``; otherwise the last column repeats
        ``u``. Defaults to ``True``.

    Returns
    -------
    Tensor
        The packed factors, shape ``(n_entry, 4)``.
    """
    z_col = u if z is None else z * cbrt_scale(coefficient)
    inv_u = 1.0 / u if need_inv_u else u
    return torch.stack([u, g, z_col, inv_u], dim=1)


def unpack_csr_sums(sums: Tensor, *, damped: bool) -> ATMSums:
    """
    Split the packed backward sums of the CSR entries into columns.

    Parameters
    ----------
    sums : Tensor
        Packed sums of shape ``(n_entry, 2)``, or ``(n_entry, 3)`` with damping.
    damped : bool
        Whether the sums hold the column of the damping.

    Returns
    -------
    ATMSums
        Views ``(du, we, wx)`` of the columns, with ``wx`` being ``None``
        without damping.
    """
    return sums[:, 0], sums[:, 1], sums[:, 2] if damped else None

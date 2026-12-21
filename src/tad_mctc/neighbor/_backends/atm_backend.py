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
"""Raw backward sums ``(du, we, wx)`` matching the shape of ``(u, g, z)``;
``wx`` is ``None`` when undamped."""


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
        """Compute per-point ATM energies and optional fused backward sums."""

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
        """Compute per-entry backward sums for point weights ``grad``."""


def cbrt_scale(coefficient: float) -> float:
    """Real signed cube root of the damping coefficient ``b``, folded into
    ``z`` so kernels damp by ``1 / (1 + z z z)`` without a multiplication."""
    return math.copysign(abs(coefficient) ** (1.0 / 3.0), coefficient)


def pack_csr_factors(
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    coefficient: float,
    *,
    need_inv_u: bool = True,
) -> Tensor:
    """Pack CSR factors ``(u, g, z, 1 / u)`` into ``(n_entry, 4)`` so CSR
    kernels read a side from one place with the damping coefficient folded
    into ``z``."""
    z_col = u if z is None else z * cbrt_scale(coefficient)
    inv_u = 1.0 / u if need_inv_u else u
    return torch.stack([u, g, z_col, inv_u], dim=1)


def unpack_csr_sums(sums: Tensor, *, damped: bool) -> ATMSums:
    """Unpack packed CSR backward sums ``(n_entry, 2 | 3)`` into
    ``(du, we, wx)`` column views."""
    return sums[:, 0], sums[:, 1], sums[:, 2] if damped else None

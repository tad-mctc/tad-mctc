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
Batch Utility: Masks
====================

Functions for creating boolean masks that distinguish real atoms, pairs, and
triples from zero-padding entries.
"""

from __future__ import annotations

import torch

from ..typing import Tensor

__all__ = ["real_atoms", "real_pairs", "real_triples"]


def real_atoms(numbers: Tensor) -> Tensor:
    """
    Create a mask for atoms, discerning zero-padding and actual atoms.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms of shape ``(..., nat)``.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(..., nat)`` (``True`` for real atoms).
    """
    return numbers != 0


def real_pairs(numbers: Tensor, mask_diagonal: bool = True) -> Tensor:
    """
    Create a mask for atom pairs from atomic numbers, discerning zero-padding
    and actual atoms.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms of shape ``(..., nat)``.
    mask_diagonal : bool, optional
        Also mask the diagonal (self-pairs ``i == j``). Defaults to ``True``.

    Returns
    -------
    Tensor
        Boolean pair mask of shape ``(..., nat, nat)``.
    """
    real = real_atoms(numbers)
    mask = real.unsqueeze(-2) & real.unsqueeze(-1)
    if mask_diagonal:
        mask = mask & ~torch.diag_embed(torch.ones_like(real))
    return mask


def real_triples(
    numbers: Tensor, mask_diagonal: bool = True, mask_self: bool = True
) -> Tensor:
    """
    Create a mask for atom triples from atomic numbers, discerning zero-padding
    and actual atoms.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms of shape ``(..., nat)``.
    mask_diagonal : bool, optional
        Mask pairs with identical last two indices (``j == k``). Subsumed by
        ``mask_self=True``. Defaults to ``True``.
    mask_self : bool, optional
        Mask all triples where at least two indices are identical. Defaults to
        ``True``.

    Returns
    -------
    Tensor
        Boolean triple mask of shape ``(..., nat, nat, nat)``.
    """
    real = real_atoms(numbers)
    mask = (
        real[..., :, None, None]
        & real[..., None, :, None]
        & real[..., None, None, :]
    )
    if mask_self:
        ones = torch.ones(
            (*numbers.shape, numbers.shape[-1]),
            dtype=torch.bool,
            device=numbers.device,
        )
        mask = mask & ~torch.diag_embed(ones, dim1=-3, dim2=-2)
        mask = mask & ~torch.diag_embed(ones, dim1=-3, dim2=-1)
        mask = mask & ~torch.diag_embed(ones, dim1=-2, dim2=-1)
    elif mask_diagonal:
        ones = torch.ones(
            (*numbers.shape, numbers.shape[-1]),
            dtype=torch.bool,
            device=numbers.device,
        )
        mask = mask & ~torch.diag_embed(ones, dim1=-2, dim2=-1)

    return mask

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
Coordination number: Dense evaluation and shared pair masking
=============================================================

Internal dense all-pairs coordination-number evaluator (molecular and
periodic) plus the tiny species and cutoff-mask helpers shared with
:mod:`._sparse`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch

from ..autograd.native import reject_native_code
from ..batch import real_pairs
from ..io.structure import Structure
from ..math import squared_norm
from ..neighbor.images import (
    PeriodicImages,
    PeriodicShifts,
    build_periodic_shifts,
    periodic_images,
)
from ..typing import Tensor
from .count import CountingFunction

__all__ = [
    "PairWeightFunction",
    "masked_distance",
    "table_index",
    "cn_dense",
]

# `(en_i, en_j) -> Tensor`: the weight on atom j's count as it is added to
# cn[i]. Elementwise, so it broadcasts over pairs.
PairWeightFunction = Callable[[Tensor, Tensor], Tensor]


def table_index(numbers: Tensor) -> Tensor:
    """
    Map atomic numbers to per-element table indices.

    Padding atoms (``numbers == 0``) look up element 1, not 0: ``rcov[0] == 0``
    makes ``r0**norm_exp`` non-differentiable, so table Jacobians would turn
    non-finite even though the padded pairs are masked out by ``real_pairs``
    regardless of which species they resolve to here.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers of any shape.

    Returns
    -------
    Tensor
        Table indices, same shape as ``numbers``.
    """
    return torch.where(numbers == 0, 1, numbers)


def masked_distance(
    distance_squared: Tensor,
    valid: Tensor,
    cutoff: float,
) -> tuple[Tensor, Tensor]:
    """
    Cutoff mask and safe Euclidean distances with finite ``sqrt`` derivatives.

    Masking before ``sqrt`` avoids infinite derivatives at ``distance_squared
    == 0`` (self-pairs and padding slots).

    Parameters
    ----------
    distance_squared : Tensor
        Squared distances.
    valid : Tensor
        Boolean mask of the real pairs, broadcastable to ``distance_squared``.
    cutoff : float
        Real-space cutoff.

    Returns
    -------
    tuple[Tensor, Tensor]
        Mask of the valid pairs within the cutoff, and the distances, which are
        one for all other pairs.
    """
    # The square of an integer of NumPy would overflow.
    within_cutoff = valid & (distance_squared <= float(cutoff) ** 2)
    distance = torch.where(within_cutoff, distance_squared, 1.0).sqrt()
    return within_cutoff, distance


class _Images(NamedTuple):
    """
    Geometry the dense kernel sums over: every atom paired with every
    periodic image of every atom. A molecule is the special case of one
    zero translation.
    """

    positions: Tensor
    translations: Tensor | None
    valid: Tensor


def _dense_images(
    structure: Structure, shifts: PeriodicShifts | None, *, cutoff: float
) -> _Images | PeriodicImages:
    """Prepare molecule or periodic cell images for :func:`cn_dense`."""
    if structure.lattice is None:
        valid = real_pairs(structure.numbers, mask_diagonal=True).unsqueeze(-1)
        return _Images(structure.positions, None, valid)

    assert structure.periodic is not None
    if shifts is None:
        shifts = build_periodic_shifts(
            structure.lattice, structure.periodic, cutoff
        )
    return periodic_images(
        structure.numbers,
        structure.positions,
        structure.lattice,
        shifts.shifts,
        structure.periodic,
    )


def cn_dense(
    structure: Structure,
    shifts: PeriodicShifts | None,
    *,
    rcov: Tensor,
    en: Tensor | None,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
    cutoff: float,
) -> Tensor:
    """
    Dense coordination number over every real pair and periodic image.

    The same kernel, masked at ``cutoff``, serves molecules and cells, single or
    batched.

    Parameters
    ----------
    structure : Structure
        Single or batched structure.
    shifts : PeriodicShifts | None
        Lattice translations to sum over, ``None`` for a molecule.
    rcov : Tensor
        Covalent radii, one per element.
    en : Tensor | None
        Electronegativities, one per element; ``None`` unless ``pair_weight`` is
        set.
    count : CountingFunction
        Pair counting function.
    pair_weight : PairWeightFunction | None
        Weight of each pair, see :class:`~tad_mctc.ncoord.common.CNModel`.
    cutoff : float
        Real-space cutoff.

    Returns
    -------
    Tensor
        Coordination numbers of shape ``(..., nat)``.

    Raises
    ------
    RuntimeError
        Native code before PyTorch 2.14 (see
        :func:`~tad_mctc.autograd.reject_native_code`).
    """
    reject_native_code("coordination numbers")

    images = _dense_images(structure, shifts, cutoff=cutoff)
    numbers = structure.numbers
    species = table_index(numbers)
    rcov_species = rcov[species]
    rcov_pair_sum = (
        rcov_species[..., :, None] + rcov_species[..., None, :]
    ).unsqueeze(-1)

    # Entry `(i, j, image)` points from atom `i` to that image of atom `j`.
    positions = images.positions
    pair_vector = positions[..., None, :, :] - positions[..., :, None, :]
    if images.translations is None:
        # The single image is the atom itself: nothing to add, and a view spares
        # a second `(..., nat, nat, 3)` tensor.
        difference = pair_vector.unsqueeze(-2)
    else:
        translations = images.translations[..., None, None, :, :]
        difference = pair_vector[..., None, :] + translations

    distance_squared = squared_norm(difference)
    del pair_vector, difference

    within_cutoff, distance = masked_distance(
        distance_squared, images.valid, cutoff
    )

    # Not needed any more; free it before reducing over periodic images.
    del distance_squared
    counts = torch.where(within_cutoff, count(distance, rcov_pair_sum), 0.0)

    # Sum over periodic images before applying shift-independent pair weights.
    counts = counts.sum(dim=-1)
    if pair_weight is not None:
        assert en is not None
        en_species = en[species]

        # Entry `(i, j)` is what atom `i` receives from atom `j` across all
        # periodic images.
        en_i = en_species[..., :, None]
        en_j = en_species[..., None, :]
        counts = pair_weight(en_i, en_j) * counts

    return counts.sum(dim=-1)

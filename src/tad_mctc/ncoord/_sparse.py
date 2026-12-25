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
Coordination number: Sparse neighbour-list evaluation
=====================================================

Internal sparse coordination-number evaluator over a pre-built
:class:`~tad_mctc.neighbor.list.NeighborList`, including species-pair lookup
tables for counting and weighting functions that opt into LUT precomputation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal, NamedTuple

import torch

from ..autograd import in_transform
from ..io.structure import Structure
from ..neighbor import (
    NeighborListMode,
    PairGeometry,
    gather_index_dtype,
    gather_rows,
    sum_over_neighborlist,
)
from ..neighbor.list import NeighborList
from ..tools import is_compiling
from ..typing import Tensor
from ._dense import PairWeightFunction, masked_distance, table_index
from .count import CountingFunction, _CountLUT

__all__ = ["cn_sparse"]


def _materialize_lut(table: Tensor) -> Tensor:
    """
    Append one unused sentinel entry under ``torch.compile`` so TorchInductor
    materializes the small ``(n_species**2,)`` lookup table as a buffer
    instead of inlining its ``pow`` and pair-weight expressions into every
    pair loop.
    """
    if not is_compiling():
        return table

    return torch.cat([table, table.new_zeros(1)])


def _weight_lut_sign(
    pair_weight: PairWeightFunction | None,
) -> Literal[1, -1] | None:
    """Return ``+1``/``-1`` for built-in LUT-safe pair weights, else ``None``."""
    fn = getattr(pair_weight, "_lut_sign", None)
    if fn is None:
        return None
    sign: Literal[1, -1] | None = fn()
    return sign


def _build_count_lut(
    count: CountingFunction, rc_sum: Tensor
) -> _CountLUT | None:
    """Build and Inductor-materialize an optional counting-function LUT."""
    fn = getattr(count, "_build_lut", None)
    if fn is None:
        return None
    lut: _CountLUT | None = fn(rc_sum)
    if lut is None:
        return None
    return _CountLUT(_materialize_lut(lut.table), lut.evaluate, lut.post_scale)


class _PairWeightLUT(NamedTuple):
    """Precomputed flattened ``(n_species, n_species)`` pair-weight LUT."""

    w_ij: Tensor
    sign: Literal[1, -1] = 1


class _DirectPairWeight(NamedTuple):
    """Per-atom electronegativities and callable for custom pair weights."""

    en_atoms: Tensor
    fn: PairWeightFunction


@dataclass(frozen=True, slots=True)
class _PairTable:
    """
    Precomputed flattened ``(n_species, n_species)`` element-pair tables
    and evaluators shared by all sparse coordination-number models.
    """

    species: Tensor
    n_species: int
    rc_mat: Tensor
    count: CountingFunction
    count_lut: _CountLUT | None
    weights: _PairWeightLUT | _DirectPairWeight | None

    @classmethod
    def build(
        cls,
        numbers: Tensor,
        *,
        rcov: Tensor,
        en: Tensor | None,
        count: CountingFunction,
        pair_weight: PairWeightFunction | None,
    ) -> _PairTable:
        """
        Precompute flattened ``(n_el, n_el)`` species-pair tables so pair
        chunks gather ``r0``, optional counting LUT entries, and LUT-safe
        pair weights by species pair.

        Custom ``pair_weight`` callables are evaluated per pair on per-atom
        electronegativities (padding and phantom atom mapped to species 1)
        so absent species such as dummy ``Z = 0`` cannot create non-finite
        derivatives.
        """
        lut_sign = _weight_lut_sign(pair_weight)
        n_el = (
            rcov.shape[0]
            if lut_sign is None or en is None
            else min(rcov.shape[0], en.shape[0])
        )

        # On CPU eager, trim the species-pair table to the largest atomic
        # number present (at least 2 so dummy 0 and phantom H=1 exist). This
        # shrinks the LUT build on light-element systems without a CUDA sync
        # or data-dependent control flow under `torch.compile` / `torch.func`.
        if (
            numbers.device.type == "cpu"
            and numbers.numel() > 0
            and not in_transform()
        ):
            max_z = int(numbers.max())
            n_el = min(n_el, max(max_z, 1) + 1)

        rc = rcov[:n_el]
        rc_sum = (rc[:, None] + rc[None, :]).reshape(-1)
        count_lut = _build_count_lut(count, rc_sum)
        rc_mat = _materialize_lut(rc_sum)

        # Append the phantom atom (species 1) at index `total_atoms`.
        atom_species = table_index(numbers.to(dtype=gather_index_dtype()))
        species = torch.cat([atom_species, atom_species.new_ones(1)])

        # An element beyond the tables must not reach the entry of another
        # pair: its keys are moved beyond the end, so that looking them up
        # fails, as it does in the dense evaluation. (TorchInductor ends the
        # whole process for an index out of bounds on the CPU.)
        species = torch.where(species < n_el, species, n_el * n_el)

        weights: _PairWeightLUT | _DirectPairWeight | None = None
        if pair_weight is not None:
            assert en is not None
            if lut_sign is not None:
                en_sub = en[:n_el]
                w_ij = _materialize_lut(
                    pair_weight(en_sub[:, None], en_sub[None, :]).reshape(-1)
                )
                weights = _PairWeightLUT(w_ij, sign=lut_sign)
            else:
                weights = _DirectPairWeight(
                    gather_rows(en, species), pair_weight
                )

        return cls(
            species=species,
            n_species=n_el,
            rc_mat=rc_mat,
            count=count,
            count_lut=count_lut,
            weights=weights,
        )

    def pair_key(self, idx_i: Tensor, idx_j: Tensor) -> Tensor:
        """Flat ``(n_species, n_species)`` index ``sp_i * n_species + sp_j``."""
        sp_j = gather_rows(self.species, idx_j)
        sp_i = gather_rows(self.species, idx_i)
        return torch.add(sp_j, sp_i, alpha=self.n_species)

    def evaluate_count(self, distance: Tensor, pair_key: Tensor) -> Tensor:
        """Evaluate raw per-pair counts (pre-:meth:`finalize`)."""
        r0 = gather_rows(self.rc_mat, pair_key)
        if self.count_lut is not None:
            entry = gather_rows(self.count_lut.table, pair_key)
            return self.count_lut.evaluate(distance, r0, entry)
        return self.count(distance, r0)

    def apply_weights(
        self,
        counts: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        pair_key: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply optional pair weights, returning ``(to_i, to_j)``."""
        weights = self.weights
        if weights is None:
            return counts, counts

        if isinstance(weights, _PairWeightLUT):
            to_i = gather_rows(weights.w_ij, pair_key) * counts
            if weights.sign < 0:
                return to_i, -to_i
            return to_i, to_i

        # The weight is taken as seen from the receiving atom.
        en_i = gather_rows(weights.en_atoms, idx_i)
        en_j = gather_rows(weights.en_atoms, idx_j)
        return weights.fn(en_i, en_j) * counts, weights.fn(en_j, en_i) * counts

    def finalize(self, counts: Tensor) -> Tensor:
        """Apply any deferred per-atom scaling after summing over pairs."""
        if self.count_lut is not None and self.count_lut.post_scale != 1.0:
            return self.count_lut.post_scale * counts
        return counts


def _sparse_pair_contributions(
    idx_i: Tensor,
    idx_j: Tensor,
    mask: Tensor,
    shift: Tensor,
    *,
    geometry: PairGeometry,
    table: _PairTable,
    cutoff: float,
) -> tuple[Tensor, Tensor]:
    """Per-pair amounts added to atom ``idx_i`` and atom ``idx_j``."""
    distance_squared = geometry.distance_squared(idx_i, idx_j, shift)
    within_cutoff, distance = masked_distance(distance_squared, mask, cutoff)
    pair_key = table.pair_key(idx_i, idx_j)
    raw_counts = table.evaluate_count(distance, pair_key)

    # A masked count is exactly zero, so it stays zero for any finite weight.
    counts = torch.where(within_cutoff, raw_counts, 0.0)
    return table.apply_weights(counts, idx_i, idx_j, pair_key)


def cn_sparse(
    structure: Structure,
    nbl: NeighborList,
    *,
    rcov: Tensor,
    en: Tensor | None,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
    cutoff: float,
    mode: NeighborListMode,
) -> Tensor:
    """
    Coordination number from a pre-built :class:`.NeighborList`.

    Consumption is fixed-shape tensor algebra (no ``nonzero`` or ``.item()``),
    so it composes with autograd to any order, ``vmap``, and
    ``torch.compile(fullgraph=True)`` (``mode="graph"``).

    Parameters
    ----------
    structure : Structure
        Single or batched structure.
    nbl : NeighborList
        The neighbour list to sum over.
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
        Real-space cutoff. Masked here even though ``nbl`` already truncated the
        search, because a list built with a skin (or shared across variants at a
        larger cutoff) may hold pairs beyond it.
    mode : NeighborListMode
        How the list is evaluated, ``"graph"`` or ``"recompute"``, see
        :class:`~tad_mctc.ncoord.common.CNModel`.

    Returns
    -------
    Tensor
        Coordination numbers of shape ``(..., nat)``.
    """
    # A batch is summed as one flat system: the list indexes atom `i` of system
    # `b` as `b * atoms_per_system + i` (see `NeighborList`).
    numbers = structure.numbers
    numbers_shape = numbers.shape
    geometry = PairGeometry.from_structure(structure, pad_phantom=True)
    table = _PairTable.build(
        numbers.reshape(-1),
        rcov=rcov,
        en=en,
        count=count,
        pair_weight=pair_weight,
    )
    pair_contributions = partial(
        _sparse_pair_contributions,
        geometry=geometry,
        table=table,
        cutoff=cutoff,
    )

    counts = sum_over_neighborlist(
        nbl, pair_contributions, structure.positions.reshape(-1, 3), mode=mode
    )
    return table.finalize(counts).reshape(numbers_shape)

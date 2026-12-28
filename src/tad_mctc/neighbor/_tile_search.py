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
Cluster-tile triangles: construction pipeline
=============================================

Construction-side machinery behind
:meth:`tad_mctc.neighbor.tile_triangles.TileTriangles.build`:

* Placement of the atoms in a size-reduced central cell
  (:func:`cluster_frame`).
* Partition of each system into spatially compact clusters by recursive
  coordinate bisection (:func:`rcb_clusters`).
* Bounding-box screen and exact distance filter for the tile pairs
  (:func:`search_tile_pairs`).
* Enumeration of the tile triples for generic three-body sums
  (:func:`enumerate_tile_triples`).

Everything here is data-dependent and runs eagerly under
``torch.no_grad()``.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol

import torch

from ..batch.sorting import rank_in_groups
from ..io.structure import Structure
from ..math import squared_norm
from ..tree import Node, child
from ..typing import Tensor
from ._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    box_distance_squared,
    check_index_range,
    check_shift_range,
    encode_pair_key,
    encode_shift,
    shift_base,
    squared_threshold,
)
from .cell import ActiveCell, _check_shift_count, _integer_box, _is_forward

__all__ = [
    "TILE_SIZE",
    "ClusterFrame",
    "TileClusters",
    "TilePairs",
    "TileTripleTable",
    "cluster_frame",
    "enumerate_tile_triples",
    "pair_lookup_table",
    "rcb_clusters",
    "search_tile_pairs",
]

TILE_SIZE = 8
"""Number of atoms per spatial cluster."""

_LUT_MAX_TILES = 2048
"""Maximum tile count for an O(1) dense ``(n_tiles, n_tiles)`` pair-id LUT."""

_FILTER_CHUNK = 65_536
"""Candidate tile pairs filtered per chunk during exact distance screening."""

_TRIPLE_CAND_CHUNK = 1_048_576
"""Candidate tile triples checked per chunk in :func:`enumerate_tile_triples`."""

_SCREEN_CHUNK = 500_000
"""Pairs of bounding boxes screened per chunk."""

_SCREEN_LEVEL = 6
"""
Cuts of each cell, into ``2**6 = 64`` segments at most, after which all pairs of
segments are screened (see :func:`_screen_boxes`). Molecules, which have no
images, are cut two more times.
"""


class ClusterFrame(NamedTuple):
    """
    The atoms of all systems, flattened, where the clusters are cut.

    A molecule stays where it is; the atoms of a cell are wrapped into its
    size-reduced central cell.
    """

    positions: Tensor
    """``(n_point, 3)`` coordinates in the dtype of the structure."""

    n_system: int
    """Number of systems."""

    nat_per_system: int
    """Atom slots per system, including padding."""

    cell: ActiveCell | None = None
    """Reduced cells, one per system; ``None`` for molecules."""

    cell_shift: Tensor | None = None
    """``(n_point, 3)`` reduced-basis wrap offset, zero on padding atoms."""

    basis_transform: Tensor | None = None
    """``(n_system, 3, 3)`` unimodular lattice reduction."""


class TileClusters(NamedTuple):
    """Spatially compact clusters of ``TILE_SIZE`` atoms."""

    atoms: Tensor
    """``(n_tiles, 8)`` flat atom indices, ``n_point`` in unused slots."""

    valid: Tensor
    """``(n_tiles, 8)`` mask of the real atoms."""

    system: Tensor
    """``(n_tiles,)`` system each cluster belongs to."""

    @property
    def n_tiles(self) -> int:
        """Number of clusters."""
        return int(self.atoms.shape[0])


class TilePairs(NamedTuple):
    """
    Active tile pairs in canonical order, see
    :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`.
    """

    a: Tensor
    b: Tensor
    shift: Tensor
    code: Tensor
    key: Tensor
    mask: Tensor
    base: int

    @classmethod
    def unshifted(
        cls, a: Tensor, b: Tensor, mask: Tensor, n_tiles: int
    ) -> TilePairs:
        """
        Tile pairs within one image.

        Their shifts and codes are zero-stride views of a single zero.

        Parameters
        ----------
        a, b : Tensor
            Clusters of each pair, shape ``(n_pair,)``.
        mask : Tensor
            Atom pairs within the cutoff, shape ``(n_pair, 8, 8)``.
        n_tiles : int
            Number of clusters.

        Returns
        -------
        TilePairs
            The tile pairs.
        """
        n_pair = a.shape[0]
        zero_shift = torch.zeros(1, 3, dtype=SHIFT_DTYPE, device=a.device)
        zero_code = torch.zeros(1, dtype=torch.int64, device=a.device)
        return cls(
            a=a,
            b=b,
            shift=zero_shift.expand(n_pair, 3),
            code=zero_code.expand(n_pair),
            key=encode_pair_key(a.long(), b.long(), None, n_tiles, 1),
            mask=mask,
            base=1,
        )

    @classmethod
    def empty(cls, device: torch.device) -> TilePairs:
        """
        No pairs at all.

        Parameters
        ----------
        device : torch.device
            Device to store the tensor on.

        Returns
        -------
        TilePairs
            Tile pairs of length zero.
        """
        none = torch.empty(0, dtype=IDX_DTYPE, device=device)
        return cls.unshifted(none, none, _empty_mask(device), 0)


class TileTripleTable(Node):
    """
    Materialized active tile triples ``(ab, ac, bc)`` for generic
    three-body sums (:mod:`~tad_mctc.neighbor.trisum`).
    """

    ab: Tensor = child()
    ac: Tensor = child()
    bc: Tensor = child()

    @classmethod
    def empty(cls, device: torch.device) -> TileTripleTable:
        """
        A table without any tile triples.

        Parameters
        ----------
        device : torch.device
            Device to store the tensor on.

        Returns
        -------
        TileTripleTable
            Table of length zero.
        """
        z = torch.empty(0, dtype=IDX_DTYPE, device=device)
        return cls(ab=z, ac=z, bc=z)


def _empty_mask(device: torch.device) -> Tensor:
    """The ``(0, 8, 8)`` pair mask of no tile pairs."""
    return torch.empty(
        (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
    )


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------


@torch.no_grad()
def cluster_frame(structure: Structure, real_mask: Tensor) -> ClusterFrame:
    """
    Flatten the atoms of a plain (unwrapped) structure.

    The atoms of a cell are wrapped into its size-reduced central cell.

    Parameters
    ----------
    structure : Structure
        Single or batched structure.
    real_mask : Tensor
        Mask of the real atoms, with the shape of ``structure.numbers``.

    Returns
    -------
    ClusterFrame
        The coordinates in which the clusters are cut.
    """
    positions = structure.positions.detach()
    nat = structure.numbers.shape[-1]
    n_system = 1 if structure.numbers.ndim == 1 else structure.numbers.shape[0]
    n_point = n_system * nat
    if structure.lattice is None:
        return ClusterFrame(positions.reshape(n_point, 3), n_system, nat)

    assert structure.periodic is not None
    cell, basis_transform = ActiveCell.from_reduced_lattice(
        structure.lattice.detach().expand(n_system, 3, 3),
        structure.periodic.detach().expand(n_system, 3),
    )
    wrapped, cell_shift = cell.wrap(
        positions.reshape(n_system, nat, 3).to(torch.float64)
    )

    # Zero cell shifts on padding atoms so they stay deterministic.
    cell_shift = torch.where(
        real_mask.reshape(n_point, 1), cell_shift.reshape(n_point, 3), 0
    )
    return ClusterFrame(
        positions=wrapped.to(positions.dtype).reshape(n_point, 3),
        n_system=n_system,
        nat_per_system=nat,
        cell=cell,
        cell_shift=cell_shift,
        basis_transform=basis_transform,
    )


def _n_tiles_for(n_atoms: int) -> int:
    """Number of clusters that hold `n_atoms` atoms."""
    return (n_atoms + TILE_SIZE - 1) // TILE_SIZE


def _unit_box_coordinates(positions: Tensor) -> Tensor:
    """
    Coordinates scaled into ``[0, 1]`` in float64, as sorting keys only.

    Non-finite coordinates are mapped into the interval too, and the values
    are halved before subtracting, so extreme or NaN/inf coordinates never
    cross the segment boundaries of :func:`_rcb_order`.
    """
    pos64 = positions.to(torch.float64)
    finite = torch.isfinite(pos64)
    any_finite = finite.any(dim=0)
    p_min = torch.where(
        any_finite,
        torch.where(finite, pos64, float("inf")).amin(dim=0),
        0.0,
    )
    p_max = torch.where(
        any_finite,
        torch.where(finite, pos64, float("-inf")).amax(dim=0),
        0.0,
    )
    half_span = (0.5 * p_max - 0.5 * p_min).clamp_min(0.5e-12)
    scaled = (0.5 * pos64 - 0.5 * p_min) / half_span
    return torch.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0).clamp_(
        0.0, 1.0
    )


def _halve_segments(seg_atoms: list[int]) -> list[int]:
    """
    Atom counts after cutting every segment of more than one cluster in
    two, the left part holding full clusters only.
    """
    halved: list[int] = []
    for n_atoms in seg_atoms:
        n_tiles = _n_tiles_for(n_atoms)
        if n_tiles <= 1:
            halved.append(n_atoms)
            continue

        left = (n_tiles // 2) * TILE_SIZE
        halved.extend((left, n_atoms - left))

    return halved


def _rcb_order(
    positions: Tensor, real_idx: Tensor, sys_counts: list[int]
) -> Tensor:
    """
    `real_idx` reordered such that consecutive runs of ``TILE_SIZE`` atoms
    of each system are spatially compact: every level sorts each segment
    along its longest axis and cuts it in two.
    """
    n_real = int(real_idx.shape[0])
    max_tiles = _n_tiles_for(max(sys_counts))
    n_levels = max(0, (max_tiles - 1).bit_length())
    if n_levels == 0:
        return real_idx

    device = positions.device
    order = real_idx
    seg_atoms = sys_counts
    coords = _unit_box_coordinates(positions.index_select(0, real_idx))
    for level in range(n_levels):
        counts = torch.tensor(seg_atoms, device=device, dtype=torch.int64)
        seg_id = torch.repeat_interleave(counts, output_size=n_real)

        # Longest axis of the bounding box of each segment.
        lo = coords.new_full((len(seg_atoms), 3), float("inf"))
        hi = coords.new_full((len(seg_atoms), 3), float("-inf"))
        seg_id3 = seg_id.unsqueeze(1).expand(-1, 3)
        lo.scatter_reduce_(0, seg_id3, coords, reduce="amin")
        hi.scatter_reduce_(0, seg_id3, coords, reduce="amax")
        axis = (hi - lo).argmax(dim=1)

        # The coordinates lie in [0, 1], so `2 * seg_id + coord` sorts all
        # segments at once without mixing them.
        atom_axis = axis.index_select(0, seg_id)
        coord = coords.gather(1, atom_axis.unsqueeze(1)).squeeze(1)
        perm = torch.argsort(seg_id.to(torch.float64) * 2.0 + coord)
        order = order.index_select(0, perm)
        if level + 1 < n_levels:
            coords = coords.index_select(0, perm)
            seg_atoms = _halve_segments(seg_atoms)

    return order


@torch.no_grad()
def rcb_clusters(frame: ClusterFrame, real_mask: Tensor) -> TileClusters:
    """
    Partition the real atoms into spatially compact clusters.

    The atoms of each system are cut independently into clusters of
    ``TILE_SIZE`` atoms via recursive coordinate bisection (RCB).

    Parameters
    ----------
    frame : ClusterFrame
        Flattened atoms of all systems.
    real_mask : Tensor
        Mask of the real atoms, shape ``(n_point,)``.

    Returns
    -------
    TileClusters
        The clusters, ordered by system.
    """
    device = frame.positions.device
    n_point = int(frame.positions.shape[0])
    real_idx = real_mask.nonzero().squeeze(-1)
    n_real = int(real_idx.shape[0])
    if n_real == 0:
        return TileClusters(
            torch.empty((0, TILE_SIZE), dtype=IDX_DTYPE, device=device),
            torch.empty((0, TILE_SIZE), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=IDX_DTYPE, device=device),
        )

    # Atom counts of the systems that hold any atom.
    if frame.n_system == 1:
        sys_ids, sys_counts = [0], [n_real]
    else:
        atom_sys = torch.div(
            real_idx, frame.nat_per_system, rounding_mode="floor"
        )
        counts = torch.bincount(atom_sys, minlength=frame.n_system).tolist()
        sys_ids = [b for b, c in enumerate(counts) if c > 0]
        sys_counts = [c for c in counts if c > 0]

    order = _rcb_order(frame.positions, real_idx, sys_counts)

    # Pack each system's ordered atoms into clusters. Only the last cluster
    # of a system is padded, with the phantom index `n_point`.
    sys_tiles = [_n_tiles_for(c) for c in sys_counts]
    n_tiles = sum(sys_tiles)
    atoms = torch.full(
        (n_tiles * TILE_SIZE,), n_point, dtype=IDX_DTYPE, device=device
    )
    valid = torch.zeros(n_tiles * TILE_SIZE, dtype=torch.bool, device=device)
    sys_tiles_t = torch.tensor(sys_tiles, dtype=torch.int64, device=device)
    if len(sys_counts) == 1:
        atoms[:n_real] = order.to(IDX_DTYPE)
        valid[:n_real] = True
    else:
        sys_counts_t = torch.tensor(
            sys_counts, dtype=torch.int64, device=device
        )
        sys_slots_t = sys_tiles_t * TILE_SIZE
        atom_starts = sys_counts_t.cumsum(0) - sys_counts_t
        slot_starts = sys_slots_t.cumsum(0) - sys_slots_t
        offset = torch.repeat_interleave(
            slot_starts - atom_starts, sys_counts_t, output_size=n_real
        )
        slot = torch.arange(n_real, dtype=torch.int64, device=device) + offset
        atoms.scatter_(0, slot, order.to(IDX_DTYPE))
        valid.scatter_(0, slot, True)

    system = torch.repeat_interleave(
        torch.tensor(sys_ids, dtype=IDX_DTYPE, device=device),
        sys_tiles_t,
        output_size=n_tiles,
    )
    return TileClusters(
        atoms.view(n_tiles, TILE_SIZE), valid.view(n_tiles, TILE_SIZE), system
    )


# ---------------------------------------------------------------------------
# Tile pairs
# ---------------------------------------------------------------------------


@torch.no_grad()
def _cluster_boxes(
    positions: Tensor,
    cluster_atoms: Tensor,
    cluster_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Return ``(cpos, box_lo, box_hi)`` in ``positions.dtype``.

    An atom without finite coordinates has no neighbours, so the box around the
    other atoms of its cluster leaves it out.
    """
    device = positions.device
    padded = torch.cat([positions, positions.new_zeros(1, 3)], dim=0)
    cpos = padded.index_select(0, cluster_atoms.reshape(-1).long()).reshape(
        cluster_atoms.shape[0], TILE_SIZE, 3
    )
    inf = torch.tensor(float("inf"), device=device, dtype=positions.dtype)
    in_box = cluster_valid.unsqueeze(-1) & cpos.isfinite().all(-1, keepdim=True)
    box_lo = torch.where(in_box, cpos, inf).amin(dim=1)
    box_hi = torch.where(in_box, cpos, -inf).amax(dim=1)
    return cpos, box_lo, box_hi


@torch.no_grad()
def _filter_pair_candidates(
    cpos: Tensor,
    cluster_valid: Tensor,
    cand_a: Tensor,
    cand_b: Tensor,
    search_cutoff: float,
    *,
    cand_sh: Tensor | None = None,
    trans_all: Tensor | None = None,
    is_zero: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Exact ``(n_cand, 8, 8)`` distance screen in chunks of ``_FILTER_CHUNK``.

    Returns ``(keep_indices, pair_mask)`` where ``pair_mask`` has shape
    ``(n_keep, 8, 8)`` in ``[p, col(B), row(A)]`` layout.
    """
    device = cpos.device
    n_cand = int(cand_a.shape[0])
    rc2 = squared_threshold(search_cutoff, cpos.dtype)
    slot = torch.arange(TILE_SIZE, device=device)
    strict_ut = slot[None, :] < slot[:, None]  # (s, r): True iff r < s

    keep_parts: list[Tensor] = []
    mask_parts: list[Tensor] = []
    for s0 in range(0, n_cand, _FILTER_CHUNK):
        e0 = min(s0 + _FILTER_CHUNK, n_cand)
        ca = cand_a[s0:e0]
        cb = cand_b[s0:e0]
        pa = cpos.index_select(0, ca)
        pb = cpos.index_select(0, cb)
        diag = ca == cb
        if cand_sh is not None:
            assert trans_all is not None and is_zero is not None
            sh = cand_sh[s0:e0]
            pb = pb + trans_all.index_select(0, sh).unsqueeze(1)
            diag = diag & is_zero.index_select(0, sh)

        diff = pb.unsqueeze(2) - pa.unsqueeze(1)
        u = squared_norm(diff)
        valid_a = cluster_valid.index_select(0, ca).unsqueeze(1)
        valid_b = cluster_valid.index_select(0, cb).unsqueeze(2)
        pm = valid_a & valid_b & (u <= rc2) & (~diag[:, None, None] | strict_ut)
        has = pm.flatten(1).any(dim=1)
        local_keep = has.nonzero().squeeze(-1)
        if local_keep.numel() > 0:
            keep_parts.append(local_keep + s0)
            mask_parts.append(pm.index_select(0, local_keep))

    if not keep_parts:
        return cand_a.new_empty(0), _empty_mask(device)

    return torch.cat(keep_parts), torch.cat(mask_parts).contiguous()


class _SegmentLevel(NamedTuple):
    """
    The segments of consecutive clusters after some cuts of the bisection.

    Where there is more than one level, an additional last box is empty and
    infinitely far from all others. It stands in for the missing half of a
    segment of one cluster.
    """

    lo: Tensor
    """``(n_segment, 3)`` or ``(n_segment + 1, 3)`` lower corners."""

    hi: Tensor
    """Upper corners of the boxes, with the shape of `lo`."""

    halves: Tensor | None = None
    """``(n_segment, 2)`` segments of the next level; ``None`` for clusters."""

    def distance_squared(self, a: Tensor, b: Tensor, offset: Tensor) -> Tensor:
        """Between the boxes of `a` and those of `b` translated by `offset`."""
        return box_distance_squared(
            self.lo.index_select(0, a),
            self.hi.index_select(0, a),
            self.lo.index_select(0, b) + offset,
            self.hi.index_select(0, b) + offset,
        )


def _segment_levels(
    box_lo: Tensor, box_hi: Tensor, counts: list[int], n_cut: int
) -> list[_SegmentLevel]:
    """
    The levels of the bisection from single clusters up to the segments after
    `n_cut` cuts of each system, with their bounding boxes.
    """
    n_levels = (max(counts) - 1).bit_length()
    if n_levels <= n_cut:
        return [_SegmentLevel(box_lo, box_hi)]

    # Repeat the cuts of `_rcb_order` with the numbers of clusters.
    halves_per_level: list[Tensor] = []
    size = torch.tensor(counts, device=torch.device("cpu"))
    for _ in range(n_levels):
        half_size = torch.stack((size // 2, size - size // 2), dim=1)
        exists = half_size > 0
        size = half_size[exists]
        index = exists.flatten().cumsum(0).view(-1, 2) - 1
        halves_per_level.append(torch.where(exists, index, size.shape[0]))

    lo = torch.cat([box_lo, box_lo.new_full((1, 3), float("inf"))])
    hi = torch.cat([box_hi, box_hi.new_full((1, 3), float("-inf"))])
    levels = [_SegmentLevel(lo, hi)]

    # The box of a segment holds those of its halves.
    for halves in reversed(halves_per_level[n_cut:]):
        halves = halves.to(box_lo.device)
        lo = torch.cat([lo[halves].amin(dim=1), lo[-1:]])
        hi = torch.cat([hi[halves].amax(dim=1), hi[-1:]])
        levels.append(_SegmentLevel(lo, hi, halves))

    return levels


def _pairs_within_systems(
    counts: list[int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """
    All pairs ``a <= b`` of consecutive numbers within each system, of which
    system ``s`` holds ``counts[s]``, in ascending order.
    """
    n = sum(counts)
    if len(counts) == 1:
        a, b = torch.triu_indices(n, n, device=device)
        return a, b

    counts_t = torch.tensor(counts, dtype=torch.int64, device=device)
    stop = torch.repeat_interleave(counts_t.cumsum(0), counts_t, output_size=n)

    # Partners of `a` are `a, a + 1, ..., stop - 1`.
    n_partner = stop - torch.arange(n, device=device)
    n_pair = sum(count * (count + 1) // 2 for count in counts)
    a = torch.repeat_interleave(n_partner, output_size=n_pair)
    return a, a + rank_in_groups(a, n_partner)


@torch.no_grad()
def _screen_boxes(
    box_lo: Tensor,
    box_hi: Tensor,
    counts: list[int],
    translations: Tensor,
    rc2: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Screen the boxes of the clusters of each system against each other and
    against their images.

    The clusters of each half of a cut are consecutive, so the segments of all
    cuts form a tree. All pairs of segments are screened after a few cuts only.
    From there on, the segments of the remaining pairs are cut in two and
    screened again until each holds a single cluster. Two segments that are too
    far apart thus rule out all pairs of their clusters at once, and the number
    of tests grows linearly with the number of clusters.

    Parameters
    ----------
    box_lo, box_hi : Tensor
        Corners of the boxes, shape ``(n_tiles, 3)``.
    counts : list[int]
        Number of clusters of each system.
    translations : Tensor
        Translations of the images, shape ``(n_shift, 3)``.
    rc2 : float
        Squared cutoff.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        The shift and the clusters ``a <= b`` of each candidate, in ascending
        order. Both signs of a shift are returned for ``a == b``.
    """
    n_cut = _SCREEN_LEVEL if translations.shape[0] > 1 else _SCREEN_LEVEL + 2
    *finer, level = _segment_levels(box_lo, box_hi, counts, n_cut)

    # The square of a huge cutoff overflows. An infinite one would include the
    # box that stands in for missing segments.
    rc2 = min(rc2, torch.finfo(box_lo.dtype).max)

    # All pairs of the first segments, for as many shifts at once as allowed.
    first_a, first_b = _pairs_within_systems(
        [min(count, 2**n_cut) for count in counts], box_lo.device
    )
    found: list[tuple[Tensor, ...]] = []
    step = max(1, _SCREEN_CHUNK // first_a.shape[0])
    for start in range(0, translations.shape[0], step):
        offset = translations[start : start + step, None]
        within = level.distance_squared(first_a, first_b, offset) <= rc2
        shift, pair = within.nonzero(as_tuple=True)
        found.append((shift + start, first_a[pair], first_b[pair]))

    shift, a, b = (torch.cat(parts) for parts in zip(*found))
    if not finer:
        return shift, a, b

    while finer:
        # Pair both halves of `a` with both halves of `b`.
        assert level.halves is not None
        shift = shift.repeat_interleave(4)
        a = level.halves[a].repeat_interleave(2, dim=1).flatten()
        b = level.halves[b].repeat(1, 2).flatten()
        level = finer.pop()

        kept: list[Tensor] = []
        for start in range(0, a.shape[0], _SCREEN_CHUNK):
            chunk = slice(start, start + _SCREEN_CHUNK)
            offset = translations[shift[chunk]]
            within = level.distance_squared(a[chunk], b[chunk], offset) <= rc2
            within &= a[chunk] <= b[chunk]
            kept.append(within.nonzero().squeeze(-1) + start)

        keep = torch.cat(kept) if kept else a.new_empty(0)
        shift, a, b = shift[keep], a[keep], b[keep]

    # The pairs were found segment by segment.
    n_tiles = box_lo.shape[0]
    order = torch.argsort((shift * n_tiles + a) * n_tiles + b)
    return shift[order], a[order], b[order]


@torch.no_grad()
def _molecular_pairs(
    frame: ClusterFrame, clusters: TileClusters, search_cutoff: float
) -> TilePairs:
    """Screen and filter molecular cluster pairs ``A <= B`` (same system)."""
    device = frame.positions.device
    cpos, box_lo, box_hi = _cluster_boxes(
        frame.positions, clusters.atoms, clusters.valid
    )
    rc2 = squared_threshold(search_cutoff, frame.positions.dtype)

    counts = [clusters.n_tiles]
    if frame.n_system > 1:
        per_system = torch.bincount(clusters.system, minlength=frame.n_system)
        counts = [c for c in per_system.tolist() if c > 0]

    unshifted = cpos.new_zeros(1, 3)
    _, cand_a, cand_b = _screen_boxes(box_lo, box_hi, counts, unshifted, rc2)
    keep, mask = _filter_pair_candidates(
        cpos, clusters.valid, cand_a, cand_b, search_cutoff
    )
    return TilePairs.unshifted(
        cand_a.index_select(0, keep).to(IDX_DTYPE),
        cand_b.index_select(0, keep).to(IDX_DTYPE),
        mask,
        clusters.n_tiles,
    )


@torch.no_grad()
def _periodic_pairs(
    frame: ClusterFrame, clusters: TileClusters, search_cutoff: float
) -> TilePairs:
    """
    Screen and filter periodic cluster pairs ``((A, 0), (B, S))`` in
    reduced-basis integer coordinates, sorted by canonical key.
    """
    assert frame.cell is not None
    device = frame.positions.device
    dtype = frame.positions.dtype
    cpos, box_lo, box_hi = _cluster_boxes(
        frame.positions, clusters.atoms, clusters.valid
    )
    rc2 = squared_threshold(search_cutoff, dtype)

    # Image rings and contiguous tile slice of each system.
    rings: list[list[int]] = frame.cell.image_rings(search_cutoff).tolist()
    counts = [clusters.n_tiles]
    if frame.n_system > 1:
        counts = torch.bincount(
            clusters.system, minlength=frame.n_system
        ).tolist()

    found: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    t1 = 0
    for sys_id, n_tiles in enumerate(counts):
        t0, t1 = t1, t1 + n_tiles
        if n_tiles == 0:
            continue

        ring0, ring1, ring2 = rings[sys_id]
        rep = (int(ring0), int(ring1), int(ring2))
        _check_shift_count(rep)
        shifts = _integer_box(rep, device=device)  # (n_shift, 3)
        translations = shifts.to(dtype) @ frame.cell.a_act[sys_id].to(dtype)

        # Pre-screen shifts against the system's overall bounding box.
        lo, hi = box_lo[t0:t1], box_hi[t0:t1]
        sys_lo = lo.amin(dim=0, keepdim=True)
        sys_hi = hi.amax(dim=0, keepdim=True)
        sys_distance_squared = box_distance_squared(
            sys_lo, sys_hi, sys_lo + translations, sys_hi + translations
        )
        live = (sys_distance_squared <= rc2).nonzero().squeeze(-1)
        if live.numel() == 0:
            continue

        shifts = shifts.index_select(0, live)
        translations = translations.index_select(0, live)

        cand_shift, cand_a, cand_b = _screen_boxes(
            lo, hi, [n_tiles], translations, rc2
        )

        # A tile and its own image are paired at forward shifts only (first
        # non-zero component > 0).
        once = (cand_a < cand_b) | _is_forward(shifts)[cand_shift]
        once = once.nonzero().squeeze(-1)
        cand_a, cand_b = cand_a[once] + t0, cand_b[once] + t0
        cand_shift = cand_shift[once]
        keep, mask = _filter_pair_candidates(
            cpos,
            clusters.valid,
            cand_a,
            cand_b,
            search_cutoff,
            cand_sh=cand_shift,
            trans_all=translations,
            is_zero=(shifts == 0).all(dim=-1),
        )
        if keep.numel() > 0:
            found.append(
                (
                    cand_a.index_select(0, keep),
                    cand_b.index_select(0, keep),
                    shifts.index_select(0, cand_shift.index_select(0, keep)),
                    mask,
                )
            )

    if not found:
        return TilePairs.empty(device)

    a, b, shift, mask = (torch.cat(parts) for parts in zip(*found))
    return _sort_periodic_pairs(a, b, shift, mask, clusters.n_tiles)


def _sort_periodic_pairs(
    a: Tensor, b: Tensor, shift: Tensor, mask: Tensor, n_tiles: int
) -> TilePairs:
    """Number the periodic pairs by their canonical key and sort by it."""
    bounds = check_shift_range(shift, "reduced image shift")
    assert bounds is not None
    max_shift = max(abs(bounds[0]), abs(bounds[1]))

    base = shift_base(max_shift)
    n_code = base**3
    if n_tiles * n_tiles * n_code >= 2**63:
        raise ValueError(
            f"Periodic tile pairs ({n_tiles} tiles, max shift {max_shift}) "
            "cannot be keyed with 64-bit integers."
        )

    code = encode_shift(shift, base)
    key = encode_pair_key(a, b, code, n_tiles, n_code)
    order = torch.argsort(key)
    return TilePairs(
        a=a.index_select(0, order).to(IDX_DTYPE),
        b=b.index_select(0, order).to(IDX_DTYPE),
        shift=shift.index_select(0, order).to(SHIFT_DTYPE).contiguous(),
        code=code.index_select(0, order).contiguous(),
        key=key.index_select(0, order).contiguous(),
        mask=mask.index_select(0, order).contiguous(),
        base=base,
    )


@torch.no_grad()
def search_tile_pairs(
    frame: ClusterFrame, clusters: TileClusters, search_cutoff: float
) -> TilePairs:
    """
    All tile pairs with an atom pair within `search_cutoff`.

    Parameters
    ----------
    frame : ClusterFrame
        Flattened atoms of all systems.
    clusters : TileClusters
        Clusters of the atoms.
    search_cutoff : float
        Search radius, including skin.

    Returns
    -------
    TilePairs
        The tile pairs, in canonical order for cells.

    Raises
    ------
    ValueError
        The pairs cannot be numbered with the integer types used.
    """
    if clusters.n_tiles == 0 or search_cutoff == 0.0:
        return TilePairs.empty(frame.positions.device)

    search = _molecular_pairs if frame.cell is None else _periodic_pairs
    pairs = search(frame, clusters, search_cutoff)
    check_index_range(int(pairs.a.shape[0]), "tile pair")
    return pairs


@torch.no_grad()
def pair_lookup_table(pairs: TilePairs, n_tiles: int) -> Tensor | None:
    """
    Dense table of the index of each molecular tile pair.

    Parameters
    ----------
    pairs : TilePairs
        The tile pairs.
    n_tiles : int
        Number of clusters.

    Returns
    -------
    Tensor | None
        Table of shape ``(n_tiles, n_tiles)`` with ``-1`` for clusters that are
        not a pair, or ``None`` for too many clusters.
    """
    if n_tiles > _LUT_MAX_TILES:
        return None

    device = pairs.a.device
    table = torch.full((n_tiles, n_tiles), -1, dtype=IDX_DTYPE, device=device)
    n_pair = int(pairs.a.shape[0])
    if n_pair > 0:
        table[pairs.a.long(), pairs.b.long()] = torch.arange(
            n_pair, dtype=IDX_DTYPE, device=device
        )

    return table


# ---------------------------------------------------------------------------
# Tile triples
# ---------------------------------------------------------------------------


class _TilePairIndex(Protocol):
    """
    Read-only structural view of the tile pairs of a
    :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`, which is built
    from this module and so cannot be imported here.
    """

    @property
    def device(self) -> torch.device:
        """Device of the index tensors."""

    @property
    def n_tiles(self) -> int:
        """Number of tiles."""

    @property
    def n_tile_pairs(self) -> int:
        """Number of tile pairs."""

    @property
    def periodic(self) -> bool:
        """Whether the index was built with periodic boundary conditions."""

    @property
    def tp_a(self) -> Tensor:
        """First tile of each pair."""

    @property
    def tp_b(self) -> Tensor:
        """Second tile of each pair."""

    @property
    def tp_code(self) -> Tensor:
        """Encoded image shift of each pair."""

    @property
    def tp_key(self) -> Tensor:
        """Sorted canonical key of each pair."""

    @property
    def row_ptr(self) -> Tensor:
        """First pair of each tile, as CSR offsets."""

    @property
    def pair_id(self) -> Tensor | None:
        """Dense lookup table of the pairs, or ``None`` for too many tiles."""

    @property
    def _n_code(self) -> int:
        """Shift-code radix ``base ** 3`` (``1`` for molecular indices)."""


@torch.no_grad()
def enumerate_tile_triples(index: _TilePairIndex) -> TileTripleTable:
    """
    Enumerate all active canonical tile triples ``(ab, ac, bc)``.

    This is done in chunks so peak memory stays bounded for large systems.

    Parameters
    ----------
    index : _TilePairIndex
        Index of the tile pairs.

    Returns
    -------
    TileTripleTable
        The tile triples.
    """
    device = index.device
    n_tp = index.n_tile_pairs
    n_tiles = index.n_tiles
    if n_tp == 0:
        return TileTripleTable.empty(device)

    tp_a_l = index.tp_a.long()
    tp_b_l = index.tp_b.long()
    a_end = index.row_ptr.index_select(0, tp_a_l + 1).long()
    p_idx = torch.arange(n_tp, dtype=torch.int64, device=device)
    deg = (a_end - p_idx).clamp_min(0)
    cum = deg.cumsum(0)
    total_cand = int(cum[-1].item())

    use_lut = index.pair_id is not None
    n_code = index._n_code

    ab_parts: list[Tensor] = []
    ac_parts: list[Tensor] = []
    bc_parts: list[Tensor] = []

    # Process candidates in flat slices of `_TRIPLE_CAND_CHUNK`.
    starts = cum - deg
    for c0 in range(0, total_cand, _TRIPLE_CAND_CHUNK):
        c1 = min(c0 + _TRIPLE_CAND_CHUNK, total_cand)
        flat = torch.arange(c0, c1, dtype=torch.int64, device=device)
        ab_c = torch.searchsorted(cum, flat, right=True)
        ac_c = ab_c + (flat - starts.index_select(0, ab_c))
        b_c = tp_b_l.index_select(0, ab_c)
        c_c = tp_b_l.index_select(0, ac_c)

        if use_lut:
            assert index.pair_id is not None
            bc_c = index.pair_id.reshape(-1).index_select(
                0, b_c * n_tiles + c_c
            )
            keep = bc_c >= 0
        else:
            code_diff = (
                index.tp_code.index_select(0, ac_c)
                - index.tp_code.index_select(0, ab_c)
                if index.periodic
                else None
            )
            want = encode_pair_key(b_c, c_c, code_diff, n_tiles, n_code)
            pos = torch.searchsorted(index.tp_key, want).clamp(0, n_tp - 1)
            keep = index.tp_key.index_select(0, pos) == want
            bc_c = pos

        idx_k = keep.nonzero().squeeze(-1)
        if idx_k.numel() > 0:
            ab_parts.append(ab_c.index_select(0, idx_k).to(IDX_DTYPE))
            ac_parts.append(ac_c.index_select(0, idx_k).to(IDX_DTYPE))
            bc_parts.append(bc_c.index_select(0, idx_k).to(IDX_DTYPE))

    if not ab_parts:
        return TileTripleTable.empty(device)

    ab = torch.cat(ab_parts)
    ac = torch.cat(ac_parts)
    bc = torch.cat(bc_parts)
    return TileTripleTable(ab=ab, ac=ac, bc=bc)

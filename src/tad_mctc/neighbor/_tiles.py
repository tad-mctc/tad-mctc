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
Neighbour search: Tiles
========================

Grouping of atoms into spatially bounded tiles of at most ``tile`` atoms
each, and the exact bounding-box screen that turns a bin grid into a list
of candidate tile pairs.

Tiles are cut out of a fine grid of bins rather than off a Morton-sorted
curve. A Morton (Z-order) cut gives a near-ideal *median* tile radius, but
the curve jumps at octree boundaries, so a handful of tiles end up spanning
most of the box. Downstream, the tile-pair stencil has to be wide enough
for the *largest* tile present, so a few oversized tiles quietly widen the
search for every tile in the system. Cutting tiles out of bins instead
bounds every tile's extent by one bin diagonal, by construction, so the
stencil width stops growing with system size.

Neither :class:`.Tiles` nor :func:`tile_pairs` carries a gradient: both are
data-dependent (`argsort`, `bincount`, boolean masks) and are meant to run
under ``torch.no_grad()`` as part of neighbour-list *construction*, not
*consumption*.

Example
-------
>>> import torch
>>> from tad_mctc.neighbor._tiles import Tiles, tile_pairs
>>>
>>> positions = torch.tensor([
...     [0.0, 0.0, 0.0],
...     [1.0, 0.0, 0.0],
...     [0.0, 1.0, 0.0],
...     [10.0, 10.0, 10.0],
... ])
>>> tiles = Tiles(positions, tile=2)
>>> a, b = tile_pairs(tiles, cutoff=2.0)
>>> bool((a <= b).all())
True
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ..autograd.unwrap import outside_transforms
from ..batch.sorting import rank_in_groups
from ..typing import Tensor
from ._index import box_distance_squared
from .cell import _integer_box

__all__ = ["Tiles", "tile_pairs"]


# A planar or linear system has a bounding-box extent of exactly zero along
# one or more axes. Clamping the extent before it enters the bin-volume
# formula keeps the bin width finite; see `_choose_n_axis` and
# `Tiles.__init__`. The floor only has to be positive, not physically
# returned by `tile_pairs` comes from an exact bounding-box test, so any
# positive bin width yields the same pairs, only at a different cost.
_MIN_EXTENT = 1e-6


# Target fraction of each tile filled when choosing the bin grid. Sizing the
# grid slightly above `nat / tile` keeps most bins within one tile (avoiding
# split half-full tiles) while avoiding three-axis simultaneous `ceil`
# overshoot.
_TILE_TARGET_FILL = 0.9


def _choose_n_axis(
    extent: Tensor | Sequence[float],
    nat: int,
    tile: int,
    min_counts: list[int] | None = None,
) -> list[int]:
    """
    Pick per-axis bin counts targeting one tile per bin while accounting for
    thin (slab/rod) axes and avoiding simultaneous 3-axis ``ceil`` overshoot.
    """
    extents = (
        extent.clamp_min(_MIN_EXTENT).tolist()
        if isinstance(extent, Tensor)
        else [max(float(e), _MIN_EXTENT) for e in extent]
    )
    floor_counts = [1, 1, 1] if min_counts is None else min_counts
    target_bins = max(1.0, nat / (tile * _TILE_TARGET_FILL))

    # Axes narrower than the target bin width collapse to a single bin;
    # recompute the width over the remaining axes so thin slabs and wires are
    # not over-subdivided along their extended directions.
    free = [True, True, True]
    width = 1.0
    for _ in range(3):
        n_free = sum(free)
        if n_free == 0:
            break

        active_vol = math.prod(extents[axis] for axis in range(3) if free[axis])
        width = (active_vol / target_bins) ** (1.0 / n_free)
        locked_any = False
        for axis in range(3):
            if free[axis] and extents[axis] <= width:
                free[axis] = False
                locked_any = True

        if not locked_any:
            break

    ideal = [extents[axis] / width if free[axis] else 1.0 for axis in range(3)]
    counts = [
        (
            max(floor_counts[axis], math.ceil(ideal[axis]))
            if free[axis]
            else floor_counts[axis]
        )
        for axis in range(3)
    ]

    # Trim the most overshot axis while staying at or above `target_bins`.
    while True:
        total_bins = counts[0] * counts[1] * counts[2]
        best_axis = -1
        best_overshoot = 0.0
        for axis in range(3):
            if counts[axis] <= floor_counts[axis]:
                continue

            reduced_bins = (total_bins // counts[axis]) * (counts[axis] - 1)
            if reduced_bins < target_bins:
                continue

            overshoot = counts[axis] / ideal[axis]
            if overshoot > best_overshoot:
                best_overshoot = overshoot
                best_axis = axis

        if best_axis < 0:
            break

        counts[best_axis] -= 1

    return counts


class Tiles:
    """
    Atoms grouped into spatially bounded tiles of at most ``tile`` atoms.

    Attributes
    ----------
    index : Tensor
        ``(ntile, tile)``, the atom index held by each tile slot. Padded
        slots repeat the tile's first (real) atom index, so that indexing
        ``positions`` with ``index`` never reads out of bounds.
    valid : Tensor
        ``(ntile, tile)``, ``True`` for a slot holding a real atom.
    lo : Tensor
        ``(ntile, 3)``, the bounding-box minimum of each tile, ignoring
        padded slots.
    hi : Tensor
        ``(ntile, 3)``, the bounding-box maximum of each tile, ignoring
        padded slots.
    """

    __slots__ = [
        "tile",
        "width",
        "n_axis",
        "strides",
        "ncells",
        "ntile",
        "index",
        "valid",
        "lo",
        "hi",
        "tile_cc",
        "bin_start",
        "bin_stop",
    ]

    def __init__(
        self,
        positions: Tensor,
        tile: int = 32,
        max_bin_width: Tensor | None = None,
        *,
        is_primary: Tensor | None = None,
    ) -> None:
        """
        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates, shape ``(nat, 3)``, of a single system.
        tile : int, optional
            Maximum number of atoms per tile. Defaults to ``32``.
        max_bin_width : Tensor | None, optional
            ``(3,)``, an optional per-axis upper bound the coarsening loop
            may never cross, even if honouring it means exceeding the
            ``tile``-derived ``max_cells`` budget. ``None`` (default)
            applies no bound. A batched search
            (:func:`tad_mctc.neighbor._search._tiles_of_separated_systems`)
            passes the guaranteed minimum gap between two adjacent systems
            (at least ``2 * search_cutoff``, see
            :func:`~tad_mctc.neighbor._search._separate_systems`) along the one
            axis the systems are shifted along, so that the coarsening loop
            can never widen a bin enough to merge atoms from two systems
            into it. An axis with no bound should carry ``float("inf")``.
        is_primary : Tensor | None, optional
            ``(nat,)`` boolean mask. When provided, each spatial bin is
            split into pure-primary and pure-ghost tiles so no tile mixes
            primary and ghost atoms. When ``max_bin_width`` is ``None`` and
            more than one primary atom spans a non-degenerate box, the bin
            width and origin also align with the primary bounding box so
            periodic cell faces are not sliced across half-filled bins.
        """
        nat = positions.shape[0]
        self.tile = tile

        if nat == 0:
            self._build_empty(positions, tile)
            return

        # Anchor bin width and origin to the primary box when present and
        # unbounded. A tiny upper slack keeps atoms on the upper face inside
        # the last primary bin under `floor(...)`.
        anchor_grid: tuple[Tensor, Tensor, list[float], int] | None = None
        if is_primary is not None and max_bin_width is None:
            # Coalesce primary count and contiguous-prefix check into one sync.
            is_prefix = (
                is_primary[0] & ~((~is_primary[:-1]) & is_primary[1:]).any()
            )
            n_primary, prefix_ok = torch.stack(
                (is_primary.sum(), is_prefix.long())
            ).tolist()
            if n_primary > 1:
                if n_primary == nat:
                    primary_pos = positions
                elif prefix_ok:
                    primary_pos = positions[:n_primary]
                else:
                    primary_pos = positions[is_primary]

                primary_lo, primary_hi = torch.aminmax(primary_pos, dim=0)
                face_slack = max(1e-6, 8.0 * torch.finfo(positions.dtype).eps)
                extent_ref = (primary_hi - primary_lo) * (1.0 + face_slack)
                # Read the 3-element extent once for anchoring, bin counts, and
                # flat-axis detection (3 syncs -> 1).
                extent_vals: list[float] = extent_ref.tolist()
                if any(e > _MIN_EXTENT for e in extent_vals):
                    anchor_grid = (
                        primary_lo,
                        extent_ref,
                        extent_vals,
                        n_primary,
                    )

        if anchor_grid is not None:
            lo_ref, extent_ref, extent_vals, n_ref = anchor_grid
            ref_counts = _choose_n_axis(extent_vals, n_ref, tile)
            n_ref_axis = torch.tensor(
                ref_counts, dtype=torch.long, device=positions.device
            )
            width = extent_ref.clamp_min(_MIN_EXTENT) / n_ref_axis

            # A flat primary axis (e.g., an atomically thin 2D sheet) has
            # zero primary extent; give it the full cloud extent so slight
            # out-of-plane drift in ghosts never explodes its bin count.
            if any(e <= _MIN_EXTENT for e in extent_vals):
                flat_axis = extent_ref <= _MIN_EXTENT
                lo_box, hi_box = torch.aminmax(positions, dim=0)
                cloud_extent = (hi_box - lo_box).clamp_min(_MIN_EXTENT)
                width = torch.where(flat_axis, cloud_extent, width)

            raw_cc = torch.floor((positions - lo_ref) / width).long()
            cc_min, cc_max = torch.aminmax(raw_cc, dim=0)
            cc = raw_cc.sub_(cc_min)
            counts = (cc_max - cc_min + 1).tolist()

            # Coarsen by merging adjacent bin pairs so the anchored origin
            # stays aligned; `ceil(count / 2)` keeps odd trailing bins in
            # range.
            max_cells = 4 * math.ceil(nat / tile)
            shifts = [0, 0, 0]
            while math.prod(counts) > max_cells:
                for axis in range(3):
                    if counts[axis] > 1:
                        counts[axis] = (counts[axis] + 1) // 2
                        shifts[axis] += 1

            if any(shifts):
                shift_t = torch.tensor(
                    shifts, dtype=torch.long, device=positions.device
                )
                cc.bitwise_right_shift_(shift_t)
                scale_t = torch.tensor(
                    [float(1 << s) for s in shifts],
                    dtype=width.dtype,
                    device=positions.device,
                )
                width = width * scale_t

            n_axis = torch.tensor(
                counts, dtype=torch.long, device=positions.device
            )
        else:
            lo_box, hi_box = torch.aminmax(positions, dim=0)
            extent = hi_box - lo_box
            extent_for_volume = extent.clamp_min(_MIN_EXTENT)

            # Per-axis floor on bin count from `max_bin_width`: `floor(...) +
            # 1` keeps the recomputed per-axis width strictly below the bound.
            min_counts = (
                [1, 1, 1]
                if max_bin_width is None
                else torch.clamp(
                    torch.floor(extent_for_volume / max_bin_width).long() + 1,
                    min=1,
                ).tolist()
            )
            # `_choose_n_axis` already trims any axis above `min_counts`
            # whenever `prod(counts) >= 2 * target_bins` (so always below
            # `4 * ceil(nat / tile)` unless `min_counts` itself exceeds it).
            counts = _choose_n_axis(extent, nat, tile, min_counts)

            # Recompute per-axis bin width from the final `n_axis` so every
            # tile stays bounded by one bin diagonal of the actual grid.
            n_axis = torch.tensor(
                counts, dtype=torch.long, device=positions.device
            )
            width = extent_for_volume / n_axis
            raw_cc = torch.floor((positions - lo_box) / width).long()
            cc = torch.clamp(
                raw_cc, min=torch.zeros_like(n_axis), max=n_axis - 1
            )

        self.n_axis = n_axis
        self.width = width

        c0, c1, c2 = counts
        s0, s1 = c1 * c2, c2
        self.strides = torch.tensor(
            [s0, s1, 1], dtype=torch.long, device=positions.device
        )
        ncells = c0 * c1 * c2
        self.ncells = ncells

        # Assign atoms to bins (and, when `is_primary` is set, sub-bucket each
        # bin into primary=0 and ghost=1 so no tile mixes the two).
        cell_id = (cc[:, 0] * s0).add_(cc[:, 1], alpha=s1).add_(cc[:, 2])
        if is_primary is not None:
            group_id = cell_id.mul_(2).add_(~is_primary)
            ngroups = 2 * ncells
        else:
            group_id = cell_id
            ngroups = ncells

        group_id_sorted, order = torch.sort(group_id)
        group_counts = torch.bincount(group_id_sorted, minlength=ngroups)

        # Cut tiles within each group, not across bin or primary boundaries.
        rank_in_group = rank_in_groups(group_id_sorted, group_counts)
        ntile_per_group = (group_counts + tile - 1) // tile
        tile_start = torch.cat(
            [ntile_per_group.new_zeros(1), torch.cumsum(ntile_per_group, dim=0)]
        )
        ntile = int(tile_start[-1].item())
        self.ntile = ntile

        tile_id = tile_start[group_id_sorted] + rank_in_group // tile
        slot = rank_in_group % tile

        index = torch.zeros(
            ntile, tile, dtype=torch.long, device=positions.device
        )
        valid = torch.zeros(
            ntile, tile, dtype=torch.bool, device=positions.device
        )
        index[tile_id, slot] = order
        valid[tile_id, slot] = True

        # Padded slots repeat the tile's own first real atom, so indexing
        # `positions` with `self.index` never reads out of bounds and
        # `aminmax` over all slots gives the exact real-atom bounding box.
        first_atom_of_tile = index[:, :1].expand_as(index)
        self.index = torch.where(valid, index, first_atom_of_tile)
        self.valid = valid
        self.lo, self.hi = torch.aminmax(positions[self.index], dim=1)

        # Bin coordinate and contiguous tile range `[bin_start[c], bin_stop[c])`
        # per spatial bin, already sorted by `cell_id`. When split, each
        # spatial bin spans two groups (primary, then ghost), so every second
        # `tile_start` entry marks a spatial bin boundary.
        self.tile_cc = cc[self.index[:, 0]]
        bin_edges = tile_start[::2] if is_primary is not None else tile_start
        self.bin_start = bin_edges[:-1]
        self.bin_stop = bin_edges[1:]

    def _build_empty(self, positions: Tensor, tile: int) -> None:
        """Fill in a degenerate, atom-free Tiles instance."""
        self.width = torch.ones(
            3, dtype=positions.dtype, device=positions.device
        )
        self.n_axis = torch.ones(3, dtype=torch.long, device=positions.device)
        self.strides = torch.tensor(
            [1, 1, 1], dtype=torch.long, device=positions.device
        )
        self.ncells = 1
        self.ntile = 0
        self.index = positions.new_zeros((0, tile), dtype=torch.long)
        self.valid = positions.new_zeros((0, tile), dtype=torch.bool)
        self.lo = positions.new_zeros((0, 3))
        self.hi = positions.new_zeros((0, 3))
        self.tile_cc = positions.new_zeros((0, 3), dtype=torch.long)
        self.bin_start = positions.new_zeros((1,), dtype=torch.long)
        self.bin_stop = positions.new_zeros((1,), dtype=torch.long)


def _ragged_runs(lengths: Tensor) -> tuple[Tensor, Tensor]:
    """
    Number the entries of consecutive runs, run ``r`` being
    ``lengths[r]`` entries long.

    Parameters
    ----------
    lengths : Tensor
        ``(n_runs,)``, non-negative integer run lengths.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``owner`` and ``position_in_run``, both ``(lengths.sum(),)``: the
        run of each entry, and its position within that run.
    """
    owner = torch.repeat_interleave(lengths)
    return owner, rank_in_groups(owner, lengths)


def tile_pairs(
    tiles: Tiles, cutoff: float, anchors: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """
    Candidate tile pairs within ``cutoff``, screened by exact bounding-box
    separation.

    Tiles are already binned, so the stencil is the bin grid itself,
    widened per axis by how many bins ``cutoff`` can reach. No extra
    binning pass is needed, and the search width does not depend on the
    largest tile in the system (see the module docstring).

    Parameters
    ----------
    tiles : Tiles
        Tiles built by :class:`.Tiles`.
    cutoff : float
        Real-space cutoff.
    anchors : Tensor | None, optional
        ``(ntile,)``, ``True`` for the tiles that matter. Only tile pairs
        with at least one anchor tile are returned, and they are
        enumerated from the anchor tiles alone, so the cost follows the
        number of anchors instead of the number of tiles. A ghost pool
        passes the tiles that hold a primary-cell atom. ``None`` (default)
        returns every tile pair.

    Returns
    -------
    tuple[Tensor, Tensor]
        Tile indices ``a``, ``b`` whose bounding boxes are within ``cutoff``
        of each other, each unordered pair once. Without ``anchors``,
        ``a <= b``; with ``anchors``, ``anchors[a]`` is always ``True`` and
        ``a <= b`` whenever ``anchors[b]`` is also ``True``.
    """
    if tiles.ntile == 0:
        empty = torch.zeros(0, dtype=torch.long, device=tiles.lo.device)
        return empty, empty

    # Batched searches translate each system apart before binning. The
    # translated coordinates can be much larger than the physical cutoff,
    # so subtracting two nearby tile bounds can lose a few low bits even
    # when their dtype is float64. Expand both the stencil and its final
    # box-distance screen by a bound on that absolute roundoff.
    cutoff_eff: float | Tensor = cutoff
    if tiles.lo.dtype == torch.float64:
        coordinate_scale = torch.maximum(
            tiles.lo.abs().amax(), tiles.hi.abs().amax()
        )
        cutoff_eff = cutoff + coordinate_scale * (
            torch.finfo(tiles.lo.dtype).eps * 8.0
        )

    # Two tiles whose bins are `k` apart along an axis are separated
    # along that axis by at least `(k - 1) * width`, not `k * width`,
    # because a tile can sit anywhere inside its own bin. `width` is
    # per-axis (the grid need not be isotropic), so the bound is computed
    # per axis too: `ceil(cutoff / width) + 1` would search too wide;
    # `cutoff // width + 1` is the tight bound along each axis. Evaluate and
    # clamp in float64 before `.long()` so huge `cutoff / width` (e.g. flat
    # axes with `width == _MIN_EXTENT`) never overflows `int64` to negative.
    max_span = tiles.n_axis - 1
    max_span_f = max_span.to(torch.float64)
    raw_span_f = torch.floor(cutoff_eff / tiles.width.to(torch.float64)) + 1.0

    # Offsets beyond the grid address bins that do not exist. In this
    # Cartesian (non-modular) binning they are simply empty, so this clamp
    # only avoids wasted stencil steps, it is not needed for correctness.
    span = torch.minimum(raw_span_f.clamp_min(0.0), max_span_f).long()
    span = torch.minimum(span.clamp_min(0), max_span)

    # Unwrap any outer transform wrapper so `.tolist()` reads all 3 stencil
    # half-widths in a single host sync instead of 3 separate `.item()` calls.
    with outside_transforms(span) as span_val:
        s0, s1, s2 = (int(width) for width in span_val.tolist())

    # Build the tiny stencil explicitly on CPU (ignoring any ambient default
    # device) and slice its second half: `_integer_box` enumerates offsets in
    # row-major lexicographic order symmetric around `(0, 0, 0)`, so its
    # second half holds all forward-or-zero offsets without a GPU `nonzero`
    # sync.
    offsets = _integer_box((s0, s1, s2), device=torch.device("cpu"))
    if anchors is None:
        # Tile ids grow with the row-major bin id, so the tiles of a bin at a
        # forward offset all have larger ids than those of the bin it is
        # reached from, and those at a backward offset all have smaller ones.
        # With every tile enumerated, a pair across a backward offset is also
        # reached forward from its other tile, and `a <= b` below would drop
        # it. So only the forward half of the stencil is searched; `a <= b`
        # still halves the zero offset.
        offsets = offsets[offsets.shape[0] // 2 :]
    if span.device.type != "cpu":
        offsets = offsets.to(device=span.device, non_blocking=True)

    n_axis, strides = tiles.n_axis, tiles.strides
    ncells = tiles.ncells

    # The tiles a pair is enumerated from: every tile, unless `anchors`
    # narrows it to the anchor tiles, where every wanted pair is found.
    # The default path does no extra work for this.
    first_tiles = None if anchors is None else anchors.nonzero().squeeze(-1)
    first_cc = (
        tiles.tile_cc
        if first_tiles is None
        else tiles.tile_cc.index_select(0, first_tiles)
    )

    # Tiles are already ordered by spatial bin id (`Tiles.__init__`), so each
    # bin `c` owns the contiguous tile slice `[bin_start[c], bin_stop[c])`.
    neighbor_cc = first_cc.unsqueeze(-2) + offsets
    inside_grid = ((neighbor_cc >= 0) & (neighbor_cc < n_axis)).all(-1)
    neighbor_id = (neighbor_cc.clamp_min(0) * strides).sum(-1)
    neighbor_id = neighbor_id.clamp(max=ncells - 1)

    neighbor_start = tiles.bin_start[neighbor_id]
    neighbor_stop = tiles.bin_stop[neighbor_id]
    neighbor_count = torch.where(
        inside_grid,
        neighbor_stop - neighbor_start,
        torch.zeros_like(neighbor_id),
    )

    owning_slot, position_within_slot = _ragged_runs(neighbor_count.reshape(-1))

    a = owning_slot // offsets.shape[0]
    if first_tiles is not None:
        a = first_tiles.index_select(0, a)

    flat_neighbor_start = neighbor_start.reshape(-1).index_select(
        0, owning_slot
    )
    b = flat_neighbor_start + position_within_slot

    keep_upper_triangle = a <= b
    if anchors is not None:
        # A pair of two anchor tiles is enumerated from both sides, and the
        # `a <= b` copy is kept. A pair with a non-anchor tile is enumerated
        # from its anchor only; keeping `(a, b)` unswapped preserves
        # `anchors[a] == True` for every returned pair.
        keep_upper_triangle |= ~anchors.index_select(0, b)

    # Compact `(a, b)` via one `nonzero` + `index_select` per stage instead of
    # boolean-indexing both tensors separately (4 `nonzero` syncs -> 2).
    keep_idx = keep_upper_triangle.nonzero().squeeze(-1)
    a = a.index_select(0, keep_idx)
    b = b.index_select(0, keep_idx)

    # Exact bounding-box separation: the closest possible distance between
    # the two boxes along each axis, zero if they overlap on that axis.
    gap_squared = box_distance_squared(
        tiles.lo.index_select(0, a),
        tiles.hi.index_select(0, a),
        tiles.lo.index_select(0, b),
        tiles.hi.index_select(0, b),
    )

    within_idx = (gap_squared <= cutoff_eff * cutoff_eff).nonzero().squeeze(-1)
    return a.index_select(0, within_idx), b.index_select(0, within_idx)

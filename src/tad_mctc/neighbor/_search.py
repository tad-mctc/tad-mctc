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
Neighbour search: construction pipeline
=======================================

Construction-side search machinery behind
:func:`tad_mctc.neighbor.list.build_neighborlists`:

* Geometric separation of batched molecules/cells so one unbatched
  :class:`._tiles.Tiles` never mixes systems.
* Periodic ghost-pool construction with Cauchy-Schwarz dual-normal shell
  pruning and memory-bounded cell chunking.
* Molecular and periodic cell searches delegating exact pair filtering to
  :func:`._pair_filter.filter_tile_pairs`.
"""

from __future__ import annotations

import math

import torch

from ..batch import real_atoms
from ..exceptions import StructureError
from ..io.structure import Structure
from ..typing import Tensor
from ._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    SearchKernelName,
    StageHook,
    check_index_range,
    squared_threshold,
)
from ._pair_filter import (
    FoundPairs,
    Padding,
    filter_tile_pairs,
    join_pairs,
)
from ._tiles import Tiles, tile_pairs
from .cell import _MAX_SHIFTS, ActiveCell, _check_shift_count, check_cutoff

__all__ = ["check_search_arguments", "search_structure"]


# A batch of cells is searched in chunks of systems whose estimated pair
# count stays below this, so the peak memory of the search does not grow
# with the number of cells. It is a memory budget, not a speed setting, and
# never changes the result. The search holds integer index data only, so
# its peak per pair of the finished list is the same on every device and
# float dtype: 83 bytes on CPU and CUDA, float32 and float64, for batches
# of 864-atom cells at 15-40 Bohr. Only on CUDA at 10 Bohr, where fixed
# costs weigh more, does it rise to about 150 bytes. This budget thus keeps
# a chunk's peak near 170-300 MB. Smaller chunks only cost the per-search
# overhead of a few milliseconds.
_PAIRS_PER_CELL_SEARCH = 2_000_000

# Minimum fractional margin absorbed around each active cell boundary in
# `_ghost_pool`, combined with a dtype- and geometry-scaled Cartesian
# roundoff bound so strongly skewed or low-precision cells never drop pairs.
_GHOST_SHELL_SLACK = 1e-4


def _separate_systems(
    positions: Tensor, batch: Tensor, cutoff: float
) -> tuple[Tensor, Tensor]:
    """
    Shift each system apart along one axis by more than any pair spans,
    so that a single (unbatched) :class:`.Tiles` built on the
    concatenated, shifted cloud cannot place atoms from two different
    systems in the same bin, and :func:`.tile_pairs`'s exact bounding-box
    screen rejects every cross-system tile pair on its own.

    Batching by folding a system id straight into the bin key would need
    :class:`.Tiles` and :func:`.tile_pairs` to know about system ids at
    all. Shifting the systems apart in space first needs neither: it
    reuses both entirely unchanged. Two systems in a batch can overlap in
    space in the caller's own coordinates -- binning that concatenated
    cloud directly would invent pairs between molecules that merely
    happen to sit on top of each other.

    Only used to decide *which* tile pairs to search; the exact
    atom-pair distance filter that follows always uses the caller's
    original, unshifted ``positions``, so the shift never reaches a real
    distance calculation.

    The shifted coordinates are float64 whatever the dtype of
    ``positions``. They grow with the number of systems, and the tile
    screen compares them directly: in float32, a batch of 20000 systems
    reaches coordinates of about 4e7 Bohr, spaced 4 Bohr apart, and a
    real pair whose ends round apart past the cutoff would be dropped.

    This shift's entire correctness argument rests on one invariant that
    it cannot enforce by itself: once :class:`.Tiles` bins the shifted
    cloud, no bin may contain atoms from two different systems. So the
    *guaranteed minimum gap* between two adjacent systems is returned
    alongside the coordinates, and :func:`_tiles_of_separated_systems`
    passes it to :class:`.Tiles` as a ``max_bin_width`` constraint: without it,
    :class:`.Tiles` could choose bins wider than the gap and silently merge
    atoms from two different systems into one of them.

    Writing ``extent`` for the whole cloud's own spread along axis 0, and
    ``gap`` for the value returned here, the shift is
    ``separation = extent + gap`` and the guarantee is

    ``gap_k = separation + min_{k+1} - max_k >= separation - extent == gap``

    (both ``min_{k+1}`` and ``max_k``, in unshifted coordinates, lie
    inside the cloud's own axis-0 range, so their difference is at most
    ``extent``). Equality is reachable: system ``k`` sitting entirely at
    the cloud's axis-0 maximum and system ``k + 1`` entirely at its
    minimum. Two details of that formula are load-bearing:

    * ``extent`` is this axis's own spread, **not** the largest spread
      over all three axes. Only axis 0 is ever shifted along, so only
      axis 0 bounds ``max_k - min_{k+1}``; using the three-axis maximum
      would let one atom far out along an unrelated axis inflate the
      shift, and with it the bin count forced by the constraint, without
      bound.
    * ``gap`` is floored at ``extent`` rather than being simply
      ``2 * cutoff``. Correctness only needs ``gap >= 2 * cutoff``, but
      cost needs ``gap`` not to be small next to ``extent``: the
      constrained axis is forced to hold about
      ``n_systems * (extent + gap) / gap`` bins, which is bounded by
      ``2 * n_systems`` exactly when ``gap >= extent``, and grows without
      limit as ``gap / extent`` shrinks. Widening the shift to buy a
      wider permitted bin is the cheaper trade.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates, shape ``(nat, 3)``, of every system
        concatenated together.
    batch : Tensor
        ``(nat,)``, the system index owning each atom.
    cutoff : float
        The largest cutoff this search will use. Must be positive: at
        zero there is no gap left to guarantee (see
        :func:`_check_batched_search_radius`).

    Returns
    -------
    tuple[Tensor, Tensor]
        Shifted coordinates, shape ``(nat, 3)``, float64, for binning
        only, and the guaranteed minimum gap between two adjacent systems
        along axis 0, a float64 scalar tensor, always ``>= 2 * cutoff``.
    """
    positions = positions.to(torch.float64)

    # A batch of padding atoms only (or an empty ghost pool) has no
    # extent to reduce over; `max()` of an empty tensor raises.
    if positions.shape[0] == 0:
        extent = positions.new_zeros(())
    else:
        extent = positions[:, 0].max() - positions[:, 0].min()

    gap = torch.clamp(extent, min=2.0 * cutoff)
    separation = extent + gap

    shift_axis = torch.zeros(3, dtype=positions.dtype, device=positions.device)
    shift_axis[0] = separation

    system = batch.unsqueeze(-1).to(positions.dtype)
    return positions + system * shift_axis, gap


@torch.no_grad()
def _tiles_of_separated_systems(
    positions: Tensor,
    system: Tensor,
    search_cutoff: float,
    *,
    tile: int,
    is_primary: Tensor | None = None,
) -> Tiles:
    """
    :class:`.Tiles` of the concatenated atoms of several independent
    systems, built so that no tile pair can hold atoms of two systems.

    The systems are shifted apart (see :func:`_separate_systems`) and the
    tiles are built on the shifted cloud; the exact distance filter that
    follows must still use the original ``positions``.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of all systems concatenated, shape ``(nat, 3)``.
    system : Tensor
        System index of each atom, shape ``(nat,)``.
    search_cutoff : float
        The largest cutoff of the search, including skin.
    tile : int
        Maximum number of atoms per tile.
    is_primary : Tensor | None, optional
        Passed to :class:`.Tiles` so periodic batches keep primary and ghost
        atoms in separate tiles. Defaults to ``None``.

    Returns
    -------
    Tiles
        The tiles of all systems.
    """
    separated_positions, gap = _separate_systems(
        positions, system, search_cutoff
    )

    # `_separate_systems` only ever shifts along axis 0 (see its
    # docstring), so only that axis needs a bound, and the bound is
    # the minimum inter-system gap it guarantees: axis-0 bins must
    # never be wider than that gap, or a bin could straddle it and mix
    # atoms from two different systems. The other
    # two axes are unconstrained (`inf`), exactly like the
    # non-batched path.
    max_bin_width = torch.full(
        (3,),
        float("inf"),
        dtype=separated_positions.dtype,
        device=positions.device,
    )
    max_bin_width[0] = gap
    return Tiles(
        separated_positions,
        tile=tile,
        max_bin_width=max_bin_width,
        is_primary=is_primary,
    )


def _ghost_shift_in_original_coordinates(
    ghost_shift: Tensor, owner: Tensor, cell_shift: Tensor
) -> Tensor:
    """
    Back out of the fold into the central cell, once per ghost: a ghost
    sits at ``wrapped[owner] + ghost_shift @ lattice``, and
    ``wrapped == positions + cell_shift @ lattice``, so relative to its
    atom's caller coordinates it is shifted by
    ``ghost_shift + cell_shift[owner]``. The shift of a pair is the
    difference of its two ghosts' shifts
    (:func:`._pair_filter._ghost_pairs_to_atom_pairs`).

    The result is ``int16`` when every entry lies within half of
    ``int16``'s range, so that the difference of two cannot overflow.
    The narrow dtype makes the per-pair gathers and the range check in
    :func:`.list._neighbor_list` several times cheaper than in ``int64``.
    An atom written thousands of cells away keeps the input's dtype.

    Parameters
    ----------
    ghost_shift : Tensor
        Integer image shift of each ghost between wrapped atoms, shape
        ``(n_ghost, 3)``.
    owner : Tensor
        Atom each ghost is an image of, shape ``(n_ghost,)``.
    cell_shift : Tensor
        Integer cell offset the fold applied to each atom, shape ``(n_atoms,
        3)``.

    Returns
    -------
    Tensor
        Integer shifts of shape ``(n_ghost, 3)``.
    """
    shift = ghost_shift + cell_shift.index_select(0, owner)
    if shift.numel() == 0:
        return shift.to(SHIFT_DTYPE)

    half_of_range = torch.iinfo(SHIFT_DTYPE).max // 2
    lowest, highest = torch.stack(torch.aminmax(shift)).tolist()
    if max(abs(lowest), abs(highest)) <= half_of_range:
        return shift.to(SHIFT_DTYPE)

    return shift


def _split_cells_by_pair_budget(
    is_real: Tensor,
    cell: ActiveCell,
    cutoff: float,
) -> list[tuple[int, int]]:
    """
    Split a batch of cells into consecutive chunks of systems that are
    searched one after the other, each with an estimated pair count of at
    most :data:`_PAIRS_PER_CELL_SEARCH` (a chunk is never smaller than one
    system).

    For periodic dimensionality ``d`` (``0..3``) with active covolume
    ``V_d`` and ``d``-ball volume ``B_d(cutoff)``, a cell with ``n`` atoms
    has about ``n * (n / V_d) * B_d(cutoff) / 2`` pairs. Using the active
    subspace covolume works uniformly for 3D bulks, 2D slabs, 1D wires and
    0D cells with zero or placeholder inactive rows.

    Parameters
    ----------
    is_real : Tensor
        Mask of the real atoms, shape ``(n_systems, nat)``.
    cell : ActiveCell
        Validated geometry of the cells.
    cutoff : float
        Search radius, including skin.

    Returns
    -------
    list[tuple[int, int]]
        ``(first, stop)`` system index ranges covering the batch.
    """
    covolume = cell.covolume
    n_real = is_real.sum(-1).to(dtype=covolume.dtype)

    # Volume of a d-ball of radius `cutoff` for d = 0, 1, 2, 3.
    ball_volumes = torch.tensor(
        (
            1.0,
            2.0 * cutoff,
            math.pi * cutoff**2,
            4.0 / 3.0 * math.pi * cutoff**3,
        ),
        dtype=covolume.dtype,
        device=covolume.device,
    )
    ball = ball_volumes[cell.periodic.sum(dim=-1)]
    estimated_pairs = (n_real**2 * ball / covolume / 2.0).tolist()

    chunks = []
    first, chunk_pairs = 0, 0.0
    for system, pairs in enumerate(estimated_pairs):
        if system > first and chunk_pairs + pairs > _PAIRS_PER_CELL_SEARCH:
            chunks.append((first, system))
            first, chunk_pairs = system, 0.0
        chunk_pairs += pairs
    chunks.append((first, len(estimated_pairs)))
    return chunks


def _expand_extra_forward_shifts(
    lo_s: Tensor, hi_s: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Expand every non-zero forward shift in each atom's ``[lo_s, hi_s]`` box.

    Every forward shift has ``s_0 >= 0``, ``s_1 >= 0`` when ``s_0 == 0``,
    and ``s_2 >= 0`` when ``s_0 == s_1 == 0``. Since ``lo_s <= 0 <= hi_s``
    on every axis, clamping ``s_0`` to start at zero places all rejected
    non-forward shifts in a leading prefix of length ``skip``, followed
    immediately by the zero shift ``(0, 0, 0)`` at rank ``skip``. Skipping
    ``skip + 1`` entries enumerates every non-primary forward image directly
    in ``int32`` arithmetic.
    """
    lo1 = lo_s[:, 1].contiguous()
    lo2 = lo_s[:, 2].contiguous()
    d0 = hi_s[:, 0] + 1
    d1 = (hi_s[:, 1] - lo1 + 1).contiguous()
    d2 = (hi_s[:, 2] - lo2 + 1).contiguous()

    skip = (-lo1) * d2 - lo2
    n_extra = (d0 * d1 * d2 - skip - 1).to(torch.int64)
    ends = torch.cumsum(n_extra, dim=0)
    total_extra = int(ends[-1])
    if total_extra == 0:
        return n_extra.new_empty((0,)), lo_s.new_empty((0, 3))

    check_index_range(lo_s.shape[0] + total_extra, "ghost pool")

    extra_atom = torch.repeat_interleave(n_extra, output_size=total_extra)

    # Combine `skip + 1 - run_start` at atom length so only one pair-sized
    # gather is needed for `rank`. Both `skip + 1` and `total_extra` fit in
    # `int32` (`_MAX_SHIFTS` and `check_index_range` above).
    run_offset = (skip + 1) - (ends - n_extra).to(torch.int32)
    rank = torch.arange(total_extra, dtype=torch.int32, device=n_extra.device)
    rank.add_(run_offset.index_select(0, extra_atom))

    d1_g = d1.index_select(0, extra_atom)
    d2_g = d2.index_select(0, extra_atom)
    q = torch.div(rank, d2_g, rounding_mode="trunc")
    s2 = rank.sub_(d2_g.mul_(q)).add_(lo2.index_select(0, extra_atom))
    s0 = torch.div(q, d1_g, rounding_mode="trunc")
    s1 = q.sub_(d1_g.mul_(s0)).add_(lo1.index_select(0, extra_atom))
    return extra_atom, torch.stack((s0, s1, s2), dim=-1)


def _ghost_pool(
    is_real: Tensor,
    wrapped_positions: Tensor,
    cell: ActiveCell,
    cutoff: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    The ghost pool of one or more cells: every real atom at the zero shift
    followed by every non-zero forward image shift (see
    :func:`.cell._is_forward`) that can reach a primary-cell atom within
    ``cutoff``.

    A bond between atom ``i`` and image ``n`` of atom ``j`` is the same
    bond as the one between ``j`` and image ``-n`` of ``i``. Exactly one of
    ``n`` and ``-n`` is forward, so a search that pairs every primary atom
    with this pool finds each bond once, and needs no deduplication pass.
    A self-image bond (``i == j``) is then one entry that stands for both
    neighbours, ``+n`` and ``-n`` (see :class:`.list.NeighborList`).

    Images are pruned by the exact Cauchy-Schwarz dual-normal bound along
    every active periodic axis: with interplanar spacing ``h_k``, an image
    ``(a, s)`` can lie within ``cutoff`` of a primary atom ``p`` only if
    ``|f_{a,k} + s_k - f_{p,k}| <= cutoff / h_k``. When the cell is larger
    than ``cutoff``, only the boundary shell of atoms near each periodic
    face is replicated. Primary atoms are emitted directly without lattice
    translations; an open axis has zero rings and produces no images.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
        ``ghost_positions`` ``(n_ghost, 3)``; ``owner`` ``(n_ghost,)``,
        the flattened atom index ``b * nat + i`` each ghost is an image
        of; ``shift`` ``(n_ghost, 3)`` (``int32``), its integer lattice
        translation; ``system`` ``(n_ghost,)``, the system it belongs to;
        and ``is_primary`` ``(n_ghost,)``, ``True`` for the leading primary
        atoms.
    """
    n_systems, nat = is_real.shape
    device = wrapped_positions.device
    rings = cell.image_rings(cutoff)  # (B, 3)
    rings_f = rings.to(dtype=torch.float64)
    bad_shifts = (2.0 * rings_f + 1.0).prod(dim=-1) > float(_MAX_SHIFTS)
    if bool(bad_shifts.any()):
        bad_idx = int(bad_shifts.nonzero()[0, 0])
        r0, r1, r2 = rings[bad_idx].tolist()
        _check_shift_count((r0, r1, r2))

    # Dual-normal bound along each active axis k:
    # `||r_a + s @ A - r_p|| >= |f_{a,k} + s_k - f_{p,k}| * h_k`.
    # With `f_{p,k} in [f_lo, f_hi]`, reachable shifts lie in
    # `[ceil(f_lo - f_a - margin), floor(f_hi - f_a + margin)]`.
    fractional = wrapped_positions.to(dtype=torch.float64) @ cell.pinv
    screen_cutoff = _tile_screen_cutoff(cutoff, wrapped_positions.dtype)

    if n_systems == 1 and nat > 0 and bool(is_real.all()):
        primary_pos = wrapped_positions[0]
        primary_owner = torch.arange(nat, device=device)
        primary_sys: Tensor | None = None
        f_real = fractional[0]  # (nat, 3)
        f_lo = f_real.amin(dim=0, keepdim=True)  # (1, 3)
        f_hi = f_real.amax(dim=0, keepdim=True)  # (1, 3)
        pos_scale = primary_pos.abs().amax().to(dtype=torch.float64)
    else:
        atom_system, real_atom = is_real.nonzero(as_tuple=True)
        if atom_system.numel() == 0:
            empty_pos = wrapped_positions.new_empty((0, 3))
            empty_idx = atom_system.new_empty((0,))
            empty_shift = torch.empty((0, 3), dtype=torch.int32, device=device)
            empty_primary = is_real.new_empty((0,))
            return empty_pos, empty_idx, empty_shift, empty_idx, empty_primary

        primary_owner = atom_system * nat + real_atom
        primary_pos = wrapped_positions.reshape(-1, 3).index_select(
            0, primary_owner
        )
        primary_sys = None if n_systems == 1 else atom_system
        real_3 = is_real.unsqueeze(-1)
        f_lo = torch.where(real_3, fractional, float("inf")).amin(dim=1)
        f_hi = torch.where(real_3, fractional, -float("inf")).amax(dim=1)
        f_real = fractional[atom_system, real_atom]
        pos_abs = torch.where(real_3, wrapped_positions.abs(), 0.0)
        pos_scale = (
            pos_abs.amax(dim=(1, 2)).unsqueeze(-1).to(dtype=torch.float64)
        )  # (B, 1)

    # Account for dtype roundoff in `wrapped + s @ A_act` and pair
    # distances, projected onto each active dual normal.
    eps = torch.finfo(wrapped_positions.dtype).eps
    a_norm = cell.a_act.to(dtype=torch.float64).norm(dim=-1)
    shift_scale = ((rings_f + 1.0) * a_norm).sum(dim=-1, keepdim=True)
    cart_slack = 8.0 * eps * (pos_scale + shift_scale)
    margin = (
        screen_cutoff + cart_slack
    ) / cell.spacing + _GHOST_SHELL_SLACK  # (B, 3)

    lo_bound = f_lo - margin  # (B, 3)
    hi_bound = f_hi + margin  # (B, 3)
    atom_rings = rings_f
    if primary_sys is not None:
        lo_bound = lo_bound.index_select(0, primary_sys)
        hi_bound = hi_bound.index_select(0, primary_sys)
        atom_rings = atom_rings.index_select(0, primary_sys)

    n_primary = primary_owner.shape[0]
    check_index_range(n_primary, "ghost pool")

    lo_s = (
        torch.ceil(lo_bound - f_real)
        .clamp(-atom_rings, atom_rings)
        .to(torch.int32)
    )
    hi_s = (
        torch.floor(hi_bound - f_real)
        .clamp(-atom_rings, atom_rings)
        .to(torch.int32)
    )
    extra_atom, extra_shift = _expand_extra_forward_shifts(lo_s, hi_s)
    n_extra = extra_atom.shape[0]
    total = n_primary + n_extra

    if n_extra == 0:
        primary_shift = torch.zeros(
            (n_primary, 3), dtype=torch.int32, device=device
        )
        system = (
            torch.zeros((), dtype=torch.long, device=device).expand(n_primary)
            if primary_sys is None
            else primary_sys
        )
        is_primary = torch.ones(n_primary, dtype=torch.bool, device=device)
        return primary_pos, primary_owner, primary_shift, system, is_primary

    dtype = wrapped_positions.dtype
    active_lattices = cell.a_act.to(dtype=dtype)

    ghost_positions = torch.empty((total, 3), dtype=dtype, device=device)
    ghost_positions[:n_primary] = primary_pos
    extra_pos = ghost_positions[n_primary:]

    if primary_sys is None:
        torch.mm(extra_shift.to(dtype), active_lattices[0], out=extra_pos)
        extra_pos.add_(primary_pos.index_select(0, extra_atom))
        system = torch.zeros((), dtype=torch.long, device=device).expand(total)
    else:
        torch.index_select(primary_pos, 0, extra_atom, out=extra_pos)
        extra_sys = primary_sys.index_select(0, extra_atom)
        s0, s1, s2 = extra_shift.to(dtype).unbind(-1)
        for axis, s_axis in enumerate((s0, s1, s2)):
            lat_axis = active_lattices[:, axis].contiguous()
            extra_pos.addcmul_(
                s_axis.unsqueeze(-1), lat_axis.index_select(0, extra_sys)
            )

        system = torch.cat((primary_sys, extra_sys))

    owner = torch.empty(total, dtype=primary_owner.dtype, device=device)
    owner[:n_primary] = primary_owner
    torch.index_select(primary_owner, 0, extra_atom, out=owner[n_primary:])

    shift = torch.empty((total, 3), dtype=torch.int32, device=device)
    shift[:n_primary].zero_()
    shift[n_primary:] = extra_shift

    is_primary = torch.empty(total, dtype=torch.bool, device=device)
    is_primary[:n_primary] = True
    is_primary[n_primary:] = False
    return ghost_positions, owner, shift, system, is_primary


def _tile_screen_cutoff(cutoff: float, dtype: torch.dtype) -> float:
    """
    A conservative radius for the tile screen preceding the pair filter.

    The first squared-threshold margin matches the pair filter. A second
    covers rounding in its squared-distance sum, which the tile-box test
    evaluates at higher precision. ``nextafter`` keeps the square-root
    round trip from rounding the screen back below that threshold.
    """
    pair_cutoff = math.sqrt(squared_threshold(cutoff, dtype))
    screen_cutoff = math.sqrt(squared_threshold(pair_cutoff, dtype))
    return math.nextafter(screen_cutoff, math.inf)


def _search_molecules(
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    system: Tensor | None = None,
    padding: Padding | None = None,
) -> list[FoundPairs]:
    """
    The atom pairs within each threshold, for one molecule or several
    independent ones concatenated in ``positions``.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    tile : int
        Maximum number of atoms per tile.
    distance_kernel : SearchKernelName | None
        Kernel of the exact distance filter, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.
    stage : StageHook
        Wraps each step of the search, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.
    system : Tensor | None, optional
        System index of each atom, shape ``(nat,)``. Defaults to ``None``, which
        treats ``positions`` as one system.
    padding : Padding | None, optional
        How to pad each list. Defaults to ``None``, i.e., no padding.

    Returns
    -------
    list[FoundPairs]
        The pairs of each threshold, indexing ``positions``.
    """
    search_cutoff = max(thresholds)
    with stage("tiles"):
        if system is None:
            tiles = Tiles(positions, tile=tile)
        else:
            tiles = _tiles_of_separated_systems(
                positions, system, search_cutoff, tile=tile
            )

    with stage("tile pairs"):
        # Keep the pruning screen at least as permissive as the exact
        # pair filter below, including its dtype-specific cutoff slack.
        tile_cutoff = _tile_screen_cutoff(search_cutoff, positions.dtype)
        tile_a, tile_b = tile_pairs(tiles, tile_cutoff)

    return filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        thresholds,
        distance_kernel=distance_kernel,
        padding=padding,
        stage=stage,
    )


def _search_cells(
    is_real: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    cell: ActiveCell,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    padding: Padding | None = None,
) -> list[FoundPairs]:
    """
    The pairs within each threshold and their image shifts, for one cell
    or several independent ones, from one ghost pool and one tile search.

    Parameters
    ----------
    is_real : Tensor
        Mask of the real atoms, shape ``(n_systems, nat)``.
    positions : Tensor
        Cartesian coordinates of shape ``(n_systems, nat, 3)``, not necessarily
        inside the cell.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    cell : ActiveCell
        Validated geometry of the cells.
    tile : int
        Maximum number of atoms per tile.
    distance_kernel : SearchKernelName | None
        Kernel of the exact distance filter, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.
    stage : StageHook
        Wraps each step of the search, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.
    padding : Padding | None, optional
        How to pad each list. Defaults to ``None``, i.e., no padding.

    Returns
    -------
    list[FoundPairs]
        The pairs of each threshold with their image shifts, with atoms numbered
        ``b * nat + i`` as in :class:`~tad_mctc.neighbor.list.NeighborList`.
    """
    n_systems, nat = is_real.shape
    search_cutoff = max(thresholds)

    # The ghost pool reaches a fixed number of image rings out from the
    # cell, sized from the lattice and the cutoff alone, so it only covers
    # pairs between atoms written within that many cells of each other.
    # Folding into the central cell first makes that unconditional, as
    # s-dftd3 does on every structure entering its API. The fold is added
    # back into each ghost's shift below, so the list still describes the
    # caller's own, unwrapped positions.
    with stage("wrap to cell"):
        wrapped_positions, cell_shift = cell.wrap(positions)
        cell_shift = cell_shift.reshape(n_systems * nat, 3)

    with stage("ghost pool"):
        ghost_positions, owner, ghost_shift, system, is_primary = _ghost_pool(
            is_real,
            wrapped_positions,
            cell,
            search_cutoff,
        )
        del wrapped_positions

    with stage("ghost shifts"):
        shift_from_original = _ghost_shift_in_original_coordinates(
            ghost_shift, owner, cell_shift
        )
        owner = owner.to(IDX_DTYPE)
        del ghost_shift, cell_shift

    with stage("tiles"):
        if n_systems == 1:
            tiles = Tiles(ghost_positions, tile=tile, is_primary=is_primary)
        else:
            tiles = _tiles_of_separated_systems(
                ghost_positions,
                system,
                search_cutoff,
                tile=tile,
                is_primary=is_primary,
            )

        del system

    with stage("tile pairs"):
        tile_cutoff = _tile_screen_cutoff(search_cutoff, positions.dtype)

        # `is_primary` split puts primary and ghost atoms into disjoint tiles,
        # so slot 0 identifies the whole tile's anchor status. `tile_pairs`
        # keeps `tile_a` anchored, so every atom in `tile_a` is primary.
        primary_tiles = is_primary[tiles.index[:, 0]]
        tile_a, tile_b = tile_pairs(tiles, tile_cutoff, anchors=primary_tiles)

    # Pure primary/ghost tiles plus anchor-first `tile_a` mean every pair
    # already starts at a primary ghost and needs no per-atom anchor mask.
    return filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        ghost_positions,
        thresholds,
        distance_kernel=distance_kernel,
        padding=padding,
        owner=owner,
        shift=shift_from_original,
        stage=stage,
    )


def check_search_arguments(
    cutoffs: tuple[float, ...], skin: float, tile: int
) -> tuple[tuple[float, ...], float]:
    """
    Validate the arguments of a neighbour search.

    Parameters
    ----------
    cutoffs : tuple[float, ...]
        Real-space cutoffs.
    skin : float
        Extra radius searched beyond each cutoff.
    tile : int
        Maximum number of atoms per tile.

    Returns
    -------
    tuple[tuple[float, ...], float]
        The cutoffs and the skin as Python numbers, see :func:`check_cutoff`.

    Raises
    ------
    ValueError
        A cutoff or the skin is not finite and non-negative, or a tile holds
        fewer than one atom.
    """
    skin = check_cutoff(skin, "skin")
    cutoffs = tuple(check_cutoff(cutoff) for cutoff in cutoffs)

    if isinstance(tile, bool) or tile < 1:
        raise ValueError(f"`tile` must be at least 1, got {tile!r}.")

    return cutoffs, skin


def _check_batched_search_radius(search_cutoff: float) -> None:
    """
    A batched search keeps systems apart purely geometrically, and the gap
    it can guarantee is proportional to the search radius (see
    :func:`_separate_systems`). At a zero radius there is no gap left, and
    two coincident atoms in *different* systems would come back as a
    pair, so the request is rejected.
    """
    if search_cutoff == 0.0:
        raise ValueError(
            "A batched neighbour search needs a positive search "
            "radius to keep systems apart, but `max(cutoffs) + skin` "
            "is zero. Pass a positive `cutoff` (or `skin`), or search "
            "each system separately."
        )


def _search_molecular(
    positions: Tensor,
    is_real: Tensor,
    system: Tensor | None,
    thresholds: tuple[float, ...],
    *,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    padding: Padding,
) -> list[FoundPairs]:
    """
    Padded pairs of a batch of molecules, with `positions` ``(b, nat, 3)``
    and `is_real` ``(b, nat)``, numbered in the flattened ``b * nat + i``
    layout. `system`, the system index of every atom slot, keeps the
    molecules of a batch apart; ``None`` for a single molecule.
    """
    if bool(is_real.all()):
        # Atom indices already match the flattened layout, so the search
        # pads each list itself and its pairs are copied only once.
        return _search_molecules(
            positions.reshape(-1, 3),
            thresholds,
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
            system=None if system is None else system.reshape(-1),
            padding=padding,
        )

    # Search the real atoms only and renumber their pairs back into the
    # flattened layout. The phantom index of a padded slot has no entry in
    # `real_atom_index`, so the lists are padded only after renumbering.
    real_atom_index = is_real.reshape(-1).nonzero().squeeze(-1).to(IDX_DTYPE)
    found = _search_molecules(
        positions[is_real],
        thresholds,
        tile=tile,
        distance_kernel=distance_kernel,
        stage=stage,
        system=None if system is None else system[is_real],
    )
    with stage("pad to capacity"):
        return [
            join_pairs(
                [real_atom_index.index_select(0, pairs.idx_i)],
                [real_atom_index.index_select(0, pairs.idx_j)],
                padding,
                positions.device,
                index=k,
            )
            for k, pairs in enumerate(found)
        ]


def _search_periodic(
    positions: Tensor,
    is_real: Tensor,
    cell: ActiveCell,
    thresholds: tuple[float, ...],
    *,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    padding: Padding,
) -> list[FoundPairs]:
    """
    Padded pairs of a batch of cells, laid out as in
    :func:`_search_molecular`.

    The cells are searched in chunks, each with one shared ghost pool, to
    bound the peak memory (see :data:`_PAIRS_PER_CELL_SEARCH`).
    """
    n_systems, nat = is_real.shape
    cell_chunks = [(0, n_systems)]
    if n_systems > 1:
        cell_chunks = _split_cells_by_pair_budget(
            is_real, cell, max(thresholds)
        )

    if len(cell_chunks) == 1:
        return _search_cells(
            is_real,
            positions,
            thresholds,
            cell=cell,
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
            padding=padding,
        )

    # The indices stay in fragments, one per chunk and threshold, which
    # `join_pairs` joins with the padding in a single copy.
    chunks_per_threshold: list[list[tuple[Tensor, Tensor, Tensor]]] = [
        [] for _ in thresholds
    ]
    for first, stop in cell_chunks:
        found = _search_cells(
            is_real[first:stop],
            positions[first:stop],
            thresholds,
            cell=cell.slice_batch(first, stop),
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
        )

        # The chunk numbers its atoms from zero. `idx + offset` stays in
        # `IDX_DTYPE`, which cannot wrap: `build_neighborlists` has checked
        # that the flattened atom count fits it.
        offset = first * nat
        for chunks, pairs in zip(chunks_per_threshold, found):
            assert pairs.shift is not None
            if offset:
                pairs.idx_i.add_(offset)
                pairs.idx_j.add_(offset)

            chunks.append((pairs.idx_i, pairs.idx_j, pairs.shift))

    fragments_per_threshold: list[
        tuple[list[Tensor], list[Tensor], list[Tensor]]
    ] = []
    for chunks in chunks_per_threshold:
        fragments_i, fragments_j, fragments_shift = map(list, zip(*chunks))
        fragments_per_threshold.append(
            (fragments_i, fragments_j, fragments_shift)
        )

        # Only the fragment lists hold the pairs, so that joining them
        # frees each one.
        chunks.clear()

    with stage("pad to capacity"):
        return [
            join_pairs(
                fragments_i,
                fragments_j,
                padding,
                positions.device,
                index=k,
                fragments_shift=fragments_shift,
            )
            for k, (fragments_i, fragments_j, fragments_shift) in enumerate(
                fragments_per_threshold
            )
        ]


def search_structure(
    structure: Structure,
    thresholds: tuple[float, ...],
    *,
    tile: int,
    capacity: int | None,
    min_capacity: tuple[int, ...],
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
) -> tuple[list[FoundPairs], Tensor]:
    """
    Run the full construction search for a plain (unwrapped) structure.

    A single system is searched as a batch of one.

    Parameters
    ----------
    structure : Structure
        Single or batched structure.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    tile : int
        Maximum number of atoms per tile.
    capacity : int | None
        Fixed capacity of every list, ``None`` to round up the pair count.
    min_capacity : tuple[int, ...]
        Least capacity of each list, empty for none.
    distance_kernel : SearchKernelName | None
        Kernel of the exact distance filter, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.
    stage : StageHook
        Wraps each step of the search, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`.

    Returns
    -------
    tuple[list[FoundPairs], Tensor]
        The padded pairs of each threshold, and the boolean mask of the real
        atoms, shape ``(nat,)`` or ``(batch, nat)``.

    Raises
    ------
    ValueError
        A batch is searched with a zero radius.
    StructureError
        An atom has a coordinate that is not finite.
    """
    is_real = real_atoms(structure.numbers)
    nat = structure.numbers.shape[-1]
    batched = structure.numbers.ndim > 1
    if batched:
        _check_batched_search_radius(max(thresholds))

    if not bool((structure.positions.isfinite().all(-1) | ~is_real).all()):
        raise StructureError(
            "A neighbour list needs finite positions, but those of at least "
            "one atom are NaN or infinite."
        )

    n_systems = is_real.shape[0] if batched else 1
    is_real_2d = is_real.reshape(n_systems, nat)
    positions = structure.positions.reshape(n_systems, nat, 3)
    padding = Padding(capacity, n_systems * nat, min_capacity)

    if structure.lattice is None:
        system: Tensor | None = None
        if batched:
            system = torch.arange(n_systems, device=positions.device)
            system = system.unsqueeze(-1).expand(n_systems, nat)

        pairs = _search_molecular(
            positions,
            is_real_2d,
            system,
            thresholds,
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
            padding=padding,
        )
        return pairs, is_real

    # `Structure` fills in a mask whenever it has a lattice.
    assert structure.periodic is not None

    # Built, and thereby validated, up front: a singular cell would fail
    # its inversion with an opaque linear-algebra error, and the pair
    # estimate of the chunks divides by the volume.
    cell = ActiveCell.from_lattice(
        structure.lattice.expand(n_systems, 3, 3),
        structure.periodic.expand(n_systems, 3),
    )
    pairs = _search_periodic(
        positions,
        is_real_2d,
        cell,
        thresholds,
        tile=tile,
        distance_kernel=distance_kernel,
        stage=stage,
        padding=padding,
    )
    return pairs, is_real

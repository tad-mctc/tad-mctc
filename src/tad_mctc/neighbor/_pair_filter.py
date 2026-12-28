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
Neighbour search: unified tile-pair distance filter
===================================================

Exact atom-pair filtering over candidate tile pairs ``(tile_a, tile_b)``
for one or more distance thresholds, optionally remapping a periodic ghost
pool to atom indices and image shifts and padding each output buffer to its
capacity.

All four filter backends sit behind one dispatch seam
(:func:`filter_tile_pairs` / :func:`_select_pair_filter`):

* ``"native"`` -- CPU OpenMP C++ extension (:mod:`._backends.native`), fusing
  filtering, ghost remapping, and padding in one pass (``float32`` /
  ``float64``).
* ``"triton"`` -- CUDA fused Triton filter (:mod:`._backends.triton_pairs`), fusing
  counting, prefix sum, ghost remapping, and padded writing in place
  (``float32`` / ``float64`` and ``0 < tile <= MAX_TILE``).
* ``"baddbmm"`` -- chunked PyTorch filter with CPU batched-matmul squared
  distances (:func:`_baddbmm_distance_squared`).
* ``"broadcast"`` -- chunked PyTorch filter with universal broadcast squared
  distances (:func:`_broadcast_distance_squared`).

Both molecular and periodic cell searches call :func:`filter_tile_pairs`
through the same path, selecting the backend once per search.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import torch

from ..math import squared_norm
from ..typing import Tensor
from ._backends import native as _native
from ._backends import triton as _triton
from ._index import (
    IDX_DTYPE,
    SEARCH_KERNELS,
    SHIFT_DTYPE,
    SearchKernelName,
    StageHook,
    bucket_capacity,
    check_shift_range,
    no_stage_hook,
    squared_threshold,
)
from ._tiles import Tiles

__all__ = [
    "FoundPairs",
    "Padding",
    "PairFilter",
    "filter_tile_pairs",
    "join_pairs",
]

_DistanceFn = Callable[[Tensor, Tensor], Tensor]


class Padding(NamedTuple):
    """
    How to pad the pairs of one or more threshold lists: to ``capacity``
    slots (``None``: the pair count rounded up by
    :func:`.bucket_capacity`, but to at least ``min_capacity[k]`` when
    given), with ``value``, the phantom atom index, in every padded slot.
    """

    capacity: int | None
    value: int
    min_capacity: tuple[int, ...] = ()

    def minimum_for(self, index: int) -> int:
        """
        Least padded capacity of a list.

        Parameters
        ----------
        index : int
            Position of the threshold.

        Returns
        -------
        int
            The minimum, zero if none is set.
        """
        return self.min_capacity[index] if self.min_capacity else 0

    def capacity_for(self, index: int, n_found: int) -> int:
        """
        Number of slots of a list.

        Parameters
        ----------
        index : int
            Position of the threshold.
        n_found : int
            Number of pairs found for the threshold.

        Returns
        -------
        int
            The padded capacity.
        """
        return _capacity_for(n_found, self.capacity, self.minimum_for(index))


class FoundPairs(NamedTuple):
    """
    The atom pairs of one threshold.

    ``idx_i`` and ``idx_j`` start with ``min(n_found, len(idx_i))`` real
    pairs, followed by padding if the search was asked to pad. ``n_found``
    is how many pairs the search found; more than ``len(idx_i)`` means a
    fixed capacity was too small and the pairs are truncated. ``shift`` is
    the ``(len(idx_i), 3)`` periodic image shift when a ghost pool was
    remapped, else ``None``.
    """

    idx_i: Tensor
    idx_j: Tensor
    n_found: int
    shift: Tensor | None = None


class _PairFilterFn(Protocol):
    """Plain callable interface behind :class:`PairFilter`."""

    def __call__(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[FoundPairs]:
        """Filter candidate tile pairs within each threshold in ``thresholds``."""


@dataclass(frozen=True)
class PairFilter:
    """Exact tile-pair distance filter with optional ghost remap and padding."""

    name: SearchKernelName
    run: _PairFilterFn


def _capacity_for(n_found: int, capacity: int | None, minimum: int = 0) -> int:
    """
    Number of slots of a padded list that holds ``n_found`` pairs:
    ``capacity`` if fixed, otherwise ``n_found`` rounded up by
    :func:`.bucket_capacity`, but at least ``minimum``.
    ``native_pairs.cpp`` applies the same rule.
    """
    if capacity is not None:
        return capacity
    return max(bucket_capacity(n_found), minimum)


def join_pairs(
    fragments_i: list[Tensor],
    fragments_j: list[Tensor],
    padding: Padding | None,
    device: torch.device,
    *,
    index: int = 0,
    fragments_shift: list[Tensor] | None = None,
) -> FoundPairs:
    """
    Concatenate the fragments of a list's pairs into one :class:`FoundPairs`.

    Shifts are range-checked, narrowed to :data:`SHIFT_DTYPE`, and zero-padded
    to ``(capacity, 3)`` in one pass so :attr:`FoundPairs.shift` always matches
    ``len(idx_i)``. Each fragment list is emptied as soon as it is joined, to
    lower the peak memory of a large build.

    Parameters
    ----------
    fragments_i, fragments_j : list[Tensor]
        Atom indices of the pairs, in :data:`IDX_DTYPE`.
    padding : Padding | None
        How to pad the list, ``None`` for no padding.
    device : torch.device
        Device of the list.
    index : int, optional
        Position of the threshold in ``padding``. Defaults to ``0``.
    fragments_shift : list[Tensor] | None, optional
        Image shifts of the pairs. Defaults to ``None`` for a molecule.

    Returns
    -------
    FoundPairs
        The joined pairs.

    Raises
    ------
    ValueError
        A shift that is kept does not fit :data:`SHIFT_DTYPE`.
    """
    # `torch.cat` promotes mixed integer dtypes without a warning, which
    # would silently rebuild the whole list as `int64` and keep its peak.
    for fragment in (*fragments_i, *fragments_j):
        assert (
            fragment.dtype == IDX_DTYPE
        ), f"pair fragments must be {IDX_DTYPE}, got {fragment.dtype}"
    n_found = sum(int(fragment.shape[0]) for fragment in fragments_i)
    empty = torch.zeros(0, dtype=IDX_DTYPE, device=device)

    if padding is None:
        capacity = n_found
        tail, n_kept = empty, n_found
    else:
        capacity = padding.capacity_for(index, n_found)
        n_kept = min(n_found, capacity)
        tail = torch.full(
            (capacity - n_kept,), padding.value, dtype=IDX_DTYPE, device=device
        )

    def _slice_kept(fragments: list[Tensor]) -> list[Tensor]:
        if n_kept >= n_found:
            return list(fragments)
        kept: list[Tensor] = []
        remaining = n_kept
        for fragment in fragments:
            if remaining <= 0:
                break
            size = int(fragment.shape[0])
            kept.append(fragment[:remaining] if remaining < size else fragment)
            remaining -= size
        return kept

    def join(fragments: list[Tensor]) -> Tensor:
        if n_kept < n_found:
            # Truncated to a too-small fixed capacity, so there is no tail;
            # slice fragments before `torch.cat` to avoid pinning oversized
            # storage.
            joined = torch.cat([empty, *_slice_kept(fragments)])
        elif len(fragments) == 1 and tail.numel() == 0:
            joined = fragments.pop()
        else:
            # `empty` keeps `torch.cat` valid when there are no fragments.
            joined = torch.cat([empty, *fragments, tail])
        fragments.clear()
        return joined

    idx_i = join(fragments_i)
    idx_j = join(fragments_j)

    shift: Tensor | None = None
    if fragments_shift is not None:
        # Only the kept pairs are stored, so the shift of a discarded pair must
        # not raise here and hide the overflow.
        kept_shifts = _slice_kept(fragments_shift)
        fragments_shift.clear()
        narrowed: list[Tensor] = []
        for fragment in kept_shifts:
            if fragment.shape[0] == 0:
                continue
            if fragment.dtype != SHIFT_DTYPE:
                check_shift_range(fragment)
                fragment = fragment.to(SHIFT_DTYPE)
            narrowed.append(fragment)

        tail_len = capacity - n_kept
        if len(narrowed) == 1 and tail_len == 0:
            shift = narrowed[0]
        else:
            parts: list[Tensor] = [
                torch.zeros((0, 3), dtype=SHIFT_DTYPE, device=device),
                *narrowed,
            ]
            if tail_len > 0:
                parts.append(
                    torch.zeros((tail_len, 3), dtype=SHIFT_DTYPE, device=device)
                )
            shift = torch.cat(parts)

    return FoundPairs(idx_i, idx_j, n_found, shift=shift)


def _ghost_pairs_to_atom_pairs(
    ghost_i: Tensor,
    ghost_j: Tensor,
    owner: Tensor,
    shift: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Turn pairs of ghost-pool indices into the ``(idx_i, idx_j, shift)``
    entries of a periodic :class:`.list.NeighborList`.

    ``ghost_i`` is already a primary ghost, guaranteed by pure primary/ghost
    tiles and anchor-first ordering in
    :func:`~tad_mctc.neighbor._tiles.tile_pairs`, so the entry's shift reaches
    from ``ghost_i`` to ``ghost_j``.

    Parameters
    ----------
    ghost_i, ghost_j : Tensor
        Indices into the ghost pool, shape ``(n_pair,)``, with ``ghost_i``
        primary.
    owner : Tensor
        Atom each ghost is an image of, shape ``(n_ghost,)``.
    shift : Tensor
        Integer shift of each ghost relative to its atom's caller coordinates,
        shape ``(n_ghost, 3)``.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``idx_i`` and ``idx_j`` of shape ``(n_pair,)``, and ``shift`` of shape
        ``(n_pair, 3)``.
    """
    # `index_select` rather than advanced indexing: its CPU gather is about
    # twice as fast on pair-sized index tensors. `owner` is `IDX_DTYPE`, so
    # `idx_i` and `idx_j` keep that dtype.
    idx_i = owner.index_select(0, ghost_i)
    idx_j = owner.index_select(0, ghost_j)
    pair_shift = shift.index_select(0, ghost_j) - shift.index_select(0, ghost_i)
    return idx_i, idx_j, pair_shift


def _baddbmm_distance_squared(
    positions_a: Tensor, positions_b: Tensor
) -> Tensor:
    """
    ``|a - b|^2 = |a|^2 + |b|^2 - 2 a.b``, computed with one batched matmul
    instead of materialising the ``(chunk, tile_width, tile_width, 3)``
    broadcast difference tensor.

    CPU-only: 3-12x faster at default ``tile_width=32`` across ``float32``
    and ``float64``. Not extended to CUDA where the speedup reverses sign
    depending on precision and tile width (and Triton covers ``fp32``/``fp64``
    there). Only ever compared against ``threshold**2``, never square-rooted,
    so tiny negative cancellation values for near-coincident points stay
    within threshold.
    """
    # Measure positions from each tile pair's own first atom. Only relative
    # positions matter, and this keeps `|a|` and `|b|` near the tile size,
    # which `|a|^2 + |b|^2 - 2 a.b` needs at float32: far from the origin
    # it cancels catastrophically and loses real pairs.
    local_origin = positions_a[:, 0:1, :]
    positions_a = positions_a - local_origin
    positions_b = positions_b - local_origin

    squared_norm_a = squared_norm(positions_a)
    squared_norm_b = squared_norm(positions_b)
    squared_norm_sum = squared_norm_a.unsqueeze(2) + squared_norm_b.unsqueeze(1)
    return torch.baddbmm(
        squared_norm_sum,
        positions_a,
        positions_b.transpose(1, 2),
        alpha=-2.0,
        beta=1.0,
    )


def _broadcast_distance_squared(
    positions_a: Tensor, positions_b: Tensor
) -> Tensor:
    """Plain broadcast difference, squared and summed (universal fallback)."""
    difference = positions_a.unsqueeze(2) - positions_b.unsqueeze(1)
    return squared_norm(difference)


def _make_native_filter(module: Any) -> PairFilter:
    """Build a :class:`PairFilter` backed by the loaded C++ native extension."""

    def _filter_native(
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[FoundPairs]:
        del max_block
        capacity = None if padding is None else padding.capacity
        pad_value = None if padding is None else padding.value
        min_capacity = [] if padding is None else list(padding.min_capacity)
        thresholds_sq = [
            squared_threshold(t, positions.dtype) for t in thresholds
        ]
        with stage("pair filter"):
            native_result = module.atom_pairs_within_thresholds_cpu(
                tiles.index,
                tiles.valid,
                tile_a,
                tile_b,
                positions,
                thresholds_sq,
                pad_value=pad_value,
                capacity=capacity,
                owner=owner,
                shift=shift,
                min_capacity=min_capacity,
            )
        return [
            FoundPairs(idx_i, idx_j, n_found, pair_shift)
            for idx_i, idx_j, pair_shift, n_found in native_result
        ]

    return PairFilter("native", _filter_native)


def _filter_triton(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    padding: Padding | None,
    owner: Tensor | None,
    shift: Tensor | None,
    max_block: int,
    stage: StageHook,
) -> list[FoundPairs]:  # pragma: no cover - needs CUDA
    """CUDA fused Triton pair filter (count, prefix sum, write in place)."""
    del max_block
    dtype, device = positions.dtype, positions.device
    thresholds_squared = torch.tensor(
        [squared_threshold(t, dtype) for t in thresholds],
        dtype=dtype,
        device=device,
    )

    with stage("pair filter"):
        from ._backends import triton_pairs as _triton_pairs

        found = _triton_pairs.filter_pairs(
            tiles.index,
            tiles.valid,
            tile_a,
            tile_b,
            positions,
            thresholds_squared,
            None if padding is None else padding.capacity_for,
            padding.value if padding is not None else 0,
            owner=owner,
            shift=shift,
        )
    return [FoundPairs(*item) for item in found]


def _filter_chunks(
    distance_fn: _DistanceFn,
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    max_block: int,
    padding: Padding | None,
) -> list[FoundPairs]:
    """Chunked PyTorch pair scan evaluated with `distance_fn`."""
    tile_width = tiles.tile
    pairs_per_tile_pair = tile_width * tile_width
    chunk_size = max(1, max_block // pairs_per_tile_pair)

    slot_index = torch.arange(tile_width, device=positions.device)
    strict_upper_triangle = slot_index.view(-1, 1) < slot_index.view(1, -1)

    # Distances are compared in the positions' dtype against each squared
    # threshold (with slack) rounded once to that dtype, matching native C++.
    thresholds_squared = [
        torch.tensor(
            squared_threshold(threshold, positions.dtype),
            dtype=positions.dtype,
            device=positions.device,
        )
        for threshold in thresholds
    ]

    collected_i: list[list[Tensor]] = [[] for _ in thresholds]
    collected_j: list[list[Tensor]] = [[] for _ in thresholds]

    # One chunk per call so its temporaries are freed on return rather than
    # kept alive by loop variables into `join_pairs`.
    def filter_chunk(start: int) -> None:
        chunk_a = tile_a[start : start + chunk_size]
        chunk_b = tile_b[start : start + chunk_size]

        atoms_a = tiles.index[chunk_a]  # (chunk, tile_width)
        atoms_b = tiles.index[chunk_b]  # (chunk, tile_width)

        positions_a = positions[atoms_a]  # (chunk, tile_width, 3)
        positions_b = positions[atoms_b]  # (chunk, tile_width, 3)

        distance_squared = distance_fn(positions_a, positions_b)

        both_real = tiles.valid[chunk_a].unsqueeze(2) & tiles.valid[
            chunk_b
        ].unsqueeze(1)

        # Within one tile paired with itself, take the strict upper triangle
        # only (excludes self-pairs and duplicate (j, i)). Distinct tiles are
        # disjoint and enumerated once by `tile_pairs`.
        same_tile = (chunk_a == chunk_b).view(-1, 1, 1)
        keep_shape = ~same_tile | strict_upper_triangle
        candidate = both_real & keep_shape

        for k, threshold_squared in enumerate(thresholds_squared):
            keep = candidate & (distance_squared <= threshold_squared)
            block_sel, row_sel, col_sel = keep.nonzero(as_tuple=True)
            # Stored as `IDX_DTYPE` from the start so `torch.cat` in
            # `join_pairs` never widens the list to `int64`.
            collected_i[k].append(atoms_a[block_sel, row_sel].to(IDX_DTYPE))
            collected_j[k].append(atoms_b[block_sel, col_sel].to(IDX_DTYPE))

    for start in range(0, tile_a.shape[0], chunk_size):
        filter_chunk(start)

    return [
        join_pairs(
            fragments_i,
            fragments_j,
            padding,
            positions.device,
            index=k,
        )
        for k, (fragments_i, fragments_j) in enumerate(
            zip(collected_i, collected_j)
        )
    ]


def _make_chunked_filter(
    name: SearchKernelName, distance_fn: _DistanceFn
) -> PairFilter:
    """Build a chunked PyTorch :class:`PairFilter` backed by `distance_fn`."""

    def _filter_chunked(
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[FoundPairs]:
        # When remapping a ghost pool afterwards, pad ghost pairs with a
        # phantom ghost one past the pool so remapping writes final padded
        # slots in one pass.
        filter_padding = (
            padding._replace(value=positions.shape[0])
            if owner is not None and padding is not None
            else padding
        )
        with stage("pair filter"):
            raw_pairs = _filter_chunks(
                distance_fn,
                tiles,
                tile_a,
                tile_b,
                positions,
                thresholds,
                max_block=max_block,
                padding=filter_padding,
            )

        if owner is None:
            return raw_pairs

        assert shift is not None
        if padding is not None:
            owner = torch.cat([owner, owner.new_full((1,), padding.value)])
            shift = torch.cat([shift, shift.new_zeros(1, 3)])

        with stage("ghost pairs to atoms"):
            remapped: list[FoundPairs] = []
            while raw_pairs:
                ghost_pairs = raw_pairs.pop(0)
                idx_i, idx_j, pair_shift = _ghost_pairs_to_atom_pairs(
                    ghost_pairs.idx_i, ghost_pairs.idx_j, owner, shift
                )
                remapped.append(
                    FoundPairs(idx_i, idx_j, ghost_pairs.n_found, pair_shift)
                )
            return remapped

    return PairFilter(name, _filter_chunked)


_TRITON_FILTER = PairFilter("triton", _filter_triton)
_BADDBMM_FILTER = _make_chunked_filter("baddbmm", _baddbmm_distance_squared)
_BROADCAST_FILTER = _make_chunked_filter(
    "broadcast", _broadcast_distance_squared
)


def _try_select_native(
    positions: Tensor, *, selected: bool
) -> PairFilter | None:
    """
    Return a native CPU pair filter when applicable and loaded, raise if
    explicitly selected and unavailable, else return ``None``.
    """
    applicable = (
        positions.device.type == "cpu"
        and positions.dtype in _native.SUPPORTED_DTYPES
    )
    if not applicable:
        if selected:
            raise ValueError(
                "The native neighbour search was selected, but is not "
                "applicable: it is CPU-only and needs float32 or float64 "
                "positions, "
                f"got {positions.device.type} and {positions.dtype}."
            )
        return None

    module, info = _native.load(selected=selected)
    if module is not None:
        return _make_native_filter(module)

    if selected:
        raise ValueError(
            "The native neighbour search was selected, but it is "
            f"{info.origin}"
            + (f" ({info.error})" if info.error else "")
            + "; see tad_mctc.neighbor.native_build_info(selected=True)."
        )
    return None


def _select_pair_filter(
    positions: Tensor,
    tile_width: int,
    distance_kernel: SearchKernelName | None = None,
) -> PairFilter:
    """
    Select the exact pair-filter backend once for a tile-pair search.

    Priority when ``distance_kernel`` is ``None``:

    1. ``"native"`` -- CPU OpenMP C++ extension (when requested/precompiled on
       CPU for float32/float64).
    2. ``"triton"`` -- fused CUDA Triton filter (when
       :func:`._backends.triton_pairs.applicable` holds).
    3. ``"baddbmm"`` -- chunked PyTorch CPU batched-matmul filter.
    4. ``"broadcast"`` -- universal chunked PyTorch broadcast fallback.

    An explicit ``distance_kernel`` runs that exact backend or raises
    ``ValueError`` if unknown or not applicable; it never silently substitutes
    another kernel.
    """
    if distance_kernel is not None and distance_kernel not in SEARCH_KERNELS:
        raise ValueError(
            f"distance_kernel={distance_kernel!r} is not a known kernel; "
            f"must be one of {sorted(SEARCH_KERNELS)}"
        )

    if distance_kernel in (None, "native"):
        native = _try_select_native(
            positions, selected=(distance_kernel == "native")
        )
        if native is not None:
            return native
        assert distance_kernel is None

    if distance_kernel in (None, "triton"):
        if positions.device.type == "cuda" and _triton.is_available():
            from ._backends import triton_pairs as _triton_pairs

            if _triton_pairs.applicable(positions, tile_width):
                return _TRITON_FILTER
        if distance_kernel == "triton":
            raise ValueError(
                "distance_kernel='triton' requested, but is not applicable: "
                "requires CUDA with `triton` (and Python C headers) installed, "
                "float32 or float64 positions, and "
                f"0 < tile <= {_triton.TRITON_MAX_TILE}; got "
                f"device={positions.device}, dtype={positions.dtype}, "
                f"tile={tile_width}."
            )

    if distance_kernel in (None, "baddbmm"):
        if positions.device.type == "cpu":
            return _BADDBMM_FILTER
        if distance_kernel == "baddbmm":
            raise ValueError(
                "distance_kernel='baddbmm' requested, but is not applicable "
                f"for device={positions.device} (CPU-only)."
            )

    return _BROADCAST_FILTER


def filter_tile_pairs(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    max_block: int = 2_000_000,
    distance_kernel: SearchKernelName | None = None,
    padding: Padding | None = None,
    owner: Tensor | None = None,
    shift: Tensor | None = None,
    stage: StageHook = no_stage_hook,
) -> list[FoundPairs]:
    """
    Exact atom pairs for every threshold, from one scan over the tile pairs.

    Every threshold is checked against the same distances so candidate traversal
    is shared across cutoffs. When ``owner`` and ``shift`` are passed (for a
    periodic ghost pool), pairs are remapped to atom indices and relative image
    shifts, fused into the native/Triton write pass where supported or performed
    afterwards under ``stage("ghost pairs to atoms")`` on the chunked PyTorch
    path.

    Parameters
    ----------
    tiles : Tiles
        Tiles of the atoms or ghosts.
    tile_a, tile_b : Tensor
        Candidate tile pairs, shape ``(n_tile_pair,)``.
    positions : Tensor
        Cartesian coordinates of the atoms or ghosts, shape ``(n, 3)``.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    max_block : int, optional
        Maximum number of atom pairs per chunk of the PyTorch path. Defaults to
        ``2000000``.
    distance_kernel : SearchKernelName | None, optional
        Kernel of the exact distance filter, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`. Defaults to
        ``None``, i.e., the automatic choice.
    padding : Padding | None, optional
        How to pad each list. Defaults to ``None``, i.e., no padding.
    owner : Tensor | None, optional
        Atom each ghost is an image of, shape ``(n,)``. Defaults to ``None`` for
        a molecule.
    shift : Tensor | None, optional
        Integer image shift of each ghost, shape ``(n, 3)``. Defaults to
        ``None`` for a molecule.
    stage : StageHook, optional
        Wraps each step of the search, see
        :func:`~tad_mctc.neighbor.list.build_neighborlists`. Defaults to no
        wrapping.

    Returns
    -------
    list[FoundPairs]
        The pairs of each threshold.

    Raises
    ------
    ValueError
        Only one of ``owner`` and ``shift`` is given.
    """
    if (owner is None) != (shift is None):
        raise ValueError("`owner` and `shift` must be passed together.")

    backend = _select_pair_filter(positions, tiles.tile, distance_kernel)
    return backend.run(
        tiles,
        tile_a,
        tile_b,
        positions,
        thresholds,
        padding=padding,
        owner=owner,
        shift=shift,
        max_block=max_block,
        stage=stage,
    )

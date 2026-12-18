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
(:func:`filter_tile_pairs`):

* ``"native"`` -- CPU OpenMP C++ extension (:mod:`._native`), fusing
  filtering, ghost remapping, and padding in one pass.
* ``"triton"`` -- CUDA fused Triton filter (:mod:`._triton_pairs`) when
  applicable (float32/float64 and ``tile <= MAX_TILE``), falling back to
  the chunked PyTorch filter with the Triton distance kernel
  (:mod:`._distance_kernels`) otherwise.
* ``"baddbmm"`` -- chunked PyTorch filter with CPU batched-matmul
  squared distances.
* ``"broadcast"`` -- chunked PyTorch filter with universal broadcast
  squared distances.

Both molecular and periodic cell searches call :func:`filter_tile_pairs`
through the same path, selecting the backend once per search.
"""

from __future__ import annotations

import contextlib
from typing import Any, Literal, NamedTuple, Protocol

import torch

from ..typing import Tensor
from . import _distance_kernels, _native, _triton_pairs
from ._distance_kernels import DistanceKernel, squared_threshold
from ._tiles import Tiles

__all__ = [
    "PairFilter",
    "SearchKernelName",
    "StageHook",
    "_CAPACITY_BUCKET",
    "_IDX_DTYPE",
    "_IDX_MAX",
    "_SHIFT_DTYPE",
    "_Padding",
    "_Pairs",
    "_capacity_for",
    "_check_index_range",
    "_ghost_pairs_to_atom_pairs",
    "_join_pairs",
    "_no_stage_hook",
    "_select_pair_filter",
    "filter_tile_pairs",
]


SearchKernelName = Literal["native", "triton", "baddbmm", "broadcast"]
"""
The kernels a neighbour-list build can be told to use with its
``distance_kernel`` argument: the native CPU extension (see
:mod:`._native`) or one of the distance kernels of the pure-Python path
(:data:`._distance_kernels.DistanceKernelName`).
"""

_SEARCH_KERNELS: tuple[SearchKernelName, ...] = (
    "native",
    "triton",
    "baddbmm",
    "broadcast",
)


# Pair counts are rounded up to a multiple of this many slots, so that a
# trajectory whose pair count wobbles from step to step reuses one
# compiled graph instead of recompiling on every rebuild.
_CAPACITY_BUCKET = 4096

# Dtype in which `idx_i`/`idx_j` are *stored*: `int32`, 4 B per index
# instead of 8, which takes a list from 17 to 9 bytes per capacity slot. An
# atom index (the phantom `nat` included) stays far below 2**31 for any
# system that fits in memory, while the number of pairs, which does not, is
# only ever a tensor length, a slice bound or a native `int64_t`, never one
# of these indices.
#
# A consumer slices a chunk and passes it through `gather_index` (see
# `tad_mctc.neighbor.pairs.sum_over_neighborlist`) before any index use.
# From PyTorch 2.8 that is the slice itself, a view, so autograd keeps it
# for the backward pass at no cost. Before 2.8 (`setup.cfg` allows
# `torch>=2.4`), the backward pass threads the indices through `gather`
# (via `index_add`'s and `index_select`'s backward), which rejects a
# narrower index (`RuntimeError: gather(): Expected dtype int64 for index`)
# under `torch.autograd`, `jacrev` and `vmap`, so `gather_index` widens the
# chunk to `int64`. That copy is kept until the backward pass, 16 bytes per
# pair more than the views of an `int64` list were. Never widen the whole
# list. On CPU, an `int32` gather from rows of a table, like `(n, 3)`
# positions, has a much slower backward pass than an `int64` one, so the
# consumers gather from columns instead (see
# `pair_distance_squared_from_columns`). Every construction-side lookup table
# (`owner`, `real_atom_index`) is `int32` too, because an index operation
# returns the dtype of the table it reads, not of the index.
_IDX_DTYPE = torch.int32

# Largest value stored in `idx_i`/`idx_j`: the phantom index of padded slots,
# which is the number of atoms of the (flattened) system, or of a periodic
# search's ghost pool. A module constant, read at call time, so a test can
# lower it to exercise the guard without a huge system.
_IDX_MAX = torch.iinfo(_IDX_DTYPE).max

# Dtype of `shift`. Never used as a `gather`/`index_add` index -- only
# read and added into positions -- so it carries none of `_IDX_DTYPE`'s
# `int64` constraint and can be as small as the values it holds allow.
# A shift is relative to the caller's own, unwrapped positions, so it
# counts the image rings the cutoff reaches *plus* how many cells apart
# the two atoms are written. The second part grows without bound in an
# unwrapped MD trajectory, where atoms diffuse through many cells, and
# `torch.int8` (up to 127 cells) is too narrow for it. `torch.int16`
# covers 32767 cells; `_neighbor_list` raises for anything beyond that
# rather than truncating a shift silently.
_SHIFT_DTYPE = torch.int16


def _check_index_range(max_index: int, what: str = "atom") -> None:
    """
    Raise ``ValueError`` if ``max_index`` does not fit :data:`_IDX_DTYPE`.

    ``max_index`` is the largest value that will be stored: the phantom
    index of the padding, i.e. the (flattened, batched) atom count, or the
    size of a periodic search's ghost pool. There is no ``int64`` fallback:
    a system with more than ``2**31 - 1`` such entries would need far more
    memory than its list.
    """
    if max_index > _IDX_MAX:
        raise ValueError(
            f"The largest {what} index of this neighbour list would be "
            f"{max_index}, above the {_IDX_MAX} (int32 maximum) that "
            "`idx_i`/`idx_j` can store."
        )


class StageHook(Protocol):
    """Context manager factory entered around one labelled step of a
    neighbour-list build (see :func:`.list.build_neighborlists`)."""

    def __call__(self, label: str) -> contextlib.AbstractContextManager[object]:
        """Return a context manager wrapping build stage ``label``."""


def _no_stage_hook(label: str) -> contextlib.AbstractContextManager[None]:
    """The default stage hook: runs each step as it is."""
    del label
    return contextlib.nullcontext()


class _Padding(NamedTuple):
    """
    How to pad the pairs of one or more threshold lists: to ``capacity``
    slots (``None``: the pair count rounded up to a multiple of
    :data:`_CAPACITY_BUCKET`, but to at least ``min_capacity[k]`` when
    given), with ``value``, the phantom atom index, in every padded slot.
    """

    capacity: int | None
    value: int
    min_capacity: tuple[int, ...] = ()

    def minimum_for(self, index: int) -> int:
        """Least padded capacity for threshold ``index``."""
        return self.min_capacity[index] if self.min_capacity else 0

    def capacity_for(self, index: int, n_found: int) -> int:
        """Padded slot count for ``n_found`` pairs of threshold ``index``."""
        return _capacity_for(n_found, self.capacity, self.minimum_for(index))


class _Pairs(NamedTuple):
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


def _capacity_for(n_found: int, capacity: int | None, minimum: int = 0) -> int:
    """
    Number of slots of a padded list that holds ``n_found`` pairs:
    ``capacity`` if fixed, otherwise ``n_found`` rounded up to a multiple
    of :data:`_CAPACITY_BUCKET`, but at least ``minimum``.
    ``_native_pairs.cpp`` applies the same rule.
    """
    if capacity is not None:
        return capacity
    return max(-(-n_found // _CAPACITY_BUCKET) * _CAPACITY_BUCKET, minimum)


def _join_pairs(
    fragments_i: list[Tensor],
    fragments_j: list[Tensor],
    padding: _Padding | None,
    device: torch.device,
    *,
    index: int = 0,
    shift: Tensor | None = None,
) -> _Pairs:
    """
    Concatenate fragments of a list's pairs into one :class:`_Pairs`, padded
    to its capacity if ``padding`` is given.

    The padding is part of the same concatenation, so every pair is copied
    once. Each fragment list is emptied as soon as it is joined, to lower
    the peak memory of a large build.
    """
    # `torch.cat` promotes mixed integer dtypes without a warning, which
    # would silently rebuild the whole list as `int64` and keep its peak.
    for fragment in (*fragments_i, *fragments_j):
        assert (
            fragment.dtype == _IDX_DTYPE
        ), f"pair fragments must be {_IDX_DTYPE}, got {fragment.dtype}"
    n_found = sum(int(fragment.shape[0]) for fragment in fragments_i)
    empty = torch.zeros(0, dtype=_IDX_DTYPE, device=device)

    if padding is None:
        tail, n_kept = empty, n_found
    else:
        capacity = padding.capacity_for(index, n_found)
        n_kept = min(n_found, capacity)
        tail = torch.full(
            (capacity - n_kept,), padding.value, dtype=_IDX_DTYPE, device=device
        )

    def join(fragments: list[Tensor]) -> Tensor:
        if n_kept < n_found:
            # Truncated to a too-small fixed capacity, so there is no tail;
            # slice fragments before `torch.cat` to avoid pinning oversized storage.
            kept: list[Tensor] = [empty]
            remaining = n_kept
            for fragment in fragments:
                if remaining <= 0:
                    break
                size = int(fragment.shape[0])
                kept.append(
                    fragment[:remaining] if remaining < size else fragment
                )
                remaining -= size
            joined = torch.cat(kept)
        elif len(fragments) == 1 and tail.numel() == 0:
            joined = fragments.pop()
        else:
            # `empty` keeps `torch.cat` valid when there are no fragments.
            joined = torch.cat([empty, *fragments, tail])
        fragments.clear()
        return joined

    idx_i = join(fragments_i)
    idx_j = join(fragments_j)
    return _Pairs(idx_i, idx_j, n_found, shift=shift)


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
    """
    # `index_select` rather than advanced indexing: its CPU gather is about
    # twice as fast on pair-sized index tensors. `owner` is `_IDX_DTYPE`, so
    # `idx_i` and `idx_j` keep that dtype.
    idx_i = owner.index_select(0, ghost_i)
    idx_j = owner.index_select(0, ghost_j)
    pair_shift = shift.index_select(0, ghost_j) - shift.index_select(0, ghost_i)
    return idx_i, idx_j, pair_shift


class PairFilter(Protocol):
    """Exact tile-pair distance filter with optional ghost remap and padding."""

    name: str

    def __call__(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: _Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[_Pairs]:
        """Filter candidate tile pairs within each threshold in ``thresholds``."""


class _NativePairFilter:
    """CPU OpenMP C++ pair filter fusing distance test, ghost remap, and padding."""

    name = "native"

    def __init__(self, module: Any) -> None:
        self._module = module

    def __call__(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: _Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[_Pairs]:
        del max_block
        capacity = None if padding is None else padding.capacity
        pad_value = None if padding is None else padding.value
        min_capacity = [] if padding is None else list(padding.min_capacity)
        thresholds_sq = [
            squared_threshold(t, positions.dtype) for t in thresholds
        ]
        with stage("pair filter"):
            native_result = self._module.atom_pairs_within_thresholds_cpu(
                tiles.index,
                tiles.valid,
                tile_a,
                tile_b,
                positions,
                thresholds_sq,
                pad_value=pad_value,
                capacity=capacity,
                capacity_bucket=_CAPACITY_BUCKET,
                owner=owner,
                shift=shift,
                min_capacity=min_capacity,
            )
        return [
            _Pairs(idx_i, idx_j, n_found, pair_shift)
            for idx_i, idx_j, pair_shift, n_found in native_result
        ]


class _FusedTritonPairFilter:
    """CUDA fused Triton pair filter (count, prefix sum, write in place)."""

    name = "triton"

    def __call__(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: _Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[_Pairs]:  # pragma: no cover - needs CUDA
        del max_block
        dtype, device = positions.dtype, positions.device
        thresholds_squared = torch.tensor(
            [squared_threshold(t, dtype) for t in thresholds],
            dtype=dtype,
            device=device,
        )

        with stage("pair filter"):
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
        return [_Pairs(*item) for item in found]


_FUSED_TRITON_FILTER = _FusedTritonPairFilter()


class _ChunkedPythonPairFilter:
    """Chunked PyTorch pair filter backed by one :class:`DistanceKernel`."""

    def __init__(self, kernel: DistanceKernel) -> None:
        self.name = kernel.name
        self._kernel = kernel

    def __call__(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        padding: _Padding | None,
        owner: Tensor | None,
        shift: Tensor | None,
        max_block: int,
        stage: StageHook,
    ) -> list[_Pairs]:
        # When remapping a ghost pool afterwards, pad ghost pairs with a
        # phantom ghost one past the pool so remapping writes the final
        # padded slots in one pass.
        filter_padding = (
            padding._replace(value=positions.shape[0])
            if owner is not None and padding is not None
            else padding
        )
        with stage("pair filter"):
            raw_pairs = self._filter_chunks(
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
            remapped: list[_Pairs] = []
            while raw_pairs:
                ghost_pairs = raw_pairs.pop(0)
                idx_i, idx_j, pair_shift = _ghost_pairs_to_atom_pairs(
                    ghost_pairs.idx_i, ghost_pairs.idx_j, owner, shift
                )
                remapped.append(
                    _Pairs(idx_i, idx_j, ghost_pairs.n_found, pair_shift)
                )
            return remapped

    def _filter_chunks(
        self,
        tiles: Tiles,
        tile_a: Tensor,
        tile_b: Tensor,
        positions: Tensor,
        thresholds: tuple[float, ...],
        *,
        max_block: int,
        padding: _Padding | None,
    ) -> list[_Pairs]:
        tile_width = tiles.tile
        pairs_per_tile_pair = tile_width * tile_width
        chunk_size = max(1, max_block // pairs_per_tile_pair)

        slot_index = torch.arange(tile_width, device=positions.device)
        strict_upper_triangle = slot_index.view(-1, 1) < slot_index.view(1, -1)

        # The distances are compared in the positions' dtype, against each
        # squared threshold (with a few ulps of slack, so that the kernels
        # agree on a pair right at it) rounded once to that dtype, exactly as
        # the native path compares them.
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

        # One chunk per call, so that its temporaries (the distance block,
        # the masks and the `nonzero` indices, together several times the
        # pairs it keeps) are freed on return rather than kept by the loop
        # variables of the last chunk into `_join_pairs`.
        def filter_chunk(start: int) -> None:
            chunk_a = tile_a[start : start + chunk_size]
            chunk_b = tile_b[start : start + chunk_size]

            atoms_a = tiles.index[chunk_a]  # (chunk, tile_width)
            atoms_b = tiles.index[chunk_b]  # (chunk, tile_width)

            positions_a = positions[atoms_a]  # (chunk, tile_width, 3)
            positions_b = positions[atoms_b]  # (chunk, tile_width, 3)

            distance_squared = self._kernel.compute(positions_a, positions_b)

            both_real = tiles.valid[chunk_a].unsqueeze(2) & tiles.valid[
                chunk_b
            ].unsqueeze(1)

            # Within one tile paired with itself, take the strict upper
            # triangle only: it excludes self-pairs and, since the two tiles
            # are the same atom set, avoids listing both (i, j) and (j, i).
            # Between two distinct tiles the full block is correct as is,
            # since the two atom sets are disjoint and each unordered tile
            # pair is enumerated exactly once by `tile_pairs`.
            same_tile = (chunk_a == chunk_b).view(-1, 1, 1)
            keep_shape = ~same_tile | strict_upper_triangle
            candidate = both_real & keep_shape

            for k, threshold_squared in enumerate(thresholds_squared):
                keep = candidate & (distance_squared <= threshold_squared)
                block_sel, row_sel, col_sel = keep.nonzero(as_tuple=True)
                # Stored as `_IDX_DTYPE` from the start: `torch.cat` in
                # `_join_pairs` would otherwise promote the whole list to
                # `int64`.
                collected_i[k].append(
                    atoms_a[block_sel, row_sel].to(_IDX_DTYPE)
                )
                collected_j[k].append(
                    atoms_b[block_sel, col_sel].to(_IDX_DTYPE)
                )

        for start in range(0, tile_a.shape[0], chunk_size):
            filter_chunk(start)

        return [
            _join_pairs(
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


def _try_select_native(
    positions: Tensor, *, selected: bool
) -> _NativePairFilter | None:
    """Return a native CPU pair filter when applicable and loaded, raise if
    explicitly selected and unavailable, else return ``None``."""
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
        return _NativePairFilter(module)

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

    1. Native CPU OpenMP C++ extension (when requested/precompiled on CPU
       for float32/float64).
    2. Fused CUDA Triton filter (when :func:`._triton_pairs.applicable` holds).
    3. Chunked PyTorch filter using the kernel chosen by
       :func:`._distance_kernels.select_kernel` (unfused ``"triton"``,
       ``"baddbmm"``, or ``"broadcast"``).
    """
    if distance_kernel is not None and distance_kernel not in _SEARCH_KERNELS:
        raise ValueError(
            f"distance_kernel={distance_kernel!r} is not a known kernel; "
            f"must be one of {sorted(_SEARCH_KERNELS)}"
        )

    if distance_kernel in (None, "native"):
        native = _try_select_native(
            positions, selected=(distance_kernel == "native")
        )
        if native is not None:
            return native
        assert distance_kernel is None

    if distance_kernel in (None, "triton") and _triton_pairs.applicable(
        positions, tile_width
    ):
        return _FUSED_TRITON_FILTER

    kernel = _distance_kernels.select_kernel(
        positions.device, force=distance_kernel
    )
    return _ChunkedPythonPairFilter(kernel)


def filter_tile_pairs(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    max_block: int = 2_000_000,
    distance_kernel: SearchKernelName | None = None,
    padding: _Padding | None = None,
    owner: Tensor | None = None,
    shift: Tensor | None = None,
    stage: StageHook = _no_stage_hook,
) -> list[_Pairs]:
    """
    Exact atom pairs for every threshold in ``thresholds``, from one shared
    scan over the candidate tile pairs ``(tile_a, tile_b)``.

    Every threshold is checked against the same distances so candidate
    traversal is shared across cutoffs. When ``owner`` and ``shift`` are
    passed (for a periodic ghost pool), pairs are remapped to atom indices
    and relative image shifts, fused into the native/Triton write pass where
    supported or performed afterwards under ``stage("ghost pairs to atoms")``
    on the chunked PyTorch path.
    """
    if (owner is None) != (shift is None):
        raise ValueError("`owner` and `shift` must be passed together.")

    backend = _select_pair_filter(positions, tiles.tile, distance_kernel)
    return backend(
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

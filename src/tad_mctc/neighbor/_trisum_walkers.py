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
Triangle-sum index walkers
==========================

Internal index adapters consumed by :mod:`tad_mctc.neighbor.trisum`: packs a
:class:`~tad_mctc.neighbor.triangles.Triangles` (CSR) or
:class:`~tad_mctc.neighbor.tile_triangles.TileTriangles` (8x8x8 cluster-tile)
index into flat tensors for :class:`~tad_mctc.neighbor.trisum._TriangleReduce`
and performs the chunked gather/evaluate/scatter walk for each layout.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from ..tools import is_compiling
from ..typing import Tensor
from ._index import check_native_code
from .pairs import add_rows, gather_index, gather_rows
from .tile_triangles import TILE_SIZE, TileTriangles
from .triangles import Triangles, decode_candidates, native_decode_available

__all__ = [
    "CSR_WALKER",
    "IndexTensors",
    "IndexWalker",
    "TILE_WALKER",
    "mask_candidates",
    "prepare_index",
]

_CHUNK_CPU = 65_536
_CHUNK_GPU = 262_144
_CHUNK_COMPILED = 1 << 20
"""
Candidates per chunk: on a CPU, on a GPU (smaller chunks are bound by
their kernel launches), and under ``torch.compile``, which unrolls the walk
over the chunks into its graph.
"""

_TILE_TRIPLE_VOLUME = TILE_SIZE**3

IndexTensors = tuple[Tensor | None, ...]
"""
Flat index tensor tuple passed through ``_TriangleReduce``. Invariant:
slot ``0`` is always a non-``None`` :class:`Tensor` on the index device.
"""


@dataclasses.dataclass(frozen=True)
class _Spec:
    """
    The static part of a reduction: the index walker, the per-chunk function
    `fn`, and how its inputs and outputs are grouped.

    ``fn(valid, sides, vertices, globals, eager)`` gets, for the three sides,
    the tuples of the `n_entry` entry inputs, for the three points the tuples
    of the `n_point` point inputs, the `n_global` global inputs, and whether
    the currently executing walk is running eagerly (outside transforms,
    ``torch.compile``, and ``meta``), and returns
    ``(entry_out, point_out, global_out)``: for the three sides tuples of
    `n_entry_out` values per candidate, scattered to the entries; for the
    three points tuples of `n_point_out` values per candidate, scattered to
    the points; and `n_global_out` values already summed over the chunk.
    Invalid candidates must contribute nothing (``fn`` masks them).

    The walk over the index of `points` points hands ``fn`` at most `chunk` of
    the `capacity` candidates at a time, and replaces the entry inputs of the
    invalid ones by the values `fills`, which are finite in ``fn``.

    A dataclass, not a named tuple: the inputs of the autograd function are
    flattened as a pytree by ``vmap``, and the spec must stay one leaf.
    """

    walker: IndexWalker
    fn: Callable[..., Any]
    n_entry: int
    n_point: int
    n_global: int
    n_entry_out: int
    n_point_out: int
    n_global_out: int
    fills: tuple[float, ...]
    capacity: int
    points: int
    chunk: int
    eager: bool = False
    fused: bool = False
    active: tuple[bool, ...] | None = None


_WalkFn = Callable[
    [
        _Spec,
        IndexTensors,
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
    ],
    tuple[Tensor, ...],
]


@dataclasses.dataclass(frozen=True)
class IndexWalker:
    """Static, hashable layout adapter stored on :class:`_Spec`."""

    n_index: int
    walk: _WalkFn


@dataclasses.dataclass(frozen=True)
class _PreparedIndex:
    """Validated flat index tensors and static walk parameters for one call."""

    walker: IndexWalker
    tensors: IndexTensors
    capacity: int
    points: int
    chunk: int


class _Index(NamedTuple):
    """
    The tensors of a :class:`Triangles` index (`code` ``None`` for a
    molecule), passed to ``_TriangleReduce`` as flat inputs so ``vmap`` maps
    stacked indices of several systems.
    """

    first: Tensor
    centre: Tensor
    other: Tensor
    code: Tensor | None
    key: Tensor
    base: Tensor


class _TileIndex(NamedTuple):
    """
    The tensors of a materialized :class:`TileTriangles` index, passed as
    flat inputs to ``_TriangleReduce`` so ``vmap`` and ``torch.compile``
    trace through fixed-shape tile chunks with zero candidate decoding.
    """

    ab: Tensor
    ac: Tensor
    bc: Tensor
    tp_a: Tensor
    tp_b: Tensor
    cluster_atoms: Tensor
    pair_mask: Tensor


def _scatter_add(
    acc: Tensor | None,
    shape: tuple[int, ...],
    idx: Tensor,
    value: Tensor,
    *,
    in_place: bool,
) -> Tensor:
    """Accumulate `value` at `idx` into `acc`, lazily allocating `shape`."""
    if acc is None:
        acc = value.new_zeros(shape)
    return (
        acc.index_add_(0, idx, value) if in_place else add_rows(acc, idx, value)
    )


def _accumulate_globals(
    global_out: list[Tensor | None],
    g_out: Sequence[Tensor],
    *,
    in_place: bool,
) -> None:
    """Accumulate chunk-summed global outputs in place or functionally."""
    for m, val in enumerate(g_out):
        acc = global_out[m]
        if acc is None:
            global_out[m] = val.clone() if in_place else val
        elif in_place:
            acc.add_(val)
        else:
            global_out[m] = acc + val


def _unpack_csr_index(tensors: IndexTensors) -> _Index:
    """Narrow a 6-slot flat CSR index tuple to :class:`_Index`."""
    first, centre, other, code, key, base = tensors
    assert (
        first is not None
        and centre is not None
        and other is not None
        and key is not None
        and base is not None
    )
    return _Index(first, centre, other, code, key, base)


def _unpack_tile_index(tensors: IndexTensors) -> _TileIndex:
    """Narrow a 7-slot flat cluster-tile index tuple to :class:`_TileIndex`."""
    ab, ac, bc, tp_a, tp_b, cluster_atoms, pair_mask = tensors
    assert (
        ab is not None
        and ac is not None
        and bc is not None
        and tp_a is not None
        and tp_b is not None
        and cluster_atoms is not None
        and pair_mask is not None
    )
    return _TileIndex(ab, ac, bc, tp_a, tp_b, cluster_atoms, pair_mask)


def mask_candidates(valid: Tensor, values: Tensor, fill: float = 0.0) -> Tensor:
    """
    Replace invalid leading candidate rows of `values` with `fill`.

    Parameters
    ----------
    valid : Tensor
        Boolean mask of shape ``(n,)``.
    values : Tensor
        Values of the candidates, shape ``(n, ...)``.
    fill : float, optional
        Value of the invalid rows. Defaults to ``0.0``.

    Returns
    -------
    Tensor
        The masked values, same shape as ``values``.
    """
    mask = valid.view(-1, *([1] * (values.dim() - 1)))
    return torch.where(mask, values, fill)


def _walk_csr(
    spec: _Spec,
    raw_index: IndexTensors,
    entry: tuple[Tensor, ...],
    point: tuple[Tensor, ...],
    globals_: tuple[Tensor, ...],
) -> tuple[Tensor, ...]:
    """
    Chunked reduction over CSR :class:`Triangles` candidates: fixed-shape
    under transforms/compile, and compacted in place when eager without grad.
    """
    index = _unpack_csr_index(raw_index)
    n_entry_slots = index.centre.shape[-1]
    compact = spec.eager
    in_place = spec.eager and not torch.is_grad_enabled()
    use_native = native_decode_available(index.first)

    entry_out: list[Tensor | None] = [None] * spec.n_entry_out
    point_out: list[Tensor | None] = [None] * spec.n_point_out
    global_out: list[Tensor | None] = [None] * spec.n_global_out

    limit = (
        min(spec.capacity, int(index.first[-1].item()))
        if compact
        else spec.capacity
    )
    # An empty walk still evaluates `fn` once, for the shapes of its outputs.
    # No `range` for a single chunk: under `torch.compile`, it would fix the
    # capacity as a constant and recompile for every new index size.
    starts = range(0, limit, spec.chunk) if limit > spec.chunk else [0]
    initialized = False
    for start in starts:
        size = min(spec.chunk, limit - start)
        c, j, k, a, b, s, valid = decode_candidates(
            *index,
            n_point=spec.points,
            start=start,
            size=size,
            compact=compact,
            use_native=use_native,
        )
        if compact and c.shape[0] == 0 and initialized:
            continue

        def side(values: Tensor, idx: Tensor, fill: float) -> Tensor:
            gathered = gather_rows(values, idx)
            if valid is None:
                return gathered
            return mask_candidates(valid, gathered, fill)

        sides = tuple(
            tuple(side(x, idx, f) for x, f in zip(entry, spec.fills))
            for idx in (a, b, s)
        )
        vertices = tuple(
            tuple(gather_rows(x, idx) for x in point) for idx in (c, j, k)
        )
        e_out, p_out, g_out = spec.fn(
            valid, sides, vertices, globals_, spec.eager
        )

        for m in range(spec.n_entry_out):
            for idx, values in zip((a, b, s), e_out):
                val = values[m]
                entry_out[m] = _scatter_add(
                    entry_out[m],
                    (n_entry_slots, *val.shape[1:]),
                    idx,
                    val,
                    in_place=in_place,
                )

        for m in range(spec.n_point_out):
            for idx, values in zip((c, j, k), p_out):
                val = values[m]
                point_out[m] = _scatter_add(
                    point_out[m],
                    (spec.points, *val.shape[1:]),
                    idx,
                    val,
                    in_place=in_place,
                )

        _accumulate_globals(global_out, g_out, in_place=in_place)
        initialized = True

    out = (*entry_out, *point_out, *global_out)
    assert all(o is not None for o in out)
    return tuple(o for o in out if o is not None)


def _walk_tiles(
    spec: _Spec,
    raw_index: IndexTensors,
    entry: tuple[Tensor, ...],
    point: tuple[Tensor, ...],
    globals_: tuple[Tensor, ...],
) -> tuple[Tensor, ...]:
    """
    Chunked reduction over materialized 8x8x8 tile triples (zero candidate
    decoding). Passes flattened ``(k * 512, *tail)`` side/vertex tensors to
    ``spec.fn`` so every formula written for :class:`Triangles` works
    unchanged, then reduces over the broadcast tile axes before scattering.
    """
    index = _unpack_tile_index(raw_index)
    n_tp = int(index.pair_mask.shape[0])
    in_place = spec.eager and not torch.is_grad_enabled()

    entry_out: list[Tensor | None] = [None] * spec.n_entry_out
    point_out: list[Tensor | None] = [None] * spec.n_point_out
    global_out: list[Tensor | None] = [None] * spec.n_global_out

    # Pad point inputs once with a constant unit row for phantom slots, and
    # mask invalid `(k, 8, 8, 8)` vertex slots to unit below so singular
    # values on disconnected atoms or phantom slots cannot leak NaN gradients
    # onto real atoms.
    padded_points = tuple(
        torch.cat([v, v.new_ones((1, *v.shape[1:]))], dim=0) for v in point
    )

    # No `range` for a single chunk, as in `_walk_csr`.
    limit = spec.capacity
    starts = range(0, limit, spec.chunk) if limit > spec.chunk else [0]
    for start in starts:
        stop = min(start + spec.chunk, limit)
        ab_i = gather_index(index.ab[start:stop])
        ac_i = gather_index(index.ac[start:stop])
        bc_i = gather_index(index.bc[start:stop])
        k = int(ab_i.shape[0])
        n_flat = k * _TILE_TRIPLE_VOLUME

        ok_4d = (
            gather_rows(index.pair_mask, ab_i).unsqueeze(1)
            & gather_rows(index.pair_mask, ac_i).unsqueeze(2)
            & gather_rows(index.pair_mask, bc_i).unsqueeze(3)
        )
        ok_flat = ok_4d.reshape(n_flat)

        def _gather_side(
            values: Tensor, idx: Tensor, unsq_dim: int, fill: float
        ) -> Tensor:
            tail = values.shape[3:]
            gathered = gather_rows(values, idx).unsqueeze(unsq_dim)
            ok_v = ok_4d.reshape(
                k, TILE_SIZE, TILE_SIZE, TILE_SIZE, *([1] * len(tail))
            )
            return torch.where(ok_v, gathered, fill).reshape(n_flat, *tail)

        sides = tuple(
            tuple(
                _gather_side(x, idx, udim, f) for x, f in zip(entry, spec.fills)
            )
            for idx, udim in ((ab_i, 1), (ac_i, 2), (bc_i, 3))
        )

        a_tile = gather_index(gather_rows(index.tp_a, ab_i))
        b_tile = gather_index(gather_rows(index.tp_b, ab_i))
        c_tile = gather_index(gather_rows(index.tp_b, ac_i))
        a_atoms = gather_index(gather_rows(index.cluster_atoms, a_tile))
        b_atoms = gather_index(gather_rows(index.cluster_atoms, b_tile))
        c_atoms = gather_index(gather_rows(index.cluster_atoms, c_tile))

        def _gather_vertex(
            v_pad: Tensor, atoms: Tensor, view_shape: tuple[int, ...]
        ) -> Tensor:
            tail = v_pad.shape[1:]
            gathered = gather_rows(v_pad, atoms.reshape(-1)).reshape(
                *view_shape, *tail
            )
            ok_v = ok_4d.reshape(
                k, TILE_SIZE, TILE_SIZE, TILE_SIZE, *([1] * len(tail))
            )
            return torch.where(ok_v, gathered, v_pad.new_ones(())).reshape(
                n_flat, *tail
            )

        vertices = (
            tuple(
                _gather_vertex(vp, a_atoms, (k, 1, 1, TILE_SIZE))
                for vp in padded_points
            ),
            tuple(
                _gather_vertex(vp, b_atoms, (k, 1, TILE_SIZE, 1))
                for vp in padded_points
            ),
            tuple(
                _gather_vertex(vp, c_atoms, (k, TILE_SIZE, 1, 1))
                for vp in padded_points
            ),
        )

        e_out, p_out, g_out = spec.fn(
            ok_flat, sides, vertices, globals_, spec.eager
        )

        for m in range(spec.n_entry_out):
            for idx, sum_dim, values in zip(
                (ab_i, ac_i, bc_i), (1, 2, 3), e_out
            ):
                val = values[m]
                tail = val.shape[1:]
                reduced = val.reshape(
                    k, TILE_SIZE, TILE_SIZE, TILE_SIZE, *tail
                ).sum(dim=sum_dim)
                entry_out[m] = _scatter_add(
                    entry_out[m],
                    (n_tp, TILE_SIZE, TILE_SIZE, *tail),
                    idx,
                    reduced,
                    in_place=in_place,
                )

        for m in range(spec.n_point_out):
            for atoms, sum_dims, values in zip(
                (a_atoms, b_atoms, c_atoms), ((1, 2), (1, 3), (2, 3)), p_out
            ):
                val = values[m]
                tail = val.shape[1:]
                reduced = (
                    val.reshape(k, TILE_SIZE, TILE_SIZE, TILE_SIZE, *tail)
                    .sum(dim=sum_dims)
                    .reshape(k * TILE_SIZE, *tail)
                )
                point_out[m] = _scatter_add(
                    point_out[m],
                    (spec.points + 1, *tail),
                    atoms.reshape(-1),
                    reduced,
                    in_place=in_place,
                )

        _accumulate_globals(global_out, g_out, in_place=in_place)

    trimmed_points = tuple(p[: spec.points] for p in point_out if p is not None)
    out = (
        *(e for e in entry_out if e is not None),
        *trimmed_points,
        *(g for g in global_out if g is not None),
    )
    assert len(out) == spec.n_entry_out + spec.n_point_out + spec.n_global_out
    return out


CSR_WALKER = IndexWalker(n_index=len(_Index._fields), walk=_walk_csr)
TILE_WALKER = IndexWalker(n_index=len(_TileIndex._fields), walk=_walk_tiles)


def _check_devices(
    device: torch.device,
    entry: Sequence[Tensor],
    point: Sequence[Tensor],
    params: Sequence[Tensor],
) -> None:
    """Raise unless every value input lives on `device`."""
    others = {t.device for t in (*entry, *point, *params)} - {device}
    if others:
        raise ValueError(
            f"The index is on {device}, but values of the triangles on "
            f"{', '.join(sorted(str(d) for d in others))}."
        )


def _resolve_chunk(device: torch.device, chunk: int | None) -> int:
    """Resolve default candidate chunk size and validate `chunk >= 1`."""
    if chunk is None:
        if is_compiling():
            return _CHUNK_COMPILED
        return _CHUNK_CPU if device.type == "cpu" else _CHUNK_GPU

    if chunk < 1:
        raise ValueError(f"A chunk needs at least one candidate, not {chunk}.")
    return chunk


def prepare_index(
    triangles: Triangles | TileTriangles,
    entry: Sequence[Tensor],
    point: Sequence[Tensor],
    params: Sequence[Tensor],
    chunk: int | None,
) -> _PreparedIndex:
    """
    Validate the inputs of a triangle sum and prepare its index.

    Parameters
    ----------
    triangles : Triangles | TileTriangles
        Index of the triangles.
    entry : Sequence[Tensor]
        Values per entry of the index.
    point : Sequence[Tensor]
        Values per point.
    params : Sequence[Tensor]
        Other tensors of the formula.
    chunk : int | None
        Candidates per chunk, ``None`` for the default of the device.

    Returns
    -------
    _PreparedIndex
        Flat index tensors and the walker that enumerates them.

    Raises
    ------
    ValueError
        A tensor is on another device or has the wrong leading shape, or
        ``chunk`` is smaller than one.
    RuntimeError
        Native code for the sums can crash or be wrong (see
        :func:`~tad_mctc.neighbor._index.check_native_code`).
    """
    device = triangles.device
    _check_devices(device, entry, point, params)

    # The points of bare pairs count as one system.
    atoms = (
        triangles if isinstance(triangles, TileTriangles) else triangles.pairs
    )
    check_native_code(() if atoms is None else atoms.numbers_shape, device)

    resolved_chunk = _resolve_chunk(device, chunk)

    expected = triangles.entry_shape
    for x in entry:
        if tuple(x.shape[: len(expected)]) != expected:
            raise ValueError(
                f"{type(triangles).__name__} entry values must have leading "
                f"shape {expected}, got {tuple(x.shape)}."
            )

    if isinstance(triangles, TileTriangles):
        tt = triangles._resolve_triples()
        chunk_tiles = max(
            1, (resolved_chunk + _TILE_TRIPLE_VOLUME - 1) // _TILE_TRIPLE_VOLUME
        )
        tile_index = _TileIndex(
            tt.ab,
            tt.ac,
            tt.bc,
            triangles.tp_a,
            triangles.tp_b,
            triangles.cluster_atoms,
            triangles.pair_mask,
        )
        return _PreparedIndex(
            walker=TILE_WALKER,
            tensors=tile_index,
            capacity=int(tt.ab.shape[0]),
            points=triangles.n_point,
            chunk=chunk_tiles,
        )

    csr_index = _Index(*triangles._raw_fields())
    return _PreparedIndex(
        walker=CSR_WALKER,
        tensors=csr_index,
        capacity=triangles.capacity,
        points=triangles.n_point,
        chunk=resolved_chunk,
    )

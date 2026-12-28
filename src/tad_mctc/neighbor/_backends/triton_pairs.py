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
Neighbour search: fused pair filter on the GPU
==============================================

The exact pair filter over candidate tile pairs (see
:func:`tad_mctc.neighbor._pair_filter.filter_tile_pairs`) as two
Triton kernels, the GPU counterpart of the native CPU filter
(``native_pairs.cpp``): a counting pass gives the number of pairs of every
tile pair, a prefix sum over them the place of each tile pair's pairs in the
output, and a writing pass computes the distances again and writes the pairs
straight into the padded list.

Why this exists
---------------
The pure-PyTorch filter materialises, per chunk of tile pairs, the block of
squared distances and several boolean masks of the same size (validity,
the upper triangle of a tile paired with itself, the threshold), compacts
them with ``nonzero`` (one host sync per chunk) and joins the fragments of
all chunks at the end. On a GPU, the distance kernel was about a third of
that time; the masks and the compaction were the rest, and the fragments
plus their join were the peak memory, about twice the final list. Here
nothing per candidate leaves the registers: the passes read the tiles and
the positions, and the second writes only the pairs, once, into their final
buffer. The pairs come in the same order as from the PyTorch filter (tile
pair, then row, then column), so the lists are the same.

It runs on CUDA, with ``triton`` installed, for float32 and float64 positions
and tiles of at most :data:`MAX_TILE` atoms. :func:`applicable` tells.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ...typing import Tensor
from . import triton as _triton
from .triton import TRITON_DTYPES, TRITON_MAX_TILE

__all__ = ["MAX_TILE", "applicable", "filter_pairs"]


MAX_TILE = TRITON_MAX_TILE
"""
The widest tile the kernels take: a program holds a square block of
``tile * tile`` candidates (rounded up to a power of two) in registers.
"""

_WARPS = 4
"""
Warps per program (one tile pair); kept at 4 even for ``BLOCK == 64``
because live SM 8.6 benchmarks show higher CTA occupancy and lower
``tl.cumsum`` sync cost than 8 warps (+14-28%).
"""


if _triton.is_available():  # pragma: no cover - needs CUDA and triton
    import triton
    import triton.language as tl

    @triton.jit
    def _filter_kernel(  # type: ignore[no-untyped-def]
        index_ptr,
        valid_ptr,
        tile_a_ptr,
        tile_b_ptr,
        pos_ptr,
        thr_ptr,
        owner_ptr,
        shift_ptr,
        out_shift_ptr,
        count_ptr,
        offset_ptr,
        out_i_ptr,
        out_j_ptr,
        capacity,
        n_tile_pair,
        tile_width,
        thr_index,
        HAS_OWNER: tl.constexpr,
        WRITE: tl.constexpr,
        N_THR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        One program per candidate tile pair. Counting (``WRITE`` false):
        the number of pairs of each of the ``N_THR`` thresholds, into
        ``count[k, pid]``. Writing: the pairs of threshold ``thr_index``,
        from ``offset[pid]`` on, as long as they fit into ``capacity``.
        """
        pid = tl.program_id(0)
        if WRITE:
            cnt = tl.load(count_ptr + thr_index * n_tile_pair + pid)
            run = (cnt > 0) & (tl.load(offset_ptr + pid) < capacity)
        else:
            run = True

        if run:
            ta = tl.load(tile_a_ptr + pid)
            tb = tl.load(tile_b_ptr + pid)

            offs = tl.arange(0, BLOCK)
            in_tile = offs < tile_width
            ia = tl.load(
                index_ptr + ta * tile_width + offs, mask=in_tile, other=0
            )
            ib = tl.load(
                index_ptr + tb * tile_width + offs, mask=in_tile, other=0
            )
            va = tl.load(
                valid_ptr + ta * tile_width + offs, mask=in_tile, other=0
            )
            vb = tl.load(
                valid_ptr + tb * tile_width + offs, mask=in_tile, other=0
            )

            # Direct coordinate subtraction in registers (no broadcast buffer).
            ax = tl.load(pos_ptr + ia * 3 + 0, mask=in_tile, other=0.0)
            ay = tl.load(pos_ptr + ia * 3 + 1, mask=in_tile, other=0.0)
            az = tl.load(pos_ptr + ia * 3 + 2, mask=in_tile, other=0.0)
            bx = tl.load(pos_ptr + ib * 3 + 0, mask=in_tile, other=0.0)
            by = tl.load(pos_ptr + ib * 3 + 1, mask=in_tile, other=0.0)
            bz = tl.load(pos_ptr + ib * 3 + 2, mask=in_tile, other=0.0)
            dx = tl.expand_dims(ax, 1) - tl.expand_dims(bx, 0)
            dy = tl.expand_dims(ay, 1) - tl.expand_dims(by, 0)
            dz = tl.expand_dims(az, 1) - tl.expand_dims(bz, 0)
            dist_sq = dx * dx + dy * dy + dz * dz

            row = tl.expand_dims(offs, 1)
            col = tl.expand_dims(offs, 0)
            candidate = tl.expand_dims(va != 0, 1) & tl.expand_dims(vb != 0, 0)
            # a tile with itself: the strict upper triangle only
            candidate = candidate & ((ta != tb) | (row < col))

            if WRITE:
                base_off = tl.load(offset_ptr + pid)
                thr = tl.load(thr_ptr + thr_index)
                keep = candidate & (dist_sq <= thr)
                flat = tl.reshape(keep.to(tl.int32), (BLOCK * BLOCK,))
                rank = tl.cumsum(flat, axis=0) - flat  # exclusive, row-major
                dst = base_off + rank
                ok = (flat != 0) & (dst < capacity)
                # ghosts to atoms and their shifts, as `_ghost_pairs_to_atom_pairs`
                if HAS_OWNER:
                    atom_a = tl.load(owner_ptr + ia, mask=in_tile, other=0)
                    atom_b = tl.load(owner_ptr + ib, mask=in_tile, other=0)
                    for d in tl.static_range(3):
                        sa = tl.load(
                            shift_ptr + ia * 3 + d, mask=in_tile, other=0
                        )
                        sb = tl.load(
                            shift_ptr + ib * 3 + d, mask=in_tile, other=0
                        )
                        diff = tl.expand_dims(sb, 0) - tl.expand_dims(sa, 1)
                        tl.store(
                            out_shift_ptr + dst * 3 + d,
                            tl.reshape(diff, (BLOCK * BLOCK,)).to(
                                out_shift_ptr.dtype.element_ty
                            ),
                            mask=ok,
                        )
                else:
                    atom_a = ia
                    atom_b = ib
                value_i = tl.reshape(
                    tl.broadcast_to(tl.expand_dims(atom_a, 1), (BLOCK, BLOCK)),
                    (BLOCK * BLOCK,),
                )
                value_j = tl.reshape(
                    tl.broadcast_to(tl.expand_dims(atom_b, 0), (BLOCK, BLOCK)),
                    (BLOCK * BLOCK,),
                )
                tl.store(out_i_ptr + dst, value_i.to(tl.int32), mask=ok)
                tl.store(out_j_ptr + dst, value_j.to(tl.int32), mask=ok)
            else:
                for k in tl.static_range(N_THR):
                    thr = tl.load(thr_ptr + k)
                    keep = candidate & (dist_sq <= thr)
                    n = tl.sum(keep.to(tl.int32), axis=1)
                    tl.store(
                        count_ptr + k * n_tile_pair + pid, tl.sum(n, axis=0)
                    )


def applicable(positions: Tensor, tile_width: int) -> bool:
    """
    Whether :func:`filter_pairs` runs for the given positions and tiles.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates of the search.
    tile_width : int
        Number of atoms per tile.

    Returns
    -------
    bool
        ``True`` for float32 or float64 positions on a CUDA device with
        ``triton`` and at most :data:`MAX_TILE` atoms per tile.
    """
    return (
        positions.device.type == "cuda"
        and positions.dtype in TRITON_DTYPES
        and 0 < tile_width <= MAX_TILE
        and _triton.is_available()
    )


def filter_pairs(  # pragma: no cover - needs CUDA and triton
    index: Tensor,
    valid: Tensor,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds_squared: Tensor,
    capacity_for: Callable[[int, int], int] | None,
    pad_value: int,
    owner: Tensor | None = None,
    shift: Tensor | None = None,
) -> list[tuple[Tensor, Tensor, int, Tensor | None]]:
    """
    The pairs within each squared threshold among the candidate tile pairs
    ``(tile_a, tile_b)``, in the order of the PyTorch filter.

    Parameters
    ----------
    index, valid : Tensor
        ``(n_tile, tile_width)``, the atom and whether the slot is real
        (:class:`~tad_mctc.neighbor._tiles.Tiles`).
    tile_a, tile_b : Tensor
        ``(n_tile_pair,)``, the candidate tile pairs.
    positions : Tensor
        ``(n, 3)``, the positions the tiles index.
    thresholds_squared : Tensor
        ``(n_thr,)``, in the dtype of `positions`.
    capacity_for : Callable[[int, int], int] | None
        The number of slots of the list of threshold ``k`` that holds
        ``n_found`` pairs, ``capacity_for(k, n_found)``; ``None`` for
        exactly ``n_found`` (no padding).
    pad_value : int
        The value of the padded slots.
    owner, shift : Tensor | None, optional
        For a ghost pool, ``(n,)`` and ``(n, 3)``: the atom of each ghost
        and its integer shift. The pairs are then written as atoms, with
        the shift from the first ghost to the second, as
        ``_ghost_pairs_to_atom_pairs`` forms them (in one pass, without the
        ghost pairs), and `pad_value` is an atom.

    Returns
    -------
    list[tuple[Tensor, Tensor, int, Tensor | None]]
        One ``(idx_i, idx_j, n_found, pair_shift)`` tuple per threshold.
    """
    device = positions.device
    n_thr = thresholds_squared.shape[0]
    n_tile_pair = tile_a.shape[0]
    tile_width = index.shape[1]
    block = max(1, 1 << (tile_width - 1).bit_length())

    index = index.contiguous()
    valid_u8 = valid.contiguous().view(torch.uint8)
    positions = positions.contiguous()
    tile_a = tile_a.contiguous()
    tile_b = tile_b.contiguous()
    thresholds_squared = thresholds_squared.contiguous()

    has_owner = owner is not None
    if owner is not None and shift is not None:
        owner = owner.contiguous()
        shift = shift.contiguous()
    else:
        assert not has_owner, "an owner needs its shifts"
        owner = shift = index  # any pointers, not read

    counts = torch.empty(n_thr, n_tile_pair, dtype=torch.int32, device=device)
    if n_tile_pair > 0:
        # `owner`/`shift` and `HAS_OWNER` are unused in the counting pass;
        # fix them to uniform dummy values so Triton shares one compiled kernel
        # across molecular and periodic builds.
        with torch.cuda.device(device):
            _filter_kernel[(n_tile_pair,)](
                index, valid_u8, tile_a, tile_b, positions, thresholds_squared,
                counts, counts, counts, counts, counts, counts, counts, 0,
                n_tile_pair, tile_width, 0,
                HAS_OWNER=False,
                WRITE=False,
                N_THR=n_thr,
                BLOCK=block,
                num_warps=_WARPS,
            )  # fmt: skip

    # inclusive prefix sums; their last column is the number of pairs
    inclusive = torch.cumsum(counts, dim=1, dtype=torch.int64)
    totals = (
        inclusive[:, -1].tolist() if n_tile_pair > 0 else [0] * n_thr
    )  # the only host sync of this function

    result: list[tuple[Tensor, Tensor, int, Tensor | None]] = []
    for k in range(n_thr):
        n_found = int(totals[k])
        capacity = n_found if capacity_for is None else capacity_for(k, n_found)
        idx_i = torch.empty((capacity,), dtype=torch.int32, device=device)
        idx_j = torch.empty((capacity,), dtype=torch.int32, device=device)
        pair_shift = (
            torch.empty((capacity, 3), dtype=shift.dtype, device=device)
            if has_owner
            else None
        )
        written = min(n_found, capacity)
        if written > 0:
            offset = inclusive[k] - counts[k]  # exclusive
            # `N_THR` is unused in the write pass; fix it to 1 so Triton shares
            # one write kernel regardless of how many cutoffs are built together.
            with torch.cuda.device(device):
                _filter_kernel[(n_tile_pair,)](
                    index, valid_u8, tile_a, tile_b, positions,
                    thresholds_squared, owner, shift,
                    pair_shift if pair_shift is not None else idx_i, counts,
                    offset, idx_i, idx_j, capacity, n_tile_pair, tile_width, k,
                    HAS_OWNER=has_owner,
                    WRITE=True,
                    N_THR=1,
                    BLOCK=block,
                    num_warps=_WARPS,
                )  # fmt: skip
            del offset
        if written < capacity:
            idx_i[written:].fill_(pad_value)
            idx_j[written:].fill_(pad_value)
            if pair_shift is not None:
                pair_shift[written:].zero_()
        result.append((idx_i, idx_j, n_found, pair_shift))
    return result

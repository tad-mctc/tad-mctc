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
Test the fused CUDA Triton pair filter (`tad_mctc.neighbor._backends.triton_pairs`):
slot-for-slot agreement with `"broadcast"`, auto-dispatch & CPU parity, fixed
capacity, empty pair sets, and fallback/rejection for wide tiles and fp16/bf16.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor._backends import triton as _triton
from tad_mctc.neighbor._backends import triton_pairs as _triton_pairs
from tad_mctc.neighbor._pair_filter import (
    _select_pair_filter,
    filter_tile_pairs,
)
from tad_mctc.neighbor._tiles import Tiles, tile_pairs
from tad_mctc.neighbor.list import (
    NeighborList,
    build_neighborlist,
    build_neighborlists,
)

from ..utils import hydrogens


@pytest.fixture(autouse=True)
def _require_triton_runtime(request: pytest.FixtureRequest) -> None:
    """Skip ``@pytest.mark.triton`` tests when Triton cannot compile kernels."""
    if (
        request.node.get_closest_marker("triton") is not None
        and not _triton.is_available()
    ):
        pytest.skip(
            "Triton CUDA runtime unavailable (missing `triton` or Python.h)."
        )


def test_not_applicable_on_cpu_or_invalid_tile() -> None:
    """Never applicable on CPU or outside `0 < tile <= MAX_TILE`, and
    `_num_warps` widens to 8 for `BLOCK == 64` to avoid register spills."""
    pos = torch.zeros(4, 3, dtype=torch.float64, device="cpu")
    assert not _triton_pairs.applicable(pos, 32)
    assert not _triton_pairs.applicable(pos, 0)
    assert not _triton_pairs.applicable(pos, _triton_pairs.MAX_TILE + 1)
    for block in (1, 8, 16, 32):
        assert _triton_pairs._num_warps(block) == 4
    assert _triton_pairs._num_warps(64) == 8


def _random(nat: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    edge = (nat / 0.02) ** (1.0 / 3.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.rand(nat, 3, generator=gen, dtype=torch.float64, device="cpu")
    return (pos * edge).to(device="cuda", dtype=dtype)


def _structure(name: str, dtype: torch.dtype) -> Structure:
    if name == "molecule":
        return hydrogens(_random(700, 1, dtype))
    if name == "padded":
        s = hydrogens(_random(300, 2, dtype))
        nums = s.numbers.clone()
        nums[::7] = 0
        return Structure(numbers=nums, positions=s.positions)
    if name == "batch":
        return pack_structures(
            [hydrogens(_random(n, n, dtype)) for n in (120, 250, 60)]
        )
    if name == "cell":
        pos = _random(200, 3, dtype)
        edge = (200 / 0.02) ** (1.0 / 3.0)
        lat = torch.tensor(
            [[edge, 0.0, 0.0], [1.5, edge, 0.0], [0.7, -1.1, edge]],
            dtype=dtype,
            device="cuda",
        )
        return hydrogens(pos, lattice=lat)
    raise ValueError(name)


def _assert_same(a: NeighborList, b: NeighborList) -> None:
    assert a.overflow == b.overflow
    for attr in ("idx_i", "idx_j", "mask", "shift"):
        x, y = getattr(a, attr), getattr(b, attr)
        assert x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)


def _unordered_pairs(nbl: NeighborList) -> set[frozenset[int]]:
    i = nbl.idx_i[nbl.mask].cpu().tolist()
    j = nbl.idx_j[nbl.mask].cpu().tolist()
    return {frozenset(p) for p in zip(i, j)}


@pytest.mark.triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["molecule", "padded", "batch", "cell"])
@pytest.mark.parametrize("tile", [8, 13, 32])
def test_matches_broadcast(name: str, dtype: torch.dtype, tile: int) -> None:
    """Every slot of every list matches `"broadcast"` across two cutoffs."""
    s = _structure(name, dtype)
    fused = build_neighborlists(
        s, (6.0, 11.0), tile=tile, skin=0.5, distance_kernel="triton"
    )
    ref = build_neighborlists(
        s, (6.0, 11.0), tile=tile, skin=0.5, distance_kernel="broadcast"
    )
    assert int(fused[1].mask.sum()) > int(fused[0].mask.sum()) > 0
    for a, b in zip(fused, ref):
        _assert_same(a, b)


@pytest.mark.triton
@pytest.mark.parametrize("capacity", [0, 100, 1_000_000])
def test_fixed_and_min_capacity(capacity: int) -> None:
    """Fixed capacities (including overflow) and `min_capacity` match."""
    s = _structure("molecule", torch.float64)
    _assert_same(
        build_neighborlist(s, 8.0, capacity=capacity, distance_kernel="triton"),
        build_neighborlist(
            s, 8.0, capacity=capacity, distance_kernel="broadcast"
        ),
    )
    fused = build_neighborlists(
        s, (5.0, 8.0), min_capacity=(9000, 0), distance_kernel="triton"
    )
    ref = build_neighborlists(
        s, (5.0, 8.0), min_capacity=(9000, 0), distance_kernel="broadcast"
    )
    assert fused[0].idx_i.shape[0] >= 9000
    for a, b in zip(fused, ref):
        _assert_same(a, b)


@pytest.mark.triton
@pytest.mark.parametrize("tile", [1, _triton_pairs.MAX_TILE])
def test_extreme_tile_widths_match_broadcast(tile: int) -> None:
    """Boundary tile widths ``1`` (``BLOCK=1``) and ``MAX_TILE`` (``64``) match
    ``"broadcast"`` slot-for-slot."""
    s = hydrogens(_random(180, 9, torch.float64))
    _assert_same(
        build_neighborlist(s, 7.0, tile=tile, distance_kernel="triton"),
        build_neighborlist(s, 7.0, tile=tile, distance_kernel="broadcast"),
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "tile"),
    [
        (torch.float64, _triton_pairs.MAX_TILE + 1),
        (torch.float16, 16),
        (torch.bfloat16, 16),
    ],
)
def test_inapplicable_cuda_cases_fallback_or_raise(
    dtype: torch.dtype, tile: int
) -> None:
    """Wide tiles and fp16/bf16 fall back to `"broadcast"` under auto and
    raise when `"triton"` is forced explicitly."""
    s = _structure("molecule", dtype)
    assert not _triton_pairs.applicable(s.positions, tile)
    assert _select_pair_filter(s.positions, tile).name == "broadcast"

    _assert_same(
        build_neighborlist(s, 7.0, tile=tile),
        build_neighborlist(s, 7.0, tile=tile, distance_kernel="broadcast"),
    )
    with pytest.raises(ValueError, match="is not applicable"):
        build_neighborlist(s, 7.0, tile=tile, distance_kernel="triton")


@pytest.mark.triton
def test_auto_dispatch_cpu_parity_and_empty_pairs() -> None:
    """CUDA auto picks `"triton"`, matches CPU unordered pairs, and handles
    empty pair sets."""
    torch.manual_seed(0)
    pos_cpu = torch.rand(300, 3, dtype=torch.float64) * 40.0
    pos_cuda = pos_cpu.to("cuda")
    assert _select_pair_filter(pos_cuda, 30).name == "triton"

    nbl_cpu = build_neighborlist(hydrogens(pos_cpu), cutoff=8.0, tile=30)
    nbl_cuda = build_neighborlist(hydrogens(pos_cuda), cutoff=8.0, tile=30)
    assert _unordered_pairs(nbl_cpu) == _unordered_pairs(nbl_cuda)

    far = torch.arange(30, dtype=torch.float64, device="cuda")
    empty_s = hydrogens(far.unsqueeze(-1).expand(30, 3) * 10.0)
    fused = build_neighborlist(empty_s, 1.0, distance_kernel="triton")
    assert int(fused.mask.sum()) == 0
    _assert_same(
        fused, build_neighborlist(empty_s, 1.0, distance_kernel="broadcast")
    )


@pytest.mark.triton
def test_filter_tile_pairs_uses_triton_on_cuda() -> None:
    """Direct `filter_tile_pairs` dispatch selects Triton on CUDA and returns
    distinct atom pairs."""
    torch.manual_seed(0)
    positions = (torch.rand(64, 3, dtype=torch.float64) * 20.0).to("cuda")
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, cutoff=6.0)

    assert _select_pair_filter(positions, tiles.tile).name == "triton"
    pairs = filter_tile_pairs(tiles, tile_a, tile_b, positions, (6.0,))[0]

    assert pairs.idx_i.shape == pairs.idx_j.shape
    assert pairs.idx_i.shape[0] > 0
    assert bool((pairs.idx_i != pairs.idx_j).all())

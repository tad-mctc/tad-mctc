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
Test the fused Triton pair filter (`tad_mctc.neighbor._triton_pairs`): the
lists are those of the unfused filter (Triton distances, PyTorch masks),
slot for slot, for molecules, cells, batches, several cutoffs, padding and
a too-small fixed capacity.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor import _triton_pairs
from tad_mctc.neighbor.list import NeighborList, build_neighborlists

from ..utils import hydrogens


def test_not_applicable_on_cpu() -> None:
    """Never on a CPU, whether or not `triton` is installed."""
    positions = torch.zeros(4, 3, dtype=torch.float64, device="cpu")
    assert not _triton_pairs.applicable(positions, 32)


def _random(nat: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    edge = (nat / 0.02) ** (1.0 / 3.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.rand(nat, 3, generator=gen, dtype=torch.float64, device="cpu")
    pos = pos * edge
    return pos.to(device="cuda", dtype=dtype)


def _structure(name: str, dtype: torch.dtype) -> Structure:
    if name == "molecule":
        return hydrogens(_random(700, 1, dtype))
    if name == "padded":  # padding atoms take the renumbering path
        s = hydrogens(_random(300, 2, dtype))
        numbers = s.numbers.clone()
        numbers[::7] = 0
        return Structure(numbers=numbers, positions=s.positions)
    if name == "batch":
        return pack_structures(
            [hydrogens(_random(n, n, dtype)) for n in (120, 250, 60)]
        )
    if name == "cell":
        pos = _random(200, 3, dtype)
        edge = (200 / 0.02) ** (1.0 / 3.0)
        lattice = torch.tensor(
            [[edge, 0.0, 0.0], [1.5, edge, 0.0], [0.7, -1.1, edge]],
            dtype=dtype,
            device="cuda",
        )
        return hydrogens(pos, lattice=lattice)
    raise ValueError(name)


def _build(
    structure: Structure,
    fused: bool,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: object,
) -> tuple[NeighborList, ...]:
    with monkeypatch.context() as mp:
        if not fused:
            mp.setattr(_triton_pairs, "applicable", lambda *_: False)
        return build_neighborlists(
            structure, distance_kernel="triton", **kwargs
        )


def _assert_same(a: NeighborList, b: NeighborList) -> None:
    assert a.overflow == b.overflow
    for name in ("idx_i", "idx_j", "mask", "shift"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.shape == y.shape, name
        assert x.dtype == y.dtype, name
        assert torch.equal(x, y), name


@pytest.mark.triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["molecule", "padded", "batch", "cell"])
@pytest.mark.parametrize("tile", [8, 13, 32])
def test_matches_unfused(
    name: str,
    dtype: torch.dtype,
    tile: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every slot of every list, for two cutoffs at once."""
    structure = _structure(name, dtype)
    kwargs = {"tile": tile, "skin": 0.5}
    fused = _build(structure, True, monkeypatch, cutoffs=(6.0, 11.0), **kwargs)
    reference = _build(
        structure, False, monkeypatch, cutoffs=(6.0, 11.0), **kwargs
    )
    assert int(fused[1].mask.sum()) > int(fused[0].mask.sum()) > 0
    for a, b in zip(fused, reference):
        _assert_same(a, b)


@pytest.mark.triton
@pytest.mark.parametrize("capacity", [0, 100, 1_000_000])
def test_fixed_capacity(capacity: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed capacity, also too small (truncated and flagged), and the
    least capacities of the lists."""
    structure = _structure("molecule", torch.float64)
    fused = _build(
        structure, True, monkeypatch, cutoffs=(8.0,), capacity=capacity
    )
    reference = _build(
        structure, False, monkeypatch, cutoffs=(8.0,), capacity=capacity
    )
    _assert_same(fused[0], reference[0])

    fused = _build(
        structure,
        True,
        monkeypatch,
        cutoffs=(5.0, 8.0),
        min_capacity=(9000, 0),
    )
    reference = _build(
        structure,
        False,
        monkeypatch,
        cutoffs=(5.0, 8.0),
        min_capacity=(9000, 0),
    )
    assert fused[0].idx_i.shape[0] >= 9000
    for a, b in zip(fused, reference):
        _assert_same(a, b)


@pytest.mark.triton
def test_wide_tile_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tile wider than `MAX_TILE` takes the unfused filter."""
    structure = _structure("molecule", torch.float64)
    tile = _triton_pairs.MAX_TILE + 1
    assert not _triton_pairs.applicable(structure.positions, tile)
    fused = _build(structure, True, monkeypatch, cutoffs=(7.0,), tile=tile)
    reference = _build(structure, False, monkeypatch, cutoffs=(7.0,), tile=tile)
    _assert_same(fused[0], reference[0])


@pytest.mark.triton
def test_no_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Atoms farther apart than the cutoff: padded, empty lists."""
    positions = torch.arange(30, dtype=torch.float64, device="cuda")
    structure = hydrogens(positions.unsqueeze(-1).expand(30, 3) * 10.0)
    fused = _build(structure, True, monkeypatch, cutoffs=(1.0,))
    reference = _build(structure, False, monkeypatch, cutoffs=(1.0,))
    assert int(fused[0].mask.sum()) == 0
    _assert_same(fused[0], reference[0])

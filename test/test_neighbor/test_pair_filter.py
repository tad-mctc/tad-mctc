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
Test the pair-filter dispatch seam (`tad_mctc.neighbor._pair_filter`),
`baddbmm` large-coordinate precision, `squared_threshold`, and `_backends.triton`.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tad_mctc.neighbor import atm as _atm
from tad_mctc.neighbor._backends import native as _native
from tad_mctc.neighbor._backends import triton as _triton
from tad_mctc.neighbor._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    squared_threshold,
)
from tad_mctc.neighbor._pair_filter import (
    Padding,
    _baddbmm_distance_squared,
    _broadcast_distance_squared,
    _select_pair_filter,
    filter_tile_pairs,
    join_pairs,
)
from tad_mctc.neighbor._tiles import Tiles, tile_pairs
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles

from ..utils import hydrogens


def _pair_set(nbl: NeighborList) -> set[tuple[int, int]]:
    return set(zip(nbl.idx_i[nbl.mask].tolist(), nbl.idx_j[nbl.mask].tolist()))


def test_select_pair_filter_auto_and_overrides() -> None:
    """Auto follows priority; explicit overrides never silently substitute;
    `owner` and `shift` must be paired."""
    cpu = torch.randn(16, 3, dtype=torch.float64, device="cpu")
    meta = torch.empty(16, 3, dtype=torch.float64, device="meta")

    want_cpu = "native" if _native.is_available() else "baddbmm"
    assert _select_pair_filter(cpu, 8).name == want_cpu
    assert _select_pair_filter(meta, 8).name == "broadcast"
    assert _select_pair_filter(cpu, 8, "baddbmm").name == "baddbmm"
    assert _select_pair_filter(cpu, 8, "broadcast").name == "broadcast"

    with pytest.raises(ValueError, match="not a known kernel"):
        _select_pair_filter(cpu, 8, "nonexistent")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="is not applicable"):
        _select_pair_filter(cpu, 8, "triton")
    with pytest.raises(ValueError, match="is not applicable"):
        _select_pair_filter(meta, 8, "baddbmm")

    tiles = Tiles(cpu, tile=8)
    ta, tb = tile_pairs(tiles, 3.0)
    with pytest.raises(ValueError, match="owner.*shift"):
        filter_tile_pairs(
            tiles,
            ta,
            tb,
            cpu,
            (3.0,),
            owner=torch.arange(16, dtype=torch.int32),
        )


def test_build_neighborlist_dispatch_and_deterministic_mode() -> None:
    """Public `build_neighborlist` honours `distance_kernel`, rejects invalid
    or inapplicable names, and works under deterministic algorithms."""
    torch.manual_seed(0)
    s = hydrogens(torch.rand(80, 3, dtype=torch.float64, device="cpu") * 15.0)

    auto = build_neighborlist(s, cutoff=6.0, tile=8)
    baddbmm = build_neighborlist(s, 6.0, tile=8, distance_kernel="baddbmm")
    bcast = build_neighborlist(s, 6.0, tile=8, distance_kernel="broadcast")
    assert _pair_set(auto) == _pair_set(baddbmm) == _pair_set(bcast)

    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        det = build_neighborlist(s, 6.0, tile=8, distance_kernel="baddbmm")
        assert _pair_set(det) == _pair_set(bcast)
    finally:
        torch.use_deterministic_algorithms(prev)

    with pytest.raises(ValueError, match="not a known kernel"):
        build_neighborlist(s, 3.0, distance_kernel="nonexistent")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="is not applicable"):
        build_neighborlist(s, 3.0, distance_kernel="triton")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_cpu_auto_matches_broadcast(dtype: torch.dtype) -> None:
    """Half-precision CPU positions bypass native and match `broadcast`."""
    torch.manual_seed(1)
    pos = (torch.rand(40, 3, dtype=torch.float32, device="cpu") * 10.0).to(
        dtype
    )
    s = hydrogens(pos)

    assert _select_pair_filter(s.positions, 8).name == "baddbmm"
    auto = build_neighborlist(s, cutoff=5.0, tile=8)
    ref = build_neighborlist(s, 5.0, tile=8, distance_kernel="broadcast")
    assert _pair_set(auto) == _pair_set(ref)


def test_baddbmm_matches_broadcast_at_large_coordinates() -> None:
    """Per-tile-pair origin shift prevents float32 cancellation far from 0."""
    torch.manual_seed(4)
    offset = torch.tensor([1500.0, 0.0, 0.0], device="cpu")
    pos = offset + torch.randn(500, 3, device="cpu") * 20.0
    cutoff = 25.0

    tiles = Tiles(pos, tile=32)
    ta, tb = tile_pairs(tiles, cutoff)
    (bcast,) = filter_tile_pairs(
        tiles, ta, tb, pos, (cutoff,), distance_kernel="broadcast"
    )
    (baddbmm,) = filter_tile_pairs(
        tiles, ta, tb, pos, (cutoff,), distance_kernel="baddbmm"
    )
    assert bcast.idx_i.shape[0] > 0
    assert torch.equal(bcast.idx_i, baddbmm.idx_i)
    assert torch.equal(bcast.idx_j, baddbmm.idx_j)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("offset", [0.0, 1e4, 1e5])
def test_baddbmm_error_does_not_grow_with_coordinates(
    dtype: torch.dtype, offset: float
) -> None:
    """`baddbmm` squared-distance error stays within `16 * eps * cutoff**2`."""
    torch.manual_seed(5)
    cutoff = 25.0
    pos = (torch.rand(600, 3, dtype=torch.float64) * 35.0 + offset).to(dtype)
    tiles = Tiles(pos, tile=32)
    ta, tb = tile_pairs(tiles, cutoff)
    pa, pb = pos[tiles.index[ta]], pos[tiles.index[tb]]

    exact = _broadcast_distance_squared(pa.double(), pb.double())
    got = _baddbmm_distance_squared(pa, pb).double()
    near = exact <= (1.2 * cutoff) ** 2
    assert (
        float((got - exact).abs()[near].max())
        <= 16 * torch.finfo(dtype).eps * cutoff**2
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_squared_threshold_edge_cases(dtype: torch.dtype) -> None:
    """`squared_threshold` preserves `0.0`/`inf` and adds `8 * eps` slack."""
    assert squared_threshold(0.0, dtype) == 0.0
    assert math.isinf(squared_threshold(float("inf"), dtype))
    got = squared_threshold(5.0, dtype)
    assert got > 25.0
    assert got == pytest.approx(25.0 * (1.0 + 8.0 * torch.finfo(dtype).eps))


def test_filter_tile_pairs_direct_invariants() -> None:
    """`filter_tile_pairs` returns distinct multi-threshold pairs matching
    across PyTorch backends."""
    torch.manual_seed(0)
    positions = torch.rand(64, 3, dtype=torch.float64, device="cpu") * 20.0
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, cutoff=8.0)

    bcast = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        (4.0, 8.0),
        distance_kernel="broadcast",
    )
    baddbmm = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (4.0, 8.0), distance_kernel="baddbmm"
    )
    assert bcast[1].n_found > bcast[0].n_found > 0
    for a, b in zip(bcast, baddbmm):
        assert a.idx_i.shape == a.idx_j.shape
        assert bool((a.idx_i != a.idx_j).all())
        assert torch.equal(a.idx_i, b.idx_i) and torch.equal(a.idx_j, b.idx_j)


def test_probe_triton_handles_missing_package_headers_and_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_available()` requires a working C compiler, `Python.h`, and `triton`."""
    try:
        monkeypatch.setattr(_triton, "has_python_headers", lambda: True)
        monkeypatch.setattr(_triton, "_has_c_compiler", lambda: True)
        monkeypatch.setitem(sys.modules, "triton", None)
        monkeypatch.setitem(sys.modules, "triton.language", None)
        _triton.is_available.cache_clear()
        assert _triton.is_available() is False

        fake_triton = types.ModuleType("triton")
        fake_tl = types.ModuleType("triton.language")
        monkeypatch.setitem(sys.modules, "triton", fake_triton)
        monkeypatch.setitem(sys.modules, "triton.language", fake_tl)
        _triton.is_available.cache_clear()
        assert _triton.is_available() is True

        monkeypatch.setattr(_triton, "has_python_headers", lambda: False)
        for os_name in ("posix", "nt"):
            monkeypatch.setattr(os, "name", os_name)
            _triton.is_available.cache_clear()
            assert _triton.is_available() is False

        monkeypatch.setattr(_triton, "has_python_headers", lambda: True)
        monkeypatch.setattr(_triton, "_has_c_compiler", lambda: False)
        _triton.is_available.cache_clear()
        assert _triton.is_available() is False

        # `_has_c_compiler()` validates `CC` via `shutil.which` instead of
        # trusting any non-empty string.
        monkeypatch.undo()
        monkeypatch.setattr(os, "name", "posix")
        monkeypatch.setenv("CC", "/nonexistent/bogus-cc")
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        assert _triton._has_c_compiler() is False

        monkeypatch.setenv("CC", "my-custom-cc -O2")
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: (
                "/usr/bin/my-custom-cc" if name == "my-custom-cc" else None
            ),
        )
        assert _triton._has_c_compiler() is True

        # Windows builds are not probed for a compiler.
        monkeypatch.setattr(os, "name", "nt")
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        assert _triton._has_c_compiler() is True
    finally:
        _triton.is_available.cache_clear()


def test_cpu_import_and_eval_do_not_probe_or_load_triton_backends() -> None:
    """Importing `_backends.triton`, `cn_d4`, and running CPU neighbor-list
    and ATM paths never probe or import Triton backends."""
    # 1. Importing the Triton leaf probe alone does not import `triton`.
    probe_only = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from tad_mctc.neighbor._backends import triton as _t; "
                "assert 'triton' not in sys.modules; "
                "info = _t.is_available.cache_info(); "
                "assert info.hits == 0 and info.misses == 0"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe_only.returncode == 0

    # 2. Importing `cn_d4` and running CPU `build_neighborlist` / `atm_energy`
    #    never probes `_backends.triton`, never imports Triton backend modules,
    #    and never imports `triton` from `tad_mctc`.
    cpu_script = """
import builtins, sys, traceback
tad_triton_imports = []
orig_import = builtins.__import__
def watch(name, *args, **kwargs):
    if name == "triton" or name.startswith("triton."):
        callers = [
            f for f in traceback.extract_stack()[:-1]
            if "<frozen importlib" not in f.filename
        ]
        if callers and "tad_mctc" in callers[-1].filename:
            tad_triton_imports.append((name, callers[-1].filename, callers[-1].lineno))
    return orig_import(name, *args, **kwargs)
builtins.__import__ = watch

import torch
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import cn_d4
from tad_mctc.neighbor._backends import triton as _t
from tad_mctc.neighbor.atm import atm_energy
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.tile_triangles import TileTriangles
from tad_mctc.neighbor.triangles import Triangles

s = Structure(
    numbers=torch.tensor([6, 6, 6]),
    positions=torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
    ),
)
nbl = build_neighborlist(s, cutoff=cn_d4.cutoff)
_ = cn_d4(s, nbl)
tri = Triangles.build(nbl)
_ = atm_energy(
    tri,
    torch.ones(tri.entry_shape, dtype=torch.float64),
    torch.ones(tri.entry_shape, dtype=torch.float64),
)
tiles = TileTriangles.build(s, cutoff=4.0)
u = tiles.distance_squared(s.positions)
g = torch.where(tiles.pair_mask, 1.0, 0.0)
_ = atm_energy(tiles, u, g)

info = _t.is_available.cache_info()
assert info.hits == 0 and info.misses == 0, info
assert tad_triton_imports == [], tad_triton_imports
for mod in (
    "tad_mctc.neighbor._backends.triton_pairs",
    "tad_mctc.neighbor._backends.triton_atm",
    "tad_mctc.neighbor._backends.triton_tile_atm",
):
    assert mod not in sys.modules, mod
if "torch._dynamo" not in sys.modules:
    assert "triton" not in sys.modules
"""
    cpu_run = subprocess.run(
        [sys.executable, "-c", cpu_script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert cpu_run.returncode == 0


@pytest.mark.cuda
def test_triton_unavailable_falls_back_cleanly_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `is_available()` is `False`, CUDA auto-dispatch falls back to
    `broadcast` and `trisum`, while explicit `distance_kernel='triton'` raises.
    """
    monkeypatch.setattr(_triton, "is_available", lambda: False)
    pos = torch.rand(16, 3, dtype=torch.float64, device="cuda") * 8.0
    s = hydrogens(pos)

    assert _select_pair_filter(pos, 8).name == "broadcast"
    nbl = build_neighborlist(s, cutoff=6.0, tile=8)
    assert int(nbl.mask.sum()) > 0
    with pytest.raises(ValueError, match="is not applicable"):
        build_neighborlist(s, cutoff=6.0, tile=8, distance_kernel="triton")

    tiles = TileTriangles.build(s, cutoff=6.0)
    u = tiles.distance_squared(pos)
    g = torch.where(tiles.pair_mask, 1.0 / (u * u.sqrt()), 0.0)
    assert not _atm.runs_natively(tiles, u, g)
    e = _atm.atm_energy(tiles, u, g)
    assert e.device.type == "cuda" and torch.isfinite(e).all()


def test_join_pairs_truncates_across_fragments() -> None:
    """A too-small capacity cuts the fragments of the indices and the shifts
    at the same slot and drops the fragments behind it."""

    def index(*values: int) -> torch.Tensor:
        return torch.tensor(values, dtype=IDX_DTYPE)

    def shift(*values: int) -> torch.Tensor:
        return torch.tensor([[v, 0, -v] for v in values], dtype=torch.long)

    pairs = join_pairs(
        [index(0, 1), index(2, 3), index(4)],
        [index(5, 6), index(7, 8), index(9)],
        Padding(value=10, capacity=3),
        torch.device("cpu"),
        fragments_shift=[shift(1, 2), shift(3, 4), shift(5)],
    )

    assert pairs.n_found == 5
    assert pairs.idx_i.tolist() == [0, 1, 2]
    assert pairs.idx_j.tolist() == [5, 6, 7]
    assert pairs.shift is not None and pairs.shift.dtype == SHIFT_DTYPE
    assert pairs.shift[:, 0].tolist() == [1, 2, 3]


def test_triton_dispatch_on_fake_cuda_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With Triton, CUDA tensors select its kernels for the pair filter and
    both ATM indices, unless the tile is too wide or algorithms must be
    deterministic. ``FakeTensor``s need no GPU for that decision."""
    # Import before `is_available` is patched: the kernels themselves are
    # only defined where Triton really is.
    from tad_mctc.neighbor._backends import (
        triton_atm,
        triton_pairs,
        triton_tile_atm,
    )

    monkeypatch.setattr(_triton, "is_available", lambda: True)
    with FakeTensorMode():
        pos = torch.empty((16, 3), dtype=torch.float64, device="cuda")
        half = torch.empty((16, 3), dtype=torch.float16, device="cuda")
        first = torch.empty(4, dtype=IDX_DTYPE, device="cuda")
        meta = torch.empty(4, dtype=torch.float64, device="meta")

    assert _select_pair_filter(pos, 8).name == "triton"
    assert _select_pair_filter(pos, 8, "triton").name == "triton"
    too_wide = triton_pairs.MAX_TILE + 1
    assert _select_pair_filter(pos, too_wide).name == "broadcast"

    molecule = hydrogens(torch.rand(16, 3, dtype=torch.float64) * 8.0)
    tiles = TileTriangles.build(molecule, cutoff=6.0)
    object.__setattr__(tiles, "tp_a", first)

    csr_backend, tile_backend = (
        triton_atm._TRITON_BACKEND,
        triton_tile_atm._TRITON_TILE_BACKEND,
    )
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        assert _atm._select_backend(None, pos) is csr_backend
        assert _atm._select_backend(tiles, pos) is tile_backend
        assert _atm._select_backend(None, half) is None
        assert _atm._select_backend(None, meta) is None

        torch.use_deterministic_algorithms(True)
        assert _atm._select_backend(None, pos) is None
        assert _atm._select_backend(tiles, pos) is None
    finally:
        torch.use_deterministic_algorithms(deterministic)

    monkeypatch.setattr(_triton, "is_available", lambda: False)
    assert _atm._select_backend(None, pos) is None
    assert _atm._select_backend(tiles, pos) is None

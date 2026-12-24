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
Test the resolution and caching of per-element tables.
"""

from __future__ import annotations

import functools
import gc
from typing import Protocol

import pytest
import torch

from tad_mctc.convert import normalize_device
from tad_mctc.data import en, hardness, mass, r4r2, radii, zeff
from tad_mctc.data.table import (
    _TABLE_CACHE,
    TableFunction,
    lookup_table,
    resolve_table,
    table_max_z,
)

from ..conftest import DEVICE


def _table(
    *, device: torch.device | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    return torch.arange(10, device=device, dtype=dtype)


def test_resolve_table_reuses_cached_tensor_for_same_table_device_dtype() -> (
    None
):
    """Two calls with the same `TableFunction` and the same `like` device/
    dtype must not re-invoke the table and must return the very same
    tensor object."""
    calls: list[tuple[torch.device | None, torch.dtype]] = []

    def spy_table(
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        calls.append((device, dtype))
        return torch.arange(10, device=device, dtype=dtype)

    like = torch.zeros(3, dtype=torch.double)

    first = resolve_table(spy_table, like)
    second = resolve_table(spy_table, like)

    assert len(calls) == 1
    assert first is second


def test_resolve_table_rebuilds_for_different_dtype() -> None:
    """A cache keyed only by table identity (ignoring device/dtype) would
    wrongly hand back a float32 table when a float64 one is asked for."""
    calls: list[tuple[torch.device | None, torch.dtype]] = []

    def spy_table(
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        calls.append((device, dtype))
        return torch.arange(10, device=device, dtype=dtype)

    like_f32 = torch.zeros(3, dtype=torch.float32)
    like_f64 = torch.zeros(3, dtype=torch.float64)

    first = resolve_table(spy_table, like_f32)
    second = resolve_table(spy_table, like_f64)

    assert len(calls) == 2
    assert first.dtype == torch.float32
    assert second.dtype == torch.float64


def test_resolve_table_tensor_is_moved_not_cached() -> None:
    """A tensor is only moved to the device and dtype of `like`."""
    table = torch.arange(10)
    out = resolve_table(table, torch.zeros(3, dtype=torch.double))

    assert out.dtype == torch.double
    assert torch.equal(out, table.double())


def test_cache_entry_lives_as_long_as_function() -> None:
    """A module-level table stays cached; a local one is dropped with it."""
    like = torch.zeros(3, dtype=torch.double)

    def local_table(
        *, device: torch.device | None = None, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.arange(10, device=device, dtype=dtype)

    _TABLE_CACHE.clear()
    resolve_table(radii.COV_D3, like)
    resolve_table(local_table, like)
    assert len(_TABLE_CACHE) == 2

    del local_table
    gc.collect()

    assert list(_TABLE_CACHE.keys()) == [radii.COV_D3]


def test_cache_does_not_grow_with_new_functions() -> None:
    """A new lambda or `functools.partial` per call must not grow the cache:
    its entry goes away once the function is freed."""
    like = torch.zeros(3, dtype=torch.double)
    _TABLE_CACHE.clear()

    for i in range(50):
        out = resolve_table(
            lambda *, device=None, dtype, i=i: torch.full(
                (10,), float(i), device=device, dtype=dtype
            ),
            like,
        )
        assert out[0] == i  # never a stale hit from an earlier function

        resolve_table(functools.partial(_table), like)

    gc.collect()
    assert len(_TABLE_CACHE) == 0


def test_not_weakly_referenceable_is_not_cached() -> None:
    """A callable without weak reference support is called every time."""

    class Table:  # pylint: disable=too-few-public-methods
        __slots__ = ("calls",)

        def __init__(self) -> None:
            self.calls = 0

        def __call__(
            self, *, device: torch.device | None = None, dtype: torch.dtype
        ) -> torch.Tensor:
            self.calls += 1
            return torch.arange(10, device=device, dtype=dtype)

    table = Table()
    like = torch.zeros(3, dtype=torch.double)
    resolve_table(table, like)
    resolve_table(table, like)

    assert table.calls == 2


def test_compiling_bypasses_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """While tracing, the table is built on every call and not cached."""
    calls = 0

    def table(
        *, device: torch.device | None = None, dtype: torch.dtype
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.arange(10, device=device, dtype=dtype)

    monkeypatch.setattr("tad_mctc.data.table.is_compiling", lambda: True)

    like = torch.zeros(3, dtype=torch.double)
    resolve_table(table, like)
    resolve_table(table, like)

    assert calls == 2
    assert table not in _TABLE_CACHE


class _BuiltinTable(Protocol):
    def __call__(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """The table on `device` with `dtype`."""


_ALL_TABLES: list[tuple[_BuiltinTable, torch.dtype, str]] = [
    (en.PAULING, torch.double, "pauling"),
    (en.EEQBC2025_EN, torch.double, "eeqbc2025_en"),
    (hardness.GAM, torch.double, "gam"),
    (mass.ATOMIC_MASS, torch.double, "atomic_mass"),
    (r4r2.R4_OVER_R2, torch.double, "r4_over_r2"),
    (r4r2.R4R2, torch.double, "r4r2"),
    (radii.ATOMIC_RADII, torch.double, "atomic_radii"),
    (radii.COV_D3, torch.double, "cov_d3"),
    (radii.EEQBC2025_COV_RADII, torch.double, "eeqbc2025_radii"),
    (radii.EEQBC_GXTB_COV_RADII, torch.double, "eeqbc_gxtb_radii"),
    (radii.VDW_D3, torch.double, "vdw_d3"),
    (radii.VDW_PAIRWISE, torch.double, "vdw_pairwise"),
    (zeff.ECORE, torch.int8, "ecore"),
    (zeff.ZEFF, torch.int8, "zeff"),
    (zeff.ZVALENCE, torch.int8, "zvalence"),
]


@pytest.mark.parametrize(
    "table_fn, default_dtype",
    [(fn, dt) for fn, dt, _ in _ALL_TABLES],
    ids=[name for _, _, name in _ALL_TABLES],
)
@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_all_table_functions_uniform_contract(
    table_fn: _BuiltinTable,
    default_dtype: torch.dtype,
    dtype: torch.dtype | None,
) -> None:
    """Every atomic table accepts ``(device, dtype)`` positionally and by
    keyword, resolves ``dtype=None`` to its default dtype, and returns a fresh
    non-grad tensor on every call."""
    # Every built-in table also satisfies the public `TableFunction` protocol.
    as_protocol: TableFunction = table_fn
    assert callable(as_protocol)

    expected_dtype = default_dtype if dtype is None else dtype
    # Both positional `(device, dtype)` and keyword forms must agree
    # (guards against swapped `(dtype, device)` signatures such as `GAM`).
    first = table_fn(DEVICE, dtype)
    second = table_fn(device=DEVICE, dtype=dtype)

    assert first.dtype == expected_dtype
    assert second.dtype == expected_dtype
    assert first.device == normalize_device(DEVICE)
    assert not first.requires_grad
    assert first is not second
    assert torch.equal(first, second)

    # Mutating one returned tensor must not affect subsequent calls.
    idx = (1, 1) if first.ndim == 2 else 1
    original = second[idx].item()
    first[idx] = -1
    assert table_fn(device=DEVICE, dtype=dtype)[idx].item() == original


def test_lookup_table_caches_and_supports_tensor_and_2d() -> None:
    """``lookup_table`` caches ``TableFunction``s, accepts prebuilt tensors,
    and handles both 1D and 2D tables."""
    calls = 0

    def spy_1d(
        device: torch.device | None = None,
        dtype: torch.dtype = torch.double,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.arange(10, device=device, dtype=dtype)

    numbers = torch.tensor([1, 3, 5], dtype=torch.long, device=DEVICE)
    out1 = lookup_table(spy_1d, numbers)
    out2 = lookup_table(spy_1d, numbers)
    assert calls == 1
    assert torch.equal(out1, out2)
    assert out1.dtype == torch.double

    # Tensor table input preserves its own dtype when `dtype` is omitted and
    # converts when an explicit dtype is requested.
    raw_1d = torch.arange(10, dtype=torch.float32)
    got_1d_default = lookup_table(raw_1d, numbers)
    assert got_1d_default.device == numbers.device
    assert got_1d_default.dtype == torch.float32
    assert torch.equal(got_1d_default, numbers.to(dtype=torch.float32))

    got_1d = lookup_table(raw_1d, numbers, dtype=torch.float64)
    assert got_1d.device == numbers.device
    assert got_1d.dtype == torch.float64
    assert torch.equal(got_1d, numbers.to(dtype=torch.float64))

    # Built-in integer tables default to their own `torch.int8` dtype without
    # requiring the caller to pass a separate default dtype.
    for int_table in (zeff.ECORE, zeff.ZEFF, zeff.ZVALENCE):
        got_int = lookup_table(int_table, numbers)
        assert got_int.dtype == torch.int8
        assert got_int.device == numbers.device

    raw_2d = torch.arange(100, dtype=torch.float64).reshape(10, 10)
    got_2d = lookup_table(raw_2d, numbers)
    assert got_2d.shape == (3, 3)
    assert torch.equal(
        got_2d,
        raw_2d.to(numbers.device)[numbers.unsqueeze(-1), numbers.unsqueeze(-2)],
    )

    # Multi-column row gather with `pairwise=False`.
    multi = torch.arange(30, dtype=torch.float64).reshape(10, 3)
    got_multi = lookup_table(multi, numbers, pairwise=False)
    assert got_multi.shape == (3, 3)
    assert torch.equal(got_multi, multi.to(numbers.device)[numbers])


def test_table_max_z_and_bounds_check() -> None:
    """``table_max_z`` reports domain ceilings and ``lookup_table`` rejects
    out-of-range or negative atomic numbers explicitly."""
    assert table_max_z(hardness.GAM) == 103
    assert table_max_z(_table()) == 9
    assert table_max_z(mass.ATOMIC_MASS) == 86
    assert table_max_z(radii.VDW_D3) == 94

    for bad in (104, -1):
        with pytest.raises(IndexError, match="GAM"):
            lookup_table(
                hardness.GAM,
                torch.tensor([bad], dtype=torch.long, device=DEVICE),
            )


@pytest.mark.parametrize("table", [radii.COV_D3, radii.VDW_PAIRWISE, r4r2.R4R2])
def test_tables_follow_the_default_device(table: TableFunction) -> None:
    """Without a `device`, a table is on PyTorch's default device, whether it
    is built from a list or from a tensor made at import time."""
    with torch.device("meta"):
        assert table(dtype=torch.double).device.type == "meta"


def test_vdw_table_is_read_on_the_cpu() -> None:
    """Another default device at import time does not reach the table, which
    is read from a file and extended on the CPU."""
    with torch.device("meta"):
        table = radii._read_vdw_rad_pairwise()

    assert torch.equal(table, radii._VDW_PAIRWISE_TABLE)


def test_lookup_table_and_bond_length_on_meta_device() -> None:
    """``lookup_table`` and ``guess_bond_length`` skip eager host-sync bounds
    checks on ``meta`` tensors."""
    from tad_mctc.properties.bond import guess_bond_length

    meta_nums = torch.empty(4, dtype=torch.long, device="meta")
    meta_cn = torch.empty(4, dtype=torch.double, device="meta")

    rcov = lookup_table(radii.COV_D3, meta_nums)
    assert rcov.device.type == "meta"
    assert rcov.shape == (4,)
    assert rcov.dtype == torch.double

    bl = guess_bond_length(meta_nums, meta_cn)
    assert bl.device.type == "meta"
    assert bl.shape == (4, 4)
    assert bl.dtype == torch.double

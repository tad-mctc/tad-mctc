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
Test real (unmocked) getters for atomic data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.func import vmap

from tad_mctc import data
from tad_mctc.convert import normalize_device
from tad_mctc.data import (
    ATOMIC_MASS,
    ATOMIC_RADII,
    ECORE,
    GAM,
    VDW_PAIRWISE,
    ZVALENCE,
    getters,
)
from tad_mctc.data.getters import (
    get_atomic_masses,
    get_atomic_radii,
    get_ecore,
    get_hardness,
    get_vdw_pairwise,
    get_zvalence,
)
from tad_mctc.data.table import _TABLE_CACHE
from tad_mctc.tools.testing import requires_compile
from tad_mctc.units import GMOL2AU

from ..conftest import DEVICE
from ..utils import compile_fullgraph

_FLOAT_GETTERS: list[
    tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]
] = [
    (get_atomic_masses, ATOMIC_MASS),
    (get_atomic_radii, ATOMIC_RADII),
    (get_hardness, GAM),
]

_INT_GETTERS: list[
    tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]
] = [
    (get_zvalence, ZVALENCE),
    (get_ecore, ECORE),
]


def test_getters_all_exports_complete() -> None:
    """Every public getter is listed in ``getters.__all__`` and re-exported on
    ``tad_mctc.data``."""
    expected = {
        "get_atomic_masses",
        "get_atomic_radii",
        "get_ecore",
        "get_hardness",
        "get_vdw_pairwise",
        "get_zvalence",
    }
    assert set(getters.__all__) == expected
    for name in expected:
        assert hasattr(data, name)


@pytest.mark.parametrize(
    "getter, table_fn",
    _FLOAT_GETTERS,
    ids=["masses", "radii", "hardness"],
)
@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_float_getters_match_tables_and_inherit_device(
    getter: Callable[..., torch.Tensor],
    table_fn: Callable[..., torch.Tensor],
    dtype: torch.dtype | None,
) -> None:
    """Float getters match their real tables on single & batched inputs and
    inherit ``numbers.device`` when ``device=None``."""
    numbers = torch.tensor(
        [[1, 6, 8], [0, 7, 1]], dtype=torch.long, device=DEVICE
    )
    expected_dtype = torch.double if dtype is None else dtype

    got = getter(numbers, dtype=dtype)
    ref = table_fn(device=DEVICE, dtype=expected_dtype)[numbers]

    assert got.device == numbers.device
    assert got.dtype == expected_dtype
    assert got.shape == numbers.shape
    torch.testing.assert_close(got, ref)
    assert got[1, 0].item() == 0.0


def test_get_atomic_masses_units() -> None:
    """``atomic_units=False`` converts atomic masses back to g/mol. The mass
    of Te is larger than that of I."""
    numbers = torch.tensor([1, 6, 8, 52, 53], dtype=torch.long, device=DEVICE)
    in_au = get_atomic_masses(numbers, atomic_units=True)
    in_gmol = get_atomic_masses(numbers, atomic_units=False)

    torch.testing.assert_close(in_gmol * GMOL2AU, in_au)
    torch.testing.assert_close(
        in_gmol,
        torch.tensor(
            [1.00797, 12.011, 15.9994, 127.60, 126.9045],
            dtype=torch.double,
            device=DEVICE,
        ),
    )


@pytest.mark.parametrize(
    "getter, table_fn",
    _INT_GETTERS,
    ids=["zvalence", "ecore"],
)
@pytest.mark.parametrize(
    "dtype", [None, torch.int8, torch.int64, torch.float64]
)
def test_int_getters_match_tables_and_inherit_device(
    getter: Callable[..., torch.Tensor],
    table_fn: Callable[..., torch.Tensor],
    dtype: torch.dtype | None,
) -> None:
    """Integer getters default to ``torch.int8``, support explicit dtypes, and
    inherit ``numbers.device`` when ``device=None``."""
    numbers = torch.tensor([0, 1, 6, 8, 17], dtype=torch.long, device=DEVICE)
    expected_dtype = torch.int8 if dtype is None else dtype

    got = getter(numbers, dtype=dtype)
    ref = table_fn(device=DEVICE, dtype=expected_dtype)[numbers]

    assert got.device == numbers.device
    assert got.dtype == expected_dtype
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_get_vdw_pairwise_matches_table_and_inherits_device(
    dtype: torch.dtype | None,
) -> None:
    """``get_vdw_pairwise`` returns symmetric ``(..., nat, nat)`` radii on
    ``numbers.device`` when ``device=None``."""
    numbers = torch.tensor(
        [[1, 6, 8], [0, 7, 1]], dtype=torch.long, device=DEVICE
    )
    expected_dtype = torch.double if dtype is None else dtype

    got = get_vdw_pairwise(numbers, dtype=dtype)
    ref = VDW_PAIRWISE(device=DEVICE, dtype=expected_dtype)[
        numbers.unsqueeze(-1), numbers.unsqueeze(-2)
    ]

    assert got.device == numbers.device
    assert got.dtype == expected_dtype
    assert got.shape == (2, 3, 3)
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(got, got.transpose(-1, -2))


@pytest.mark.parametrize("elements", [[1, 6, 8], 6])
def test_getters_use_table_cache_and_return_independent_tensors(
    elements: list[int] | int,
) -> None:
    """Getters populate ``_TABLE_CACHE`` and return independent tensors whose
    in-place mutation never corrupts the cache, also for a 0-dim tensor."""
    numbers = torch.tensor(elements, dtype=torch.long, device=DEVICE)
    _TABLE_CACHE.clear()

    first = get_hardness(numbers)
    assert GAM in _TABLE_CACHE
    cached_table = _TABLE_CACHE[GAM][(numbers.device, torch.double)]

    first.zero_()
    second = get_hardness(numbers)
    assert _TABLE_CACHE[GAM][(numbers.device, torch.double)] is cached_table
    assert bool((second > 0).all())


def test_getters_under_vmap() -> None:
    """1D and 2D getters work under ``torch.func.vmap`` with ``device=None``."""
    batch = torch.tensor(
        [[1, 6, 8], [7, 1, 0]], dtype=torch.long, device=DEVICE
    )
    for getter in (
        get_atomic_masses,
        get_atomic_radii,
        get_hardness,
        get_zvalence,
        get_ecore,
        get_vdw_pairwise,
    ):
        vmapped = vmap(getter)(batch)
        eager = getter(batch)
        assert torch.equal(vmapped, eager)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_getters_under_compile() -> None:
    """Getters trace cleanly under ``torch.compile(fullgraph=True)``."""
    numbers = torch.tensor([1, 6, 8], dtype=torch.long, device=DEVICE)

    def fn(n: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            get_atomic_masses(n),
            get_atomic_radii(n),
            get_hardness(n),
            get_zvalence(n),
            get_ecore(n),
            get_vdw_pairwise(n),
        )

    compiled = compile_fullgraph(fn)(numbers)
    eager = fn(numbers)
    for got, ref in zip(compiled, eager):
        torch.testing.assert_close(got, ref)


@pytest.mark.cuda
def test_getters_on_cuda_with_default_device() -> None:
    """All six getters work on CUDA tensors with ``device=None``."""
    numbers = torch.tensor([1, 6, 8], dtype=torch.long, device="cuda")
    for getter in (
        get_atomic_masses,
        get_atomic_radii,
        get_hardness,
        get_zvalence,
        get_ecore,
        get_vdw_pairwise,
    ):
        out = getter(numbers)
        assert out.device == numbers.device


def test_explicit_device_override() -> None:
    """Passing an explicit ``device`` moves lookup indices and returns on that
    device."""
    numbers = torch.tensor([1, 6, 8], dtype=torch.long, device="cpu")
    target = normalize_device(DEVICE)
    out: Any = get_hardness(numbers, device=target)
    assert out.device == target
    assert get_hardness(numbers, device="cpu").device == torch.device("cpu")

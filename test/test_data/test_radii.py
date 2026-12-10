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
Test covalent radii tables for the EEQBC coordination-number family.
"""

from __future__ import annotations

from typing import Protocol

import pytest
import torch

from tad_mctc.data import radii
from tad_mctc.typing import Tensor

from ..conftest import DEVICE


class _RadiiTable(Protocol):
    def __call__(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.double,
    ) -> Tensor: ...


_EEQBC_RADII_TABLES: list[tuple[str, _RadiiTable]] = [
    ("eeqbc", radii.EEQBC_COV_RADII),
    ("eeqbc2025", radii.EEQBC2025_COV_RADII),
    ("eeqbc_gxtb", radii.EEQBC_GXTB_COV_RADII),
]


@pytest.mark.parametrize(
    "radii_fn",
    [fn for _, fn in _EEQBC_RADII_TABLES],
    ids=[name for name, _ in _EEQBC_RADII_TABLES],
)
def test_eeqbc_radii_shape_dummy_and_positivity(
    radii_fn: _RadiiTable,
) -> None:
    """Each EEQBC radii table has length 104 (Z=0..103), a zero Z=0 dummy,
    and strictly positive finite radii for H through Lr."""
    table = radii_fn()

    assert table.shape == (104,)
    assert table.dtype == torch.float64
    assert not table.requires_grad
    assert table[0].item() == 0.0
    assert bool(torch.isfinite(table).all())
    assert bool((table[1:] > 0.0).all())


def test_eeqbc_radii_spot_checks_and_distinctness() -> None:
    """All three EEQBC radii tables apply the 0.5 Bohr factor once, match
    upstream spot-check entries, and are pairwise distinct across Z=1..103."""
    orig = radii.EEQBC_COV_RADII()
    r2025 = radii.EEQBC2025_COV_RADII()
    gxtb = radii.EEQBC_GXTB_COV_RADII()

    # Spot checks (Z=1 H, Z=6 C, Z=9 F, Z=95 Am, Z=103 Lr): 0.5 * raw Bohr.
    expected = (
        (
            orig,
            {
                1: 0.5 * 1.0873678902,
                6: 0.5 * 2.5556464299,
                9: 0.5 * 2.0970520036,
                95: 0.5 * 3.4255592145,
                103: 0.5 * 3.5692246969,
            },
        ),
        (
            r2025,
            {
                1: 0.5 * 1.1980006149,
                6: 0.5 * 2.6763007964,
                9: 0.5 * 2.0647114131,
                95: 0.5 * 3.8887399930,
                103: 0.5 * 2.9392265506,
            },
        ),
        (
            gxtb,
            {
                1: 0.5 * 0.5930850061,
                6: 0.5 * 2.1547612587,
                9: 0.5 * 2.2785689025,
                95: 0.5 * 3.2094752255,
                103: 0.5 * 2.7482546063,
            },
        ),
    )

    for table, values in expected:
        for z, ref in values.items():
            torch.testing.assert_close(
                table[z],
                torch.tensor(ref, dtype=torch.float64),
                atol=1e-15,
                rtol=0,
            )

    assert bool((orig[1:] != r2025[1:]).all())
    assert bool((orig[1:] != gxtb[1:]).all())
    assert bool((r2025[1:] != gxtb[1:]).all())


@pytest.mark.parametrize(
    "radii_fn",
    [fn for _, fn in _EEQBC_RADII_TABLES],
    ids=[name for name, _ in _EEQBC_RADII_TABLES],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eeqbc_radii_dtype_device_and_fresh_tensor(
    radii_fn: _RadiiTable, dtype: torch.dtype
) -> None:
    """Each radii table respects requested dtype/device and returns a fresh
    non-grad tensor on every call."""
    first = radii_fn(device=DEVICE, dtype=dtype)
    second = radii_fn(device=DEVICE, dtype=dtype)

    expected_device = torch.device("cpu") if DEVICE is None else DEVICE
    assert first.dtype == dtype
    assert first.device == expected_device
    assert not first.requires_grad
    assert first is not second

    # Mutating one returned tensor must not affect subsequent calls.
    original_h = second[1].item()
    first[1] = -1.0
    assert radii_fn(device=DEVICE, dtype=dtype)[1].item() == original_h

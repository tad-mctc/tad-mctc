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
Tests for atomic ``<r4>/<r2>`` expectation value tables and extended pairwise
van-der-Waals radii (``Z = 0..118``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tad_mctc.data import (
    COV_D3,
    R4_OVER_R2,
    R4R2,
    VDW_PAIRWISE,
    lookup_table,
)
from tad_mctc.data import radii as radii_mod

from ..conftest import DEVICE


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_r4r2_shapes_values_and_formula(dtype: torch.dtype) -> None:
    """Verify ``R4_OVER_R2`` and ``R4R2`` cover Z=0..118 and satisfy the scaling relation."""
    raw = R4_OVER_R2(device=DEVICE, dtype=dtype)
    scaled = R4R2(device=DEVICE, dtype=dtype)

    assert raw.shape == (119,)
    assert scaled.shape == (119,)
    assert raw.dtype == dtype
    assert scaled.dtype == dtype
    assert raw[0].item() == 0.0
    assert scaled[0].item() == 0.0

    # Check representative reference values (H, C, Og)
    assert raw[1].item() == pytest.approx(8.0589, rel=1e-6)
    assert raw[6].item() == pytest.approx(7.8715, rel=1e-6)
    assert raw[118].item() == pytest.approx(8.6641, rel=1e-6)

    z = torch.arange(119, device=raw.device, dtype=torch.float64)
    expected = torch.sqrt(
        0.5 * R4_OVER_R2(device=DEVICE, dtype=torch.float64) * torch.sqrt(z)
    ).to(dtype=dtype)
    torch.testing.assert_close(scaled, expected, atol=0.0, rtol=0.0)


def test_r4r2_lookup_table() -> None:
    """Verify ``R4R2`` and ``R4_OVER_R2`` work with cached ``lookup_table``."""
    numbers = torch.tensor([0, 1, 6, 8, 118], device=DEVICE, dtype=torch.long)
    vals = lookup_table(R4R2, numbers, dtype=torch.float64)
    raw = lookup_table(R4_OVER_R2, numbers, dtype=torch.float64)

    torch.testing.assert_close(
        vals, R4R2(device=DEVICE, dtype=torch.float64)[numbers]
    )
    torch.testing.assert_close(
        raw, R4_OVER_R2(device=DEVICE, dtype=torch.float64)[numbers]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_vdw_pairwise_extended_to_z118(dtype: torch.dtype) -> None:
    """Verify ``VDW_PAIRWISE`` is (119, 119), preserves Z<=103 verbatim, and extends Z=104..118."""
    table = VDW_PAIRWISE(device=DEVICE, dtype=dtype)
    assert table.shape == (119, 119)
    assert table.dtype == dtype
    assert torch.all(table[0, :] == 0.0)
    assert torch.all(table[:, 0] == 0.0)
    torch.testing.assert_close(table, table.T, atol=0.0, rtol=0.0)
    assert torch.all(table[1:, 1:] > 0.0)

    # Exact preservation of Z=0..103 binary reference
    base_path = Path(radii_mod.__file__).parent / "vdw-pairwise.pt"
    base = torch.load(base_path, map_location="cpu", weights_only=True).to(
        device=table.device, dtype=dtype
    )
    assert base.shape == (104, 104)
    torch.testing.assert_close(table[:104, :104], base, atol=0.0, rtol=0.0)

    # Exact mctc-lib extension rule for Z=104..118: 1.45 * (0.75 * COV_D3[Z])
    cov64 = COV_D3(device=DEVICE, dtype=torch.float64) * 0.75
    base64 = VDW_PAIRWISE(device=DEVICE, dtype=torch.float64)
    r_c = 0.5 * base64[6, 6]
    r_rf = 1.45 * cov64[104]
    r_og = 1.45 * cov64[118]
    torch.testing.assert_close(base64[6, 104], r_c + r_rf, atol=1e-14, rtol=0.0)
    torch.testing.assert_close(
        base64[104, 118], r_rf + r_og, atol=1e-14, rtol=0.0
    )

    # lookup_table works for super-heavy elements Z > 103
    numbers = torch.tensor([6, 104, 118], device=DEVICE, dtype=torch.long)
    pairs = lookup_table(VDW_PAIRWISE, numbers, dtype=dtype)
    assert pairs.shape == (3, 3)
    torch.testing.assert_close(
        pairs, table[numbers.unsqueeze(-1), numbers.unsqueeze(-2)]
    )

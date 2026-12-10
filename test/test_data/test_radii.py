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

import pytest
import torch

from tad_mctc.data import radii
from tad_mctc.typing import Callable, Tensor


@pytest.mark.parametrize(
    "radii_fn",
    [radii.EEQBC2025_COV_RADII, radii.EEQBC_GXTB_COV_RADII],
    ids=["eeqbc2025", "eeqbc_gxtb"],
)
def test_eeqbc_radii_shape_dummy_and_positivity(
    radii_fn: Callable[[], Tensor],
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


def test_eeqbc_radii_tables_are_distinct() -> None:
    """EEQBC2025 and g-xTB EEQBC radii tables are distinct across all
    supported elements Z=1..103."""
    r2025 = radii.EEQBC2025_COV_RADII()
    gxtb = radii.EEQBC_GXTB_COV_RADII()

    assert bool((r2025[1:] != gxtb[1:]).all())

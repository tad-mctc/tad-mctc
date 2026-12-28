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
Test sum formula generation.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.data.structures import get_structure
from tad_mctc.properties import sum_formula

from ...conftest import DEVICE

_SAMPLES = [
    ("mb16_43", "H2", "H2"),
    ("mb16_43", "LiH", "HLi"),
    ("heavy28", "h2o", "H2O"),
    ("mb16_43", "SiH4", "H4Si"),
    ("mb16_43", "01", "H6B2N2O2FNaAlCl"),
    ("other", "vancoh2", "H77C66N9O24"),
]


@pytest.mark.parametrize("collection,record,expected", _SAMPLES)
def test_sum_formula(collection: str, record: str, expected: str) -> None:
    """``sum_formula`` formats element counts in atomic-number order."""
    numbers = get_structure(collection, record).numbers.to(DEVICE)
    assert sum_formula(numbers) == expected


def test_sum_formula_ignores_zero_padding() -> None:
    """Zero-padding entries must not emit dummy ``X`` symbols."""
    padded = torch.tensor([8, 1, 1, 0, 0], device=DEVICE)
    assert sum_formula(padded) == "H2O"

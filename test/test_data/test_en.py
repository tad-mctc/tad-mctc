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
Test electronegativity tables (`PAULING` and `EEQBC2025_EN`).
"""

from __future__ import annotations

import torch

from tad_mctc.data import en


def test_pauling_table_structure() -> None:
    """`PAULING` has length 119 (Z=0..118), a zero Z=0 dummy, and strictly
    positive finite entries for Z=1..118."""
    pauling = en.PAULING()

    assert pauling.shape == (119,)
    assert pauling.dtype == torch.float64
    assert not pauling.requires_grad
    assert pauling[0].item() == 0.0
    assert bool(torch.isfinite(pauling).all())
    assert bool((pauling[1:] > 0.0).all())


def test_eeqbc2025_en_structure_and_invariants() -> None:
    """`EEQBC2025_EN` has length 104 (Z=0..103), zero Z=0 dummy, strictly
    positive finite entries, fluorine normalized to 1.0, and matches
    `PAULING / PAULING[F]` for H--Rn while adjusting heavy elements."""
    pauling = en.PAULING()
    table = en.EEQBC2025_EN()

    assert table.shape == (104,)
    assert table.dtype == torch.float64
    assert not table.requires_grad
    assert table[0].item() == 0.0
    assert bool(torch.isfinite(table).all())
    assert bool((table[1:] > 0.0).all())

    torch.testing.assert_close(
        table[9], torch.tensor(1.0, dtype=torch.float64), atol=1e-15, rtol=0
    )
    torch.testing.assert_close(
        table[:87], pauling[:87] / pauling[9], atol=1e-15, rtol=0
    )
    assert not torch.allclose(table[87:], pauling[87:104] / pauling[9])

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

import pytest
import torch

from tad_mctc.data import en
from tad_mctc.typing import TableFunction

from ..conftest import DEVICE

_FLUORINE_PAULING = 3.98
_ACTINIDE_DEFAULT = 1.30
_EXPECTED_OVERRIDES: dict[int, float] = {
    87: 0.80,  # Fr
    89: 1.00,  # Ac
    90: 1.10,  # Th
    91: 1.10,  # Pa
    92: 1.10,  # U
    93: 1.20,  # Np
    94: 1.20,  # Pu
    95: 1.10,  # Am
    97: 1.20,  # Bk
    103: 1.20,  # Lr
}
_DEFAULT_ACTINIDE_ZS: tuple[int, ...] = (96, 98, 99, 100, 101, 102)


def test_pauling_table_preserved() -> None:
    """`PAULING` preserves its full length, zero dummy, fluorine value, and
    unmodified actinide entries."""
    pauling = en.PAULING()

    assert pauling.shape == (119,)
    assert pauling.dtype == torch.float64
    assert not pauling.requires_grad
    assert pauling[0].item() == 0.0
    assert pauling[9].item() == pytest.approx(_FLUORINE_PAULING, abs=1e-15)
    assert pauling[87].item() == pytest.approx(0.79, abs=1e-15)
    assert pauling[89].item() == pytest.approx(1.10, abs=1e-15)
    assert pauling[91].item() == pytest.approx(1.50, abs=1e-15)
    assert pauling[92].item() == pytest.approx(1.38, abs=1e-15)
    assert pauling[93].item() == pytest.approx(1.36, abs=1e-15)
    assert pauling[94].item() == pytest.approx(1.28, abs=1e-15)
    assert pauling[95].item() == pytest.approx(1.30, abs=1e-15)
    assert pauling[103].item() == pytest.approx(1.30, abs=1e-15)


def test_eeqbc2025_en_shape_dummy_and_fluorine_normalization() -> None:
    """`EEQBC2025_EN` has length 104 (Z=0..103), zero Z=0 dummy, strictly
    positive entries for Z=1..103, and normalizes fluorine (Z=9) to 1.0."""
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


def test_eeqbc2025_en_overrides_actinide_default_and_pauling_scaling() -> None:
    """Verify all 10 explicit overrides, the 1.30 actinide default before
    normalization, and exact `PAULING / 3.98` scaling elsewhere."""
    pauling = en.PAULING()
    table = en.EEQBC2025_EN()

    assert len(_EXPECTED_OVERRIDES) == 10
    for z, raw_value in _EXPECTED_OVERRIDES.items():
        expected = torch.tensor(
            raw_value / _FLUORINE_PAULING, dtype=torch.float64
        )
        torch.testing.assert_close(table[z], expected, atol=1e-15, rtol=0)

    # Non-overridden Th-Lr actinides (Cm, Cf, Es, Fm, Md, No) take default 1.30.
    default_actinide = torch.tensor(
        _ACTINIDE_DEFAULT / _FLUORINE_PAULING, dtype=torch.float64
    )
    for z in _DEFAULT_ACTINIDE_ZS:
        torch.testing.assert_close(
            table[z], default_actinide, atol=1e-15, rtol=0
        )

    # All non-overridden Z in 1..89 (H-Rn and Ra) match PAULING / 3.98.
    for z in range(1, 90):
        if z in _EXPECTED_OVERRIDES:
            continue
        torch.testing.assert_close(
            table[z], pauling[z] / _FLUORINE_PAULING, atol=1e-15, rtol=0
        )


def test_eeqbc2025_en_actinide_default_independent_of_pauling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Th--Lr (Z=90..103) are set explicitly to 1.30 before overrides, so
    future edits to `PAULING` actinides cannot silently drift `EEQBC2025_EN`."""
    perturbed = list(en._PAULING)
    for z in range(90, 104):
        perturbed[z] = 9.99

    monkeypatch.setattr(en, "_PAULING", tuple(perturbed))
    assert en._build_eeqbc2025_en() == en._EEQBC2025_EN


@pytest.mark.parametrize(
    "en_fn", [en.PAULING, en.EEQBC2025_EN], ids=["pauling", "eeqbc2025_en"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_en_tables_dtype_device_and_fresh_tensor(
    en_fn: TableFunction, dtype: torch.dtype
) -> None:
    """Each EN table respects requested dtype/device and returns a fresh
    non-grad tensor on every call."""
    first = en_fn(device=DEVICE, dtype=dtype)
    second = en_fn(device=DEVICE, dtype=dtype)

    expected_device = torch.device("cpu") if DEVICE is None else DEVICE
    assert first.dtype == dtype
    assert first.device == expected_device
    assert not first.requires_grad
    assert first is not second

    # Mutating one returned tensor must not affect subsequent calls.
    original_f = second[9].item()
    first[9] = -1.0
    assert en_fn(device=DEVICE, dtype=dtype)[9].item() == original_f

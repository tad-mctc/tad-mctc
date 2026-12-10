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
Test getters for atomic data.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from tad_mctc.data.getters import (
    get_atomic_masses,
    get_ecore,
    get_hardness,
    get_vdw_pairwise,
    get_zvalence,
)
from tad_mctc.units import GMOL2AU


@pytest.fixture
def atomic_numbers() -> torch.Tensor:
    return torch.tensor([1, 2, 3], dtype=torch.long)


@pytest.fixture
def mock_mass_tensor() -> torch.Tensor:
    return torch.tensor([1.0, 4.0, 7.0, 10.0], dtype=torch.float)


@pytest.fixture
def mock_zeff_tensor() -> torch.Tensor:
    return torch.tensor([1, 2, 3, 4], dtype=torch.long)


@pytest.fixture
def mock_hardness_tensor() -> torch.Tensor:
    return torch.tensor(
        [
            0.00000000,
            0.4725929,
            0.92203391,
            0.17452888,
        ],
        dtype=torch.float,
    )


@pytest.fixture
def mock_vdw_pairwise_tensor() -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 1.5, 2.0, 2.5],
            [1.0, 1.5, 2.0, 2.5],
            [1.0, 1.5, 2.0, 2.5],
            [1.0, 1.5, 2.0, 2.5],
        ],
        dtype=torch.float64,
    )


def test_get_atomic_masses(
    atomic_numbers: torch.Tensor, mock_mass_tensor: torch.Tensor
) -> None:
    # patch the name that `get_atomic_masses()` dereferences
    with patch(
        "tad_mctc.data.mass.ATOMIC_MASS",
        side_effect=lambda dtype=torch.float64, device=None: mock_mass_tensor,
    ):
        ref = mock_mass_tensor[atomic_numbers]
        torch.testing.assert_close(
            get_atomic_masses(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )

        ref_no_au = mock_mass_tensor[atomic_numbers] / GMOL2AU
        torch.testing.assert_close(
            get_atomic_masses(atomic_numbers, atomic_units=False),
            ref_no_au,
            atol=1e-12,
            rtol=1e-6,
        )


def test_get_atomic_radii(
    atomic_numbers: torch.Tensor, mock_mass_tensor: torch.Tensor
) -> None:
    # patch the name that `get_atomic_radii()` dereferences
    with patch(
        "tad_mctc.data.radii.ATOMIC_RADII",
        side_effect=lambda dtype=torch.float64, device=None: mock_mass_tensor,
    ):
        ref = mock_mass_tensor[atomic_numbers]
        from tad_mctc.data.getters import get_atomic_radii

        torch.testing.assert_close(
            get_atomic_radii(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )


def test_get_zvalence(
    atomic_numbers: torch.Tensor, mock_zeff_tensor: torch.Tensor
) -> None:
    with patch(
        "tad_mctc.data.zeff.ZVALENCE",
        side_effect=lambda dtype=torch.long, device=None: mock_zeff_tensor,
    ):
        ref = mock_zeff_tensor[atomic_numbers]
        torch.testing.assert_close(
            get_zvalence(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )


def test_get_ecore(
    atomic_numbers: torch.Tensor, mock_zeff_tensor: torch.Tensor
) -> None:
    with patch(
        "tad_mctc.data.zeff.ECORE",
        side_effect=lambda dtype=torch.long, device=None: mock_zeff_tensor,
    ):
        ref = mock_zeff_tensor[atomic_numbers]
        torch.testing.assert_close(
            get_ecore(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )


def test_get_hardness(
    atomic_numbers: torch.Tensor, mock_hardness_tensor: torch.Tensor
) -> None:
    with patch(
        "tad_mctc.data.hardness.GAM",
        side_effect=lambda dtype=torch.float64, device=None: mock_hardness_tensor,
    ):
        ref = mock_hardness_tensor[atomic_numbers]
        torch.testing.assert_close(
            get_hardness(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )


def test_get_vdw_pairwise(
    atomic_numbers: torch.Tensor, mock_vdw_pairwise_tensor: torch.Tensor
) -> None:
    # patch the name that `get_vdw_pairwise()` dereferences
    with patch(
        "tad_mctc.data.radii.VDW_PAIRWISE",
        side_effect=lambda dtype=torch.float64, device=None: mock_vdw_pairwise_tensor,
    ):
        ref = mock_vdw_pairwise_tensor[
            atomic_numbers.unsqueeze(-1), atomic_numbers.unsqueeze(-2)
        ]
        torch.testing.assert_close(
            get_vdw_pairwise(atomic_numbers), ref, atol=1e-12, rtol=1e-6
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, None])
def test_load(dtype: torch.dtype | None) -> None:
    from tad_mctc.data import (
        ATOMIC_MASS,
        ATOMIC_RADII,
        ECORE,
        GAM,
        VDW_D3,
        VDW_PAIRWISE,
        ZEFF,
        ZVALENCE,
    )

    atomic = ATOMIC_MASS(dtype=dtype)
    assert atomic.dtype == dtype or dtype is None

    atomic = ATOMIC_RADII(dtype=dtype)
    assert atomic.dtype == dtype or dtype is None

    ecore = ECORE(dtype=dtype)
    assert ecore.dtype == dtype or dtype is None

    gam = GAM(dtype=dtype)
    assert gam.dtype == dtype or dtype is None

    vdw_d3 = VDW_D3(dtype=dtype)
    assert vdw_d3.dtype == dtype or dtype is None

    vdw_pairwise = VDW_PAIRWISE(dtype=dtype)
    assert vdw_pairwise.dtype == dtype or dtype is None

    zeff = ZEFF(dtype=dtype)
    assert zeff.dtype == dtype or dtype is None

    zvalence = ZVALENCE(dtype=dtype)
    assert zvalence.dtype == dtype or dtype is None

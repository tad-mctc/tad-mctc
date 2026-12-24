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
Test the calculation of the geometric properties of a molecule.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.batch import pack
from tad_mctc.data.structures import get_structure
from tad_mctc.properties import geometry
from tad_mctc.typing import DD

from ..conftest import DEVICE

# Historical name -> (mstore collection, record), or None for a bespoke
# `tad_mctc.data.structures` entry (`CO2` has no molecular mstore
# namesake -- `x23/CO2` is a crystal) -- see `test_ncoord/samples.py` for
# the same pattern and its rationale.
_SAMPLE_SOURCES: dict[str, tuple[str, str] | None] = {
    "LiH": ("mb16_43", "LiH"),
    "CO2": None,
    "H2O": ("heavy28", "h2o"),
    "SiH4": ("mb16_43", "SiH4"),
}
samples = {
    name: (
        get_structure("other", name)
        if source is None
        else get_structure(*source)
    )
    for name, source in _SAMPLE_SOURCES.items()
}


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["LiH", "CO2"])
def test_linear(dtype: torch.dtype, name: str) -> None:
    """Linear molecules are recognized in every orientation."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name].numbers.to(DEVICE)
    positions = samples[name].positions.to(**dd)
    assert bool(geometry.is_linear(numbers, positions))

    rotations = torch.linalg.qr(torch.randn(50, 3, 3, **dd))[0]
    mask = geometry.is_linear(numbers.expand(50, -1), positions @ rotations)
    assert mask.shape == (50,)
    assert mask.all()

    # also without atoms
    assert geometry.is_linear(numbers[:0], positions[:0])


def test_linear_tolerance() -> None:
    """The tolerance is an angle in degrees, seen from the first atom."""
    numbers = torch.tensor([6, 8, 8], device=DEVICE)
    bend = torch.deg2rad(torch.tensor(1.0, dtype=torch.double, device=DEVICE))
    positions = torch.zeros(3, 3, dtype=torch.double, device=DEVICE)
    positions[1, 2] = 2.2
    positions[2, 1] = -2.0 * torch.sin(bend)
    positions[2, 2] = -2.0 * torch.cos(bend)

    assert not geometry.is_linear(numbers, positions)
    assert not geometry.is_linear(numbers, positions, atol=0.9)
    assert geometry.is_linear(numbers, positions, atol=1.1)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", ["LiH", "CO2"])
@pytest.mark.parametrize("name2", ["LiH", "CO2"])
def test_linear_batch(dtype: torch.dtype, name1: str, name2: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = pack(
        [
            samples[name1].numbers.to(DEVICE),
            samples[name2].numbers.to(DEVICE),
        ]
    )
    positions = pack(
        [
            samples[name1].positions.to(**dd),
            samples[name2].positions.to(**dd),
        ]
    )

    mask = geometry.is_linear(numbers, positions)
    assert (mask == torch.tensor([True, True], device=DEVICE)).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name", ["H2O", "SiH4"])
def test_nonlinear(dtype: torch.dtype, name: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = samples[name].numbers.to(DEVICE)
    positions = samples[name].positions.to(**dd)

    mask = geometry.is_linear(numbers, positions)
    assert (mask == torch.tensor([False], device=DEVICE)).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", ["H2O", "SiH4"])
@pytest.mark.parametrize("name2", ["H2O", "SiH4"])
def test_nonlinear_batch(dtype: torch.dtype, name1: str, name2: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = pack(
        [
            samples[name1].numbers.to(DEVICE),
            samples[name2].numbers.to(DEVICE),
        ]
    )
    positions = pack(
        [
            samples[name1].positions.to(**dd),
            samples[name2].positions.to(**dd),
        ]
    )

    mask = geometry.is_linear(numbers, positions)
    assert (mask == torch.tensor([False, False], device=DEVICE)).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("name1", ["H2O", "SiH4"])
@pytest.mark.parametrize("name2", ["LiH", "CO2"])
def test_mixed_batch(dtype: torch.dtype, name1: str, name2: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = pack(
        [
            samples[name1].numbers.to(DEVICE),
            samples[name2].numbers.to(DEVICE),
        ]
    )
    positions = pack(
        [
            samples[name1].positions.to(**dd),
            samples[name2].positions.to(**dd),
        ]
    )

    mask = geometry.is_linear(numbers, positions)
    assert (mask == torch.tensor([False, True], device=DEVICE)).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_bond_angles_exact_and_batched(dtype: torch.dtype) -> None:
    """``bond_angles`` computes exact right/straight angles and masks padded atoms."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    # Right triangle at atom 1: 0=(1,0,0), 1=(0,0,0), 2=(0,1,0) -> angle(0,1,2)=90
    nums_right = torch.tensor([1, 8, 1], device=DEVICE)
    pos_right = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], **dd
    )
    ang = geometry.bond_angles(nums_right, pos_right)
    tol = 1e-5 if dtype == torch.float else 1e-12
    torch.testing.assert_close(
        ang[0, 1, 2], torch.tensor(90.0, **dd), atol=tol, rtol=0
    )
    torch.testing.assert_close(
        ang[0, 2, 1], torch.tensor(45.0, **dd), atol=tol, rtol=0
    )
    assert ang[0, 0, 1].item() == 0.0

    # Batched with a linear 3-atom molecule + padded 4th slot
    nums_lin = torch.tensor([8, 6, 8, 0], device=DEVICE)
    pos_lin = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        **dd,
    )
    batched = geometry.bond_angles(
        pack([nums_right, nums_lin]), pack([pos_right, pos_lin])
    )
    torch.testing.assert_close(
        batched[0, 0, 1, 2], torch.tensor(90.0, **dd), atol=tol, rtol=0
    )
    torch.testing.assert_close(
        batched[1, 0, 1, 2], torch.tensor(180.0, **dd), atol=tol, rtol=0
    )
    assert (batched[1, :, :, 3] == 0.0).all()

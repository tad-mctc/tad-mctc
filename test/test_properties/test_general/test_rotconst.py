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
Test the calculation of the rotational constants.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc import units
from tad_mctc.batch import pack
from tad_mctc.data.getters import get_atomic_masses
from tad_mctc.data.structures import get_structure
from tad_mctc.properties import rot_consts
from tad_mctc.typing import DD

from ...conftest import DEVICE


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_rotconst_linear_diatomic(dtype: torch.dtype) -> None:
    """For a homonuclear diatomic of mass m and separation d, I = [0, m d^2/2, m d^2/2]."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    mass = 2.0
    sep = 1.5
    masses = torch.tensor([mass, mass], **dd)
    positions = torch.tensor(
        [[-0.5 * sep, 0.0, 0.0], [0.5 * sep, 0.0, 0.0]], **dd
    )

    i_perp = 0.5 * mass * sep**2
    b_perp = 1.0 / (4.0 * torch.pi * units.CODATA.c_au * i_perp)
    expected = torch.tensor([0.0, b_perp, b_perp], **dd)

    got = rot_consts(masses, positions)
    assert got.device == positions.device
    assert got.dtype == dtype
    tol = 1e-6 if dtype == torch.float else 1e-12
    torch.testing.assert_close(got, expected, atol=tol, rtol=tol)


def test_rotconst_zero_moments_in_single_precision() -> None:
    """The numerical noise of a moment that is zero gives no constant: neither
    for the axis of a linear molecule nor for an atom far from the origin."""
    dd: DD = {"device": DEVICE, "dtype": torch.float}
    rotations = torch.linalg.qr(torch.randn(50, 3, 3, **dd))[0]

    co2 = get_structure("other", "CO2")
    masses = get_atomic_masses(co2.numbers.to(DEVICE), **dd)
    got = rot_consts(masses.expand(50, -1), co2.positions.to(**dd) @ rotations)
    assert ((got > 0).sum(-1) == 2).all()
    assert got.amax() < 1e-8

    atom = torch.tensor([[60.0, 50.0, 80.0]], **dd)
    mass = get_atomic_masses(torch.tensor([78], device=DEVICE), **dd)
    assert (rot_consts(mass.expand(50, -1), atom @ rotations) == 0).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_rotconst_batched_matches_single(dtype: torch.dtype) -> None:
    """Batched ``rot_consts`` agrees with individual evaluations and preserves device."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    co2 = get_structure("other", "CO2")
    h2o = get_structure("heavy28", "h2o")

    m_co2 = get_atomic_masses(co2.numbers.to(DEVICE), **dd)
    m_h2o = get_atomic_masses(h2o.numbers.to(DEVICE), **dd)
    p_co2 = co2.positions.to(**dd)
    p_h2o = h2o.positions.to(**dd)

    b_co2 = rot_consts(m_co2, p_co2)
    b_h2o = rot_consts(m_h2o, p_h2o)
    batched = rot_consts(pack([m_co2, m_h2o]), pack([p_co2, p_h2o]))

    assert batched.shape == (2, 3)
    assert batched.device == p_co2.device
    tol = 1e-5 if dtype == torch.float else 1e-11
    torch.testing.assert_close(
        batched, torch.stack([b_co2, b_h2o]), atol=tol, rtol=tol
    )
    # Linear CO2 has one zero rotational constant and two degenerate nonzero ones.
    assert b_co2[0].item() == 0.0
    torch.testing.assert_close(b_co2[1], b_co2[2], atol=tol, rtol=tol)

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
Tests for public :func:`tad_mctc.neighbor.periodic_images`,
:class:`tad_mctc.neighbor.PeriodicImages`, and
:func:`tad_mctc.neighbor.active_metric`.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.neighbor import (
    PeriodicImages,
    active_lattice,
    active_metric,
    build_periodic_shifts,
)
from tad_mctc.neighbor import cell as cell_mod
from tad_mctc.neighbor import images as images_mod
from tad_mctc.neighbor import periodic_images

from ..conftest import DEVICE


def test_public_exports() -> None:
    """Verify ``active_metric``, ``PeriodicImages``, and ``periodic_images`` are in ``__all__``."""
    assert "active_metric" in cell_mod.__all__
    assert "PeriodicImages" in images_mod.__all__
    assert "periodic_images" in images_mod.__all__


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_images_raw_and_bundle_shifts(dtype: torch.dtype) -> None:
    """Verify ``periodic_images`` accepts both ``Tensor`` and ``PeriodicShifts`` and masks self/open pairs."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE, dtype=torch.long)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.5], [12.0, 0.0, 0.5]],
        device=DEVICE,
        dtype=dtype,
    )
    lattice = torch.diag(
        torch.tensor([10.0, 10.0, 10.0], device=DEVICE, dtype=dtype)
    )
    periodic = torch.tensor([True, True, False], device=DEVICE)

    shifts = build_periodic_shifts(lattice, periodic, cutoff=12.0)
    img_raw = periodic_images(
        numbers, positions, lattice, shifts.shifts, periodic
    )
    img_bundle = periodic_images(numbers, positions, lattice, shifts, periodic)

    assert isinstance(img_raw, PeriodicImages)
    assert isinstance(img_bundle, PeriodicImages)
    torch.testing.assert_close(img_raw.positions, img_bundle.positions)
    torch.testing.assert_close(img_raw.translations, img_bundle.translations)
    assert torch.equal(img_raw.valid, img_bundle.valid)

    # Atom 2 at x=12.0 wraps to x=2.0 along periodic x axis
    torch.testing.assert_close(
        img_raw.positions[2, 0], torch.tensor(2.0, device=DEVICE, dtype=dtype)
    )
    # Self-pair at zero shift is masked; self-pair at non-zero shift is valid
    zero_idx = int(((shifts.shifts == 0).all(-1)).nonzero()[0].item())
    assert not img_raw.valid[0, 0, zero_idx].item()
    non_zero_idx = 0 if zero_idx != 0 else 1
    assert img_raw.valid[0, 0, non_zero_idx].item()


def test_periodic_images_open_axis_zero_gradient() -> None:
    """Verify inactive lattice rows receive zero gradient from ``periodic_images``."""
    numbers = torch.tensor([6, 6], device=DEVICE, dtype=torch.long)
    positions = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        device=DEVICE,
        dtype=torch.float64,
        requires_grad=True,
    )
    lattice = torch.tensor(
        [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 5.0]],
        device=DEVICE,
        dtype=torch.float64,
        requires_grad=True,
    )
    periodic = torch.tensor([True, True, False], device=DEVICE)
    shifts = build_periodic_shifts(lattice.detach(), periodic, cutoff=9.0)

    imgs = periodic_images(numbers, positions, lattice, shifts, periodic)
    loss = imgs.positions.pow(2).sum() + imgs.translations.pow(2).sum()
    g_pos, g_lat = torch.autograd.grad(loss, (positions, lattice))

    assert torch.isfinite(g_pos).all()
    assert torch.isfinite(g_lat).all()
    # Non-periodic z row of lattice must have exact zero gradient
    torch.testing.assert_close(
        g_lat[2], torch.zeros(3, device=DEVICE, dtype=torch.float64)
    )


def test_active_metric_mixed_pbc() -> None:
    """Verify ``active_metric`` equals ``A @ A.T`` in 3D and sets unit diagonal on open axes."""
    lattice = torch.tensor(
        [[5.0, 1.0, 0.0], [0.0, 4.0, 0.0], [99.0, 99.0, 99.0]],
        device=DEVICE,
        dtype=torch.float64,
    )
    periodic = torch.tensor([True, True, False], device=DEVICE)
    a_act = active_lattice(lattice, periodic)
    g = active_metric(a_act, periodic)

    expected = torch.tensor(
        [[26.0, 4.0, 0.0], [4.0, 16.0, 0.0], [0.0, 0.0, 1.0]],
        device=DEVICE,
        dtype=torch.float64,
    )
    torch.testing.assert_close(g, expected, atol=1e-14, rtol=0.0)

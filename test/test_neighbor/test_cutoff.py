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
Tests for :func:`tad_mctc.neighbor.smooth_cutoff`.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.neighbor import smooth_cutoff
from tad_mctc.tools import get_compile_backend
from tad_mctc.tools.testing import requires_compile

from ..conftest import DEVICE


def _switch(r: torch.Tensor) -> torch.Tensor:
    """Smooth cutoff with fixed ``cutoff=10.0`` and ``width=2.0``."""
    return smooth_cutoff(r, cutoff=10.0, width=2.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_smooth_cutoff_values_and_hard_modes(dtype: torch.dtype) -> None:
    """Verify boundary values, midpoint symmetry, and hard-cutoff fallbacks."""
    r = torch.tensor(
        [0.5, 5.0, 8.0, 8.5, 9.0, 9.5, 10.0, 12.0],
        device=DEVICE,
        dtype=dtype,
    )
    s = smooth_cutoff(r, cutoff=10.0, width=2.0)

    assert s.dtype == dtype
    assert s.shape == r.shape
    torch.testing.assert_close(s[:3], torch.ones(3, device=DEVICE, dtype=dtype))
    torch.testing.assert_close(
        s[4], torch.tensor(0.5, device=DEVICE, dtype=dtype)
    )
    torch.testing.assert_close(
        s[3] + s[5], torch.tensor(1.0, device=DEVICE, dtype=dtype)
    )
    torch.testing.assert_close(
        s[6:], torch.zeros(2, device=DEVICE, dtype=dtype)
    )

    # Hard cutoff when width <= 0 or width >= cutoff
    for width in (0.0, -1.0, 10.0, 15.0):
        torch.testing.assert_close(
            smooth_cutoff(r, cutoff=10.0, width=width),
            torch.ones_like(r),
        )


def test_smooth_cutoff_derivatives_and_c2_edges() -> None:
    """Verify 1st and 2nd derivatives match analytic formulas and vanish at edges."""
    r = torch.tensor(
        [7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5],
        device=DEVICE,
        dtype=torch.float64,
        requires_grad=True,
    )
    s = _switch(r)
    (ds,) = torch.autograd.grad(s.sum(), r, create_graph=True)
    (d2s,) = torch.autograd.grad(ds.sum(), r)

    # Analytic derivatives on (cutoff - width, cutoff):
    # ds/dr = -(30/w) * x^2 * (1 - x)^2
    # d2s/dr2 = (60/w^2) * x * (1 - x) * (1 - 2x)
    x = torch.clamp((10.0 - r.detach()) / 2.0, min=0.0, max=1.0)
    expected_ds = -15.0 * x.pow(2) * (1.0 - x).pow(2)
    expected_d2s = 15.0 * x * (1.0 - x) * (1.0 - 2.0 * x)

    assert torch.isfinite(ds).all()
    assert torch.isfinite(d2s).all()
    torch.testing.assert_close(ds, expected_ds, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(d2s, expected_d2s, atol=1e-13, rtol=1e-13)
    # C2 continuity at both edges (r=8.0, r=10.0)
    assert ds[1].item() == 0.0 and ds[5].item() == 0.0
    assert d2s[1].item() == 0.0 and d2s[5].item() == 0.0

    # Gradcheck on interior points
    r_int = torch.tensor(
        [8.3, 9.0, 9.7],
        device=DEVICE,
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(_switch, (r_int,), eps=1e-6, atol=1e-6)


def test_smooth_cutoff_functorch() -> None:
    """Verify ``smooth_cutoff`` composes with ``vmap``, ``jacrev``, and ``jacfwd``."""
    r = torch.tensor(
        [[8.2, 9.0, 9.8], [7.0, 8.5, 11.0]],
        device=DEVICE,
        dtype=torch.float64,
    )
    out = torch.func.vmap(_switch)(r)
    torch.testing.assert_close(out, _switch(r))

    j_rev = torch.func.vmap(torch.func.jacrev(_switch))(r)
    j_fwd = torch.func.vmap(torch.func.jacfwd(_switch))(r)
    torch.testing.assert_close(j_rev, j_fwd, atol=1e-13, rtol=1e-13)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_smooth_cutoff_compile() -> None:
    """Verify ``smooth_cutoff`` compiles cleanly with ``fullgraph=True``."""
    r = torch.tensor([7.5, 8.5, 9.2, 10.5], device=DEVICE, dtype=torch.float64)
    compiled = torch.compile(
        _switch, backend=get_compile_backend(), fullgraph=True
    )
    torch.testing.assert_close(compiled(r), _switch(r))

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
Test vector norm helpers.
"""

from __future__ import annotations

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc.autograd import no_vmap_fallback
from tad_mctc.math import squared_norm
from tad_mctc.typing import Tensor

from ..conftest import DEVICE


def _sample_vectors(dim: int) -> Tensor:
    return torch.linspace(
        -2.0, 3.0, 2 * 4 * dim, device=DEVICE, dtype=torch.float64
    ).reshape(2, 4, dim)


@pytest.mark.parametrize("dim", [2, 3, 5])
def test_squared_norm_matches_sum(dim: int) -> None:
    """`squared_norm` matches `(v * v).sum(-1)` on 3-vectors and general
    dims."""
    vec = _sample_vectors(dim)
    assert torch.allclose(
        squared_norm(vec), (vec * vec).sum(-1), atol=1e-13, rtol=0
    )
    assert squared_norm(vec.int()).dtype == torch.int32


@pytest.mark.parametrize("dim", [2, 3])
def test_squared_norm_vmap(dim: int) -> None:
    """`squared_norm` runs under `vmap` without fallback."""
    vec = _sample_vectors(dim)
    with no_vmap_fallback():
        got = vmap(squared_norm)(vec)

    assert torch.allclose(got, squared_norm(vec), atol=1e-13, rtol=0)


@pytest.mark.parametrize("dim", [2, 3])
def test_squared_norm_jacrev_matches_jacfwd(dim: int) -> None:
    """Reverse- and forward-mode Jacobians of `squared_norm` agree."""
    vec = _sample_vectors(dim)[0]
    g_rev = jacrev(squared_norm)(vec)
    g_fwd = jacfwd(squared_norm)(vec)
    assert torch.allclose(g_rev, g_fwd, atol=1e-13, rtol=0)

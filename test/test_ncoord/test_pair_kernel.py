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
Tests of the shared pair-kernel invariants through the public
:class:`tad_mctc.ncoord.common.CNModel` interface (both dense and sparse
neighbour-list paths): exact cutoff inclusion, padding exclusion, and finite
first/second derivatives across masked zero distances.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import CNModel
from tad_mctc.ncoord.count import ExpCount
from tad_mctc.neighbor import build_neighborlist
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE


def _distance_plus_radius(r: Tensor, r0: Tensor) -> Tensor:
    """Counting function whose value reveals the distance and radius sum."""
    return r + r0


@pytest.mark.parametrize("sparse", [False, True])
def test_counts_only_valid_pairs_within_cutoff(sparse: bool) -> None:
    """
    Pairs at ``r < cutoff`` and ``r == cutoff`` are counted; pairs just
    beyond ``cutoff`` and pairs involving padding atoms (``Z == 0``) are zero.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    # Atom 0 at x=0, atom 1 at x=2 (d=2 <= 3), atom 2 at x=3 (d02=3 == cutoff,
    # d12=1 <= 3), atom 3 at x=6.01 (d03=6.01, d13=4.01, d23=3.01 > 3), and
    # padded atom 4 (Z=0) at x=1 (d04=1, d14=1, d24=2 <= 3, must be ignored).
    numbers = torch.tensor([1, 1, 1, 1, 0], device=DEVICE)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [6.01, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        **dd,
    )
    rcov = torch.tensor([0.0, 5.0], **dd)  # r0 = 10.0 for H-H
    model = CNModel(count=_distance_plus_radius, cutoff=3.0, rcov=rcov)
    structure = Structure(numbers=numbers, positions=positions)

    # Use a wider search cutoff in sparse mode so the 3.01 pair is in `nbl`
    # and must be filtered by `model.cutoff`.
    nbl = build_neighborlist(structure, cutoff=4.0) if sparse else None
    cn = model(structure, pairs=nbl)

    # Pairs within cutoff 3.0: (0,1) d=2 -> 12, (0,2) d=3 -> 13, (1,2) d=1 -> 11
    expected = torch.tensor([25.0, 23.0, 24.0, 0.0, 0.0], **dd)
    torch.testing.assert_close(cn, expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("sparse", [False, True])
def test_masked_zero_distance_has_finite_derivatives(sparse: bool) -> None:
    """
    Self-pairs (dense diagonal) and padding atoms sitting at zero distance
    must contribute exact zero to first and second derivatives, never ``nan``.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers = torch.tensor([1, 1, 0], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        **dd,
        requires_grad=True,
    )
    model = CNModel(count=ExpCount(), cutoff=25.0)
    structure = Structure(numbers=numbers, positions=positions)
    nbl = build_neighborlist(structure, cutoff=25.0) if sparse else None

    cn = model(structure, pairs=nbl)
    (first,) = torch.autograd.grad(cn.sum(), positions, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), positions)

    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    assert torch.equal(first[2], torch.zeros(3, **dd))
    assert torch.equal(second[2], torch.zeros(3, **dd))
    assert first[0, 0] != 0.0

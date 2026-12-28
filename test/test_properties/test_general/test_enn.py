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
Test nuclear repulsion energy calculation.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.batch import pack
from tad_mctc.data.structures import get_structure
from tad_mctc.properties import enn
from tad_mctc.typing import DD

from ...conftest import DEVICE


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_enn_single_and_batched(dtype: torch.dtype) -> None:
    """``enn`` matches the exact analytical repulsion for single and padded batches."""
    dd: DD = {"device": DEVICE, "dtype": dtype}

    h2 = get_structure("mb16_43", "H2")
    h2o = get_structure("heavy28", "h2o")

    e_h2 = enn(h2.numbers.to(DEVICE), h2.positions.to(**dd))
    e_h2o = enn(h2o.numbers.to(DEVICE), h2o.positions.to(**dd))

    torch.testing.assert_close(
        e_h2.item(), 1.0 / (2.0 * 0.702529), atol=1e-12, rtol=1e-6
    )

    numbers = pack([h2.numbers.to(DEVICE), h2o.numbers.to(DEVICE)])
    positions = pack([h2.positions.to(**dd), h2o.positions.to(**dd)])
    batched = enn(numbers, positions)

    assert batched.shape == (2,)
    torch.testing.assert_close(
        batched, torch.stack([e_h2, e_h2o]), atol=1e-12, rtol=1e-6
    )


def test_enn_vmap_and_jacrev() -> None:
    """``enn`` composes with ``vmap`` and ``jacrev`` on positions."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers = torch.tensor([1, 1], device=DEVICE)
    r = torch.tensor(1.5, **dd)
    positions = torch.tensor([[0.0, 0.0, 0.0], [r.item(), 0.0, 0.0]], **dd)

    def enn_of_positions(pos: torch.Tensor) -> torch.Tensor:
        return enn(numbers, pos)

    grad = torch.func.jacrev(enn_of_positions)(positions)
    # d(1/r)/dx_0 = +1/r^2, d(1/r)/dx_1 = -1/r^2
    expected = torch.tensor(
        [[1.0 / r**2, 0.0, 0.0], [-1.0 / r**2, 0.0, 0.0]], **dd
    )
    torch.testing.assert_close(grad, expected, atol=1e-12, rtol=1e-12)

    batch_pos = torch.stack([positions, 2.0 * positions])
    vmapped = torch.func.vmap(enn_of_positions)(batch_pos)
    torch.testing.assert_close(
        vmapped, torch.tensor([1.0 / r, 0.5 / r], **dd), atol=1e-12, rtol=1e-12
    )

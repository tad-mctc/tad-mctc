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
Unit tests for counting functions (:mod:`tad_mctc.ncoord.count`).
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc import storch
from tad_mctc.ncoord import ErfCount
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE

_KCN = 2.0


def _erf_count_pow_reference(
    r: Tensor, r0: Tensor, kcn: float, norm_exp: Tensor | float
) -> Tensor:
    """Reference `ErfCount` evaluating ``r0**norm_exp`` directly."""
    return 0.5 * (
        1.0 + torch.erf(-kcn * storch.safe_divide(r - r0, r0**norm_exp))
    )


def _sample_pairs(dd: DD) -> tuple[Tensor, Tensor]:
    """Representative pair distances and covalent radius sums."""
    r = torch.tensor([1.1, 2.3, 3.8, 5.5, 9.2], **dd)
    r0 = torch.tensor([1.2, 2.6, 3.5, 4.9, 7.1], **dd)
    return r, r0


@pytest.mark.parametrize(
    "dtype,atol",
    [
        pytest.param(torch.float32, 1e-6, id="float32"),
        pytest.param(torch.float64, 1e-14, id="float64"),
    ],
)
def test_erf_count_matches_pow_values(dtype: torch.dtype, atol: float) -> None:
    """`ErfCount` matches ``r0**norm_exp`` for scalar and tensor exponents."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    r, r0 = _sample_pairs(dd)

    for exp in (1.0, 0.75, 0.5):
        out = ErfCount(kcn=_KCN, norm_exp=exp)(r, r0)
        expected = _erf_count_pow_reference(r, r0, _KCN, exp)
        as_tensor = ErfCount(kcn=_KCN, norm_exp=torch.tensor(exp, **dd))(r, r0)
        torch.testing.assert_close(out, expected, atol=atol, rtol=0)
        torch.testing.assert_close(out, as_tensor, atol=atol, rtol=0)


@pytest.mark.parametrize("exp_value", [0.75, 1.0], ids=["0.75", "1.0"])
def test_erf_count_tensor_norm_exp_stays_differentiable(
    exp_value: float,
) -> None:
    """A tensor ``norm_exp`` always takes the differentiable ``pow`` branch."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    r, r0 = _sample_pairs(dd)

    exp = torch.tensor(exp_value, **dd, requires_grad=True)
    out = ErfCount(kcn=_KCN, norm_exp=exp)(r, r0)
    (d1,) = torch.autograd.grad(out.sum(), (exp,), create_graph=True)
    (d2,) = torch.autograd.grad(d1, (exp,))

    exp_ref = torch.tensor(exp_value, **dd, requires_grad=True)
    ref = _erf_count_pow_reference(r, r0, _KCN, exp_ref)
    (d1_ref,) = torch.autograd.grad(ref.sum(), (exp_ref,), create_graph=True)
    (d2_ref,) = torch.autograd.grad(d1_ref, (exp_ref,))

    torch.testing.assert_close(out, ref, atol=1e-14, rtol=0)
    torch.testing.assert_close(d1, d1_ref, atol=1e-13, rtol=0)
    torch.testing.assert_close(d2, d2_ref, atol=1e-13, rtol=0)
    assert d1.abs().item() > 0.0

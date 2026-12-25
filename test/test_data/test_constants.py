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
Test physical constants.
"""

from __future__ import annotations

import torch

from tad_mctc.units.codata import CODATA, get_constant


def test_codata() -> None:
    torch.testing.assert_close(CODATA.h, 6.62607015e-34, atol=1e-34, rtol=1e-10)
    torch.testing.assert_close(
        CODATA.me, 9.10938356e-31, atol=1e-31, rtol=1e-10
    )
    torch.testing.assert_close(CODATA.c, 299792458.0, atol=1e-12, rtol=1e-6)
    torch.testing.assert_close(CODATA.kb, 1.380649e-23, atol=1e-23, rtol=1e-10)
    torch.testing.assert_close(CODATA.na, 6.02214076e23, atol=1e-12, rtol=1e-6)

    torch.testing.assert_close(
        get_constant("elementary charge"),
        1.602176634e-19,
        atol=1e-20,
        rtol=1e-10,
    )
    torch.testing.assert_close(
        get_constant("planck constant"), 6.62607015e-34, atol=1e-34, rtol=1e-10
    )

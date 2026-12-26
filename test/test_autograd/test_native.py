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
Test :mod:`tad_mctc.autograd.native`.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.func import grad

from tad_mctc._version import __tversion__
from tad_mctc.autograd import native, reject_native_code
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import RELIABLE_BACKEND, compile_fullgraph, jacfwd

DD: dict[str, Any] = {"dtype": torch.double, "device": DEVICE}


def _always_true() -> bool:
    return True


def _cubes(x: Tensor) -> Tensor:
    """A function that is known to be wrong in unreliable native code."""
    reject_native_code("cubes")
    return x**3


def test_reject_native_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreliable native code is refused, and all other code is not."""
    x = torch.tensor([1.2, 0.7], **DD)
    torch.testing.assert_close(_cubes(x), x**3)

    monkeypatch.setattr(native, "_NATIVE_CODE_BUGS", True)
    torch.testing.assert_close(_cubes(x), x**3)

    monkeypatch.setattr(native, "compiles_natively", _always_true)
    with pytest.raises(RuntimeError, match="wrong results for cubes"):
        _cubes(x)

    monkeypatch.setattr(native, "_NATIVE_CODE_BUGS", False)
    torch.testing.assert_close(_cubes(x), x**3)


def _energy(x: Tensor) -> Tensor:
    return _cubes(x).sum()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("order", ["value", "gradient", "hessian"])
def test_reject_native_code_while_compiling(order: str) -> None:
    """Before PyTorch 2.14, the default backend raises an error for a function
    and its derivatives. Other backends and later versions are not affected."""
    fn, factor, power = {
        "value": (_cubes, 1.0, 3),
        "gradient": (grad(_energy), 3.0, 2),
        "hessian": (jacfwd(grad(_energy)), 6.0, 1),
    }[order]
    x = torch.tensor([1.2, 0.7], **DD)
    ref = factor * x**power
    ref = torch.diag(ref) if order == "hessian" else ref
    torch.testing.assert_close(
        compile_fullgraph(fn, backend=RELIABLE_BACKEND)(x), ref
    )

    if __tversion__ < (2, 14, 0):
        with pytest.raises(Exception, match="Before PyTorch 2.14"):
            compile_fullgraph(fn, backend="inductor")(x)

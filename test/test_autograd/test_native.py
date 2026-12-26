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

from functools import partial
from typing import Any

import pytest
import torch
from torch.func import grad

from tad_mctc.autograd import native, reject_native_code
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import NATIVE_BACKEND, compile_fullgraph, jacfwd, jacrev

DD: dict[str, Any] = {"dtype": torch.double, "device": DEVICE}


def _always_true() -> bool:
    return True


def _cubes(x: Tensor, *, only_forward_mode: bool) -> Tensor:
    """A function that is known to be wrong in unreliable native code."""
    reject_native_code("cubes", only_forward_mode=only_forward_mode)
    return x**3


def test_reject_native_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreliable native code is refused always or in forward mode only, and
    all other code never."""
    x = torch.tensor([1.2, 0.7], **DD)
    slope = torch.diag(3.0 * x**2)
    always = partial(_cubes, only_forward_mode=False)
    forward = partial(_cubes, only_forward_mode=True)
    torch.testing.assert_close(always(x), x**3)
    torch.testing.assert_close(jacfwd(forward)(x), slope)

    monkeypatch.setattr(native, "_NATIVE_CODE_BUGS", True)
    monkeypatch.setattr(native, "compiles_natively", _always_true)
    with pytest.raises(RuntimeError, match="wrong results for cubes"):
        always(x)

    torch.testing.assert_close(jacrev(forward)(x), slope)
    with pytest.raises(RuntimeError, match="`hessian`\\) of cubes"):
        jacfwd(forward)(x)


def _energy(x: Tensor) -> Tensor:
    return _cubes(x, only_forward_mode=True).sum()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_reject_native_code_while_compiling() -> None:
    """Compiled forward mode only raises for the default backend and before
    PyTorch 2.14."""
    x = torch.tensor([1.2, 0.7], **DD)
    hessian = jacfwd(grad(_energy))
    ref = torch.diag(6.0 * x)
    torch.testing.assert_close(compile_fullgraph(hessian)(x), ref)

    compiled = compile_fullgraph(hessian, backend=NATIVE_BACKEND)
    if native._NATIVE_CODE_BUGS and NATIVE_BACKEND == "inductor":
        with pytest.raises(Exception, match="Before PyTorch 2.14"):
            compiled(x)
        return

    torch.testing.assert_close(compiled(x), ref)

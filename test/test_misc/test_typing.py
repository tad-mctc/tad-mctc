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
Test PyTorch default helpers and public surface of ``tad_mctc.typing``.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc import typing as mctc_typing
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import get_default_device, get_default_dtype

from ..utils import compile_fullgraph


def test_default_device_tracks_torch_default() -> None:
    """``get_default_device`` tracks the active default device context."""
    default = torch.get_default_device()
    assert get_default_device() == default
    with torch.device("meta"):
        assert get_default_device() == torch.device("meta")
        with torch.device("cpu"):
            assert get_default_device() == torch.device("cpu")

        assert get_default_device() == torch.device("meta")

    assert get_default_device() == default


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_default_device_under_compile() -> None:
    """``get_default_device`` traces cleanly under ``torch.compile``."""

    def add_zeros(x: torch.Tensor) -> torch.Tensor:
        return x + torch.zeros_like(x, device=get_default_device())

    x = torch.ones(2, device=get_default_device())
    compiled = compile_fullgraph(add_zeros)
    torch.testing.assert_close(compiled(x), x)


def test_default_dtype_tracks_torch_default() -> None:
    """``get_default_dtype`` mirrors ``torch.get_default_dtype``."""
    original = torch.get_default_dtype()
    target = torch.float64 if original != torch.float64 else torch.float32
    try:
        torch.set_default_dtype(target)
        assert get_default_dtype() == target
    finally:
        torch.set_default_dtype(original)


def test_typing_excludes_removed_legacy_and_domain_symbols() -> None:
    """Removed legacy base classes and moved domain types are absent from ``tad_mctc.typing``."""
    for removed in (
        "TensorLike",
        "ModuleLike",
        "MockTensor",
        "Molecule",
        "TableFunction",
        "CountingFunction",
        "PairWeightFunction",
        "CacheKey",
        "_wraps",
    ):
        assert not hasattr(mctc_typing, removed)


def test_top_level_exports_match_imported_subpackages() -> None:
    """Every public subpackage imported by ``tad_mctc`` on a fresh import
    appears in ``__all__``, and every name in ``__all__`` resolves."""
    import subprocess
    import sys

    script = (
        "import types, tad_mctc\n"
        "imported = {\n"
        "    name for name, value in vars(tad_mctc).items()\n"
        "    if not name.startswith('_')\n"
        "    and isinstance(value, types.ModuleType)\n"
        "    and value.__name__.startswith('tad_mctc.')\n"
        "}\n"
        "exported = set(tad_mctc.__all__)\n"
        "assert imported <= exported, f'Missing from __all__: {imported - exported}'\n"
        "for name in tad_mctc.__all__:\n"
        "    assert hasattr(tad_mctc, name), f'Missing attribute: {name}'\n"
        "for expected in ('ewald', 'kpoints', 'properties', 'tools', 'tree'):\n"
        "    assert expected in exported\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

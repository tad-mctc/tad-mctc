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


def test_top_level_exports_lazy_and_complete() -> None:
    """``import tad_mctc`` keeps subpackages and ``torch._dynamo`` lazy while
    resolving every name in ``__all__`` and exposing it via ``dir()``."""
    import subprocess
    import sys

    script = (
        "import sys, tad_mctc\n"
        "for mod in ('torch._dynamo', 'tad_mctc.neighbor', 'tad_mctc.ewald', 'tad_mctc.ncoord'):\n"
        "    assert mod not in sys.modules, f'Eagerly imported: {mod}'\n"
        "exported = set(tad_mctc.__all__)\n"
        "assert exported <= set(dir(tad_mctc))\n"
        "for expected in ('Structure', 'ewald', 'kpoints', 'properties', 'tools', 'tree'):\n"
        "    assert expected in exported\n"
        "for name in tad_mctc.__all__:\n"
        "    assert hasattr(tad_mctc, name), f'Missing attribute: {name}'\n"
        "try:\n"
        "    getattr(tad_mctc, '_definitely_nonexistent_attr')\n"
        "    raise AssertionError('Expected AttributeError')\n"
        "except AttributeError:\n"
        "    pass\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_leaf_packages_and_lazy_neighbor_ncoord_avoid_dynamo() -> None:
    """Importing ``ewald``, ``kpoints``, ``properties``, ``neighbor.cell``, or
    ``ncoord.count`` keeps ``torch._dynamo`` and ``triton`` unloaded, while
    ``neighbor`` and ``ncoord`` resolve every name in ``__all__`` lazily."""
    import subprocess
    import sys

    script = (
        "import importlib, sys\n"
        "for mod in (\n"
        "    'tad_mctc.ewald',\n"
        "    'tad_mctc.kpoints',\n"
        "    'tad_mctc.properties',\n"
        "    'tad_mctc.neighbor.cell',\n"
        "    'tad_mctc.ncoord.count',\n"
        "):\n"
        "    importlib.import_module(mod)\n"
        "    for forbidden in ('torch._dynamo', 'triton'):\n"
        "        assert forbidden not in sys.modules, f'{mod} loaded {forbidden}'\n"
        "import tad_mctc.neighbor as nb, tad_mctc.ncoord as nc\n"
        "for pkg in (nb, nc):\n"
        "    assert set(pkg.__all__) <= set(dir(pkg))\n"
        "    for name in pkg.__all__:\n"
        "        assert hasattr(pkg, name), f'{pkg.__name__} missing {name}'\n"
        "    try:\n"
        "        getattr(pkg, '_definitely_nonexistent_attr')\n"
        "        raise AssertionError('Expected AttributeError')\n"
        "    except AttributeError:\n"
        "        pass\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

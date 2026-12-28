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
Test the lazy exports of the packages.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

import pytest

from tad_mctc._lazy import lazy_exports

LAZY_PACKAGES = [
    "tad_mctc",
    "tad_mctc.io",
    "tad_mctc.io.read",
    "tad_mctc.io.write",
    "tad_mctc.ncoord",
    "tad_mctc.neighbor",
]


@pytest.mark.parametrize("name", LAZY_PACKAGES)
def test_exports_resolve(name: str) -> None:
    """Every public and every listed name of a lazy package can be loaded."""
    package = importlib.import_module(name)
    assert set(package.__all__) <= set(dir(package))
    for export in dir(package):
        assert getattr(package, export) is not None or export.startswith("__")


@pytest.mark.parametrize("name", LAZY_PACKAGES)
def test_unknown_attribute(name: str) -> None:
    """An unknown name raises the error of a plain module."""
    package = importlib.import_module(name)
    with pytest.raises(AttributeError, match=f"module '{name}' has no"):
        _ = package.does_not_exist


def test_loaded_values_are_cached() -> None:
    """Submodules, attributes and aliases are stored in the namespace."""
    namespace: dict[str, Any] = {"__name__": "tad_mctc.units"}
    getter, lister = lazy_exports(
        namespace,
        submodules=("length",),
        attributes={".length": ("AA2AU",)},
        aliases={"ANGSTROM": (".length", "AA2AU")},
    )
    assert set(namespace) == {"__name__"}
    assert lister() == ["AA2AU", "ANGSTROM", "__name__", "length"]

    assert isinstance(getter("length"), ModuleType)
    assert getter("ANGSTROM") == getter("AA2AU") == namespace["length"].AA2AU
    assert set(namespace) == {"__name__", "AA2AU", "ANGSTROM", "length"}

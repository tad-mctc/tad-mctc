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
Lazy package exports
====================

Shared implementation of the module-level ``__getattr__`` and ``__dir__``
(:pep:`562`) of the packages that import their submodules on first access.
It keeps ``import tad_mctc`` cheap and breaks import cycles between
subpackages, e.g. ``io.structure`` and ``neighbor``.

A package lists what it exports, and repeats the same names as plain imports
under ``TYPE_CHECKING`` for type checkers and editors.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping
from typing import Any

__all__ = ["lazy_exports"]


def lazy_exports(
    namespace: dict[str, Any],
    *,
    submodules: Iterable[str] = (),
    attributes: Mapping[str, Iterable[str]] | None = None,
    aliases: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """
    Create ``__getattr__`` and ``__dir__`` of a package.

    Every value is stored in `namespace` once loaded, so ``__getattr__``
    runs at most once per name.

    Parameters
    ----------
    namespace : dict[str, Any]
        The ``globals()`` of the package.
    submodules : Iterable[str], optional
        Submodules that are available as attributes.
    attributes : Mapping[str, Iterable[str]] | None, optional
        Names exported from each relative module, e.g.
        ``{".list": ("NeighborList",)}``.
    aliases : Mapping[str, tuple[str, str]] | None, optional
        Names exported under another one, as ``(module, original_name)``.

    Returns
    -------
    tuple[Callable[[str], Any], Callable[[], list[str]]]
        The functions ``(__getattr__, __dir__)``.

    Example
    -------
    >>> from tad_mctc._lazy import lazy_exports
    >>> namespace = {"__name__": "tad_mctc.units"}
    >>> getter, _ = lazy_exports(
    ...     namespace, attributes={".length": ("AA2AU",)}
    ... )
    >>> getter("AA2AU") == namespace["AA2AU"]
    True
    """
    package: str = namespace["__name__"]
    modules = frozenset(submodules)
    sources = {
        name: (module, name)
        for module, names in (attributes or {}).items()
        for name in names
    }
    sources.update(aliases or {})

    def getter(name: str) -> Any:
        """Load a submodule or an exported name on first access."""
        if name in sources:
            module, original = sources[name]
            value = getattr(importlib.import_module(module, package), original)
        elif name in modules:
            value = importlib.import_module(f".{name}", package)
        else:
            raise AttributeError(
                f"module {package!r} has no attribute {name!r}"
            )

        namespace[name] = value
        return value

    def lister() -> list[str]:
        """List loaded names and everything that can still be loaded."""
        return sorted({*namespace, *sources, *modules})

    return getter, lister

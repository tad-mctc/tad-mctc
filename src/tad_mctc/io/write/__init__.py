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
I/O: Write
==========

This module contains functions for writing files.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import topath, turbomole, writer, xyz
    from .turbomole import write_turbomole
    from .writer import write, write_to_fileobj
    from .xyz import write_xyz

_EXPORTS: dict[str, str] = {
    "write": ".writer",
    "write_to_fileobj": ".writer",
    "write_turbomole": ".turbomole",
    "write_xyz": ".xyz",
}

_SUBMODULES: frozenset[str] = frozenset(
    {"topath", "turbomole", "writer", "xyz"}
)

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily load format writers so importing ``tad_mctc.io.write`` only loads
    the requested format writer."""
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(module_name, __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | _SUBMODULES)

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

from typing import TYPE_CHECKING

from ..._lazy import lazy_exports

if TYPE_CHECKING:
    from . import topath, turbomole, writer, xyz
    from .turbomole import write_turbomole
    from .writer import write, write_to_fileobj
    from .xyz import write_xyz

_EXPORTS: dict[str, tuple[str, ...]] = {
    ".turbomole": ("write_turbomole",),
    ".writer": (
        "write",
        "write_to_fileobj",
    ),
    ".xyz": ("write_xyz",),
}

__all__ = sorted(name for names in _EXPORTS.values() for name in names)

__getattr__, __dir__ = lazy_exports(
    globals(),
    submodules=(
        "topath",
        "turbomole",
        "writer",
        "xyz",
    ),
    attributes=_EXPORTS,
)

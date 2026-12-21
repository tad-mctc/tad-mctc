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
Coordination number
===================

Functions for calculating the coordination numbers.

Example
-------
>>> import torch
>>> import tad_mctc as mctc
>>>
>>> # S22 system 4: formamide dimer
>>> numbers = mctc.batch.pack((
...     mctc.convert.symbol_to_number("C C N N H H H H H H O O".split()),
...     mctc.convert.symbol_to_number("C O N H H H".split()),
... ))
>>>
>>> # coordinates in Bohr
>>> positions = mctc.batch.pack((
...     torch.tensor([
...         [-3.81469488143921, +0.09993441402912, 0.00000000000000],
...         [+3.81469488143921, -0.09993441402912, 0.00000000000000],
...         [-2.66030049324036, -2.15898251533508, 0.00000000000000],
...         [+2.66030049324036, +2.15898251533508, 0.00000000000000],
...         [-0.73178529739380, -2.28237795829773, 0.00000000000000],
...         [-5.89039325714111, -0.02589114569128, 0.00000000000000],
...         [-3.71254944801331, -3.73605775833130, 0.00000000000000],
...         [+3.71254944801331, +3.73605775833130, 0.00000000000000],
...         [+0.73178529739380, +2.28237795829773, 0.00000000000000],
...         [+5.89039325714111, +0.02589114569128, 0.00000000000000],
...         [-2.74426102638245, +2.16115570068359, 0.00000000000000],
...         [+2.74426102638245, -2.16115570068359, 0.00000000000000],
...     ]),
...     torch.tensor([
...         [-0.55569743203406, +1.09030425468557, 0.00000000000000],
...         [+0.51473634678469, +3.15152550263611, 0.00000000000000],
...         [+0.59869690244446, -1.16861263789477, 0.00000000000000],
...         [-0.45355203669134, -2.74568780438064, 0.00000000000000],
...         [+2.52721209544999, -1.29200800956867, 0.00000000000000],
...         [-2.63139587595376, +0.96447869452240, 0.00000000000000],
...     ]),
... ))
>>>
>>> structure = mctc.Structure(numbers=numbers, positions=positions)
>>>
>>> torch.set_printoptions(precision=4, linewidth=80)
>>> print(mctc.ncoord.cn_d4(structure))
tensor([[2.6886, 2.6886, 2.6314, 2.6314, 0.8595, 0.9231, 0.8605, 0.8605, 0.8595,
         0.9231, 0.8568, 0.8568],
        [2.6886, 0.8568, 2.6314, 0.8605, 0.8595, 0.9231, 0.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 0.0000]])
>>> torch.set_printoptions(profile="default")
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import common, count, d3, d4, defaults, eeq, eeqbc, gfn2
    from .common import (
        CNModel,
        NeighborListMode,
        PairWeightFunction,
        cut_coordination_number,
        sum_over_neighborlist,
    )
    from .count import CountingFunction, ErfCount, ExpCount, GFN2Count
    from .d3 import cn_d3
    from .d4 import D4ENWeight, cn_d4
    from .eeq import ENDifference, cn_eeq, cn_eeq_en
    from .eeqbc import (
        cn_eeqbc2025,
        cn_eeqbc2025_en,
        cn_eeqbc_gxtb,
        cn_eeqbc_gxtb_en,
    )
    from .gfn2 import cn_gfn2

    PRESETS: Mapping[str, CNModel]

_EXPORTS: dict[str, tuple[str, ...]] = {
    ".common": (
        "CNModel",
        "NeighborListMode",
        "PairWeightFunction",
        "cut_coordination_number",
        "sum_over_neighborlist",
    ),
    ".count": (
        "CountingFunction",
        "ErfCount",
        "ExpCount",
        "GFN2Count",
    ),
    ".d3": ("cn_d3",),
    ".d4": ("D4ENWeight", "cn_d4"),
    ".eeq": ("ENDifference", "cn_eeq", "cn_eeq_en"),
    ".eeqbc": (
        "cn_eeqbc2025",
        "cn_eeqbc2025_en",
        "cn_eeqbc_gxtb",
        "cn_eeqbc_gxtb_en",
    ),
    ".gfn2": ("cn_gfn2",),
}

_PRESET_NAMES: tuple[str, ...] = (
    "cn_d3",
    "cn_d4",
    "cn_eeq",
    "cn_eeq_en",
    "cn_eeqbc2025",
    "cn_eeqbc2025_en",
    "cn_eeqbc_gxtb",
    "cn_eeqbc_gxtb_en",
    "cn_gfn2",
)

_LAZY_ATTRS: dict[str, str] = {
    name: mod for mod, names in _EXPORTS.items() for name in names
}

_SUBMODULES: frozenset[str] = frozenset(
    {"common", "count", "d3", "d4", "defaults", "eeq", "eeqbc", "gfn2"}
)

__all__ = sorted(["PRESETS", *_LAZY_ATTRS])


def __getattr__(name: str) -> Any:
    """Lazily load coordination-number submodules, presets, and exports."""
    if name == "PRESETS":
        value: Any = MappingProxyType(
            {preset: __getattr__(preset) for preset in _PRESET_NAMES}
        )
    elif name in _SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
    elif name in _LAZY_ATTRS:
        value = getattr(
            importlib.import_module(_LAZY_ATTRS[name], __name__), name
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)

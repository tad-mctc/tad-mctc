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
Neighbour search
================

Linear-scaling neighbour search, molecular or periodic: atoms are grouped
into spatially bounded tiles, tile pairs within a cutoff are found by an
exact bounding-box screen, and the result is compacted into a
fixed-capacity, padded neighbour list (:mod:`.list`) that is cheap to
consume under autograd, ``vmap`` and ``torch.compile``. Periodic boundary
conditions (:mod:`.images`) replicate atoms into a ghost pool ahead of
that same search, rather than changing it.
"""

from __future__ import annotations

import builtins
import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import (
        atm,
        cell,
        cutoff,
        images,
        list,
        pairs,
        radii,
        tile_triangles,
        triangles,
        trisum,
        wignerseitz,
    )
    from ._backends.native import BuildInfo as NativeBuildInfo
    from ._backends.native import build_info as native_build_info
    from ._backends.native import is_available as native_is_available
    from .cell import (
        ActiveCell,
        active_lattice,
        active_metric,
        reciprocal_lattice,
        reduce_basis,
        wrap_to_central_cell,
    )
    from .cutoff import smooth_cutoff
    from .images import (
        PeriodicImages,
        PeriodicShifts,
        build_periodic_shifts,
        count_image_rings,
        lattice_shifts_mctclib,
        periodic_images,
    )
    from .list import (
        NeighborList,
        SearchKernelName,
        StageHook,
        build_neighborlist,
        build_neighborlists,
        estimate_neighborlist_memory,
        split_by_system,
    )
    from .pairs import (
        NeighborListMode,
        PairGeometry,
        gather_index,
        gather_index_dtype,
        gather_rows,
        sum_over_neighborlist,
    )
    from .radii import pairs_within_radii, periodic_pairs_within_radii
    from .tile_triangles import TILE_SIZE, TileTriangles
    from .triangles import TriangleChunk, Triangles
    from .wignerseitz import WignerSeitzCell, wignerseitz_cell

_EXPORTS: dict[str, tuple[str, ...]] = {
    ".cell": (
        "ActiveCell",
        "active_lattice",
        "active_metric",
        "reciprocal_lattice",
        "reduce_basis",
        "wrap_to_central_cell",
    ),
    ".cutoff": ("smooth_cutoff",),
    ".images": (
        "PeriodicImages",
        "PeriodicShifts",
        "build_periodic_shifts",
        "count_image_rings",
        "lattice_shifts_mctclib",
        "periodic_images",
    ),
    ".list": (
        "NeighborList",
        "SearchKernelName",
        "StageHook",
        "build_neighborlist",
        "build_neighborlists",
        "estimate_neighborlist_memory",
        "split_by_system",
    ),
    ".pairs": (
        "NeighborListMode",
        "PairGeometry",
        "gather_index",
        "gather_index_dtype",
        "gather_rows",
        "sum_over_neighborlist",
    ),
    ".radii": (
        "pairs_within_radii",
        "periodic_pairs_within_radii",
    ),
    ".tile_triangles": (
        "TILE_SIZE",
        "TileTriangles",
    ),
    ".triangles": (
        "TriangleChunk",
        "Triangles",
    ),
    ".wignerseitz": (
        "WignerSeitzCell",
        "wignerseitz_cell",
    ),
}

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "NativeBuildInfo": ("._backends.native", "BuildInfo"),
    "native_build_info": ("._backends.native", "build_info"),
    "native_is_available": ("._backends.native", "is_available"),
    **{name: (mod, name) for mod, names in _EXPORTS.items() for name in names},
}

_SUBMODULES: frozenset[str] = frozenset(
    {
        "atm",
        "cell",
        "cutoff",
        "images",
        "list",
        "pairs",
        "radii",
        "tile_triangles",
        "triangles",
        "trisum",
        "wignerseitz",
    }
)

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str) -> Any:
    """Lazily load neighbour submodules and exports on first access."""
    if name in _SUBMODULES:
        value: Any = importlib.import_module(f".{name}", __name__)
    elif name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> builtins.list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)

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

from ._native import BuildInfo as NativeBuildInfo
from ._native import build_info as native_build_info
from ._native import is_available as native_is_available
from .cell import *
from .cutoff import *
from .images import *
from .list import *
from .pairs import *
from .radii import *
from .triangles import *
from .wignerseitz import *

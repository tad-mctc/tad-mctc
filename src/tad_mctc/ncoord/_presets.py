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
Coordination number: Presets
============================

All ready-made coordination-number models by name.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from .common import CNModel
from .d3 import cn_d3
from .d4 import cn_d4
from .eeq import cn_eeq, cn_eeq_en
from .eeqbc import (
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
)
from .gfn2 import cn_gfn2

__all__ = ["PRESETS"]

PRESETS: Mapping[str, CNModel] = MappingProxyType(
    {
        "cn_d3": cn_d3,
        "cn_d4": cn_d4,
        "cn_eeq": cn_eeq,
        "cn_eeq_en": cn_eeq_en,
        "cn_eeqbc2025": cn_eeqbc2025,
        "cn_eeqbc2025_en": cn_eeqbc2025_en,
        "cn_eeqbc_gxtb": cn_eeqbc_gxtb,
        "cn_eeqbc_gxtb_en": cn_eeqbc_gxtb_en,
        "cn_gfn2": cn_gfn2,
    }
)
"""Read-only mapping from the name of every preset to its model."""

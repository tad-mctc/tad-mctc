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
Typing: Compatibility
=====================

Since typing still significantly changes across different Python versions,
all the special cases are handled here.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import TypeAlias, TypeGuard

import torch
from torch import Tensor

# Python 3.12
if sys.version_info >= (3, 12):  # pragma: >=3.12 cover
    from typing import override
else:  # pragma: <3.12 cover
    from typing_extensions import override

# Python 3.11
if sys.version_info >= (3, 11):  # pragma: >=3.11 cover
    from typing import NotRequired, Self, Unpack
else:  # pragma: <3.11 cover
    from typing_extensions import NotRequired, Self, Unpack

__all__ = [
    "Callable",
    "Generator",
    "NotRequired",
    "PathLike",
    "Self",
    "Sequence",
    "Size",
    "Tensor",
    "TensorOrTensors",
    "TypeAlias",
    "TypeGuard",
    "Unpack",
    "override",
]

PathLike = str | Path
Size = list[int] | tuple[int, ...] | torch.Size
TensorOrTensors = list[Tensor] | tuple[Tensor, ...] | Tensor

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
from pathlib import Path
from typing import Any, Protocol, TypeVar

import torch
from torch import Tensor

__all__ = [
    "CacheKey",
    "Callable",
    "CountingFunction",
    "Generator",
    "NotRequired",
    "PairWeightFunction",
    "PathLike",
    "Self",
    "Sequence",
    "Size",
    "TableFunction",
    "Tensor",
    "TensorOrTensors",
    "TypeAlias",
    "TypeGuard",
    "Unpack",
    "override",
    "_wraps",
]


# Python 3.12
if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

# Python 3.11
if sys.version_info >= (3, 11):
    from typing import NotRequired, Self, Unpack
else:
    from typing_extensions import NotRequired, Self, Unpack

# Python 3.10
from collections.abc import Callable, Generator, Sequence
from typing import TypeAlias, TypeGuard

CountingFunction = Callable[[Tensor, Tensor], Tensor]
"""
Signature every counting callable (``ExpCount``, ``ErfCount``, ``GFN2Count``,
or a custom function) satisfies: ``(r, r0) -> Tensor``.
"""

# `(en_i, en_j) -> Tensor`: the weight on atom j's count as it is added to
# cn[i]. Elementwise, so it broadcasts over pairs.
PairWeightFunction = Callable[[Tensor, Tensor], Tensor]


class TableFunction(Protocol):
    """
    A per-element table (such as ``radii.COV_D3``), created on the given
    device and dtype.

    The result must depend on ``device`` and ``dtype`` only: a
    :class:`~tad_mctc.ncoord.CNModel` builds each table once per
    device/dtype and reuses it for the rest of the process. To change the
    values, pass a new table (or a tensor) via
    :meth:`~tad_mctc.ncoord.CNModel.replace` instead of mutating state the
    callable reads.
    """

    def __call__(
        self, *, device: torch.device | None = None, dtype: torch.dtype
    ) -> Tensor:
        """Return the per-element table on ``device`` and ``dtype``."""


PathLike = str | Path
Size = list[int] | tuple[int, ...] | torch.Size
TensorOrTensors = list[Tensor] | tuple[Tensor, ...] | Tensor

CacheKey = tuple[int, str, tuple[Any, ...], frozenset[tuple[str, Any]]]


T = TypeVar("T")


def _wraps(
    wrapped: Callable[..., Any],
    namestr: str | None = None,
    docstr: str | None = None,
    **kwargs: Any,
) -> Callable[[T], T]:
    def wrapper(fun: T) -> T:
        try:
            name = getattr(wrapped, "__name__", "<unnamed function>")
            doc = getattr(wrapped, "__doc__", "") or ""
            fun.__dict__.update(getattr(wrapped, "__dict__", {}))
            fun.__annotations__ = getattr(wrapped, "__annotations__", {})
            fun.__name__ = name if namestr is None else namestr.format(fun=name)  # type: ignore
            fun.__module__ = getattr(wrapped, "__module__", "<unknown module>")
            fun.__doc__ = (
                doc
                if docstr is None
                else docstr.format(fun=name, doc=doc, **kwargs)
            )
            fun.__qualname__ = getattr(wrapped, "__qualname__", fun.__name__)  # type: ignore
            fun.__wrapped__ = wrapped  # type: ignore
        except AttributeError:
            # Best-effort metadata propagation: some callables/objects do not
            # expose or allow setting all wrapped attributes.
            pass
        return fun

    return wrapper

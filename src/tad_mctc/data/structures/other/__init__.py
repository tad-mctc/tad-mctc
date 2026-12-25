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
Data: Structures - Other
=========================

Bespoke test structures with no verified upstream origin, split by content
shape across three sibling modules:

- :mod:`tad_mctc.data.structures.other.atoms` -- single-atom systems.
- :mod:`tad_mctc.data.structures.other.molecules` -- diatomics through the
  largest bespoke fixtures.
- :mod:`tad_mctc.data.structures.other.periodic` -- every periodic
  (lattice-bearing) record, real crystals and synthetic PBC test cells
  alike -- see that module's own docstring for why the two share a file.

Unlike :mod:`tad_mctc.data.structures.mstore` (one file per verified
upstream source, matching mstore's own Fortran file boundaries), `other`
has no per-record sources to split along -- this grouping is by shape, not
provenance, purely for file-level navigability while editing. `other`
merges all three lazily into one flat mapping, keyed by record name; callers
reach a record the same way regardless of which sibling module backs its
name, and nothing outside this package should import `atoms`, `molecules` or
`periodic` directly.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping

from torch import Tensor

__all__ = ["other"]

_SUBMODULES: tuple[str, ...] = ("atoms", "molecules", "periodic")


class _LazyOther(Mapping[str, dict[str, Tensor]]):
    """Read-only lazy mapping merging ``atoms``, ``molecules``, and ``periodic``."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Tensor]] | None = None

    def _load(self) -> dict[str, dict[str, Tensor]]:
        if self._records is None:
            merged: dict[str, dict[str, Tensor]] = {}
            for name in _SUBMODULES:
                mod = importlib.import_module(f".{name}", __name__)
                merged.update(getattr(mod, name))
            self._records = merged
        return self._records

    def __getitem__(self, record: str) -> dict[str, Tensor]:
        return self._load()[record]

    def __iter__(self) -> Iterator[str]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())


other: Mapping[str, dict[str, Tensor]] = _LazyOther()

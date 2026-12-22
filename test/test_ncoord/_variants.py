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
Authoritative registry of coordination-number presets and reference-test
variants.

`PRESETS` discovers every public :class:`~tad_mctc.ncoord.common.CNModel`
exported by :mod:`tad_mctc.ncoord` (explicitly excluding private names).
`VARIANTS` maps each variant name to the model evaluated against the stored
Fortran references in :mod:`samples`, deriving the value key
(``cn_<variant>``) and gradient key (``dcn_<variant>dr``) directly from the
variant entry rather than duplicating strings. Every test that sweeps presets
or reference variants takes them from here so a new variant cannot be silently
missed by one file.
"""

from __future__ import annotations

from typing import NamedTuple

from tad_mctc import ncoord
from tad_mctc.ncoord import PRESETS
from tad_mctc.ncoord.common import CNModel

__all__ = ["PRESETS", "VARIANTS", "Variant"]

_DISCOVERED_PRESETS = {
    name
    for name in ncoord.__all__
    if isinstance(getattr(ncoord, name), CNModel)
}
assert (
    set(PRESETS) == _DISCOVERED_PRESETS
), f"tad_mctc.ncoord.PRESETS out of sync: {set(PRESETS) ^ _DISCOVERED_PRESETS}"


class Variant(NamedTuple):
    """Reference-test entry binding a variant name to its evaluated model."""

    name: str
    call: CNModel
    abs_tol: float | None = None

    @property
    def ref_key(self) -> str:
        """Fortran reference key for the coordination number."""
        return self.name

    @property
    def dref_key(self) -> str:
        """Fortran reference key for the Cartesian position Jacobian."""
        return f"d{self.name}dr"


# `cn_eeq`'s public preset caps at `cn_max=8`, but the stored Fortran
# reference is the uncapped construction (matching mctc-lib's own uncapped
# CN), so this uncapped model is what `VARIANTS["cn_eeq"]` calls; the cap
# itself is exercised separately (`test_model.py`, `test_reference.py::
# test_single_cnmax`, and every test iterating `PRESETS`).
_REF_OVERRIDES: dict[str, CNModel] = {
    "cn_eeq": PRESETS["cn_eeq"].replace(cn_max=None),
}

# Single-precision absolute tolerances for variants whose counting function
# or EN weighting compounds more `float32` roundoff than the `1e-6` relative
# tolerance in `test_reference._assert_close`.
_FLOAT_ABS_TOLS: dict[str, float] = {
    "cn_gfn2": 1e-5,
    "cn_eeq_en": 1e-5,
    "cn_eeqbc2025": 1e-5,
    "cn_eeqbc2025_en": 1e-5,
    "cn_eeqbc_gxtb": 1e-5,
    "cn_eeqbc_gxtb_en": 1e-5,
}

# Every variant is exercised against the full shared sample list(s): every
# stored sample carries a `cn_<variant>`/`dcn_<variant>dr` pair for every
# variant (see `samples.py`), so there is no reason for a variant to see
# only a subset of either.
VARIANTS: dict[str, Variant] = {
    name: Variant(
        name,
        _REF_OVERRIDES.get(name, preset),
        abs_tol=_FLOAT_ABS_TOLS.get(name),
    )
    for name, preset in PRESETS.items()
}

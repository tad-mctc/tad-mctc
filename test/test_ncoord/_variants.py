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

import torch

from tad_mctc import ncoord
from tad_mctc.ncoord import (
    cn_d3,
    cn_d4,
    cn_eeq,
    cn_eeq_en,
    cn_eeqbc,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
    cn_gfn2,
)
from tad_mctc.ncoord.common import CNModel

PRESETS: dict[str, CNModel] = {
    name: obj
    for name, obj in sorted(vars(ncoord).items())
    if not name.startswith("_") and isinstance(obj, CNModel)
}
"""Every public :class:`~tad_mctc.ncoord.common.CNModel` preset exported by
:mod:`tad_mctc.ncoord`, keyed by its public name."""


def vanishes_for_homonuclear_pairs(model: CNModel) -> bool:
    """Return True when ``model`` assigns zero weight to pairs of atoms with
    equal electronegativity, making any homonuclear system or single-atom
    periodic cell identically zero."""
    if model.pair_weight is None:
        return False

    probe = torch.tensor([1.0, 2.5, 3.98], dtype=torch.double)
    return bool(torch.all(model.pair_weight(probe, probe) == 0.0))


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
_cn_eeq_uncapped = cn_eeq.replace(cn_max=None)

# Every variant is exercised against the full shared sample list(s): every
# stored sample carries a `cn_<variant>`/`dcn_<variant>dr` pair for every
# variant (see `samples.py`), so there is no reason for a variant to see
# only a subset of either.
_VARIANT_ENTRIES: tuple[Variant, ...] = (
    Variant("cn_d3", cn_d3),
    Variant("cn_d4", cn_d4),
    Variant("cn_gfn2", cn_gfn2, abs_tol=1e-5),
    Variant("cn_eeq", _cn_eeq_uncapped),
    Variant("cn_eeqbc", cn_eeqbc, abs_tol=1e-5),
    Variant("cn_eeq_en", cn_eeq_en, abs_tol=1e-5),
    Variant("cn_eeqbc_en", cn_eeqbc_en, abs_tol=1e-5),
    Variant("cn_eeqbc2025", cn_eeqbc2025, abs_tol=1e-5),
    Variant("cn_eeqbc2025_en", cn_eeqbc2025_en, abs_tol=1e-5),
    Variant("cn_eeqbc_gxtb", cn_eeqbc_gxtb, abs_tol=1e-5),
    Variant("cn_eeqbc_gxtb_en", cn_eeqbc_gxtb_en, abs_tol=1e-5),
)

VARIANTS: dict[str, Variant] = {
    variant.name: variant for variant in _VARIANT_ENTRIES
}

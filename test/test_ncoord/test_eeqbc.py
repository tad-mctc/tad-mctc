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
Focused scientific parameter and invariant regression tests for the EEQBC
coordination-number family: EEQBC2025 (`cn_eeqbc2025`, `cn_eeqbc2025_en`) and
g-xTB EEQBC (`cn_eeqbc_gxtb`, `cn_eeqbc_gxtb_en`).
"""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

from tad_mctc.data import en, radii
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
    defaults,
    en_difference,
    erf_count,
)
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.typing import DD, TableFunction

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from ._paths import bind_dense, bind_precomputed, bind_sparse
from ._variants import PRESETS
from .samples import MOLECULE_PAIR, Source, source_id

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}


class _EEQBCSpec(NamedTuple):
    """Expected scientific configuration of one EEQBC parametrization."""

    name: str
    unweighted: CNModel
    weighted: CNModel
    cutoff: float
    kcn: float
    norm_exp: float
    rcov: TableFunction


_EEQBC_SPECS: tuple[_EEQBCSpec, ...] = (
    _EEQBCSpec(
        name="eeqbc2025",
        unweighted=cn_eeqbc2025,
        weighted=cn_eeqbc2025_en,
        cutoff=defaults.CUTOFF_EEQBC2025,
        kcn=defaults.KCN_EEQBC2025,
        norm_exp=defaults.NORM_EXP_EEQBC2025,
        rcov=radii.EEQBC2025_COV_RADII,
    ),
    _EEQBCSpec(
        name="eeqbc_gxtb",
        unweighted=cn_eeqbc_gxtb,
        weighted=cn_eeqbc_gxtb_en,
        cutoff=defaults.CUTOFF_EEQBC_GXTB,
        kcn=defaults.KCN_EEQBC_GXTB,
        norm_exp=defaults.NORM_EXP_EEQBC_GXTB,
        rcov=radii.EEQBC_GXTB_COV_RADII,
    ),
)


def _has_antisymmetric_pair_weight(model: CNModel) -> bool:
    """Return True when ``model`` uses an antisymmetric pair weight
    ``w(a, b) == -w(b, a)``, which forces the total CN over symmetric pair
    enumeration to vanish identically."""
    if model.pair_weight is None:
        return False

    a = torch.tensor([0.80, 1.30, 2.55, 3.98], dtype=torch.double)
    b = torch.tensor([3.98, 2.20, 1.30, 0.80], dtype=torch.double)
    w_ab = model.pair_weight(a, b)
    w_ba = model.pair_weight(b, a)
    return bool(torch.allclose(w_ab, -w_ba, atol=0.0, rtol=0.0)) and bool(
        torch.all(w_ab != 0.0)
    )


_EN_WEIGHTED_PRESETS: dict[str, CNModel] = {
    name: model
    for name, model in PRESETS.items()
    if _has_antisymmetric_pair_weight(model)
}


@pytest.mark.parametrize("spec", _EEQBC_SPECS, ids=lambda s: s.name)
def test_eeqbc_preset_parameters_and_no_cn_cap(spec: _EEQBCSpec) -> None:
    """Each EEQBC parametrization carries its own cutoff, counting function,
    rcov, EN table, pair weight, and no unintended CN cap."""
    r = torch.tensor([1.5, 3.0, 5.0], **DD_DOUBLE)
    r0 = torch.tensor([2.0, 3.5, 4.5], **DD_DOUBLE)
    expected_count = erf_count(r, r0, kcn=spec.kcn, norm_exp=spec.norm_exp)

    for model in (spec.unweighted, spec.weighted):
        assert model.cutoff == spec.cutoff
        assert model.rcov is spec.rcov
        assert model.cn_max is None

    torch.testing.assert_close(
        spec.unweighted.count(r, r0), expected_count, atol=1e-15, rtol=0
    )
    assert spec.weighted.count is spec.unweighted.count
    assert spec.unweighted.pair_weight is None
    assert spec.weighted.pair_weight is en_difference
    assert spec.weighted.en is en.EEQBC2025_EN


def test_eeqbc_default_constants_exact() -> None:
    """Model-specific EEQBC default constants carry exact upstream values."""
    assert defaults.CUTOFF_EEQBC2025 == 25.0
    assert defaults.KCN_EEQBC2025 == 2.0
    assert defaults.NORM_EXP_EEQBC2025 == 0.75

    assert defaults.CUTOFF_EEQBC_GXTB == 35.0
    assert defaults.KCN_EEQBC_GXTB == 1.80
    assert defaults.NORM_EXP_EEQBC_GXTB == 1.0


def test_en_difference_antisymmetry() -> None:
    """`en_difference` is antisymmetric and vanishes on equal inputs."""
    en_i = torch.tensor([0.80, 1.30, 2.55, 3.98], **DD_DOUBLE)
    en_j = torch.tensor([3.98, 2.20, 1.30, 0.80], **DD_DOUBLE)

    w_ij = en_difference(en_i, en_j)
    w_ji = en_difference(en_j, en_i)

    torch.testing.assert_close(w_ij, -w_ji, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        en_difference(en_i, en_i), torch.zeros_like(en_i), atol=0.0, rtol=0.0
    )


@pytest.mark.parametrize("spec", _EEQBC_SPECS, ids=lambda s: s.name)
def test_weighted_preset_matches_unweighted_on_heteronuclear_dimer(
    spec: _EEQBCSpec,
) -> None:
    """On an Am-F dimer, each EN-weighted preset equals its unweighted
    counterpart scaled by the signed EN difference, and agrees with a
    direct `erf_count` evaluation."""
    distance = 4.0
    dimer = Structure(
        numbers=torch.tensor([95, 9], device=DEVICE),
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, distance]], **DD_DOUBLE
        ),
    )

    cn_plain = spec.unweighted(dimer)
    cn_en = spec.weighted(dimer)

    rcov_t = spec.rcov(**DD_DOUBLE)
    en_t = en.EEQBC2025_EN(**DD_DOUBLE)
    r = torch.tensor(distance, **DD_DOUBLE)
    r0 = rcov_t[95] + rcov_t[9]
    direct_count = erf_count(r, r0, kcn=spec.kcn, norm_exp=spec.norm_exp)

    torch.testing.assert_close(
        cn_plain, torch.stack([direct_count, direct_count]), atol=1e-15, rtol=0
    )

    delta_en = en_t[9] - en_t[95]
    expected_en = torch.stack([delta_en * cn_plain[0], -delta_en * cn_plain[1]])
    torch.testing.assert_close(cn_en, expected_en, atol=1e-15, rtol=0)
    torch.testing.assert_close(
        cn_en.sum(), torch.tensor(0.0, **DD_DOUBLE), atol=1e-15, rtol=0
    )


@pytest.mark.parametrize("preset_name", list(_EN_WEIGHTED_PRESETS))
def test_en_weighted_total_cn_vanishes_and_homonuclear_is_zero(
    preset_name: str,
) -> None:
    """Antisymmetric EN-weighted CN sums to zero over symmetric pair
    enumeration (molecular, padded batch, and periodic; dense and sparse)
    and is identically zero on homonuclear systems."""
    model = _EN_WEIGHTED_PRESETS[preset_name]
    zero = torch.tensor(0.0, **DD_DOUBLE)

    for source in (("mb16_43", "01"), ("other", "AmF3")):
        mol = load_structure(*source, DD_DOUBLE)
        for bind in (bind_dense, bind_sparse):
            cn = bind(model, mol)(mol)
            assert cn.abs().max() > 1e-2
            torch.testing.assert_close(cn.sum(), zero, atol=1e-13, rtol=0)

    batch = load_batch(MOLECULE_PAIR, DD_DOUBLE)
    batch_zero = torch.zeros(batch.numbers.shape[0], **DD_DOUBLE)
    for bind in (bind_dense, bind_sparse):
        cn_batch = bind(model, batch)(batch)
        torch.testing.assert_close(
            cn_batch.sum(dim=-1), batch_zero, atol=1e-13, rtol=0
        )
        assert bool((cn_batch[batch.numbers == 0] == 0.0).all())

    for source in (("other", "nacl"), ("other", "periodic_triclinic")):
        cell = load_structure(*source, DD_DOUBLE)
        for bind in (bind_dense, bind_precomputed, bind_sparse):
            cn_cell = bind(model, cell)(cell)
            assert cn_cell.abs().max() > 1e-2
            torch.testing.assert_close(cn_cell.sum(), zero, atol=1e-13, rtol=0)

    homonuclear = load_structure("other", "Li2", DD_DOUBLE)
    cn_homo = model(homonuclear)
    torch.testing.assert_close(
        cn_homo, torch.zeros_like(cn_homo), atol=0.0, rtol=0.0
    )


@pytest.mark.parametrize(
    "source",
    [
        ("mb16_43", "01"),
        ("other", "AmF3"),
        ("other", "nacl"),
        ("f_block", "Fr_to_Lr"),
    ],
    ids=source_id,
)
def test_eeqbc_parametrizations_are_distinct(source: Source) -> None:
    """EEQBC2025 and g-xTB EEQBC produce clearly distinct values for both
    unweighted and EN-weighted presets."""
    structure = load_structure(*source, DD_DOUBLE)

    for first, second in (
        (cn_eeqbc2025, cn_eeqbc_gxtb),
        (cn_eeqbc2025_en, cn_eeqbc_gxtb_en),
    ):
        assert (first(structure) - second(structure)).abs().max() > 1e-2


def test_heavy_elements_fr_to_lr_boundary_and_parity() -> None:
    """All four EEQBC presets handle every heavy element from Fr (Z=87) to
    Lr (Z=103) consistently across dense and sparse paths, with zero-sum
    EN-weighted totals."""
    structure = load_structure("f_block", "Fr_to_Lr", DD_DOUBLE)
    assert structure.numbers.tolist() == list(range(87, 104))
    zero = torch.tensor(0.0, **DD_DOUBLE)

    for spec in _EEQBC_SPECS:
        nbl = build_neighborlist(structure, spec.cutoff)
        cn_plain = spec.unweighted(structure)
        cn_en = spec.weighted(structure)

        for dense, sparse in (
            (cn_plain, spec.unweighted(structure, pairs=nbl)),
            (cn_en, spec.weighted(structure, pairs=nbl)),
        ):
            assert dense.shape == (17,)
            assert bool(torch.isfinite(dense).all())
            torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=0)

        assert cn_en.abs().max() > 1e-2
        torch.testing.assert_close(cn_en.sum(), zero, atol=1e-13, rtol=0)

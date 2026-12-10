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
coordination-number family: original EEQBC (`cn_eeqbc`, `cn_eeqbc_en`),
EEQBC2025 (`cn_eeqbc2025`, `cn_eeqbc2025_en`), and g-xTB EEQBC
(`cn_eeqbc_gxtb`, `cn_eeqbc_gxtb_en`).
"""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import pytest
import torch

from tad_mctc.data import en, radii
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    cn_eeqbc,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
    defaults,
    en_difference,
    erf_count,
)
from tad_mctc.neighbor.images import PeriodicShifts, build_periodic_shifts
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.typing import DD, TableFunction

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from ._variants import PRESETS, vanishes_for_homonuclear_pairs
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
    en_table: TableFunction


_EEQBC_SPECS: tuple[_EEQBCSpec, ...] = (
    _EEQBCSpec(
        name="eeqbc",
        unweighted=cn_eeqbc,
        weighted=cn_eeqbc_en,
        cutoff=defaults.CUTOFF_EEQBC,
        kcn=defaults.KCN_EEQBC,
        norm_exp=defaults.NORM_EXP_EEQBC,
        rcov=radii.EEQBC_COV_RADII,
        en_table=en.PAULING,
    ),
    _EEQBCSpec(
        name="eeqbc2025",
        unweighted=cn_eeqbc2025,
        weighted=cn_eeqbc2025_en,
        cutoff=defaults.CUTOFF_EEQBC2025,
        kcn=defaults.KCN_EEQBC2025,
        norm_exp=defaults.NORM_EXP_EEQBC2025,
        rcov=radii.EEQBC2025_COV_RADII,
        en_table=en.EEQBC2025_EN,
    ),
    _EEQBCSpec(
        name="eeqbc_gxtb",
        unweighted=cn_eeqbc_gxtb,
        weighted=cn_eeqbc_gxtb_en,
        cutoff=defaults.CUTOFF_EEQBC_GXTB,
        kcn=defaults.KCN_EEQBC_GXTB,
        norm_exp=defaults.NORM_EXP_EEQBC_GXTB,
        rcov=radii.EEQBC_GXTB_COV_RADII,
        en_table=en.EEQBC2025_EN,
    ),
)

_EN_WEIGHTED_PRESETS: dict[str, CNModel] = {
    name: model
    for name, model in PRESETS.items()
    if vanishes_for_homonuclear_pairs(model)
}


class _ZeroSumFixtures(NamedTuple):
    """Shared structures and prebuilt pair data keyed by unique cutoff."""

    molecules: tuple[tuple[Structure, dict[float, NeighborList]], ...]
    batch: tuple[Structure, dict[float, NeighborList]]
    cells: tuple[
        tuple[
            Structure, dict[float, PeriodicShifts], dict[float, NeighborList]
        ],
        ...,
    ]
    homonuclear: Structure


@pytest.fixture(scope="module")
def zero_sum_fixtures() -> _ZeroSumFixtures:
    """Build structures, neighbor lists, and periodic shifts once per unique
    cutoff shared across the EN-weighted presets."""
    cutoffs = sorted({model.cutoff for model in _EN_WEIGHTED_PRESETS.values()})

    molecules = []
    for source in (("mb16_43", "01"), ("other", "AmF3")):
        mol = load_structure(*source, DD_DOUBLE)
        nbls = {c: build_neighborlist(mol, c) for c in cutoffs}
        molecules.append((mol, nbls))

    batch = load_batch(MOLECULE_PAIR, DD_DOUBLE)
    batch_nbls = {c: build_neighborlist(batch, c) for c in cutoffs}

    cells = []
    for source in (("other", "nacl"), ("other", "periodic_triclinic")):
        cell = load_structure(*source, DD_DOUBLE)
        assert cell.lattice is not None and cell.periodic is not None
        shifts = {
            c: build_periodic_shifts(cell.lattice, cell.periodic, cutoff=c)
            for c in cutoffs
        }
        nbls = {c: build_neighborlist(cell, c) for c in cutoffs}
        cells.append((cell, shifts, nbls))

    homonuclear = load_structure("other", "Li2", DD_DOUBLE)
    return _ZeroSumFixtures(
        molecules=tuple(molecules),
        batch=(batch, batch_nbls),
        cells=tuple(cells),
        homonuclear=homonuclear,
    )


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
            model.count(r, r0), expected_count, atol=1e-15, rtol=0
        )

    assert spec.unweighted.pair_weight is None
    assert spec.weighted.pair_weight is en_difference
    assert spec.weighted.en is spec.en_table
    assert spec.weighted.count is spec.unweighted.count


def test_eeqbc_default_constants_exact() -> None:
    """Model-specific EEQBC default constants carry exact upstream values."""
    assert defaults.CUTOFF_EEQBC == 25.0
    assert defaults.KCN_EEQBC == 2.0
    assert defaults.NORM_EXP_EEQBC == 0.75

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
    en_t = spec.en_table(**DD_DOUBLE)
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
    preset_name: str, zero_sum_fixtures: _ZeroSumFixtures
) -> None:
    """Antisymmetric EN-weighted CN sums to zero over symmetric pair
    enumeration (molecular, padded batch, and periodic; dense and sparse)
    and is identically zero on homonuclear systems."""
    model = _EN_WEIGHTED_PRESETS[preset_name]
    zero = torch.tensor(0.0, **DD_DOUBLE)

    for mol, nbls in zero_sum_fixtures.molecules:
        for cn in (model(mol), model(mol, pairs=nbls[model.cutoff])):
            assert cn.abs().max() > 1e-2
            torch.testing.assert_close(cn.sum(), zero, atol=1e-13, rtol=0)

    batch, batch_nbls = zero_sum_fixtures.batch
    for cn_batch in (
        model(batch),
        model(batch, pairs=batch_nbls[model.cutoff]),
    ):
        torch.testing.assert_close(
            cn_batch.sum(dim=-1),
            torch.zeros(cn_batch.shape[0], **DD_DOUBLE),
            atol=1e-13,
            rtol=0,
        )
        assert bool((cn_batch[batch.numbers == 0] == 0.0).all())

    for cell, shifts, nbls in zero_sum_fixtures.cells:
        for cn_cell in (
            model(cell),
            model(cell, pairs=shifts[model.cutoff]),
            model(cell, pairs=nbls[model.cutoff]),
        ):
            assert cn_cell.abs().max() > 1e-2
            torch.testing.assert_close(cn_cell.sum(), zero, atol=1e-13, rtol=0)

    cn_homo = model(zero_sum_fixtures.homonuclear)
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
def test_three_eeqbc_parametrizations_are_distinct(source: Source) -> None:
    """Original EEQBC, EEQBC2025, and g-xTB EEQBC produce clearly distinct
    values for both unweighted and EN-weighted presets."""
    structure = load_structure(*source, DD_DOUBLE)

    unweighted = [spec.unweighted(structure) for spec in _EEQBC_SPECS]
    weighted = [spec.weighted(structure) for spec in _EEQBC_SPECS]

    for group in (unweighted, weighted):
        for first, second in combinations(group, 2):
            assert (first - second).abs().max() > 1e-2


def test_heavy_elements_fr_to_lr_boundary_and_parity() -> None:
    """All six EEQBC presets handle every heavy element from Fr (Z=87) to
    Lr (Z=103) consistently across dense and sparse paths, with zero-sum
    EN-weighted totals."""
    structure = load_structure("f_block", "Fr_to_Lr", DD_DOUBLE)
    assert structure.numbers.tolist() == list(range(87, 104))

    nbls = {
        cutoff: build_neighborlist(structure, cutoff)
        for cutoff in {spec.cutoff for spec in _EEQBC_SPECS}
    }

    for spec in _EEQBC_SPECS:
        nbl = nbls[spec.cutoff]
        for model in (spec.unweighted, spec.weighted):
            dense = model(structure)
            sparse = model(structure, pairs=nbl)

            assert dense.shape == (17,)
            assert bool(torch.isfinite(dense).all())
            torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=0)

        weighted_cn = spec.weighted(structure)
        assert weighted_cn.abs().max() > 1e-2
        torch.testing.assert_close(
            weighted_cn.sum(),
            torch.tensor(0.0, **DD_DOUBLE),
            atol=1e-13,
            rtol=0,
        )

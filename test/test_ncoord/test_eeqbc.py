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

from functools import partial

import pytest
import torch

from tad_mctc.data import en, radii
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    cn_eeq_en,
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
from tad_mctc.typing import DD, TableFunction

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from ._paths import bind_dense, bind_precomputed, bind_sparse
from .samples import MOLECULE_PAIR, refs

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}

_EEQBC_SPECS: list[
    tuple[
        str,
        CNModel,
        CNModel,
        float,
        float,
        float,
        TableFunction,
        TableFunction,
    ]
] = [
    (
        "eeqbc",
        cn_eeqbc,
        cn_eeqbc_en,
        defaults.CUTOFF_EEQBC,
        defaults.KCN_EEQBC,
        defaults.NORM_EXP_EEQBC,
        radii.EEQBC_COV_RADII,
        en.PAULING,
    ),
    (
        "eeqbc2025",
        cn_eeqbc2025,
        cn_eeqbc2025_en,
        defaults.CUTOFF_EEQBC2025,
        defaults.KCN_EEQBC2025,
        defaults.NORM_EXP_EEQBC2025,
        radii.EEQBC2025_COV_RADII,
        en.EEQBC2025_EN,
    ),
    (
        "eeqbc_gxtb",
        cn_eeqbc_gxtb,
        cn_eeqbc_gxtb_en,
        defaults.CUTOFF_EEQBC_GXTB,
        defaults.KCN_EEQBC_GXTB,
        defaults.NORM_EXP_EEQBC_GXTB,
        radii.EEQBC_GXTB_COV_RADII,
        en.EEQBC2025_EN,
    ),
]


@pytest.mark.parametrize(
    ("unweighted", "weighted", "cutoff", "kcn", "norm_exp", "rcov", "en_table"),
    [spec[1:] for spec in _EEQBC_SPECS],
    ids=[spec[0] for spec in _EEQBC_SPECS],
)
def test_eeqbc_preset_parameters_and_no_cn_cap(
    unweighted: CNModel,
    weighted: CNModel,
    cutoff: float,
    kcn: float,
    norm_exp: float,
    rcov: TableFunction,
    en_table: TableFunction,
) -> None:
    """Each EEQBC parametrization carries its own cutoff, kcn, norm_exp,
    rcov, EN table, pair weight, and no unintended CN cap."""
    for model in (unweighted, weighted):
        assert model.cutoff == cutoff
        assert model.rcov is rcov
        assert model.cn_max is None
        assert isinstance(model.count, partial)
        assert model.count.func is erf_count
        assert model.count.keywords == {"kcn": kcn, "norm_exp": norm_exp}

    assert unweighted.pair_weight is None
    assert weighted.pair_weight is en_difference
    assert weighted.en is en_table
    assert weighted.count is unweighted.count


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


@pytest.mark.parametrize(
    ("unweighted", "weighted", "kcn", "norm_exp", "rcov", "en_table"),
    [(s[1], s[2], s[4], s[5], s[6], s[7]) for s in _EEQBC_SPECS],
    ids=[s[0] for s in _EEQBC_SPECS],
)
def test_weighted_preset_matches_unweighted_on_heteronuclear_dimer(
    unweighted: CNModel,
    weighted: CNModel,
    kcn: float,
    norm_exp: float,
    rcov: TableFunction,
    en_table: TableFunction,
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

    cn_plain = unweighted(dimer)
    cn_en = weighted(dimer)

    rcov_t = rcov(**DD_DOUBLE)
    en_t = en_table(**DD_DOUBLE)
    r = torch.tensor(distance, **DD_DOUBLE)
    r0 = rcov_t[95] + rcov_t[9]
    direct_count = erf_count(r, r0, kcn=kcn, norm_exp=norm_exp)

    torch.testing.assert_close(
        cn_plain, torch.stack([direct_count, direct_count]), atol=1e-15, rtol=0
    )

    delta_en = en_t[9] - en_t[95]
    expected_en = torch.stack([delta_en * cn_plain[0], -delta_en * cn_plain[1]])
    torch.testing.assert_close(cn_en, expected_en, atol=1e-15, rtol=0)
    torch.testing.assert_close(
        cn_en.sum(), torch.tensor(0.0, **DD_DOUBLE), atol=1e-15, rtol=0
    )


@pytest.mark.parametrize(
    "model",
    [cn_eeq_en, cn_eeqbc_en, cn_eeqbc2025_en, cn_eeqbc_gxtb_en],
    ids=["cn_eeq_en", "cn_eeqbc_en", "cn_eeqbc2025_en", "cn_eeqbc_gxtb_en"],
)
def test_en_weighted_total_cn_vanishes_and_homonuclear_is_zero(
    model: CNModel,
) -> None:
    """Antisymmetric EN-weighted CN sums to zero over symmetric pair
    enumeration (molecular, padded batch, and periodic; dense and sparse)
    and is identically zero on homonuclear systems."""
    zero = torch.tensor(0.0, **DD_DOUBLE)

    for source in (("mb16_43", "01"), ("other", "AmF3")):
        mol = load_structure(*source, DD_DOUBLE)
        for bind in (bind_dense, bind_sparse):
            cn = bind(model, mol)(mol)
            assert cn.abs().max() > 1e-2
            torch.testing.assert_close(cn.sum(), zero, atol=1e-13, rtol=0)

    batch = load_batch(MOLECULE_PAIR, DD_DOUBLE)
    for bind in (bind_dense, bind_sparse):
        cn_batch = bind(model, batch)(batch)
        torch.testing.assert_close(
            cn_batch.sum(dim=-1),
            torch.zeros(cn_batch.shape[0], **DD_DOUBLE),
            atol=1e-13,
            rtol=0,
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


def test_original_eeqbc_numerical_behavior_preserved() -> None:
    """`cn_eeqbc` and `cn_eeqbc_en` preserve original EEQBC numerics
    (`kcn=2.0`, `norm_exp=0.75`, `EEQBC_COV_RADII`, plain `PAULING` EN)."""
    explicit_plain = CNModel(
        count=partial(erf_count, kcn=2.0, norm_exp=0.75),
        cutoff=25.0,
        rcov=radii.EEQBC_COV_RADII,
    )
    explicit_en = explicit_plain.replace(
        en=en.PAULING,
        pair_weight=en_difference,
    )

    for source in (("mb16_43", "SiH4"), ("other", "AmF3")):
        structure = load_structure(*source, DD_DOUBLE)

        got_plain = cn_eeqbc(structure)
        got_en = cn_eeqbc_en(structure)

        torch.testing.assert_close(
            got_plain, explicit_plain(structure), atol=1e-15, rtol=0
        )
        torch.testing.assert_close(
            got_en, explicit_en(structure), atol=1e-15, rtol=0
        )
        torch.testing.assert_close(
            got_plain,
            refs[source]["cn_eeqbc"].to(**DD_DOUBLE),
            atol=1e-12,
            rtol=0,
        )
        torch.testing.assert_close(
            got_en,
            refs[source]["cn_eeqbc_en"].to(**DD_DOUBLE),
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize(
    "source",
    [("mb16_43", "01"), ("other", "AmF3"), ("other", "nacl")],
    ids=["01", "AmF3", "nacl"],
)
def test_three_eeqbc_parametrizations_are_distinct(
    source: tuple[str, str],
) -> None:
    """Original EEQBC, EEQBC2025, and g-xTB EEQBC produce clearly distinct
    values for both unweighted and EN-weighted presets."""
    structure = load_structure(*source, DD_DOUBLE)

    unweighted = [
        cn_eeqbc(structure),
        cn_eeqbc2025(structure),
        cn_eeqbc_gxtb(structure),
    ]
    weighted = [
        cn_eeqbc_en(structure),
        cn_eeqbc2025_en(structure),
        cn_eeqbc_gxtb_en(structure),
    ]

    for group in (unweighted, weighted):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                assert (group[i] - group[j]).abs().max() > 1e-2


def test_heavy_elements_fr_to_lr_boundary_and_parity() -> None:
    """All six EEQBC presets handle every heavy element from Fr (Z=87) to
    Lr (Z=103) consistently across dense and sparse paths, with distinct
    parametrizations and zero-sum EN-weighted totals."""
    structure = load_structure("f_block", "Fr_to_Lr", DD_DOUBLE)
    assert structure.numbers.tolist() == list(range(87, 104))

    unweighted_vals: list[torch.Tensor] = []
    weighted_vals: list[torch.Tensor] = []

    for _, plain, en_model, *_ in _EEQBC_SPECS:
        for model, bucket in (
            (plain, unweighted_vals),
            (en_model, weighted_vals),
        ):
            dense = model(structure)
            sparse = bind_sparse(model, structure)(structure)

            assert dense.shape == (17,)
            assert bool(torch.isfinite(dense).all())
            torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=0)
            bucket.append(dense)

        assert weighted_vals[-1].abs().max() > 1e-2
        torch.testing.assert_close(
            weighted_vals[-1].sum(),
            torch.tensor(0.0, **DD_DOUBLE),
            atol=1e-13,
            rtol=0,
        )

    for group in (unweighted_vals, weighted_vals):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                assert (group[i] - group[j]).abs().max() > 1e-2

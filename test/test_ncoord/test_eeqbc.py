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
Behavioral invariant tests for EN-weighted coordination numbers and the
heavy-element boundary (Fr--Lr, Z=87--103) of the EEQBC parametrizations.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.ncoord import (
    CNModel,
    cn_eeq_en,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
    en_difference,
)
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.typing import DD

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from ._paths import bind_dense, bind_precomputed, bind_sparse
from .samples import MOLECULE_PAIR

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}

_EN_WEIGHTED_PRESETS: dict[str, CNModel] = {
    "cn_eeq_en": cn_eeq_en,
    "cn_eeqbc2025_en": cn_eeqbc2025_en,
    "cn_eeqbc_gxtb_en": cn_eeqbc_gxtb_en,
}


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
    ("unweighted", "weighted"),
    [
        pytest.param(cn_eeqbc2025, cn_eeqbc2025_en, id="eeqbc2025"),
        pytest.param(cn_eeqbc_gxtb, cn_eeqbc_gxtb_en, id="eeqbc_gxtb"),
    ],
)
def test_heavy_elements_fr_to_lr_boundary_and_parity(
    unweighted: CNModel, weighted: CNModel
) -> None:
    """EEQBC presets handle every heavy element from Fr (Z=87) to Lr (Z=103)
    consistently across dense and sparse paths, with zero-sum EN totals."""
    structure = load_structure("f_block", "Fr_to_Lr", DD_DOUBLE)
    assert structure.numbers.tolist() == list(range(87, 104))
    zero = torch.tensor(0.0, **DD_DOUBLE)

    nbl = build_neighborlist(structure, unweighted.cutoff)
    cn_plain = unweighted(structure)
    cn_en = weighted(structure)

    for dense, sparse in (
        (cn_plain, unweighted(structure, pairs=nbl)),
        (cn_en, weighted(structure, pairs=nbl)),
    ):
        assert dense.shape == (17,)
        assert bool(torch.isfinite(dense).all())
        torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=0)

    assert cn_en.abs().max() > 1e-2
    torch.testing.assert_close(cn_en.sum(), zero, atol=1e-13, rtol=0)

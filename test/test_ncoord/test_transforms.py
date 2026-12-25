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
`vmap`, `jacrev`, and `jacfwd` of structural coordination-number presets over
positions and lattices through every traceable evaluation path (`dense` for
molecules; `precomputed` and `sparse` for cells). `torch.compile` lives in
`test_compile.py`.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.autograd import jacrev_matches_finite_diff, vmap_matches_loop
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import CNModel
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import jacfwd, jacrev, load_batch, load_structure
from ._paths import Bind, bind_dense, bind_precomputed, bind_sparse
from ._variants import PRESETS
from .samples import CELL_PAIR, MOLECULE_PAIR, bulk_and_slab

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}

# Structural representatives covering every counting function, pair-weight
# symmetry (none / symmetric / antisymmetric), and CN cap.
REP_PRESETS = ["cn_d3", "cn_d4", "cn_eeq", "cn_eeq_en", "cn_gfn2"]


def _vanishes_for_homonuclear_pairs(model: CNModel) -> bool:
    if model.pair_weight is None:
        return False
    probe = torch.tensor([1.0, 2.5, 3.98], dtype=torch.double)
    return bool(torch.all(model.pair_weight(probe, probe) == 0.0))


ONE_ATOM_PRESETS = [
    name
    for name, model in PRESETS.items()
    if not _vanishes_for_homonuclear_pairs(model)
]
ONE_ATOM_REP_PRESETS = [
    name for name in REP_PRESETS if name in ONE_ATOM_PRESETS
]


def _load_target(kind: str) -> Structure:
    if kind == "SiH4":
        return load_structure("mb16_43", "SiH4", DD_DOUBLE)
    if kind == "01":
        return load_structure("mb16_43", "01", DD_DOUBLE)
    if kind == "triclinic":
        return load_structure("other", "periodic_triclinic", DD_DOUBLE)
    if kind == "one_atom":
        return load_structure("other", "periodic_one_atom", DD_DOUBLE)
    if kind == "mol_batch":
        return load_batch(MOLECULE_PAIR, DD_DOUBLE)
    if kind == "cell_batch":
        return load_batch(CELL_PAIR, DD_DOUBLE)
    if kind == "bulk_and_slab":
        return bulk_and_slab(DD_DOUBLE)
    raise ValueError(kind)


POS_CASES = [
    pytest.param(bind_dense, "SiH4", id="dense-SiH4"),
    pytest.param(bind_dense, "mol_batch", id="dense-mol_batch"),
    pytest.param(bind_precomputed, "triclinic", id="precomputed-triclinic"),
    pytest.param(bind_precomputed, "cell_batch", id="precomputed-cell_batch"),
    pytest.param(
        bind_precomputed, "bulk_and_slab", id="precomputed-bulk_and_slab"
    ),
    pytest.param(bind_sparse, "01", id="sparse-01"),
    pytest.param(bind_sparse, "mol_batch", id="sparse-mol_batch"),
    pytest.param(bind_sparse, "triclinic", id="sparse-triclinic"),
    pytest.param(bind_sparse, "cell_batch", id="sparse-cell_batch"),
    pytest.param(bind_sparse, "bulk_and_slab", id="sparse-bulk_and_slab"),
]

CELL_CASES = [
    pytest.param(bind_precomputed, "triclinic", id="precomputed-triclinic"),
    pytest.param(bind_precomputed, "cell_batch", id="precomputed-cell_batch"),
    pytest.param(
        bind_precomputed, "bulk_and_slab", id="precomputed-bulk_and_slab"
    ),
    pytest.param(bind_sparse, "triclinic", id="sparse-triclinic"),
    pytest.param(bind_sparse, "cell_batch", id="sparse-cell_batch"),
    pytest.param(bind_sparse, "bulk_and_slab", id="sparse-bulk_and_slab"),
]

ONE_ATOM_CASES = [
    pytest.param(bind_precomputed, "one_atom", id="precomputed-one_atom"),
    pytest.param(bind_sparse, "one_atom", id="sparse-one_atom"),
]


def test_one_atom_cell_exclusion_matches_zero_cn() -> None:
    """Presets excluded from one-atom cell checks evaluate to exact zero."""
    cell = _load_target("one_atom")
    included = set(ONE_ATOM_PRESETS)
    for name, model in PRESETS.items():
        cn = model(cell)
        assert bool(torch.all(cn != 0.0 if name in included else cn == 0.0))


def _check_vmap_positions(model: CNModel, bind: Bind, kind: str) -> None:
    structure = _load_target(kind)
    cn = bind(model, structure)

    def f(positions: Tensor) -> Tensor:
        return cn(structure.replace(positions=positions))

    batch = torch.stack(
        [
            structure.positions,
            structure.positions + 0.01,
            structure.positions - 0.01,
        ]
    )
    assert vmap_matches_loop(f, batch)


def _check_vmap_and_jacrev_lattice(
    model: CNModel, bind: Bind, kind: str
) -> None:
    structure = _load_target(kind)
    assert structure.lattice is not None
    cn = bind(model, structure)

    def f(lattice: Tensor) -> Tensor:
        return cn(structure.replace(lattice=lattice))

    batch = torch.stack(
        [structure.lattice * scale for scale in (1.0, 1.01, 1.02)]
    )
    assert vmap_matches_loop(f, batch)
    assert jacrev_matches_finite_diff(f, 1.013 * structure.lattice)


@pytest.mark.parametrize("variant_name", REP_PRESETS)
@pytest.mark.parametrize("bind,kind", POS_CASES)
def test_vmap_over_positions(variant_name: str, bind: Bind, kind: str) -> None:
    _check_vmap_positions(PRESETS[variant_name], bind, kind)


@pytest.mark.parametrize("variant_name", REP_PRESETS)
@pytest.mark.parametrize("bind,kind", CELL_CASES)
def test_vmap_and_jacrev_over_lattices(
    variant_name: str, bind: Bind, kind: str
) -> None:
    _check_vmap_and_jacrev_lattice(PRESETS[variant_name], bind, kind)


@pytest.mark.parametrize("variant_name", ONE_ATOM_REP_PRESETS)
@pytest.mark.parametrize("bind,kind", ONE_ATOM_CASES)
def test_one_atom_cell_vmap_and_jacrev(
    variant_name: str, bind: Bind, kind: str
) -> None:
    model = PRESETS[variant_name]
    _check_vmap_positions(model, bind, kind)
    _check_vmap_and_jacrev_lattice(model, bind, kind)


@pytest.mark.parametrize("variant_name", REP_PRESETS)
@pytest.mark.parametrize(
    "bind,kind",
    [
        pytest.param(bind_dense, "SiH4", id="dense-SiH4"),
        pytest.param(bind_sparse, "SiH4", id="sparse-SiH4"),
        pytest.param(bind_precomputed, "triclinic", id="precomputed-triclinic"),
        pytest.param(bind_sparse, "triclinic", id="sparse-triclinic"),
    ],
)
def test_jacfwd_matches_jacrev(
    variant_name: str, bind: Bind, kind: str
) -> None:
    """`jacfwd` matches `jacrev` w.r.t. positions (and lattice for cells)."""
    structure = _load_target(kind)
    cn = bind(PRESETS[variant_name], structure)

    def f_pos(positions: Tensor) -> Tensor:
        return cn(structure.replace(positions=positions))

    torch.testing.assert_close(
        jacfwd(f_pos)(structure.positions),
        jacrev(f_pos)(structure.positions),
        atol=1e-12,
        rtol=0,
    )

    if structure.lattice is not None:

        def f_lat(lattice: Tensor) -> Tensor:
            return cn(structure.replace(lattice=lattice))

        lat = 1.013 * structure.lattice
        torch.testing.assert_close(
            jacfwd(f_lat)(lat), jacrev(f_lat)(lat), atol=1e-12, rtol=0
        )

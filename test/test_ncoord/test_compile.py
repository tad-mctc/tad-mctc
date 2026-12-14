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
`torch.compile(fullgraph=True)` of the coordination number, in positions
and, for a periodic structure, in the lattice: no data-dependent shape or
control flow may reach the evaluation, since the periodic shifts or the
neighbour list are built ahead of the call (see `_paths.py`).

Compiling costs ~2 s per case, so preset coverage stays selective: `cn_d3`
on every traceable path, `cn_eeq` for the `cn_max` cap, and targeted sparse
pair-table, `Node`-callable, and custom `pair_weight` checks. `vmap` and
`jacrev` are in `test_transforms.py`.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.data import en as eneg
from tad_mctc.data import radii
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    D4ENWeight,
    ErfCount,
    cn_d3,
    cn_d4,
    cn_eeq,
    cn_eeqbc2025_en,
    defaults,
)
from tad_mctc.neighbor import build_neighborlist
from tad_mctc.tools.testing import requires_compile
from tad_mctc.tree import Node, child
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    assert_compiled_matches_eager,
    compile_fullgraph,
    load_structure,
)
from ._paths import (
    Bind,
    bind_dense,
    bind_precomputed,
    bind_sparse,
)
from .samples import bulk_and_slab

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}


def _assert_compiles_like_eager(
    model: CNModel, bind: Bind, structure: Structure
) -> None:
    cn = bind(model, structure)

    # A fresh `Structure`, not `structure.replace`: Dynamo in older
    # PyTorch cannot trace `dataclasses.replace`.
    def f(positions: Tensor, lattice: Tensor | None = None) -> Tensor:
        return cn(
            Structure(
                numbers=structure.numbers,
                positions=positions,
                lattice=lattice,
                periodic=structure.periodic,
            )
        )

    args: tuple[Tensor, ...] = (structure.positions,)
    if structure.lattice is not None:
        args = (structure.positions, structure.lattice)

    torch._dynamo.reset()  # pylint: disable=protected-access
    compiled_value = compile_fullgraph(f)(*args)

    assert torch.allclose(compiled_value, f(*args), atol=1e-12, rtol=0)


# Every path that can be traced on each sample. The dense path builds the
# periodic shifts of a cell inside the call, so it takes only molecules.
@requires_compile
@pytest.mark.parametrize(
    "bind,source",
    [
        pytest.param(bind_dense, ("mb16_43", "SiH4"), id="dense-SiH4"),
        pytest.param(
            bind_precomputed,
            ("other", "periodic_triclinic"),
            id="precomputed-periodic_triclinic",
        ),
        pytest.param(bind_sparse, ("mb16_43", "SiH4"), id="sparse-SiH4"),
        pytest.param(
            bind_sparse,
            ("other", "periodic_triclinic"),
            id="sparse-periodic_triclinic",
        ),
    ],
)
def test_compiles_fullgraph(bind: Bind, source: tuple[str, str]) -> None:
    structure = load_structure(*source, DD_DOUBLE)
    _assert_compiles_like_eager(cn_d3, bind, structure)


# The paths that accept a batch of cells and can be traced.
@requires_compile
@pytest.mark.parametrize(
    "bind",
    [bind_precomputed, bind_sparse],
    ids=["precomputed", "sparse"],
)
def test_compiles_fullgraph_bulk_and_slab(bind: Bind) -> None:
    _assert_compiles_like_eager(cn_d3, bind, bulk_and_slab(DD_DOUBLE))


@requires_compile
def test_compiles_fullgraph_with_cn_max() -> None:
    """The capped `cn_eeq` preset: `cn_max` is a plain float here, so the
    cap must trace without a data-dependent branch."""
    structure = load_structure("mb16_43", "SiH4", DD_DOUBLE)
    _assert_compiles_like_eager(cn_eeq, bind_dense, structure)


def _sample_molecule(dd: DD) -> Structure:
    """Small multi-element molecule (H, C, N, O) with padding-free indices."""
    numbers = torch.tensor([6, 7, 8, 1, 1, 6], device=dd["device"])
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.4, 0.3, 0.1],
            [-1.8, 1.5, -0.4],
            [0.5, -1.9, 0.8],
            [2.9, 1.8, -0.7],
            [-0.9, -1.2, 2.2],
        ],
        **dd,
    )
    return Structure(numbers=numbers, positions=positions)


class _InverseENSumWeight(Node):
    """Custom pair weight singular at ``en_i + en_j == 0`` (e.g. ``Z = 0``)."""

    scale: Tensor | float = child(default=1.0)

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        return self.scale / (en_i + en_j)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_sparse_pair_table_compile_fullgraph() -> None:
    """
    Sparse pair table compiles under ``fullgraph=True`` in ``recompute`` mode,
    matching eager values and ``rcov`` derivatives.
    """
    mol = _sample_molecule(DD_DOUBLE)
    nbl = build_neighborlist(
        mol, cutoff=cn_eeqbc2025_en.cutoff, tile=4, capacity=64
    )
    rcov_base = radii.COV_D3(**DD_DOUBLE)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(positions: Tensor, rcov: Tensor) -> Tensor:
        out = cn_eeqbc2025_en.replace(rcov=rcov)(
            mol.replace(positions=positions),
            pairs=nbl,
            mode="recompute",
        )
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        (mol.positions, rcov_base),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=False,
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_cnmodel_node_callables_compile_fullgraph() -> None:
    """
    A weighted sparse `CNModel` with tensor `rcov`, `ErfCount`, and
    `D4ENWeight` leaves compiles under ``fullgraph=True`` and matches eager
    values and `jacrev` gradients.
    """
    mol = _sample_molecule(DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=cn_d4.cutoff, tile=4, capacity=64)
    rcov_base = radii.COV_D3(**DD_DOUBLE)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(
        positions: Tensor,
        rcov: Tensor,
        kcn: Tensor,
        norm_exp: Tensor,
        k4: Tensor,
    ) -> Tensor:
        model = cn_d4.replace(
            count=ErfCount(kcn=kcn, norm_exp=norm_exp),
            rcov=rcov,
            pair_weight=D4ENWeight(k4=k4),
        )
        out = model(mol.replace(positions=positions), pairs=nbl)
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        (
            mol.positions,
            rcov_base,
            torch.tensor(2.0, **DD_DOUBLE),
            torch.tensor(0.75, **DD_DOUBLE),
            torch.tensor(defaults.D4_K4, **DD_DOUBLE),
        ),
        tol=1e-12,
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_sparse_custom_pair_weight_compile_fullgraph() -> None:
    """Custom singular-at-zero `pair_weight` compiles under ``fullgraph=True``
    with matching `jacrev` gradients."""
    mol = _sample_molecule(DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)
    en_base = eneg.PAULING(**DD_DOUBLE)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(positions: Tensor, en: Tensor, scale: Tensor) -> Tensor:
        model = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en,
            pair_weight=_InverseENSumWeight(scale=scale),
        )
        out = model(mol.replace(positions=positions), pairs=nbl)
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        (mol.positions, en_base, torch.tensor(1.0, **DD_DOUBLE)),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=True,
    )

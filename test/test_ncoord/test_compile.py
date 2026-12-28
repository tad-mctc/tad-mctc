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

from tad_mctc.autograd import native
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
    cn_eeq_en,
    cn_gfn2,
    defaults,
)
from tad_mctc.neighbor import build_neighborlist
from tad_mctc.tools.testing import requires_compile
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
from .samples import InverseENSumWeight, bulk_and_slab

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}


def _assert_compiles_like_eager(
    model: CNModel, bind: Bind, structure: Structure
) -> None:
    cn = bind(model, structure)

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

    compiled_value = compile_fullgraph(f, backend="aot_eager")(*args)
    torch.testing.assert_close(compiled_value, f(*args), atol=1e-12, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "bind,source",
    [
        pytest.param(bind_dense, ("mb16_43", "SiH4"), id="dense-SiH4"),
        pytest.param(
            bind_precomputed, ("other", "periodic_triclinic"), id="pre-tri"
        ),
        pytest.param(bind_sparse, ("mb16_43", "SiH4"), id="sparse-SiH4"),
        pytest.param(
            bind_sparse, ("other", "periodic_triclinic"), id="sparse-tri"
        ),
        pytest.param(bind_precomputed, None, id="pre-bulk_slab"),
        pytest.param(bind_sparse, None, id="sparse-bulk_slab"),
    ],
)
def test_compiles_fullgraph(bind: Bind, source: tuple[str, str] | None) -> None:
    structure = (
        bulk_and_slab(DD_DOUBLE)
        if source is None
        else load_structure(*source, DD_DOUBLE)
    )
    _assert_compiles_like_eager(cn_d3, bind, structure)


def _always_true() -> bool:
    return True


def test_dense_refuses_native_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a neighbour list, native code before PyTorch 2.14 is refused, too."""
    structure = load_structure("mb16_43", "SiH4", DD_DOUBLE)
    monkeypatch.setattr(native, "_NATIVE_CODE_BUGS", True)
    monkeypatch.setattr(native, "compiles_natively", _always_true)
    with pytest.raises(RuntimeError, match="results for coordination numbers"):
        cn_d3(structure)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("tensor_cap", [False, True], ids=["float", "tensor"])
def test_compiles_fullgraph_with_cn_max(tensor_cap: bool) -> None:
    """`cn_eeq` compiles fullgraph for both float and 0-d Tensor `cn_max`."""
    mol = load_structure("mb16_43", "SiH4", DD_DOUBLE)
    if not tensor_cap:
        _assert_compiles_like_eager(cn_eeq, bind_dense, mol)
        return

    w = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(positions: Tensor, cn_max: Tensor) -> Tensor:
        out = cn_eeq.replace(cn_max=cn_max)(
            Structure(numbers=mol.numbers, positions=positions)
        )
        return (out * w).sum()

    assert_compiled_matches_eager(
        fn,
        mol.positions,
        torch.tensor(defaults.CUTOFF_EEQ_MAX, **DD_DOUBLE),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=True,
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "model", [cn_d3, cn_eeq_en, cn_gfn2], ids=["d3", "eeq_en", "gfn2"]
)
def test_sparse_presets_compile_fullgraph_with_jacrev(model: CNModel) -> None:
    """Sparse presets (`ExpCount`, antisymmetric LUT, `GFN2Count`) compile
    fullgraph with matching `jacrev` gradients."""
    mol = load_structure("other", "C2H4F+", DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=model.cutoff, tile=4, capacity=64)
    w = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(positions: Tensor) -> Tensor:
        out = model(
            Structure(numbers=mol.numbers, positions=positions), pairs=nbl
        )
        return (out * w).sum()

    assert_compiled_matches_eager(
        fn, mol.positions, backend="aot_eager", tol=1e-12, check_jacrev=True
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_cnmodel_node_callables_compile_fullgraph() -> None:
    """Weighted sparse `CNModel` with tensor `rcov`, `ErfCount`, and
    `D4ENWeight` leaves compiles fullgraph with matching `jacrev`."""
    mol = load_structure("other", "C2H4F+", DD_DOUBLE)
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
        out = model(
            Structure(numbers=mol.numbers, positions=positions), pairs=nbl
        )
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        mol.positions,
        rcov_base,
        torch.tensor(2.0, **DD_DOUBLE),
        torch.tensor(0.75, **DD_DOUBLE),
        torch.tensor(defaults.D4_K4, **DD_DOUBLE),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=True,
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_sparse_custom_pair_weight_compile_fullgraph() -> None:
    """Custom singular-at-zero `pair_weight` compiles fullgraph with `jacrev`."""
    mol = load_structure("other", "C2H4F+", DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)
    en_base = eneg.PAULING(**DD_DOUBLE)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **DD_DOUBLE)

    def fn(positions: Tensor, en: Tensor, scale: Tensor) -> Tensor:
        model = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en,
            pair_weight=InverseENSumWeight(scale=scale),
        )
        out = model(
            Structure(numbers=mol.numbers, positions=positions), pairs=nbl
        )
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        mol.positions,
        en_base,
        torch.tensor(1.0, **DD_DOUBLE),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=True,
    )

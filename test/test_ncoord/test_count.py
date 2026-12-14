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
Unit tests for counting functions (:mod:`tad_mctc.ncoord.count`) and the
sparse ``(Z, Z)`` species-pair lookup table (:mod:`tad_mctc.ncoord.common`).
"""

from __future__ import annotations

import pytest
import torch
from torch.func import jacrev, vmap
from torch.utils import _pytree as pytree

from tad_mctc import storch
from tad_mctc.data import en as eneg
from tad_mctc.data import radii
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    D4ENWeight,
    ErfCount,
    ExpCount,
    GFN2Count,
    cn_d3,
    cn_d4,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_gfn2,
    defaults,
    en_difference,
)
from tad_mctc.ncoord.common import NeighborListMode
from tad_mctc.neighbor import build_neighborlist
from tad_mctc.tools.testing import requires_compile
from tad_mctc.tree import stack
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import assert_compiled_matches_eager

_KCN = 2.0


def _erf_count_pow_reference(
    r: Tensor, r0: Tensor, kcn: float, norm_exp: Tensor | float
) -> Tensor:
    """Reference `ErfCount` evaluating ``r0**norm_exp`` directly."""
    return 0.5 * (
        1.0 + torch.erf(-kcn * storch.safe_divide(r - r0, r0**norm_exp))
    )


def _sample_pairs(dd: DD) -> tuple[Tensor, Tensor]:
    """Representative pair distances and covalent radius sums."""
    r = torch.tensor([1.1, 2.3, 3.8, 5.5, 9.2], **dd)
    r0 = torch.tensor([1.2, 2.6, 3.5, 4.9, 7.1], **dd)
    return r, r0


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


def _erf_count_tensor_exp(r: Tensor, r0: Tensor, norm_exp: Tensor) -> Tensor:
    """`ErfCount` taking ``norm_exp`` as a tensor argument."""
    return ErfCount(kcn=_KCN, norm_exp=norm_exp)(r, r0)


@pytest.mark.parametrize(
    "dtype,atol",
    [
        pytest.param(torch.float32, 1e-6, id="float32"),
        pytest.param(torch.float64, 1e-14, id="float64"),
    ],
)
def test_erf_count_matches_pow_values(dtype: torch.dtype, atol: float) -> None:
    """`ErfCount` matches ``r0**norm_exp`` for scalar and tensor exponents."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    r, r0 = _sample_pairs(dd)

    for exp in (1.0, 0.75, 0.5):
        out = ErfCount(kcn=_KCN, norm_exp=exp)(r, r0)
        expected = _erf_count_pow_reference(r, r0, _KCN, exp)
        as_tensor = ErfCount(kcn=_KCN, norm_exp=torch.tensor(exp, **dd))(r, r0)
        torch.testing.assert_close(out, expected, atol=atol, rtol=0)
        torch.testing.assert_close(out, as_tensor, atol=atol, rtol=0)


@pytest.mark.parametrize("exp_value", [0.75, 1.0], ids=["0.75", "1.0"])
def test_erf_count_tensor_norm_exp_stays_differentiable(
    exp_value: float,
) -> None:
    """A tensor ``norm_exp`` always takes the differentiable ``pow`` branch."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    r, r0 = _sample_pairs(dd)

    exp = torch.tensor(exp_value, **dd, requires_grad=True)
    out = ErfCount(kcn=_KCN, norm_exp=exp)(r, r0)
    (d1,) = torch.autograd.grad(out.sum(), (exp,), create_graph=True)
    (d2,) = torch.autograd.grad(d1, (exp,))

    exp_ref = torch.tensor(exp_value, **dd, requires_grad=True)
    ref = _erf_count_pow_reference(r, r0, _KCN, exp_ref)
    (d1_ref,) = torch.autograd.grad(ref.sum(), (exp_ref,), create_graph=True)
    (d2_ref,) = torch.autograd.grad(d1_ref, (exp_ref,))

    torch.testing.assert_close(out, ref, atol=1e-14, rtol=0)
    torch.testing.assert_close(d1, d1_ref, atol=1e-13, rtol=0)
    torch.testing.assert_close(d2, d2_ref, atol=1e-13, rtol=0)
    assert d1.abs().item() > 0.0


def test_erf_count_tensor_norm_exp_vmap() -> None:
    """`ErfCount` with batched tensor ``norm_exp`` works under ``vmap``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    r_base, r0_base = _sample_pairs(dd)
    r_batch = torch.stack([r_base, r_base + 0.25, r_base + 0.5])
    r0_batch = torch.stack([r0_base, r0_base + 0.1, r0_base + 0.2])
    exp_batch = torch.tensor([0.75, 1.0, 0.5], **dd)

    got = vmap(_erf_count_tensor_exp)(r_batch, r0_batch, exp_batch)
    ref = _erf_count_pow_reference(
        r_batch, r0_batch, _KCN, exp_batch.unsqueeze(-1)
    )
    torch.testing.assert_close(got, ref, atol=1e-14, rtol=0)


def test_sparse_pair_table_parameter_derivatives_first_and_second_order() -> (
    None
):
    """
    Sparse pair table matches dense for 1st and 2nd derivatives w.r.t.
    positions, ``rcov``, ``en``, ``kcn``, and ``norm_exp``, keeping
    ``rcov[0] == 0`` finite.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)

    rcov_base = radii.COV_D3(**dd).clone()
    en_base = eneg.PAULING(**dd).clone()
    assert rcov_base[0].item() == 0.0
    assert en_base[0].item() == 0.0

    w1 = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    w2 = torch.linspace(1.2, 0.7, mol.numbers.numel(), **dd)

    def eval_with_grads(
        *, use_sparse: bool
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        pos = mol.positions.clone().requires_grad_(True)
        rcov = rcov_base.clone().requires_grad_(True)
        en = en_base.clone().requires_grad_(True)
        kcn = torch.tensor(2.0, **dd, requires_grad=True)
        norm_exp = torch.tensor(0.75, **dd, requires_grad=True)

        model = CNModel(
            count=ErfCount(kcn=kcn, norm_exp=norm_exp),
            cutoff=25.0,
            rcov=rcov,
            en=en,
            pair_weight=en_difference,
        )
        struct = mol.replace(positions=pos)
        cn = model(struct, pairs=nbl if use_sparse else None)

        params = (pos, rcov, en, kcn, norm_exp)
        d1 = torch.autograd.grad((cn * w1).sum(), params, create_graph=True)
        # Contract first-order position grad with w2 for second derivatives.
        d2 = torch.autograd.grad((d1[0] * w2[:, None]).sum(), params)
        return cn, d1, d2

    cn_s, d1_s, d2_s = eval_with_grads(use_sparse=True)
    cn_d, d1_d, d2_d = eval_with_grads(use_sparse=False)

    torch.testing.assert_close(cn_s, cn_d, atol=1e-14, rtol=0)
    for g_s, g_d in zip(d1_s, d1_d):
        assert torch.isfinite(g_s).all()
        torch.testing.assert_close(g_s, g_d, atol=1e-12, rtol=0)

    for h_s, h_d in zip(d2_s, d2_d):
        assert torch.isfinite(h_s).all()
        torch.testing.assert_close(h_s, h_d, atol=1e-11, rtol=0)

    # Dummy element 0 stays exactly zero in both 1st and 2nd derivatives.
    assert d1_s[1][0].item() == 0.0
    assert d1_s[2][0].item() == 0.0
    assert d2_s[1][0].item() == 0.0
    assert d2_s[2][0].item() == 0.0


@pytest.mark.parametrize(
    "rcov_len,en_len",
    [(40, 20), (20, 40)],
    ids=["rcov_longer", "en_longer"],
)
def test_sparse_pair_table_mismatched_table_lengths(
    rcov_len: int, en_len: int
) -> None:
    """Mismatched ``rcov`` and ``en`` table lengths use ``min`` cleanly."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4)

    model = cn_eeqbc2025_en.replace(
        rcov=radii.COV_D3(**dd)[:rcov_len],
        en=eneg.PAULING(**dd)[:en_len],
    )
    sparse = model(mol, pairs=nbl)
    dense = model(mol)
    torch.testing.assert_close(sparse, dense, atol=1e-14, rtol=0)


def test_sparse_pair_table_vmap_over_rcov_and_positions() -> None:
    """Sparse pair table supports ``vmap`` over ``rcov`` and ``positions``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)

    rcov_base = radii.COV_D3(**dd)
    rcov_batch = torch.stack([rcov_base, rcov_base * 1.05, rcov_base * 0.95])
    pos_batch = torch.stack(
        [mol.positions, mol.positions * 1.03, mol.positions * 0.97]
    )

    def eval_sparse(positions: Tensor, rcov: Tensor) -> Tensor:
        model = cn_eeqbc2025_en.replace(rcov=rcov)
        return model(mol.replace(positions=positions), pairs=nbl)

    got = vmap(eval_sparse)(pos_batch, rcov_batch)
    expected = torch.stack(
        [
            cn_eeqbc2025_en.replace(rcov=rc)(mol.replace(positions=p))
            for p, rc in zip(pos_batch, rcov_batch)
        ]
    )
    torch.testing.assert_close(got, expected, atol=1e-13, rtol=0)


def test_sparse_pair_table_custom_count_and_asymmetric_weight() -> None:
    """
    Custom counting functions and general (neither symmetric nor
    antisymmetric) pair weights match dense values and gradients.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4)

    def custom_count(r: Tensor, r0: Tensor) -> Tensor:
        return torch.exp(-r / r0)

    def asymmetric_weight(en_i: Tensor, en_j: Tensor) -> Tensor:
        return 1.0 + 0.3 * en_i + 0.7 * en_j

    models = [
        CNModel(count=ExpCount(), cutoff=25.0, pair_weight=en_difference),
        CNModel(count=GFN2Count(), cutoff=25.0, pair_weight=asymmetric_weight),
        CNModel(count=custom_count, cutoff=25.0, pair_weight=asymmetric_weight),
        CNModel(count=ErfCount(), cutoff=25.0, pair_weight=asymmetric_weight),
    ]
    w = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    for model in models:
        pos_s = mol.positions.clone().requires_grad_(True)
        pos_d = mol.positions.clone().requires_grad_(True)
        sparse = model(mol.replace(positions=pos_s), pairs=nbl)
        dense = model(mol.replace(positions=pos_d))
        torch.testing.assert_close(sparse, dense, atol=1e-14, rtol=0)

        (gs,) = torch.autograd.grad((sparse * w).sum(), (pos_s,))
        (gd,) = torch.autograd.grad((dense * w).sum(), (pos_d,))
        torch.testing.assert_close(gs, gd, atol=1e-13, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "model,mode",
    [
        pytest.param(cn_eeqbc2025, "graph", id="eeqbc2025-graph"),
        pytest.param(cn_eeqbc2025_en, "recompute", id="eeqbc2025_en-recompute"),
    ],
)
def test_sparse_pair_table_compile_fullgraph(
    model: CNModel, mode: NeighborListMode
) -> None:
    """
    Sparse pair table compiles under ``fullgraph=True`` in both ``graph``
    and ``recompute`` modes, matching eager values and ``rcov`` derivatives.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=model.cutoff, tile=4, capacity=64)
    rcov_base = radii.COV_D3(**dd)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

    def fn(positions: Tensor, rcov: Tensor) -> Tensor:
        out = model.replace(rcov=rcov)(
            mol.replace(positions=positions),
            pairs=nbl,
            mode=mode,
        )
        return (out * weight).sum()

    assert_compiled_matches_eager(
        fn,
        (mol.positions, rcov_base),
        backend="aot_eager",
        tol=1e-12,
        check_jacrev=(mode == "graph"),
    )


def _tensor_d4_model(dd: DD) -> CNModel:
    """`CNModel` with tensor leaves on `ErfCount`, `D4ENWeight`, and tables."""
    return CNModel(
        count=ErfCount(
            kcn=torch.tensor(2.0, **dd),
            norm_exp=torch.tensor(0.75, **dd),
        ),
        cutoff=25.0,
        rcov=radii.COV_D3(**dd),
        en=eneg.PAULING(**dd),
        pair_weight=D4ENWeight(
            k4=torch.tensor(defaults.D4_K4, **dd),
            k5=torch.tensor(defaults.D4_K5, **dd),
            k6=torch.tensor(defaults.D4_K6, **dd),
        ),
    )


def test_cnmodel_node_callables_to_and_cross_dtype() -> None:
    """
    `CNModel.to()` converts tensor leaves inside `count` and `pair_weight`,
    cross-dtype calls follow `structure.positions.dtype`, and mixed dtypes on
    construction raise `TypeError`.
    """
    dd64: DD = {"device": DEVICE, "dtype": torch.double}
    dd32: DD = {"device": DEVICE, "dtype": torch.float32}
    mol64 = _sample_molecule(dd64)
    mol32 = mol64.to(dtype=torch.float32)
    nbl64 = build_neighborlist(mol64, cutoff=25.0, tile=4)
    nbl32 = build_neighborlist(mol32, cutoff=25.0, tile=4)

    model64 = _tensor_d4_model(dd64)
    model32 = model64.to(dtype=torch.float32)

    leaves = pytree.tree_leaves(model32)
    assert len(leaves) == 7
    assert model32.dtype == torch.float32
    assert all(leaf.dtype == torch.float32 for leaf in leaves)

    # Evaluating a float64 model on a float32 structure (and vice versa) keeps
    # the structure's dtype in both dense and sparse paths.
    for pairs in (None, nbl32):
        out_from_64 = model64(mol32, pairs=pairs)
        out_from_32 = model32(mol32, pairs=pairs)
        assert out_from_64.dtype == torch.float32
        torch.testing.assert_close(out_from_64, out_from_32, atol=1e-6, rtol=0)

    for pairs in (None, nbl64):
        out_upcast = model32(mol64, pairs=pairs)
        assert out_upcast.dtype == torch.float64

    with pytest.raises(TypeError, match="different dtypes"):
        CNModel(
            count=ErfCount(kcn=torch.tensor(2.0, **dd32)),
            cutoff=25.0,
            rcov=radii.COV_D3(**dd64),
        )


@pytest.mark.parametrize("use_sparse", [False, True], ids=["dense", "sparse"])
def test_cnmodel_node_callables_jacrev_and_vmap(use_sparse: bool) -> None:
    """
    `jacrev` and `vmap` directly over a `CNModel` differentiate and batch
    tensor parameters inside `ErfCount`, `ExpCount`, `GFN2Count`, and
    `D4ENWeight` in both dense and sparse paths.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    pairs = (
        build_neighborlist(mol, cutoff=cn_d4.cutoff, tile=4, capacity=64)
        if use_sparse
        else None
    )
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

    def weighted_cn(model: CNModel) -> Tensor:
        return (model(mol, pairs=pairs) * weight).sum()

    def dense_weighted(model: CNModel) -> Tensor:
        return (model(mol) * weight).sum()

    def eval_cn(model: CNModel) -> Tensor:
        return model(mol, pairs=pairs)

    models_to_diff = (
        _tensor_d4_model(dd),
        cn_d3.replace(count=ExpCount(kcn=torch.tensor(16.0, **dd))),
        cn_gfn2.replace(
            count=GFN2Count(
                ka=torch.tensor(10.0, **dd),
                kb=torch.tensor(20.0, **dd),
                r_shift=torch.tensor(2.0, **dd),
            )
        ),
    )
    for model in models_to_diff:
        grad_leaves = pytree.tree_leaves(jacrev(weighted_cn)(model))
        assert grad_leaves
        for grad in grad_leaves:
            assert torch.isfinite(grad).all()
            assert grad.abs().max().item() > 0.0

        if use_sparse:
            ref_leaves = pytree.tree_leaves(jacrev(dense_weighted)(model))
            for grad, want in zip(grad_leaves, ref_leaves):
                torch.testing.assert_close(grad, want, atol=1e-12, rtol=0)

    # `vmap` directly over stacked `CNModel`s with `ErfCount` and `D4ENWeight`.
    kcn_b = torch.tensor([1.5, 2.0, 2.5], **dd)
    exp_b = torch.tensor([0.75, 0.85, 1.0], **dd)
    k4_b = torch.tensor([3.5, 4.1, 4.7], **dd)
    stacked_models = [
        cn_d4.replace(
            count=ErfCount(kcn=k, norm_exp=e),
            pair_weight=D4ENWeight(k4=w),
        )
        for k, e, w in zip(kcn_b, exp_b, k4_b)
    ]
    got_vmap = vmap(eval_cn)(stack(stacked_models))
    expected_vmap = torch.stack([m(mol) for m in stacked_models])
    torch.testing.assert_close(got_vmap, expected_vmap, atol=1e-13, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_cnmodel_node_callables_compile_fullgraph() -> None:
    """
    A weighted sparse `CNModel` with tensor `rcov`, `ErfCount`, and
    `D4ENWeight` leaves compiles under ``fullgraph=True`` and matches eager
    values and `jacrev` gradients.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=cn_d4.cutoff, tile=4, capacity=64)
    rcov_base = radii.COV_D3(**dd)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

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
            torch.tensor(2.0, **dd),
            torch.tensor(0.75, **dd),
            torch.tensor(defaults.D4_K4, **dd),
        ),
        tol=1e-12,
    )

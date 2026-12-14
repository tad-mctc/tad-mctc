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
The sparse molecular quadrant: `CNModel` with `pairs=nbl`, a list
built for a molecule, checked against the dense all-pairs path.

Covers a cutoff that actually truncates, arbitrary pair weights, nested
derivatives, `vmap` of `jacrev`, the `"recompute"` mode, and a list moved
between devices. Agreement with the Fortran references is checked for
every evaluation path in `test_reference.py` and `test_grad/`, and
`vmap` and `torch.compile` in `test_transforms.py` and `test_compile.py`;
the checks shared with periodic lists live in `test_sparse.py`.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from torch.func import vmap

import tad_mctc.ncoord.common as common_module
from tad_mctc.autograd import dgradcheck, dgradgradcheck
from tad_mctc.data import en as eneg
from tad_mctc.data import radii
from tad_mctc.data.structures import get_structure
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import (
    CNModel,
    D4ENWeight,
    ENDifference,
    cn_d3,
    cn_d4,
    cn_eeq,
    cn_eeq_en,
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
    cn_gfn2,
    defaults,
)
from tad_mctc.ncoord.common import (
    NeighborListMode,
    _build_pair_table,
    _DirectPairWeight,
    _PairWeightLUT,
)
from tad_mctc.ncoord.count import ErfCount, ExpCount
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.tree import Node, child
from tad_mctc.typing import DD, Callable, PairWeightFunction, Tensor

from ..conftest import DEVICE
from ..utils import hydrogens, jacrev

########################################################################
# A cutoff that truncates
#
# On a small molecule -- like every sample in `test_reference.py` -- every
# pair sits inside the default cutoff, so comparing the two paths there
# would pass even if the sparse path's cutoff mask were missing entirely.
#
# A real, merely *large* molecule does not fix this: every counting
# function here decays to numerical zero well before any realistic
# cutoff, so masking a real bonded geometry (checked with mstore's
# 123-atom `polyala_12` polyalanine chain, whose 42 Bohr maximum pairwise
# distance does exceed every `cn_*` preset's own 25-30 Bohr default)
# changes the coordination number by at most 0.001 -- a completely broken
# cutoff mask would still agree with the unmasked reference to ~1e-12.
# These tests instead use a synthetic cloud whose density (0.01
# atoms/Bohr**3) is deliberately higher than any real molecule -- a
# condensed-phase stand-in -- so that an 8 Bohr cutoff excludes pairs that
# still contribute meaningfully, and build both paths at that same
# cutoff via `CNModel.replace`.

TRUNCATING_CUTOFF = 8.0

truncated_variants: dict[str, CNModel] = {
    "d3": cn_d3.replace(cutoff=TRUNCATING_CUTOFF),
    "gfn2": cn_gfn2.replace(cutoff=TRUNCATING_CUTOFF),
    "eeq": cn_eeq.replace(cutoff=TRUNCATING_CUTOFF),
    "d4": cn_d4.replace(cutoff=TRUNCATING_CUTOFF),
    "eeq_en": cn_eeq_en.replace(cutoff=TRUNCATING_CUTOFF),
    "eeqbc2025": cn_eeqbc2025.replace(cutoff=TRUNCATING_CUTOFF),
    "eeqbc2025_en": cn_eeqbc2025_en.replace(cutoff=TRUNCATING_CUTOFF),
    "eeqbc_gxtb": cn_eeqbc_gxtb.replace(cutoff=TRUNCATING_CUTOFF),
    "eeqbc_gxtb_en": cn_eeqbc_gxtb_en.replace(cutoff=TRUNCATING_CUTOFF),
}


def _condensed_positions(nat: int, dtype: torch.dtype) -> Tensor:
    """A fixed-seed, roughly condensed-density cloud of `nat` points."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    density = 0.01  # atoms per Bohr**3, roughly condensed phase
    box_edge = (nat / density) ** (1.0 / 3.0)
    return (
        torch.rand(nat, 3, dtype=dtype, device=DEVICE, generator=generator)
        * box_edge
    )


def _condensed_cloud(nat: int, dtype: torch.dtype, seed: int) -> Structure:
    """`nat` random elements from H to Ar on `_condensed_positions`."""
    numbers = torch.randint(
        1,
        18,
        (nat,),
        device=DEVICE,
        generator=torch.Generator(device=DEVICE).manual_seed(seed),
    )
    return Structure(
        numbers=numbers, positions=_condensed_positions(nat, dtype)
    )


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_truncation_bites_at_condensed_density(dtype: torch.dtype) -> None:
    """Sanity check for the fixture itself: at this size and cutoff,
    truncating really does change the coordination number, so the tests
    below are not accidentally trivial. A cutoff far larger than the box
    stands in for "untruncated", since `CNModel.cutoff` is always a real
    mask."""
    structure = _condensed_cloud(500, dtype, seed=1)

    truncated = CNModel(count=ExpCount(), cutoff=TRUNCATING_CUTOFF)
    untruncated = CNModel(count=ExpCount(), cutoff=1.0e6)

    diff = (truncated(structure) - untruncated(structure)).abs()
    assert diff.max() > 0.1


@pytest.mark.parametrize("name", list(truncated_variants))
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_sparse_matches_dense_masked_at_same_cutoff(
    dtype: torch.dtype, name: str
) -> None:
    """All presets, dense vs. sparse, both masked at the same
    `TRUNCATING_CUTOFF`, on a system large enough for the cutoff to
    genuinely discard pairs. Catches a `pair_weight` that is wrong for
    one variant only, and, together with
    `test_truncation_bites_at_condensed_density` above, confirms the
    dense reference is truncated too, not left unmasked."""
    structure = _condensed_cloud(500, dtype, seed=2)
    model = truncated_variants[name]

    dense = model(structure)

    nbl = build_neighborlist(structure, cutoff=TRUNCATING_CUTOFF, tile=16)
    sparse = model(structure, pairs=nbl)

    # Both paths sum the same pairs but in a different order (a dense
    # row-sum vs. a scattered `index_add`), so float32 agreement is
    # bounded by float32 rounding over ~500 atoms' worth of terms, not by
    # the 1e-12 that float64 reaches.
    tol = 1e-12 if dtype == torch.double else 5e-4
    torch.testing.assert_close(sparse, dense, atol=tol, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_sparse_matches_dense_with_skin(dtype: torch.dtype) -> None:
    """A list built with extra `skin` holds pairs beyond the cutoff. The
    model must mask them out itself, so the sparse result still matches
    the dense one masked at the model's own cutoff, not the list's larger
    search radius."""
    structure = _condensed_cloud(300, dtype, seed=0)
    model = CNModel(count=ExpCount(), cutoff=TRUNCATING_CUTOFF)

    dense = model(structure)

    nbl_no_skin = build_neighborlist(
        structure, cutoff=TRUNCATING_CUTOFF, tile=16, skin=0.0
    )
    nbl_with_skin = build_neighborlist(
        structure, cutoff=TRUNCATING_CUTOFF, tile=16, skin=2.0
    )

    sparse_no_skin = model(structure, pairs=nbl_no_skin)
    sparse_with_skin = model(structure, pairs=nbl_with_skin)

    tol = 1e-12 if dtype == torch.double else 5e-4
    torch.testing.assert_close(sparse_no_skin, dense, atol=tol, rtol=0)
    torch.testing.assert_close(sparse_with_skin, dense, atol=tol, rtol=0)


########################################################################
# Species-pair lookup table and pair weights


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


class _D4SubclassSingularWeight(D4ENWeight):
    """Subclass overriding ``__call__`` so LUT opt-in is not inherited."""

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        return self.k4 / (en_i + en_j)


@pytest.mark.parametrize("weight_kind", ["en_diff", "d4"])
def test_sparse_pair_table_parameter_derivatives_first_and_second_order(
    weight_kind: Literal["en_diff", "d4"],
) -> None:
    """
    Sparse pair-table LUT matches dense for 1st and 2nd derivatives w.r.t.
    positions, ``rcov``, ``en``, ``kcn``, ``norm_exp``, and D4 weight
    parameters, keeping zero dummy and absent table entries finite and zero.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)

    rcov_base = radii.COV_D3(**dd).clone()
    en_base = eneg.PAULING(**dd).clone()
    en_base[2] = 0.0  # absent He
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

        pair_weight: PairWeightFunction
        params: tuple[Tensor, ...]
        if weight_kind == "en_diff":
            pair_weight = ENDifference()
            params = (pos, rcov, en, kcn, norm_exp)
        else:
            k4 = torch.tensor(defaults.D4_K4, **dd, requires_grad=True)
            k5 = torch.tensor(defaults.D4_K5, **dd, requires_grad=True)
            k6 = torch.tensor(defaults.D4_K6, **dd, requires_grad=True)
            pair_weight = D4ENWeight(k4=k4, k5=k5, k6=k6)
            params = (pos, rcov, en, kcn, norm_exp, k4, k5, k6)

        model = CNModel(
            count=ErfCount(kcn=kcn, norm_exp=norm_exp),
            cutoff=25.0,
            rcov=rcov,
            en=en,
            pair_weight=pair_weight,
        )
        cn = model(
            mol.replace(positions=pos), pairs=nbl if use_sparse else None
        )
        d1 = torch.autograd.grad((cn * w1).sum(), params, create_graph=True)

        # Contract first-order grads for second derivatives across all inputs.
        d2_scalar = (d1[0] * w2[:, None]).sum()
        if weight_kind == "d4":
            d2_scalar = d2_scalar + d1[5] + d1[6] + d1[7]

        d2 = torch.autograd.grad(d2_scalar, params)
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

    # Dummy Z=0 and absent He stay exactly zero in 1st and 2nd derivatives.
    assert d1_s[1][0].item() == 0.0
    assert d2_s[1][0].item() == 0.0
    assert d1_s[2][0].item() == 0.0
    assert d2_s[2][0].item() == 0.0
    assert d1_s[2][2].item() == 0.0
    assert d2_s[2][2].item() == 0.0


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
    """Custom counting function and general asymmetric pair weight match
    dense values and position gradients."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4)

    def custom_count(r: Tensor, r0: Tensor) -> Tensor:
        return torch.exp(-r / r0)

    def asymmetric_weight(en_i: Tensor, en_j: Tensor) -> Tensor:
        return 1.0 + 0.3 * en_i + 0.7 * en_j

    model = CNModel(
        count=custom_count, cutoff=25.0, pair_weight=asymmetric_weight
    )
    w = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    pos_s = mol.positions.clone().requires_grad_(True)
    pos_d = mol.positions.clone().requires_grad_(True)
    sparse = model(mol.replace(positions=pos_s), pairs=nbl)
    dense = model(mol.replace(positions=pos_d))
    torch.testing.assert_close(sparse, dense, atol=1e-14, rtol=0)

    (gs,) = torch.autograd.grad((sparse * w).sum(), (pos_s,))
    (gd,) = torch.autograd.grad((dense * w).sum(), (pos_d,))
    torch.testing.assert_close(gs, gd, atol=1e-13, rtol=0)


def test_sparse_pair_weight_lut_dispatch() -> None:
    """Built-in weights use ``_PairWeightLUT``; custom weights and subclasses
    fall back to ``_DirectPairWeight``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    rcov = radii.COV_D3(**dd)
    en = eneg.PAULING(**dd)

    for builtin in (D4ENWeight(), ENDifference()):
        table = _build_pair_table(
            mol.numbers,
            rcov=rcov,
            en=en,
            count=ErfCount(),
            pair_weight=builtin,
        )
        assert isinstance(table.weights, _PairWeightLUT)

    def plain_weight(en_i: Tensor, en_j: Tensor) -> Tensor:
        return 1.0 / (en_i + en_j)

    for custom in (
        plain_weight,
        _InverseENSumWeight(),
        _D4SubclassSingularWeight(),
    ):
        table = _build_pair_table(
            mol.numbers,
            rcov=rcov,
            en=en,
            count=ErfCount(),
            pair_weight=custom,
        )
        assert isinstance(table.weights, _DirectPairWeight)


@pytest.mark.parametrize("mode", ["graph", "recompute"])
def test_sparse_custom_pair_weight_singular_at_zero_grad(
    mode: NeighborListMode,
) -> None:
    """Custom ``pair_weight`` singular at ``en == 0`` keeps 1st and 2nd
    derivatives finite and matches dense in both ``graph`` and ``recompute``
    modes."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)
    en_base = eneg.PAULING(**dd)
    assert en_base[0].item() == 0.0

    w1 = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    w2 = torch.linspace(1.2, 0.7, mol.numbers.numel(), **dd)

    def eval_with_grads(
        *, use_sparse: bool
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        pos = mol.positions.clone().requires_grad_(True)
        en = en_base.clone().requires_grad_(True)
        scale = torch.tensor(1.0, **dd, requires_grad=True)
        model = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en,
            pair_weight=_InverseENSumWeight(scale=scale),
        )
        cn = model(
            mol.replace(positions=pos),
            pairs=nbl if use_sparse else None,
            mode=mode if use_sparse else "graph",
        )
        params = (pos, en, scale)
        d1 = torch.autograd.grad((cn * w1).sum(), params, create_graph=True)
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

    assert d1_s[1][0].item() == 0.0
    assert d2_s[1][0].item() == 0.0


def test_sparse_custom_pair_weight_padding_and_empty_with_zero_en1() -> None:
    """
    Leading all-padding, all-padding, and empty structures with
    ``en[0] == en[1] == 0.0`` stay finite in both sparse and dense paths.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    sparse_en = torch.zeros(10, **dd)
    sparse_en[6] = 2.55
    sparse_en[8] = 3.44
    cases = (
        Structure(
            numbers=torch.tensor([[0, 0], [6, 8]], device=DEVICE),
            positions=torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]],
                ],
                **dd,
            ),
        ),
        Structure(
            numbers=torch.zeros(1, 2, dtype=torch.long, device=DEVICE),
            positions=torch.zeros(1, 2, 3, **dd),
        ),
        Structure(
            numbers=torch.zeros(0, dtype=torch.long, device=DEVICE),
            positions=torch.zeros(0, 3, **dd),
        ),
    )
    for struct in cases:
        nbl = build_neighborlist(struct, cutoff=25.0, capacity=16)
        scale_s = torch.tensor(1.0, **dd, requires_grad=True)
        scale_d = torch.tensor(1.0, **dd, requires_grad=True)
        en_s = sparse_en.clone().requires_grad_(True)
        en_d = sparse_en.clone().requires_grad_(True)
        cn_s = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en_s,
            pair_weight=_InverseENSumWeight(scale=scale_s),
        )(struct, pairs=nbl)
        cn_d = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en_d,
            pair_weight=_InverseENSumWeight(scale=scale_d),
        )(struct)
        g_s = torch.autograd.grad(cn_s.sum(), (scale_s, en_s))
        g_d = torch.autograd.grad(cn_d.sum(), (scale_d, en_d))
        assert torch.isfinite(cn_s).all()
        assert torch.isfinite(cn_d).all()
        torch.testing.assert_close(cn_s, cn_d, atol=1e-14, rtol=0)
        for gs, gd in zip(g_s, g_d):
            assert torch.isfinite(gs).all()
            assert torch.isfinite(gd).all()
            torch.testing.assert_close(gs, gd, atol=1e-12, rtol=0)

        assert g_s[1][0].item() == 0.0
        assert g_s[1][1].item() == 0.0
        assert g_d[1][0].item() == 0.0
        assert g_d[1][1].item() == 0.0


def test_sparse_custom_pair_weight_vmap_and_jacrev() -> None:
    """
    Custom singular-at-zero `Node` pair weight supports `vmap` and `jacrev`.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = _sample_molecule(dd)
    nbl = build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64)
    en_base = eneg.PAULING(**dd)
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

    def eval_sparse(en: Tensor, scale: Tensor) -> Tensor:
        model = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en,
            pair_weight=_InverseENSumWeight(scale=scale),
        )
        return model(mol, pairs=nbl)

    def weighted_sparse(en: Tensor, scale: Tensor) -> Tensor:
        return (eval_sparse(en, scale) * weight).sum()

    def weighted_dense(en: Tensor, scale: Tensor) -> Tensor:
        model = CNModel(
            count=ErfCount(),
            cutoff=25.0,
            en=en,
            pair_weight=_InverseENSumWeight(scale=scale),
        )
        return (model(mol) * weight).sum()

    en_batch = torch.stack([en_base, en_base * 1.05, en_base * 0.95])
    scale_batch = torch.tensor([0.8, 1.0, 1.3], **dd)
    got_vmap = vmap(eval_sparse)(en_batch, scale_batch)
    expected_vmap = torch.stack(
        [
            CNModel(
                count=ErfCount(),
                cutoff=25.0,
                en=e,
                pair_weight=_InverseENSumWeight(scale=s),
            )(mol)
            for e, s in zip(en_batch, scale_batch)
        ]
    )
    torch.testing.assert_close(got_vmap, expected_vmap, atol=1e-13, rtol=0)

    scale0 = torch.tensor(1.0, **dd)
    g_en_s, g_scale_s = jacrev(weighted_sparse, argnums=(0, 1))(en_base, scale0)
    g_en_d, g_scale_d = jacrev(weighted_dense, argnums=(0, 1))(en_base, scale0)
    assert torch.isfinite(g_en_s).all()
    assert torch.isfinite(g_scale_s).all()
    torch.testing.assert_close(g_en_s, g_en_d, atol=1e-12, rtol=0)
    torch.testing.assert_close(g_scale_s, g_scale_d, atol=1e-12, rtol=0)


########################################################################
# Transforms with one fixed list
#
# Every check contracts the coordination number with a fixed random weight
# vector before differentiating. Contracting with `.sum()` instead would be
# wrong: the total coordination number is translationally invariant, so
# `grad(cn.sum())` is identically zero and every check below would pass
# against a badly broken implementation just as easily as a correct one.

torch.manual_seed(0)

NAT = 16
NUMBERS = torch.randint(1, 18, (NAT,))
POSITIONS = torch.rand(NAT, 3, dtype=torch.float64) * 9.0
WEIGHT = torch.rand(NAT, dtype=torch.float64)
STRUCTURE = Structure(numbers=NUMBERS, positions=POSITIONS)
MODEL = CNModel(count=ExpCount(), cutoff=25.0)

# An explicit, small capacity keeps the nested-derivative checks fast: the
# default auto-bucketed capacity rounds up to 4096, and every consumption op
# below pays for that many pairs regardless of how few of NAT=16 atoms' ~120
# possible pairs are real.
NBL = build_neighborlist(
    hydrogens(POSITIONS), cutoff=MODEL.cutoff, tile=8, capacity=128
)


def f_dense(positions: torch.Tensor) -> torch.Tensor:
    cn = MODEL(STRUCTURE.replace(positions=positions))
    return (cn * WEIGHT).sum()


def f_sparse(
    positions: torch.Tensor, mode: NeighborListMode = "graph"
) -> torch.Tensor:
    structure = STRUCTURE.replace(positions=positions)
    cn = MODEL(structure, pairs=NBL, mode=mode)
    return (cn * WEIGHT).sum()


def test_value_matches_dense() -> None:
    """Sanity check before differentiating anything."""
    assert (
        pytest.approx(f_dense(POSITIONS).item(), abs=1e-12)
        == f_sparse(POSITIONS).item()
    )


@pytest.mark.parametrize("order,tolerance", [(1, 1e-12), (2, 1e-11)])
def test_jacrev_matches_dense_to_order(order: int, tolerance: float) -> None:
    """`jacrev` nested `order` times, sparse vs. dense."""
    dense, sparse = f_dense, f_sparse
    for _ in range(order):
        dense = jacrev(dense)
        sparse = jacrev(sparse)

    dense_value = dense(POSITIONS)
    sparse_value = sparse(POSITIONS)

    assert torch.isfinite(
        sparse_value
    ).all()  # pyright: ignore[reportArgumentType]
    torch.testing.assert_close(
        sparse_value, dense_value, atol=tolerance, rtol=0
    )


def _third_derivative_contraction(
    f: Callable[[Tensor], Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """The first three derivatives of `f` at `POSITIONS`, each contracted
    with `WEIGHT` before the next differentiation so that no full
    third-order tensor is built. Classic `autograd.grad` with
    `create_graph=True`."""
    p = POSITIONS.clone().requires_grad_(True)

    (first,) = torch.autograd.grad(f(p), p, create_graph=True)
    (second,) = torch.autograd.grad(
        (first * WEIGHT.unsqueeze(-1)).sum(), p, create_graph=True
    )
    (third,) = torch.autograd.grad((second * WEIGHT.unsqueeze(-1)).sum(), p)
    return first, second, third


def test_autograd_create_graph_three_deep_matches_dense() -> None:
    """Three nested derivatives through the padded list stay finite, are
    not identically zero (which would match a broken implementation just
    as well as a correct one), and agree with the dense path."""
    sparse = _third_derivative_contraction(f_sparse)
    dense = _third_derivative_contraction(f_dense)

    for sparse_order, dense_order in zip(sparse, dense):
        assert torch.isfinite(sparse_order).all()
        torch.testing.assert_close(
            sparse_order, dense_order, atol=1e-10, rtol=0
        )
    assert sparse[-1].abs().max() > 1e-6


def test_vmap_jacrev_matches_explicit_loop() -> None:
    """`vmap(jacrev(f_sparse))` over a batch of geometries must match an
    explicit Python loop calling `jacrev(f_sparse)` once per geometry."""
    batch = torch.stack([POSITIONS + 0.01 * k for k in range(4)])

    batched = vmap(jacrev(f_sparse))(batch)
    looped = torch.stack([jacrev(f_sparse)(p) for p in batch])

    torch.testing.assert_close(batched, looped, atol=1e-12, rtol=0)


########################################################################
# The "recompute" mode
#
# `mode="recompute"` checkpoints the pair list in chunks to bound backward
# memory. It supports first- and second-order derivatives, but cannot be
# composed with `vmap`.


def test_vmap_over_recompute_mode_raises() -> None:
    """`torch.utils.checkpoint` cannot be composed with `vmap`:
    `mode="recompute"` must fail loudly under `vmap`, not silently produce
    a wrong gradient."""
    batch = torch.stack([POSITIONS + 0.01 * k for k in range(3)])

    def f_recompute(positions: torch.Tensor) -> torch.Tensor:
        return f_sparse(positions, mode="recompute")

    # The message differs across torch versions: older ones fail inside
    # `_NoopSaveInputs`, newer ones reject saved tensor hooks up front.
    with pytest.raises(
        RuntimeError, match="_NoopSaveInputs|saved tensor hooks"
    ):
        vmap(jacrev(f_recompute))(batch)


@pytest.mark.grad
def test_gradcheck_recompute(monkeypatch: pytest.MonkeyPatch) -> None:
    """`dgradcheck` (numerical vs. analytical) through `mode="recompute"`,
    the checkpointed, chunked pair loop. The default chunk sizes are far
    larger than this fixture's ~120 real pairs, so the un-patched defaults
    would checkpoint the whole list as a single chunk and never touch the
    multi-chunk `index_add` accumulation; patching them down forces
    several checkpointed chunks to accumulate into one gradient, which is
    the part actually worth distrusting."""
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_CPU_PER_THREAD", 16)
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_CPU_MAX", 16)
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_GPU", 16)
    p = POSITIONS.clone().requires_grad_(True)

    def func(pos: torch.Tensor) -> torch.Tensor:
        return f_sparse(pos, mode="recompute")

    assert dgradcheck(func, p)


@pytest.mark.grad
def test_gradgradcheck_recompute(monkeypatch: pytest.MonkeyPatch) -> None:
    """`dgradgradcheck` (double backward) through `mode="recompute"`.
    `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`
    recomputes each chunk's forward pass under backward rather than
    saving its activations, and that recomputation builds a graph when
    invoked under `create_graph=True`, which is what a second backward
    needs."""
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_CPU_PER_THREAD", 16)
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_CPU_MAX", 16)
    monkeypatch.setattr(common_module, "_CHUNK_SIZE_GPU", 16)
    p = POSITIONS.clone().requires_grad_(True)

    def func(pos: torch.Tensor) -> torch.Tensor:
        return f_sparse(pos, mode="recompute")

    assert dgradgradcheck(func, p)


########################################################################
# A list without pairs
#
# An isolated atom, a dissociated dimer, or a batch in which no system has
# a pair inside the cutoff gives a list with no slots at all. The
# coordination numbers are then zero, but they must still be part of the
# graph of the positions, with a zero gradient like the dense path's.

EMPTY_CUTOFF = 5.0
EMPTY_DD: DD = {"device": DEVICE, "dtype": torch.double}

empty_structures: dict[str, Structure] = {
    "dissociated dimer": hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], **EMPTY_DD)
    ),
    "single atom": hydrogens(torch.tensor([[0.0, 0.0, 0.0]], **EMPTY_DD)),
    "batch without pairs": hydrogens(
        torch.tensor(
            [
                [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 30.0, 0.0]],
            ],
            **EMPTY_DD,
        )
    ),
}


@pytest.mark.parametrize("mode", ["graph", "recompute"])
@pytest.mark.parametrize("name", list(empty_structures))
def test_list_without_pairs_has_zero_gradient(
    name: str, mode: NeighborListMode
) -> None:
    """First and second derivatives exist and are zero, as on the dense
    path."""
    structure = empty_structures[name]
    nbl = build_neighborlist(structure, EMPTY_CUTOFF)
    assert nbl.idx_i.shape[0] == 0

    model = cn_d3.replace(cutoff=EMPTY_CUTOFF)
    positions = structure.positions.clone().requires_grad_(True)
    structure = structure.replace(positions=positions)

    cn = model(structure, pairs=nbl, mode=mode)
    (first,) = torch.autograd.grad((cn**2).sum(), positions, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), positions)

    dense = model(structure)
    (dense_first,) = torch.autograd.grad((dense**2).sum(), positions)

    assert (cn == 0).all()
    torch.testing.assert_close(first, dense_first, atol=0, rtol=0)
    assert (second == 0).all()


########################################################################
# GPU


@pytest.mark.cuda
def test_cpu_built_list_moved_to_cuda_matches_cuda_built() -> None:
    """A `NeighborList` built on CPU and moved with `.to(cuda)` must give
    the same coordination number as one built on CUDA directly."""
    model = CNModel(count=ErfCount(), cutoff=25.0)

    cpu = get_structure("mb16_43", "01", dtype=torch.double)
    cuda = cpu.to(torch.device("cuda"))

    nbl_moved = build_neighborlist(cpu, model.cutoff, tile=4).to(
        torch.device("cuda")
    )
    nbl_cuda = build_neighborlist(cuda, model.cutoff, tile=4)

    cn_moved = model(cuda, pairs=nbl_moved)
    cn_cuda = model(cuda, pairs=nbl_cuda)

    assert cn_moved.device.type == "cuda"
    assert torch.allclose(cn_moved, cn_cuda, atol=1e-12, rtol=0)

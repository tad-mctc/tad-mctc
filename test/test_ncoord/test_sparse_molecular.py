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
    cn_eeqbc2025_en,
    cn_gfn2,
    defaults,
)
from tad_mctc.ncoord.common import (
    NeighborListMode,
    PairWeightFunction,
)
from tad_mctc.ncoord.count import (
    CountingFunction,
    ErfCount,
    ExpCount,
    GFN2Count,
)
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.typing import DD, Callable, Tensor

from ..conftest import DEVICE
from ..utils import hydrogens, jacfwd, jacrev, load_structure, set_chunk_size
from .samples import InverseENSumWeight

########################################################################
# A cutoff that truncates (synthetic condensed cloud at 0.01 atoms/Bohr^3)

TRUNCATING_CUTOFF = 8.0

truncated_variants: dict[str, CNModel] = {
    "d3": cn_d3.replace(cutoff=TRUNCATING_CUTOFF),
    "gfn2": cn_gfn2.replace(cutoff=TRUNCATING_CUTOFF),
    "eeq": cn_eeq.replace(cutoff=TRUNCATING_CUTOFF),
    "d4": cn_d4.replace(cutoff=TRUNCATING_CUTOFF),
    "eeq_en": cn_eeq_en.replace(cutoff=TRUNCATING_CUTOFF),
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
    """At condensed density, `TRUNCATING_CUTOFF` changes CN meaningfully."""
    structure = _condensed_cloud(500, dtype, seed=1)
    truncated = CNModel(count=ExpCount(), cutoff=TRUNCATING_CUTOFF)
    untruncated = CNModel(count=ExpCount(), cutoff=1.0e6)
    assert (truncated(structure) - untruncated(structure)).abs().max() > 0.1


@pytest.mark.parametrize("name", list(truncated_variants))
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_sparse_matches_dense_masked_at_same_cutoff(
    dtype: torch.dtype, name: str
) -> None:
    """Representative presets agree dense vs. sparse under active truncation."""
    structure = _condensed_cloud(500, dtype, seed=2)
    model = truncated_variants[name]
    nbl = build_neighborlist(structure, cutoff=TRUNCATING_CUTOFF, tile=16)
    tol = 1e-12 if dtype == torch.double else 5e-4
    torch.testing.assert_close(
        model(structure, pairs=nbl), model(structure), atol=tol, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_sparse_matches_dense_with_skin(dtype: torch.dtype) -> None:
    """Pairs beyond `model.cutoff` inside a list built with `skin` are masked."""
    structure = _condensed_cloud(300, dtype, seed=0)
    model = CNModel(count=ExpCount(), cutoff=TRUNCATING_CUTOFF)
    dense = model(structure)
    tol = 1e-12 if dtype == torch.double else 5e-4
    for skin in (0.0, 2.0):
        nbl = build_neighborlist(
            structure, cutoff=TRUNCATING_CUTOFF, tile=16, skin=skin
        )
        torch.testing.assert_close(
            model(structure, pairs=nbl), dense, atol=tol, rtol=0
        )


########################################################################
# Species-pair lookup table and pair weights


class _D4SubclassSingularWeight(D4ENWeight):
    """Subclass overriding ``__call__`` so LUT opt-in is not inherited."""

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        return self.k4 / (en_i + en_j)


class _ErfSubclassCount(ErfCount):
    """Subclass overriding ``__call__`` so `ErfCount` LUT is not inherited."""

    def __call__(self, r: Tensor, r0: Tensor) -> Tensor:
        return 0.5 * super().__call__(r, r0)


def _plain_inv_en_weight(en_i: Tensor, en_j: Tensor) -> Tensor:
    """Plain callable pair weight singular at ``en_i + en_j == 0``."""
    return 1.0 / (en_i + en_j)


def _c2h4f_and_nbl() -> tuple[Structure, NeighborList, DD]:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = load_structure("other", "C2H4F+", dd)
    return mol, build_neighborlist(mol, cutoff=25.0, tile=4, capacity=64), dd


def _assert_val_d1_d2_match(
    eval_fn: Callable[
        [bool], tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]
    ],
) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
    cn_s, d1_s, d2_s = eval_fn(True)
    cn_d, d1_d, d2_d = eval_fn(False)
    torch.testing.assert_close(cn_s, cn_d, atol=1e-14, rtol=0)
    for g_s, g_d in zip(d1_s, d1_d):
        assert torch.isfinite(g_s).all()
        torch.testing.assert_close(g_s, g_d, atol=1e-12, rtol=0)
    for h_s, h_d in zip(d2_s, d2_d):
        assert torch.isfinite(h_s).all()
        torch.testing.assert_close(h_s, h_d, atol=1e-11, rtol=0)
    return cn_s, d1_s, d2_s


@pytest.mark.parametrize("weight_kind", ["en_diff", "d4"])
def test_sparse_pair_table_parameter_derivatives_first_and_second_order(
    weight_kind: Literal["en_diff", "d4"],
) -> None:
    """Sparse LUT matches dense for 1st/2nd grads across positions & params."""
    mol, nbl, dd = _c2h4f_and_nbl()
    rcov_base = radii.COV_D3(**dd).clone()
    en_base = eneg.PAULING(**dd).clone()
    en_base[2] = 0.0  # absent He
    assert rcov_base[0].item() == 0.0 and en_base[0].item() == 0.0
    w1 = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    w2 = torch.linspace(1.2, 0.7, mol.numbers.numel(), **dd)

    def eval_with_grads(
        use_sparse: bool,
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        pos = mol.positions.clone().requires_grad_(True)
        rcov = rcov_base.clone().requires_grad_(True)
        en = en_base.clone().requires_grad_(True)
        kcn = torch.tensor(2.0, **dd, requires_grad=True)
        norm_exp = torch.tensor(0.75, **dd, requires_grad=True)
        pair_weight: PairWeightFunction
        params: tuple[Tensor, ...]
        if weight_kind == "en_diff":
            pair_weight, params = ENDifference(), (pos, rcov, en, kcn, norm_exp)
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
        d2_scalar = (d1[0] * w2[:, None]).sum()
        if weight_kind == "d4":
            d2_scalar = d2_scalar + d1[5] + d1[6] + d1[7]
        return cn, d1, torch.autograd.grad(d2_scalar, params)

    _, d1_s, d2_s = _assert_val_d1_d2_match(eval_with_grads)
    assert d1_s[1][0].item() == 0.0 and d2_s[1][0].item() == 0.0
    assert d1_s[2][0].item() == 0.0 and d2_s[2][0].item() == 0.0
    assert d1_s[2][2].item() == 0.0 and d2_s[2][2].item() == 0.0


@pytest.mark.parametrize(
    "rcov_len,en_len", [(40, 20), (20, 40)], ids=["rcov_longer", "en_longer"]
)
def test_sparse_pair_table_mismatched_table_lengths(
    rcov_len: int, en_len: int
) -> None:
    """Mismatched ``rcov`` and ``en`` table lengths use ``min`` cleanly."""
    mol, nbl, dd = _c2h4f_and_nbl()
    model = cn_eeqbc2025_en.replace(
        rcov=radii.COV_D3(**dd)[:rcov_len], en=eneg.PAULING(**dd)[:en_len]
    )
    torch.testing.assert_close(
        model(mol, pairs=nbl), model(mol), atol=1e-14, rtol=0
    )


def test_sparse_pair_table_vmap_over_rcov_and_positions() -> None:
    """Sparse pair table supports ``vmap`` over ``rcov`` and ``positions``."""
    mol, nbl, dd = _c2h4f_and_nbl()
    rcov_base = radii.COV_D3(**dd)
    rcov_batch = torch.stack([rcov_base, rcov_base * 1.05, rcov_base * 0.95])
    pos_batch = torch.stack(
        [mol.positions, mol.positions * 1.03, mol.positions * 0.97]
    )

    def eval_sparse(positions: Tensor, rcov: Tensor) -> Tensor:
        return cn_eeqbc2025_en.replace(rcov=rcov)(
            mol.replace(positions=positions), pairs=nbl
        )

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
    dense values, reverse gradients, and `jacfwd`."""
    mol, nbl, dd = _c2h4f_and_nbl()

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

    def eval_s(p: Tensor) -> Tensor:
        return model(mol.replace(positions=p), pairs=nbl)

    def eval_d(p: Tensor) -> Tensor:
        return model(mol.replace(positions=p))

    torch.testing.assert_close(
        jacfwd(eval_s)(mol.positions),
        jacfwd(eval_d)(mol.positions),
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize(
    "count,pair_weight",
    [
        pytest.param(ErfCount(), D4ENWeight(), id="erf-d4"),
        pytest.param(ErfCount(), ENDifference(), id="erf-en_diff"),
        pytest.param(ErfCount(), _plain_inv_en_weight, id="erf-plain_fn"),
        pytest.param(ErfCount(), InverseENSumWeight(), id="erf-custom_node"),
        pytest.param(
            ErfCount(), _D4SubclassSingularWeight(), id="erf-d4_subclass"
        ),
        pytest.param(_ErfSubclassCount(), None, id="erf_subclass"),
        pytest.param(ExpCount(), D4ENWeight(), id="exp-d4"),
        pytest.param(GFN2Count(), ENDifference(), id="gfn2-en_diff"),
    ],
)
def test_sparse_lut_and_fallback_behavior_matches_dense(
    count: CountingFunction, pair_weight: PairWeightFunction | None
) -> None:
    """Public-interface parity for built-in LUT paths, custom/subclass
    fallbacks, and weighted non-`ErfCount` models (including finite `en` grads).
    """
    mol, nbl, dd = _c2h4f_and_nbl()
    en_base = eneg.PAULING(**dd)
    assert en_base[0].item() == 0.0
    w = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

    en_s = en_base.clone().requires_grad_(True)
    en_d = en_base.clone().requires_grad_(True)
    sparse = CNModel(
        count=count, cutoff=25.0, en=en_s, pair_weight=pair_weight
    )(mol, pairs=nbl)
    dense = CNModel(count=count, cutoff=25.0, en=en_d, pair_weight=pair_weight)(
        mol
    )
    torch.testing.assert_close(sparse, dense, atol=1e-14, rtol=0)

    if pair_weight is not None:
        (gs,) = torch.autograd.grad((sparse * w).sum(), (en_s,))
        (gd,) = torch.autograd.grad((dense * w).sum(), (en_d,))
        assert torch.isfinite(gs).all() and gs[0].item() == 0.0
        torch.testing.assert_close(gs, gd, atol=1e-12, rtol=0)


def _inverse_en_model(en: Tensor, scale: Tensor) -> CNModel:
    return CNModel(
        count=ErfCount(),
        cutoff=25.0,
        en=en,
        pair_weight=InverseENSumWeight(scale=scale),
    )


@pytest.mark.parametrize("mode", ["graph", "recompute"])
def test_sparse_custom_pair_weight_singular_at_zero_grad(
    mode: NeighborListMode,
) -> None:
    """Singular-at-zero custom `pair_weight` keeps 1st/2nd grads finite."""
    mol, nbl, dd = _c2h4f_and_nbl()
    en_base = eneg.PAULING(**dd)
    assert en_base[0].item() == 0.0
    w1 = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)
    w2 = torch.linspace(1.2, 0.7, mol.numbers.numel(), **dd)

    def eval_with_grads(
        use_sparse: bool,
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        pos = mol.positions.clone().requires_grad_(True)
        en = en_base.clone().requires_grad_(True)
        scale = torch.tensor(1.0, **dd, requires_grad=True)
        cn = _inverse_en_model(en, scale)(
            mol.replace(positions=pos),
            pairs=nbl if use_sparse else None,
            mode=mode if use_sparse else "graph",
        )
        params = (pos, en, scale)
        d1 = torch.autograd.grad((cn * w1).sum(), params, create_graph=True)
        return cn, d1, torch.autograd.grad((d1[0] * w2[:, None]).sum(), params)

    _, d1_s, d2_s = _assert_val_d1_d2_match(eval_with_grads)
    assert d1_s[1][0].item() == 0.0 and d2_s[1][0].item() == 0.0


def test_sparse_custom_pair_weight_vmap() -> None:
    """Custom singular-at-zero `Node` pair weight supports `vmap`."""
    mol, nbl, dd = _c2h4f_and_nbl()
    en_base = eneg.PAULING(**dd)

    def eval_sparse(en: Tensor, scale: Tensor) -> Tensor:
        return _inverse_en_model(en, scale)(mol, pairs=nbl)

    en_batch = torch.stack([en_base, en_base * 1.05, en_base * 0.95])
    scale_batch = torch.tensor([0.8, 1.0, 1.3], **dd)
    got_vmap = vmap(eval_sparse)(en_batch, scale_batch)
    expected_vmap = torch.stack(
        [_inverse_en_model(e, s)(mol) for e, s in zip(en_batch, scale_batch)]
    )
    torch.testing.assert_close(got_vmap, expected_vmap, atol=1e-13, rtol=0)


########################################################################
# Transforms with one fixed list (weighted to break translational invariance)

torch.manual_seed(0)
NAT = 16
NUMBERS = torch.randint(1, 18, (NAT,))
POSITIONS = torch.rand(NAT, 3, dtype=torch.float64) * 9.0
WEIGHT = torch.rand(NAT, dtype=torch.float64)
STRUCTURE = Structure(numbers=NUMBERS, positions=POSITIONS)
MODEL = CNModel(count=ExpCount(), cutoff=25.0)
NBL = build_neighborlist(
    hydrogens(POSITIONS), cutoff=MODEL.cutoff, tile=8, capacity=128
)


def f_dense(positions: torch.Tensor) -> torch.Tensor:
    return (MODEL(STRUCTURE.replace(positions=positions)) * WEIGHT).sum()


def f_sparse(
    positions: torch.Tensor, mode: NeighborListMode = "graph"
) -> torch.Tensor:
    cn = MODEL(STRUCTURE.replace(positions=positions), pairs=NBL, mode=mode)
    return (cn * WEIGHT).sum()


@pytest.mark.parametrize(
    "order,tolerance", [(0, 1e-12), (1, 1e-12), (2, 1e-11)]
)
def test_jacrev_matches_dense_to_order(order: int, tolerance: float) -> None:
    """Value and nested `jacrev` (orders 0, 1, 2), sparse vs. dense."""
    dense, sparse = f_dense, f_sparse
    for _ in range(order):
        dense, sparse = jacrev(dense), jacrev(sparse)
    sparse_value = sparse(POSITIONS)
    assert torch.isfinite(
        sparse_value
    ).all()  # pyright: ignore[reportArgumentType]
    torch.testing.assert_close(
        sparse_value, dense(POSITIONS), atol=tolerance, rtol=0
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
    """Three nested derivatives through the padded list stay finite, non-zero,
    and match dense."""
    sparse = _third_derivative_contraction(f_sparse)
    dense = _third_derivative_contraction(f_dense)

    for sparse_order, dense_order in zip(sparse, dense):
        assert torch.isfinite(sparse_order).all()
        torch.testing.assert_close(
            sparse_order, dense_order, atol=1e-10, rtol=0
        )
    assert sparse[-1].abs().max() > 1e-6


########################################################################
# The "recompute" mode


def test_vmap_over_recompute_mode_raises() -> None:
    """`mode="recompute"` fails loudly under `vmap`."""
    batch = torch.stack([POSITIONS + 0.01 * k for k in range(3)])

    def f_recompute(positions: torch.Tensor) -> torch.Tensor:
        return f_sparse(positions, mode="recompute")

    with pytest.raises(
        RuntimeError, match="_NoopSaveInputs|saved tensor hooks"
    ):
        vmap(jacrev(f_recompute))(batch)


@pytest.mark.grad
def test_gradcheck_and_gradgradcheck_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-chunk `mode="recompute"` passes `dgradcheck` & `dgradgradcheck`."""
    set_chunk_size(monkeypatch, 16)

    def func(pos: torch.Tensor) -> torch.Tensor:
        return f_sparse(pos, mode="recompute")

    assert dgradcheck(func, POSITIONS.clone().requires_grad_(True))
    assert dgradgradcheck(func, POSITIONS.clone().requires_grad_(True))


########################################################################
# Empty systems and lists without pairs

EMPTY_CUTOFF = 5.0
EMPTY_DD: DD = {"device": DEVICE, "dtype": torch.double}

empty_structures: dict[str, Structure] = {
    "zero atoms": Structure(
        numbers=torch.empty(0, dtype=torch.long, device=DEVICE),
        positions=torch.empty(0, 3, **EMPTY_DD),
    ),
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
    """Empty atoms/pair lists return zeros with exact zero 1st & 2nd grads."""
    structure = empty_structures[name]
    nbl = build_neighborlist(structure, EMPTY_CUTOFF)
    assert nbl.idx_i.shape[0] == 0

    models = (
        (cn_d3, cn_d4, cn_eeq, cn_eeq_en) if name == "zero atoms" else (cn_d3,)
    )
    for base in models:
        model = base.replace(cutoff=EMPTY_CUTOFF)
        positions = structure.positions.clone().requires_grad_(True)
        target = structure.replace(positions=positions)

        cn = model(target, pairs=nbl, mode=mode)
        (first,) = torch.autograd.grad(
            (cn**2).sum(), positions, create_graph=True
        )
        (second,) = torch.autograd.grad(first.sum(), positions)

        dense = model(target)
        (dense_first,) = torch.autograd.grad((dense**2).sum(), positions)

        assert cn.shape == structure.numbers.shape
        assert (cn == 0).all() and (dense == 0).all()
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

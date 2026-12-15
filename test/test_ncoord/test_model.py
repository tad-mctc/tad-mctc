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
Tests of :class:`tad_mctc.ncoord.common.CNModel` that hold for every
evaluation path: the presets, call-time validation, the CN cap's numerics,
the per-element tables and their cache, and derivatives with respect to
model parameters. The plain molecular `__call__` serves as the vehicle.

Tests specific to one path live in the quadrant modules
(`test_dense_molecular.py`, `test_dense_periodic.py`,
`test_sparse_molecular.py`, `test_sparse_periodic.py`, and `test_sparse.py`
for both sparse geometries). Per-preset correctness against the mctc-lib
Fortran references lives in `test_reference.py` and `test_grad/`.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from torch.func import vmap
from torch.utils import _pytree as pytree

from tad_mctc.autograd import jacrev_matches_finite_diff
from tad_mctc.data import en as eneg
from tad_mctc.data import radii
from tad_mctc.data.structures import get_structure
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import defaults
from tad_mctc.ncoord.common import CNModel, cut_coordination_number
from tad_mctc.ncoord.count import ErfCount, ExpCount, GFN2Count
from tad_mctc.ncoord.d3 import cn_d3
from tad_mctc.ncoord.d4 import D4ENWeight, cn_d4
from tad_mctc.ncoord.eeq import ENDifference, cn_eeq, cn_eeq_en
from tad_mctc.ncoord.eeqbc import (
    cn_eeqbc2025,
    cn_eeqbc2025_en,
    cn_eeqbc_gxtb,
    cn_eeqbc_gxtb_en,
)
from tad_mctc.ncoord.gfn2 import cn_gfn2
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.tools.testing import requires_compile
from tad_mctc.tree import stack
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    compile_fullgraph,
    jacrev,
    load_batch,
    load_structure,
    run_compiled_or_skip,
)
from ._paths import bind_dense, bind_precomputed, bind_sparse
from .samples import MOLECULE_PAIR

# ---------------------------------------------------------------------------
# Call-time validation


def test_non_scalar_cn_max_raises() -> None:
    """A per-atom cap is rejected when the model is built, not on each
    call, and also for a variant made with `replace`."""
    with pytest.raises(ValueError, match="cn_max"):
        CNModel(count=ErfCount(), cutoff=5.0, cn_max=torch.tensor([1.0, 2.0]))

    with pytest.raises(ValueError, match="cn_max"):
        cn_eeq.replace(cn_max=torch.tensor([1.0, 2.0]))


# ---------------------------------------------------------------------------
# CN cap numerics


def test_cn_cap_tensor_matches_float() -> None:
    """A 0-d tensor `cn_max` must give the same cap as the equal Python
    float, on either device/dtype combination."""
    cn = torch.tensor([1.0, 5.0, 12.0], dtype=torch.double)

    capped_float = cut_coordination_number(cn, 8.0)
    capped_tensor = cut_coordination_number(cn, torch.tensor(8.0))

    assert torch.allclose(capped_float, capped_tensor)


def test_cn_cap_large_float_is_noop() -> None:
    """The `> 50` shortcut only applies to a plain Python number and
    disables the cap exactly."""
    cn = torch.tensor([1.0, 5.0, 100.0], dtype=torch.double)
    assert torch.equal(cut_coordination_number(cn, 100.0), cn)


def test_cn_cap_checks_is_not_none_not_truthiness() -> None:
    """A `cn_max` of exactly `0` is a valid (if degenerate) cap, not a
    falsy sentinel meaning "no cap" -- `CNModel` must test `is not None`."""
    model_zero_cap = CNModel(count=ErfCount(), cutoff=25.0, cn_max=0.0)
    numbers = torch.tensor([6, 1, 1, 1, 1])
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, -1.0, -1.0],
        ],
        dtype=torch.double,
    )
    structure = Structure(numbers=numbers, positions=positions)

    cn = model_zero_cap(structure)

    # `cut_coordination_number(cn, 0.0)` is finite and strictly below the
    # uncapped value for any positive `cn`, unlike an accidentally skipped
    # cap (`if self.cn_max:` would treat `0.0` as "no cap" and return `cn`
    # unmodified).
    uncapped = model_zero_cap.replace(cn_max=None)(structure)
    assert torch.isfinite(cn).all()
    assert torch.all(cn < uncapped)


# ---------------------------------------------------------------------------


def test_dispatch_without_pair_weight_skips_en() -> None:
    """`en` is only read when `pair_weight` is set (see `CNModel`'s own
    docstring), so evaluating a model with `pair_weight=None` must not
    resolve `en` -- not even build the tensor."""
    en_calls: list[tuple[torch.device | None, torch.dtype]] = []

    def en_table(
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        en_calls.append((device, dtype))
        return torch.arange(10, device=device, dtype=dtype)

    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.double
    )
    structure = Structure(numbers=numbers, positions=positions)
    model = CNModel(count=ErfCount(), cutoff=5.0, en=en_table)

    model(structure)

    assert en_calls == []


def test_dispatch_with_pair_weight_resolves_en_like_rcov() -> None:
    """With `pair_weight` set, `en` must be resolved on `positions`'
    device/dtype, same as `rcov`."""
    en_calls: list[tuple[torch.device | None, torch.dtype]] = []

    def en_table(
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        en_calls.append((device, dtype))
        return torch.arange(10, device=device, dtype=dtype)

    numbers = torch.tensor([1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.double
    )
    structure = Structure(numbers=numbers, positions=positions)
    model = CNModel(
        count=ErfCount(),
        cutoff=5.0,
        en=en_table,
        pair_weight=lambda en_i, en_j: en_i - en_j,
    )

    model(structure)

    assert en_calls == [(positions.device, positions.dtype)]


def test_table_cache_is_shared_across_replace() -> None:
    """The cache lives at function level, not on the `CNModel` instance, so
    `.replace()` copies (the documented way to get a different variant)
    share it rather than each rebuilding their own table."""
    calls: list[tuple[torch.device | None, torch.dtype]] = []

    def spy_table(
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        calls.append((device, dtype))
        return radii.COV_D3(device=device, dtype=dtype)

    model = CNModel(count=ErfCount(), cutoff=25.0, rcov=spy_table)
    other = model.replace(cutoff=40.0)

    numbers = torch.tensor([6, 1, 1, 1, 1])
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, -1.0, -1.0],
        ],
        dtype=torch.double,
    )
    structure = Structure(numbers=numbers, positions=positions)

    first = model(structure)
    second = other(structure)

    assert len(calls) == 1
    assert torch.allclose(first, second)


def _cached_tables() -> list[torch.Tensor]:
    """All tensors in the table cache, across tables, devices and dtypes."""
    from tad_mctc.data.table import _TABLE_CACHE

    return [
        t for per_table in _TABLE_CACHE.values() for t in per_table.values()
    ]


def test_table_cache_survives_cold_fill_under_vmap() -> None:
    """The first resolution of a `TableFunction` (a cold cache) happening
    *while* ``torch.func.vmap`` is tracing must cache a plain `Tensor`, not a
    functorch batched-tensor wrapper -- `radii.COV_D3()` builds a table with
    no data dependency on the vmapped argument, so it is never wrapped, but
    this pins that behaviour down as a regression test."""
    from tad_mctc.data.table import _TABLE_CACHE

    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    _TABLE_CACHE.clear()

    def f(scale: torch.Tensor) -> torch.Tensor:
        return cn_d3(structure) * scale

    batch = torch.tensor([1.0, 1.01, 1.02], dtype=torch.double)
    batched = vmap(f)(batch)
    looped = torch.stack([f(s) for s in batch])
    assert torch.allclose(batched, looped)

    assert len(_TABLE_CACHE) > 0
    for cached in _cached_tables():
        assert type(cached) is torch.Tensor

    # The cached tensor must remain usable in a plain eager call afterward.
    eager = cn_d3(structure)
    assert torch.allclose(eager, f(torch.tensor(1.0, dtype=torch.double)))


def test_table_cache_survives_cold_fill_under_jacrev() -> None:
    """A cold cache filled while ``torch.func.jacrev`` is active must cache
    the plain table, not the grad-tracking wrapper created at that level
    (`type()` does not tell them apart). Otherwise, a later Hessian, i.e. a
    different transform stack, fails with "INTERNAL ASSERT FAILED ...
    escaped?"."""
    from tad_mctc.data.table import _TABLE_CACHE

    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()

    def energy(p: torch.Tensor) -> torch.Tensor:
        return cn_d3(Structure(numbers=numbers, positions=p)).sum()

    hess = jacrev(jacrev(energy))

    _TABLE_CACHE.clear()
    first = hess(positions)

    assert len(_TABLE_CACHE) > 0
    for cached in _cached_tables():
        assert not getattr(torch._C, "_functorch").is_functorch_wrapped_tensor(
            cached
        )

    # A second Hessian and a plain call reuse the cached table.
    assert torch.allclose(hess(positions), first)
    assert torch.allclose(jacrev(energy)(positions), jacrev(energy)(positions))
    energy(positions)


@requires_compile
def test_table_cache_not_filled_under_compile() -> None:
    """A cold cache is left cold while `torch.compile(fullgraph=True)` is
    tracing (see `test_table_cache_cold_under_compiled_jacrev` for why), and
    the next eager call fills it with a plain `Tensor`."""
    from tad_mctc.data.table import _TABLE_CACHE

    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()

    _TABLE_CACHE.clear()
    torch._dynamo.reset()  # pylint: disable=protected-access

    def f(p: torch.Tensor) -> torch.Tensor:
        return cn_d3(Structure(numbers=numbers, positions=p))

    compiled_value = run_compiled_or_skip(f, positions)
    assert len(_TABLE_CACHE) == 0

    eager_value = f(positions)
    assert torch.allclose(compiled_value, eager_value)

    assert len(_TABLE_CACHE) > 0
    for cached in _cached_tables():
        assert type(cached) is torch.Tensor


@requires_compile
@pytest.mark.parametrize("warm", [False, True])
def test_table_cache_cold_under_compiled_jacrev(warm: bool) -> None:
    """`torch.compile(jacrev(...))` with a `TableFunction`. Filling a cold
    cache while tracing would make the table a graph output, which inside
    the transform is a functorch wrapper and fails to compile ("Cannot
    access storage of TensorWrapper"). Called directly rather than through
    `run_compiled_or_skip`, which would turn that failure into a skip."""
    from tad_mctc.data.table import _TABLE_CACHE

    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()

    def energy(p: torch.Tensor) -> torch.Tensor:
        return cn_d3(Structure(numbers=numbers, positions=p)).sum()

    grad = jacrev(energy)
    batch = torch.stack([positions, positions * 1.01])

    for fn, arg in ((grad, positions), (vmap(grad), batch)):
        _TABLE_CACHE.clear()
        torch._dynamo.reset()  # pylint: disable=protected-access
        if warm:
            energy(positions)

        compiled = compile_fullgraph(fn)(arg)
        assert torch.allclose(compiled, fn(arg))


# ---------------------------------------------------------------------------
# Tables: a tensor and its matching table function give the same result


def test_tensor_table_matches_table_function() -> None:
    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    as_function = CNModel(count=ErfCount(), cutoff=25.0, rcov=radii.COV_D3)
    as_tensor = CNModel(
        count=ErfCount(), cutoff=25.0, rcov=radii.COV_D3(dtype=torch.double)
    )

    assert torch.allclose(as_function(structure), as_tensor(structure))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_model_follows_input_dtype(dtype: torch.dtype) -> None:
    model = CNModel(count=ErfCount(), cutoff=25.0)
    numbers = torch.tensor([6, 1, 1, 1, 1])
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, -1.0, -1.0],
        ],
        dtype=dtype,
    )
    structure = Structure(numbers=numbers, positions=positions)
    assert model(structure).dtype == dtype


# ---------------------------------------------------------------------------
# `cn_max` as a tensor: matches the float preset and survives
# jacrev/vmap/compile


def test_cn_eeq_tensor_cn_max_matches_float() -> None:
    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    float_result = cn_eeq(structure)
    tensor_result = cn_eeq.replace(cn_max=torch.tensor(cn_eeq.cn_max))(
        structure
    )
    assert torch.allclose(float_result, tensor_result)


def test_cn_eeq_jacrev_wrt_cn_max_matches_finite_differences() -> None:
    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    def f(cn_max: torch.Tensor) -> torch.Tensor:
        return cn_eeq.replace(cn_max=cn_max)(structure)

    cn_max = torch.tensor(8.0, dtype=torch.double)
    assert jacrev_matches_finite_diff(f, cn_max)


def test_cn_eeq_vmap_over_cn_max() -> None:
    """`vmap` over a batch of `cn_max` values, obtained via `.replace()`
    inside the vmapped function, matches a plain Python loop -- for the
    dense (all-pairs) path."""
    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    cn_max_batch = torch.tensor([6.0, 8.0, 10.0], dtype=torch.double)

    def f(cn_max: torch.Tensor) -> torch.Tensor:
        return cn_eeq.replace(cn_max=cn_max)(structure)

    batched = vmap(f)(cn_max_batch)
    looped = torch.stack([f(c) for c in cn_max_batch])
    assert torch.allclose(batched, looped)


# ---------------------------------------------------------------------------
# `cn_d4`: jacrev with respect to the EN-weight parameters


def test_cn_d4_jacrev_wrt_k5_matches_finite_differences() -> None:
    sample = get_structure("mb16_43", "01")
    numbers = sample.numbers
    positions = sample.positions.double()
    structure = Structure(numbers=numbers, positions=positions)

    def f(k5: torch.Tensor) -> torch.Tensor:
        return cn_d4.replace(pair_weight=D4ENWeight(k5=k5))(structure).sum()

    k5 = torch.tensor(defaults.D4_K5, dtype=torch.double)
    assert jacrev_matches_finite_diff(f, k5)


# ---------------------------------------------------------------------------
# `cut_coordination_number`: exact formula and fullgraph compile


def test_cut_coordination_number_matches_log1p_formula() -> None:
    cn = torch.tensor([1.0, 5.0, 12.0], dtype=torch.double)
    cn_max = 8.0

    got = cut_coordination_number(cn, cn_max)
    want = torch.log1p(
        torch.exp(torch.tensor(cn_max, dtype=torch.double))
    ) - torch.log1p(torch.exp(torch.tensor(cn_max, dtype=torch.double) - cn))
    assert torch.allclose(got, want, atol=1e-12, rtol=0)


@requires_compile
def test_cut_coordination_number_compiles_fullgraph_with_tensor_cn_max() -> (
    None
):
    cn = torch.tensor([1.0, 5.0, 12.0], dtype=torch.double)
    cn_max = torch.tensor(8.0, dtype=torch.double)

    torch._dynamo.reset()  # pylint: disable=protected-access
    compiled_value = compile_fullgraph(cut_coordination_number)(cn, cn_max)
    assert torch.allclose(compiled_value, cut_coordination_number(cn, cn_max))


# ---------------------------------------------------------------------------
# EN-weighted presets: antisymmetry, zero-sum conservation, homonuclear zero

_EN_WEIGHTED_PRESETS: dict[str, CNModel] = {
    "cn_eeq_en": cn_eeq_en,
    "cn_eeqbc2025_en": cn_eeqbc2025_en,
    "cn_eeqbc_gxtb_en": cn_eeqbc_gxtb_en,
}


def test_endifference_antisymmetry() -> None:
    """`ENDifference` is antisymmetric and vanishes on equal inputs."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    en_i = torch.tensor([0.80, 1.30, 2.55, 3.98], **dd)
    en_j = torch.tensor([3.98, 2.20, 1.30, 0.80], **dd)
    weight = ENDifference()

    torch.testing.assert_close(
        weight(en_i, en_j),
        -weight(en_j, en_i),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        weight(en_i, en_i), torch.zeros_like(en_i), atol=0.0, rtol=0.0
    )


@pytest.mark.parametrize("preset_name", list(_EN_WEIGHTED_PRESETS))
def test_en_weighted_total_cn_vanishes(preset_name: str) -> None:
    """Antisymmetric EN-weighted CN sums to zero over symmetric pair
    enumeration (molecular, padded batch, and periodic; dense and sparse)."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = _EN_WEIGHTED_PRESETS[preset_name]
    zero = torch.tensor(0.0, **dd)

    for source in (("mb16_43", "01"), ("other", "AmF3")):
        mol = load_structure(*source, dd)
        for bind in (bind_dense, bind_sparse):
            cn = bind(model, mol)(mol)
            assert cn.abs().max() > 1e-2
            torch.testing.assert_close(cn.sum(), zero, atol=1e-13, rtol=0)

    batch = load_batch(MOLECULE_PAIR, dd)
    batch_zero = torch.zeros(batch.numbers.shape[0], **dd)
    for bind in (bind_dense, bind_sparse):
        cn_batch = bind(model, batch)(batch)
        torch.testing.assert_close(
            cn_batch.sum(dim=-1), batch_zero, atol=1e-13, rtol=0
        )
        assert bool((cn_batch[batch.numbers == 0] == 0.0).all())

    for source in (("other", "nacl"), ("other", "periodic_triclinic")):
        cell = load_structure(*source, dd)
        for bind in (bind_dense, bind_precomputed, bind_sparse):
            cn_cell = bind(model, cell)(cell)
            assert cn_cell.abs().max() > 1e-2
            torch.testing.assert_close(cn_cell.sum(), zero, atol=1e-13, rtol=0)


@pytest.mark.parametrize("preset_name", list(_EN_WEIGHTED_PRESETS))
def test_en_weighted_homonuclear_is_zero(preset_name: str) -> None:
    """Antisymmetric EN-weighted CN is identically zero on a homonuclear
    molecule."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = _EN_WEIGHTED_PRESETS[preset_name]
    cn = model(load_structure("other", "Li2", dd))
    torch.testing.assert_close(cn, torch.zeros_like(cn), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# EEQBC presets: Fr--Lr heavy-element boundary (Z=87..103)


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(cn_eeqbc2025, id="cn_eeqbc2025"),
        pytest.param(cn_eeqbc2025_en, id="cn_eeqbc2025_en"),
        pytest.param(cn_eeqbc_gxtb, id="cn_eeqbc_gxtb"),
        pytest.param(cn_eeqbc_gxtb_en, id="cn_eeqbc_gxtb_en"),
    ],
)
def test_eeqbc_heavy_elements_fr_to_lr(model: CNModel) -> None:
    """EEQBC presets evaluate Fr (Z=87) through Lr (Z=103) finitely and
    consistently across dense and sparse paths."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    structure = load_structure("f_block", "Fr_to_Lr", dd)
    assert structure.numbers.tolist() == list(range(87, 104))

    dense = model(structure)
    nbl = build_neighborlist(structure, model.cutoff)
    sparse = model(structure, pairs=nbl)

    assert dense.shape == (17,)
    assert bool(torch.isfinite(dense).all())
    torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Nested Node callables: `.to()`, cross-dtype calls, `jacrev`, and `vmap`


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


def test_cnmodel_node_callables_to() -> None:
    """`CNModel.to()` converts tensor leaves in `count` and `pair_weight`."""
    dd64: DD = {"device": DEVICE, "dtype": torch.double}
    model64 = _tensor_d4_model(dd64)
    model32 = model64.to(dtype=torch.float32)

    assert model32.dtype == torch.float32
    assert all(
        leaf.dtype == torch.float32 for leaf in pytree.tree_leaves(model32)
    )


@pytest.mark.parametrize("use_sparse", [False, True], ids=["dense", "sparse"])
def test_cnmodel_node_callables_cross_dtype(use_sparse: bool) -> None:
    """Cross-dtype `CNModel` calls follow `structure.positions.dtype`."""
    dd64: DD = {"device": DEVICE, "dtype": torch.double}
    mol64 = load_structure("other", "C2H4F+", dd64)
    mol32 = mol64.to(dtype=torch.float32)
    pairs64 = (
        build_neighborlist(mol64, cutoff=25.0, tile=4) if use_sparse else None
    )
    pairs32 = (
        build_neighborlist(mol32, cutoff=25.0, tile=4) if use_sparse else None
    )

    model64 = _tensor_d4_model(dd64)
    model32 = model64.to(dtype=torch.float32)

    # Evaluating a float64 model on a float32 structure keeps float32.
    out_from_64 = model64(mol32, pairs=pairs32)
    out_from_32 = model32(mol32, pairs=pairs32)
    assert out_from_64.dtype == torch.float32
    torch.testing.assert_close(out_from_64, out_from_32, atol=1e-6, rtol=0)

    # Evaluating a float32 model on a float64 structure upcasts to float64.
    out_upcast = model32(mol64, pairs=pairs64)
    assert out_upcast.dtype == torch.float64


@pytest.mark.parametrize("use_sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("model_kind", ["d4", "d3", "gfn2"])
def test_cnmodel_node_callables_jacrev(
    use_sparse: bool, model_kind: Literal["d4", "d3", "gfn2"]
) -> None:
    """
    `jacrev` directly over a `CNModel` differentiates tensor parameters inside
    `ErfCount`, `ExpCount`, `GFN2Count`, and `D4ENWeight` in dense and sparse
    paths.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = load_structure("other", "C2H4F+", dd)
    pairs = (
        build_neighborlist(mol, cutoff=cn_d4.cutoff, tile=4, capacity=64)
        if use_sparse
        else None
    )
    weight = torch.linspace(0.5, 1.5, mol.numbers.numel(), **dd)

    if model_kind == "d4":
        model = _tensor_d4_model(dd)
    elif model_kind == "d3":
        model = cn_d3.replace(count=ExpCount(kcn=torch.tensor(16.0, **dd)))
    else:
        model = cn_gfn2.replace(
            count=GFN2Count(
                ka=torch.tensor(10.0, **dd),
                kb=torch.tensor(20.0, **dd),
                r_shift=torch.tensor(2.0, **dd),
            )
        )

    def weighted_cn(m: CNModel) -> Tensor:
        return (m(mol, pairs=pairs) * weight).sum()

    def dense_weighted(m: CNModel) -> Tensor:
        return (m(mol) * weight).sum()

    grad_leaves = pytree.tree_leaves(jacrev(weighted_cn)(model))
    assert grad_leaves
    for grad in grad_leaves:
        assert torch.isfinite(grad).all()
        assert grad.abs().max().item() > 0.0

    if use_sparse:
        ref_leaves = pytree.tree_leaves(jacrev(dense_weighted)(model))
        for grad, want in zip(grad_leaves, ref_leaves):
            torch.testing.assert_close(grad, want, atol=1e-12, rtol=0)


@pytest.mark.parametrize("use_sparse", [False, True], ids=["dense", "sparse"])
def test_cnmodel_node_callables_vmap(use_sparse: bool) -> None:
    """
    `vmap` directly over stacked `CNModel`s batches tensor parameters inside
    `ErfCount` and `D4ENWeight` in both dense and sparse paths.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    mol = load_structure("other", "C2H4F+", dd)
    pairs = (
        build_neighborlist(mol, cutoff=cn_d4.cutoff, tile=4, capacity=64)
        if use_sparse
        else None
    )

    def eval_cn(model: CNModel) -> Tensor:
        return model(mol, pairs=pairs)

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

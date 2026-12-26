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
Test :mod:`tad_mctc.neighbor.pairs`: :class:`PairGeometry` and
:func:`sum_over_neighborlist` across molecules, shared cells, per-system
batched cells, autograd, ``vmap``, and ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
import torch
from torch.func import grad, vmap

from tad_mctc.autograd import native
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.ncoord import cn_d3
from tad_mctc.ncoord.common import sum_over_neighborlist as ncoord_sum
from tad_mctc.neighbor import (
    NeighborList,
    PairGeometry,
    TileTriangles,
    Triangles,
    add_rows,
    build_neighborlist,
    gather_rows,
)
from tad_mctc.neighbor import pairs as pairs_module
from tad_mctc.neighbor import sum_over_neighborlist
from tad_mctc.neighbor.trisum import triangle_sum
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import (
    NATIVE_BACKEND,
    compile_fullgraph,
    hydrogens,
    jacfwd,
    jacrev,
    load_batch,
    load_structure,
    nest_jac,
    run_compiled_or_skip,
    set_chunk_size,
)

DD_DOUBLE: DD = {"device": DEVICE, "dtype": torch.double}
SMALL_CHUNK = 37
ONE_CHUNK = 2**40


def _always_true(*_: Tensor) -> bool:
    return True


def _reference_r2(
    structure: Structure, idx_i: Tensor, idx_j: Tensor, shift: Tensor
) -> Tensor:
    flat_pos = structure.positions.reshape(-1, 3)
    diff = flat_pos[idx_j] - flat_pos[idx_i]
    if structure.lattice is not None:
        assert structure.periodic is not None
        active = torch.where(
            structure.periodic.unsqueeze(-1), structure.lattice, 0.0
        )
        if active.ndim == 2 or active.shape[0] == 1:
            cell = active.reshape(3, 3)
            diff = diff + shift.to(diff.dtype) @ cell
        else:
            nat = structure.positions.shape[-2]
            sys_idx = torch.div(idx_i.long(), nat, rounding_mode="trunc")
            cells = active.reshape(-1, 3, 3)[sys_idx]
            diff = diff + torch.einsum(
                "ni,nij->nj", shift.to(diff.dtype), cells
            )
    return (diff * diff).sum(-1)


def _batched_cells() -> Structure:
    return load_batch(
        [("other", "periodic_cubic"), ("other", "periodic_triclinic")],
        DD_DOUBLE,
    )


def _exp_pair_energy(
    geom: PairGeometry,
    idx_i: Tensor,
    idx_j: Tensor,
    mask: Tensor,
    shift: Tensor,
) -> tuple[Tensor, Tensor]:
    e = torch.where(
        mask, torch.exp(-0.2 * geom.distance_squared(idx_i, idx_j, shift)), 0.0
    )
    return e, e


@pytest.mark.compile
@pytest.mark.parametrize("kind", ["molecule", "cell", "batched_cells"])
def test_pair_geometry_with_phantom_and_sum(kind: str) -> None:
    """`PairGeometry` (direct and `pad_phantom=True`) + `sum_over_neighborlist`
    match reference across values, `jacrev`, `jacfwd`, `vmap`, and `compile`."""
    if kind == "molecule":
        structure = load_structure("mb16_43", "01", DD_DOUBLE)
    elif kind == "cell":
        structure = load_structure("other", "periodic_triclinic", DD_DOUBLE)
    else:
        structure = _batched_cells()

    nbl = build_neighborlist(structure, cutoff=5.0)
    real_i, real_j, real_shift = nbl.real_entries()
    torch.testing.assert_close(
        PairGeometry.from_structure(structure).distance_squared(
            real_i, real_j, real_shift
        ),
        _reference_r2(structure, real_i, real_j, real_shift),
        rtol=1e-13,
        atol=1e-13,
    )

    total_atoms = structure.positions.reshape(-1, 3).shape[0]

    def energy_sparse(positions: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(
            positions,
            lattice=structure.lattice,
            periodic=structure.periodic,
            pad_phantom=True,
        )

        return sum_over_neighborlist(
            nbl, partial(_exp_pair_energy, geom), positions.reshape(-1, 3)
        ).reshape(structure.numbers.shape)

    def energy_ref(positions: Tensor) -> Tensor:
        r2 = _reference_r2(
            structure.replace(positions=positions), real_i, real_j, real_shift
        )
        e = torch.exp(-0.2 * r2)
        out = positions.new_zeros(total_atoms)
        out = out.index_add(0, real_i.long(), e)
        out = out.index_add(0, real_j.long(), e)
        return out.reshape(structure.numbers.shape)

    pos = structure.positions
    torch.testing.assert_close(
        energy_sparse(pos), energy_ref(pos), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        jacrev(energy_sparse)(pos),
        jacrev(energy_ref)(pos),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        jacfwd(energy_sparse)(pos),
        jacfwd(energy_ref)(pos),
        rtol=1e-12,
        atol=1e-12,
    )

    batched = torch.stack([pos, 1.02 * pos])
    torch.testing.assert_close(
        vmap(energy_sparse)(batched),
        vmap(energy_ref)(batched),
        rtol=1e-12,
        atol=1e-12,
    )

    compiled = run_compiled_or_skip(energy_sparse, pos)
    torch.testing.assert_close(
        compiled, energy_ref(pos), rtol=1e-12, atol=1e-12
    )


@requires_compile
def test_compiled_graph_is_shared_by_list_sizes() -> None:
    """One symbolic graph serves every capacity after the first: a rebuilt
    list of another size does not recompile the pair sum."""
    from torch._dynamo.testing import CompileCounter

    structure = load_structure("mb16_43", "01", DD_DOUBLE)
    npair = int(build_neighborlist(structure, cutoff=5.0).mask.sum())

    def energy(positions: Tensor, nbl: NeighborList) -> Tensor:
        geom = PairGeometry.from_positions(positions, pad_phantom=True)
        return sum_over_neighborlist(
            nbl, partial(_exp_pair_energy, geom), positions
        )

    counter = CompileCounter()
    compiled = torch.compile(energy, backend=counter, fullgraph=True)
    for extra in (0, 5, 40, 300, 5000):
        nbl = build_neighborlist(structure, cutoff=5.0, capacity=npair + extra)
        torch.testing.assert_close(
            compiled(structure.positions, nbl),
            energy(structure.positions, nbl),
            rtol=1e-12,
            atol=1e-12,
        )

    # the first size is compiled as a constant, the second one symbolically
    assert counter.frame_count == 2


def test_pair_geometry_validation_and_reexport() -> None:
    """Bad coordinate shapes / modes raise; `ncoord.common` re-exports walk."""
    with pytest.raises(ValueError, match="positions"):
        PairGeometry.from_positions(torch.zeros(4, 2, **DD_DOUBLE))
    with pytest.raises(ValueError, match="periodic"):
        PairGeometry.from_positions(
            torch.zeros(4, 3, **DD_DOUBLE), lattice=torch.eye(3, **DD_DOUBLE)
        )
    assert ncoord_sum is sum_over_neighborlist

    mol = load_structure("mb16_43", "SiH4", DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=5.0)

    def one_per_pair(
        idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
    ) -> tuple[Tensor, Tensor]:
        ones = mask.to(mol.positions.dtype)
        return ones, ones

    with pytest.raises(ValueError, match="mode"):
        sum_over_neighborlist(
            nbl, one_per_pair, mol.positions, mode="bogus"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="positions"):
        sum_over_neighborlist(nbl, one_per_pair, mol.positions.unsqueeze(0))
    with pytest.raises(ValueError, match="positions"):
        sum_over_neighborlist(nbl, one_per_pair, torch.zeros(5, 2, **DD_DOUBLE))


@pytest.mark.parametrize("mode", ["graph", "recompute"])
def test_sum_over_neighborlist_chunking_and_autograd(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Multi-chunk `sum_over_neighborlist` matches one chunk (value & grad) in
    both `"graph"` and `"recompute"` modes."""
    mol = load_structure("mb16_43", "01", DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=10.0)
    w = torch.linspace(0.5, 1.5, mol.positions.shape[0], **DD_DOUBLE)

    def eval_val_grad(chunk: int) -> tuple[Tensor, Tensor]:
        set_chunk_size(monkeypatch, chunk)
        pos = mol.positions.clone().requires_grad_(True)
        geom = PairGeometry.from_positions(pos, pad_phantom=True)

        out = sum_over_neighborlist(
            nbl, partial(_exp_pair_energy, geom), pos, mode=mode  # type: ignore[arg-type]
        )
        (g,) = torch.autograd.grad((out * w).sum(), pos)
        return out.detach(), g

    v1, g1 = eval_val_grad(ONE_CHUNK)
    v2, g2 = eval_val_grad(SMALL_CHUNK)
    torch.testing.assert_close(v2, v1, atol=1e-12, rtol=0)
    torch.testing.assert_close(g2, g1, atol=1e-12, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_sum_over_neighborlist_compile_uses_one_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `torch.compile(fullgraph=True)`, `"graph"` fuses into 1 chunk."""
    mol = load_structure("mb16_43", "01", DD_DOUBLE)
    nbl = build_neighborlist(mol, cutoff=10.0)
    set_chunk_size(monkeypatch, SMALL_CHUNK)
    calls: list[int] = []

    def fn(positions: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(positions, pad_phantom=True)

        def contrib(
            idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
        ) -> tuple[Tensor, Tensor]:
            calls.append(1)
            return _exp_pair_energy(geom, idx_i, idx_j, mask, shift)

        return sum_over_neighborlist(nbl, contrib, positions)

    compiled = compile_fullgraph(fn, backend="aot_eager")(mol.positions)
    assert len(calls) == 1
    torch.testing.assert_close(compiled, fn(mol.positions), atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["graph", "recompute"])
@pytest.mark.parametrize("kind", ["empty_pairs", "zero_atoms"])
def test_sum_over_neighborlist_empty_preserves_zero_grad(
    mode: str, kind: str
) -> None:
    """Zero-pair lists and 0-atom inputs stay attached with exact zero grad."""
    pos0 = (
        torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], **DD_DOUBLE)
        if kind == "empty_pairs"
        else torch.empty(0, 3, **DD_DOUBLE)
    )
    nbl = build_neighborlist(hydrogens(pos0), cutoff=5.0)
    assert nbl.idx_i.shape[0] == 0

    pos = pos0.clone().requires_grad_(True)
    geom = PairGeometry.from_positions(pos, pad_phantom=True)

    out = sum_over_neighborlist(
        nbl, partial(_exp_pair_energy, geom), pos, mode=mode  # type: ignore[arg-type]
    )
    (grad,) = torch.autograd.grad((out**2).sum(), pos)
    assert out.shape == (pos0.shape[0],)
    assert (out == 0).all() and (grad == 0).all()


def test_pair_geometry_masks_inactive_nonfinite_lattice_rows() -> None:
    """Inactive rows (including NaN/Inf) are masked to zero."""
    pos = torch.zeros(4, 3, **DD_DOUBLE)
    lat_nan = torch.tensor(
        [
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [float("nan"), float("inf"), 1e10],
        ],
        **DD_DOUBLE,
    )
    per = torch.tensor([True, True, False], device=DEVICE)

    for lattice in (lat_nan, lat_nan.unsqueeze(0)):
        geom = PairGeometry.from_positions(pos, lattice=lattice, periodic=per)
        assert geom.shared_lattice is not None
        assert geom.system_lattice_columns is None
        assert torch.isfinite(geom.shared_lattice).all()
        assert torch.equal(geom.shared_lattice[2], torch.zeros(3, **DD_DOUBLE))


def _three_pair_cases() -> (
    dict[
        str, tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]
    ]
):
    """Positions, int64 indices, shifts, lattice, periodic for 3 cases."""
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    positions = torch.randn(6, 3, generator=generator, **DD_DOUBLE)
    idx_i = torch.randint(0, 6, (40,), generator=generator)
    idx_j = torch.randint(0, 6, (40,), generator=generator)
    shift = torch.randint(-2, 3, (40, 3), generator=generator).short()
    zero_shift = torch.zeros_like(shift)
    cell = torch.tensor(
        [[5.0, 0.3, 0.0], [0.2, 6.0, 0.4], [0.0, 0.1, 7.0]], **DD_DOUBLE
    )
    per = torch.tensor([True, True, True], device=DEVICE)
    return {
        "molecule": (positions, idx_i, idx_j, zero_shift, None, None),
        "shared_cell": (positions, idx_i, idx_j, shift, cell, per),
        "cell_per_system": (
            positions,
            idx_i,
            idx_j,
            shift,
            torch.stack([cell, 1.5 * cell]),
            per.expand(2, 3),
        ),
    }


def _row_distance_squared(
    positions: Tensor,
    idx_i: Tensor,
    idx_j: Tensor,
    shift: Tensor,
    lattice: Tensor | None,
) -> Tensor:
    """Reference row-gather formula."""
    difference = positions.index_select(0, idx_j) - positions.index_select(
        0, idx_i
    )
    if lattice is not None:
        if lattice.ndim == 2:
            difference = difference + shift.to(positions.dtype) @ lattice
        else:
            cells = lattice.index_select(0, idx_i // 3)
            difference = difference + (
                shift.to(positions.dtype).unsqueeze(-2) @ cells
            ).squeeze(-2)
    x, y, z = difference[..., 0], difference[..., 1], difference[..., 2]
    return x * x + y * y + z * z


@pytest.mark.compile
@pytest.mark.parametrize("case", ["molecule", "shared_cell", "cell_per_system"])
def test_pair_geometry_int32_matches_int64_across_transforms(
    case: str,
) -> None:
    """
    Column-wise ``PairGeometry.distance_squared`` matches the row formula
    and produces identical bits for ``int32`` and ``int64`` indices across
    eager, ``jacrev``, ``jacfwd``, ``vmap``, ``compile``, and compiled
    ``jacrev``.
    """
    positions, idx_i, idx_j, shift, lattice, periodic = _three_pair_cases()[
        case
    ]

    def eval_with(i: Tensor, j: Tensor, pos: Tensor) -> Tensor:
        geom = PairGeometry.from_positions(
            pos, lattice=lattice, periodic=periodic, atoms_per_system=3
        )
        return geom.distance_squared(i, j, shift)

    def f_int32(pos: Tensor) -> Tensor:
        return eval_with(idx_i.int(), idx_j.int(), pos)

    def f_int64(pos: Tensor) -> Tensor:
        return eval_with(idx_i, idx_j, pos)

    ref = _row_distance_squared(positions, idx_i, idx_j, shift, lattice)
    got32 = f_int32(positions)
    got64 = f_int64(positions)
    assert torch.equal(got32, got64)
    if case == "molecule":
        assert torch.equal(got32, ref)
    else:
        torch.testing.assert_close(got32, ref, rtol=1e-14, atol=1e-14)

    rev32, rev64 = jacrev(f_int32)(positions), jacrev(f_int64)(positions)
    fwd32, fwd64 = jacfwd(f_int32)(positions), jacfwd(f_int64)(positions)
    assert torch.equal(rev32, rev64)
    assert torch.equal(fwd32, fwd64)
    torch.testing.assert_close(rev32, fwd32, rtol=1e-12, atol=1e-12)

    batch = torch.stack([positions, 1.1 * positions, positions + 0.3])
    expected_vmap = torch.stack([f_int32(p) for p in batch])
    assert torch.equal(vmap(f_int32)(batch), expected_vmap)

    compiled = run_compiled_or_skip(f_int32, positions)
    torch.testing.assert_close(compiled, got32, rtol=1e-14, atol=0)

    compiled_jac = run_compiled_or_skip(torch.func.jacrev(f_int32), positions)
    torch.testing.assert_close(compiled_jac, rev32, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("case", ["shared_cell", "cell_per_system"])
def test_pair_geometry_lattice_gradients_match_reference(case: str) -> None:
    """Chained ``addcmul`` translation matches matrix-product lattice gradients."""
    positions, idx_i, idx_j, shift, lattice, periodic = _three_pair_cases()[
        case
    ]
    assert lattice is not None
    lattice = lattice.clone().requires_grad_(True)

    geom = PairGeometry.from_positions(
        positions, lattice=lattice, periodic=periodic, atoms_per_system=3
    )
    got = geom.distance_squared(idx_i.int(), idx_j.int(), shift)
    ref = _row_distance_squared(positions, idx_i, idx_j, shift, lattice)
    torch.testing.assert_close(got, ref, rtol=1e-14, atol=1e-14)

    (g_got,) = torch.autograd.grad(got.sum(), lattice)
    (g_ref,) = torch.autograd.grad(ref.sum(), lattice)
    torch.testing.assert_close(g_got, g_ref, rtol=1e-13, atol=1e-13)


def test_gather_rows_is_index_select_in_eager() -> None:
    table = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    assert torch.equal(gather_rows(table, index), table.index_select(0, index))
    assert torch.equal(gather_rows(table[:, 0], index), table[:, 0][index])


@pytest.mark.parametrize(
    "has_bug,beyond", [(True, False), (True, True), (False, False)]
)
def test_gather_rows_compiling_dispatch(
    monkeypatch: pytest.MonkeyPatch, has_bug: bool, beyond: bool
) -> None:
    """All tracing branches match eager values."""
    monkeypatch.setattr(
        pairs_module, "_COMPILED_INDEX_SELECT_JACREV_BUG", has_bug
    )
    monkeypatch.setattr(pairs_module, "is_compiling", _always_true)
    if beyond:
        monkeypatch.setattr(
            pairs_module, "_traces_beyond_gradient", _always_true
        )

    table = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    assert torch.equal(gather_rows(table, index), table[index])


@requires_compile
def test_compiled_gather_rows_gradient() -> None:
    """``torch.compile(jacrev(f))`` of an ``index_select`` is wrong on
    PyTorch 2.5 to 2.13: every row came out as the sum of all rows."""
    x = torch.arange(1.0, 5.0, **DD_DOUBLE)
    index = torch.tensor([3, 2, 1, 0], device=DEVICE)

    def f(p: Tensor) -> Tensor:
        return gather_rows(p, index) ** 2

    expected = torch.flip(torch.diag(2 * x.flip(0)), (1,))
    assert torch.equal(torch.func.jacrev(f)(x), expected)
    result = run_compiled_or_skip(torch.func.jacrev(f), x)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("beyond", [False, True])
def test_add_rows(monkeypatch: pytest.MonkeyPatch, beyond: bool) -> None:
    """Rows are added up as with `index_add`, also while tracing a higher
    derivative."""
    if beyond:
        monkeypatch.setattr(
            pairs_module, "_traces_beyond_gradient", _always_true
        )

    total = torch.ones((4, 3), **DD_DOUBLE)
    index = torch.tensor([3, 3, 0, 2], device=DEVICE)
    rows = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3)

    expected = total.index_add(0, index, rows)
    assert torch.equal(add_rows(total, index, rows), expected)
    assert torch.equal(add_rows(total[:, 0], index, rows[:, 0]), expected[:, 0])
    assert (total == 1.0).all()


def _doubled_beyond_gradient(x: Tensor) -> Tensor:
    """``x**3``, but twice as much if more than a gradient is compiled."""
    return 2.0 * x**3 if pairs_module._traces_beyond_gradient(x) else x**3


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "modes, factor",
    [("", 1.0), ("r", 1.0), ("rr", 2.0), ("f", 2.0), ("rf", 2.0)],
)
def test_traces_beyond_gradient(modes: str, factor: float) -> None:
    """Compiled code knows if it is a part of more than a gradient."""
    x = torch.tensor(1.2, **DD_DOUBLE)
    derivative = nest_jac(_doubled_beyond_gradient, modes)
    torch.testing.assert_close(
        compile_fullgraph(derivative)(x), factor * derivative(x)
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_traces_beyond_gradient_outside() -> None:
    """Mapped functions and derivatives of the caller count, too."""
    x = torch.tensor([1.2, 0.7], **DD_DOUBLE)
    mapped = compile_fullgraph(vmap(_doubled_beyond_gradient))
    torch.testing.assert_close(mapped(x), 2.0 * x**3)

    # A graph with its backward pass is a gradient, that of a gradient is not.
    leaf = x[0].clone().requires_grad_(True)
    value = compile_fullgraph(_doubled_beyond_gradient)(leaf)
    torch.testing.assert_close(value, x[0] ** 3)
    slope = compile_fullgraph(jacrev(_doubled_beyond_gradient))(leaf)
    torch.testing.assert_close(slope, 6.0 * x[0] ** 2)

    compiled = compile_fullgraph(_doubled_beyond_gradient, backend="eager")
    torch.testing.assert_close(compiled(x), x**3)
    with torch.autograd.forward_ad.dual_level():
        torch.testing.assert_close(compiled(x), 2.0 * x**3)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "order", ["third", "one_input", "jacobian", "hessian", "hessian_along_line"]
)
def test_native_derivatives_of_rows(order: str) -> None:
    """Derivatives through lookups and sums of rows are right in native code, in
    which those of `index_select`, `table[index]` and `index_add` are not."""
    if order != "third" and native._NATIVE_CODE_BUGS:
        pytest.skip("Forward mode can crash native code before PyTorch 2.14.")

    index_in = torch.tensor([3, 0, 1, 3, 2, 3], device=DEVICE)
    index_out = torch.tensor([0, 1, 1, 2, 3, 0], device=DEVICE)

    def rows(x: Tensor) -> Tensor:
        looked = torch.sin(gather_rows(x, index_in)) * gather_rows(x, index_out)
        return add_rows(looked.new_zeros((4, 3)), index_out, looked)

    x = torch.arange(12.0, **DD_DOUBLE).reshape(4, 3) / 7.0

    def stretched(factor: Tensor) -> Tensor:
        return rows(factor * x)

    def energy(x: Tensor) -> Tensor:
        return (rows(x) ** 3).sum()

    def stretched_gradient(factor: Tensor) -> Tensor:
        return jacrev(energy)(factor * x)

    factor = torch.tensor(1.1, **DD_DOUBLE)
    derivative, at = {
        "third": (jacrev(jacrev(grad(energy))), x),
        "one_input": (jacfwd(stretched), factor),
        "jacobian": (jacfwd(rows), x),
        "hessian": (jacfwd(jacrev(energy)), x),
        "hessian_along_line": (jacfwd(stretched_gradient), factor),
    }[order]

    compiled = run_compiled_or_skip(derivative, at, backend=NATIVE_BACKEND)
    torch.testing.assert_close(compiled, derivative(at), rtol=1e-12, atol=1e-12)


def _build_index(
    kind: str, structure: Structure
) -> NeighborList | Triangles | TileTriangles:
    """List of the pairs, triangles or tiles within 8 Bohr."""
    if kind == "tiles":
        return TileTriangles.build(structure, 8.0).materialize_triples()

    pairs = build_neighborlist(structure, 8.0)
    return pairs if kind == "pairs" else Triangles.build(pairs)


def _check_index(
    positions: Tensor,
    *,
    structure: Structure,
    index: NeighborList | Triangles | TileTriangles,
) -> Tensor:
    """Use a list with the check that needs a structure."""
    index.check_compatible(structure.replace(positions=positions), 8.0)
    return positions.sum()


def _count_pairs(
    _i: Tensor, _j: Tensor, mask: Tensor, _shift: Tensor
) -> tuple[Tensor, Tensor]:
    return mask.double(), mask.double()


def _count_triangles(sides: Any, _vertices: Any, _params: Any) -> Tensor:
    return sides[0][0] * sides[1][0] * sides[2][0]


def _sum_over_index(
    positions: Tensor,
    *,
    structure: Structure,
    index: NeighborList | Triangles | TileTriangles,
) -> Tensor:
    """Sum over a list directly, which does not need the structure."""
    del structure
    if isinstance(index, NeighborList):
        flat = positions.reshape(-1, 3)
        counts = sum_over_neighborlist(index, _count_pairs, flat)
    else:
        ones = positions.new_ones(index.entry_shape)
        counts = triangle_sum(index, _count_triangles, (ones,))
    return counts.sum() * positions.sum()


@pytest.mark.parametrize("use", [_check_index, _sum_over_index])
@pytest.mark.parametrize("kind", ["pairs", "triangles", "tiles"])
def test_native_check(
    monkeypatch: pytest.MonkeyPatch, kind: str, use: Callable[..., Tensor]
) -> None:
    """Lists of all kinds and the sums over them refuse native code for several
    systems and in forward mode before PyTorch 2.14, but not for one system and
    its gradient."""
    monkeypatch.setattr(native, "_NATIVE_CODE_BUGS", True)
    monkeypatch.setattr(native, "compiles_natively", _always_true)

    dd: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    single = load_structure("mb16_43", "SiH4", dd)
    one = pack_structures([single])
    use(one.positions, structure=one, index=_build_index(kind, one))

    used = partial(use, structure=single, index=_build_index(kind, single))
    jacrev(jacrev(used))(single.positions)
    with pytest.raises(RuntimeError, match="Before PyTorch 2.14"):
        jacfwd(used)(single.positions)
    with pytest.raises(RuntimeError, match="Before PyTorch 2.14"):
        vmap(used)(one.positions)

    batch = pack_structures([single, single])
    index = _build_index(kind, batch)
    with pytest.raises(RuntimeError, match="Before PyTorch 2.14"):
        use(batch.positions, structure=batch, index=index)


def _energy_of_batch(
    positions: Tensor, *, structure: Structure, pairs: NeighborList
) -> Tensor:
    """Coordination numbers next to values per atom times one per system."""
    weights = 0.1 * structure.numbers
    size = positions.square().sum((-2, -1)).sqrt().unsqueeze(-1)
    counts = cn_d3(structure.replace(positions=positions), pairs)

    scaled = torch.tanh(weights * size)
    local = weights * torch.sqrt(counts + 0.1)
    return torch.stack((scaled, local)).square().sum()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.skipif(NATIVE_BACKEND != "inductor", reason="No C++ compiler.")
def test_native_batch() -> None:
    """The gradient of a batch is right in native code, or refused if the sums
    over the pairs can be read before they are complete."""
    batch = load_batch([("mb16_43", "SiH4"), ("mb16_43", "01")], DD_DOUBLE)
    pairs = build_neighborlist(batch, 40.0)
    gradient = jacrev(partial(_energy_of_batch, structure=batch, pairs=pairs))

    if native._NATIVE_CODE_BUGS and batch.positions.device.type == "cpu":
        with pytest.raises(Exception, match="Before PyTorch 2.14"):
            run_compiled_or_skip(
                gradient, batch.positions, backend=NATIVE_BACKEND
            )
        return

    compiled = run_compiled_or_skip(
        gradient, batch.positions, backend=NATIVE_BACKEND
    )
    torch.testing.assert_close(
        compiled, gradient(batch.positions), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "threads,expected",
    [
        pytest.param(1, pairs_module._CHUNK_SIZE_CPU_PER_THREAD, id="t1"),
        pytest.param(4, 4 * pairs_module._CHUNK_SIZE_CPU_PER_THREAD, id="t4"),
        pytest.param(64, pairs_module._CHUNK_SIZE_CPU_MAX, id="t64-capped"),
    ],
)
def test_chunk_size_scales_with_cpu_threads(
    monkeypatch: pytest.MonkeyPatch, threads: int, expected: int
) -> None:
    """CPU chunk size scales with thread count, caps, and differs on meta."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    assert (
        pairs_module._chunk_size(torch.empty(1, device="cpu"), capacity=100)
        == expected
    )
    assert (
        pairs_module._chunk_size(torch.empty(1, device="meta"), capacity=100)
        == pairs_module._CHUNK_SIZE_GPU
    )


def test_chunk_size_under_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While compiling, ``"graph"`` takes one chunk and ``"recompute"`` falls
    back to ``_CHUNK_SIZE_CPU_PER_THREAD`` without querying threads."""

    def fail_if_called() -> int:
        raise AssertionError("get_num_threads must not run while compiling")

    monkeypatch.setattr(torch, "get_num_threads", fail_if_called)
    monkeypatch.setattr(pairs_module, "is_compiling", _always_true)
    cpu = torch.empty(1, device="cpu")
    assert pairs_module._chunk_size(cpu, capacity=500, mode="graph") == 500
    assert pairs_module._chunk_size(cpu, capacity=0, mode="graph") == 1
    assert (
        pairs_module._chunk_size(cpu, capacity=500, mode="recompute")
        == pairs_module._CHUNK_SIZE_CPU_PER_THREAD
    )

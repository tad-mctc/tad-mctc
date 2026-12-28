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
`CNModel` with `pairs=nbl` across molecular and periodic geometries:
call-time compatibility checks, batched periodic cells, and multi-chunk parity.
Molecular-specific checks live in `test_sparse_molecular.py`; Fortran reference
agreement lives in `test_reference.py` and `test_grad/`.
"""

from __future__ import annotations

import pytest
import torch
from torch.func import vmap

from tad_mctc.autograd import dgradcheck
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.ncoord import (
    ErfCount,
    _sparse,
    cn_d3,
    cn_d4,
    cn_eeq_en,
    cn_eeqbc2025,
)
from tad_mctc.ncoord.common import CNModel
from tad_mctc.neighbor.images import build_periodic_shifts
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import jacrev, load_structure, set_chunk_size
from .samples import PLACEHOLDER, bulk_and_slab, carbon_pair


def _dimer(dd: DD) -> Structure:
    """Two hydrogen atoms one Bohr apart, the smallest valid molecule."""
    numbers = torch.tensor([1, 1], device=dd["device"])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        device=dd["device"],
        dtype=dd["dtype"],
    )
    return Structure(numbers=numbers, positions=positions)


def _cloud(nat: int, dd: DD) -> Structure:
    """`nat` atoms scattered over a ~24 Bohr box, so that a 6 Bohr cutoff
    leaves many but far from all pairs."""
    generator = torch.Generator(device=dd["device"]).manual_seed(1)
    positions = torch.randn(
        nat, 3, device=dd["device"], dtype=dd["dtype"], generator=generator
    )
    numbers = torch.randint(
        1, 10, (nat,), device=dd["device"], generator=generator
    )
    return Structure(numbers=numbers, positions=positions * 12.0)


def test_pairs_can_be_passed_positionally() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = CNModel(count=ErfCount(), cutoff=5.0)
    structure = _dimer(dd)
    nbl = build_neighborlist(structure, model.cutoff)

    assert torch.equal(model(structure, nbl), model(structure, pairs=nbl))


def test_unknown_mode_raises() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = CNModel(count=ErfCount(), cutoff=5.0)
    structure = _dimer(dd)
    nbl = build_neighborlist(structure, model.cutoff)

    with pytest.raises(ValueError, match="mode"):
        model(structure, pairs=nbl, mode="not-a-mode")  # type: ignore[arg-type]


@pytest.mark.parametrize("numbers", [[6, 110], [110, 6]])
def test_element_beyond_the_parameters_raises(numbers: list[int]) -> None:
    """An element without parameters raises, whichever atom of a pair it is,
    instead of taking the parameters of another pair."""
    dd: DD = {"device": torch.device("cpu"), "dtype": torch.double}
    structure = _dimer(dd).replace(
        numbers=torch.tensor(numbers, device=dd["device"])
    )
    nbl = build_neighborlist(structure, cn_eeqbc2025.cutoff)

    for pairs in (None, nbl):
        with pytest.raises(IndexError):
            cn_eeqbc2025(structure, pairs)


@pytest.mark.parametrize("source", ["none", "shifts"])
def test_recompute_without_list_raises(source: str) -> None:
    """`mode="recompute"` chunks a neighbour list's pair loop, so it has
    nothing to apply to for the all-pairs paths."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = CNModel(count=ErfCount(), cutoff=5.0)
    cell = load_structure("other", "periodic_cubic", dd)
    assert cell.lattice is not None and cell.periodic is not None
    pairs = (
        None
        if source == "none"
        else build_periodic_shifts(
            cell.lattice, cell.periodic, cutoff=model.cutoff
        )
    )

    with pytest.raises(ValueError, match="NeighborList"):
        model(cell, pairs=pairs, mode="recompute")


def test_incompatible_list_raises() -> None:
    """Incompatible list shape, lattice presence, cutoff, or overflow raises."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = CNModel(count=ErfCount(), cutoff=6.0)

    single = _dimer(dd)
    nbl_single = build_neighborlist(single, model.cutoff)
    batch = Structure(
        numbers=single.numbers.repeat(2, 1),
        positions=single.positions.repeat(2, 1, 1),
    )
    with pytest.raises(ValueError, match="shape"):
        model(batch, pairs=nbl_single)

    periodic = load_structure("other", "periodic_cubic", dd)
    molecule = periodic.replace(lattice=None, periodic=None)
    with pytest.raises(ValueError, match="lattice"):
        model(molecule, pairs=build_neighborlist(periodic, model.cutoff))
    with pytest.raises(ValueError, match="molecular list"):
        model(periodic, pairs=build_neighborlist(molecule, model.cutoff))

    cloud = _cloud(150, dd)
    with pytest.raises(ValueError, match="cutoff"):
        model(cloud, pairs=build_neighborlist(cloud, model.cutoff / 2))

    full = build_neighborlist(cloud, model.cutoff, tile=16)
    npair = int(full.mask.sum().item())
    assert npair > 8
    overflowed = build_neighborlist(
        cloud, model.cutoff, tile=16, capacity=npair // 2
    )
    assert overflowed.overflow is True
    with pytest.raises(ValueError, match="overflow"):
        model(cloud, pairs=overflowed)

    generous = build_neighborlist(
        cloud, model.cutoff, tile=16, capacity=npair + 64
    )
    assert generous.overflow is False
    model(cloud, pairs=generous)


def test_list_built_for_other_periodic_axes_raises() -> None:
    """A slab evaluated with a 3D-periodic list is rejected."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    lattice = torch.diag(
        torch.tensor([4.0, 4.0, PLACEHOLDER], device=DEVICE, dtype=torch.double)
    )
    slab = carbon_pair(dd, lattice, [True, True, False])
    all_axes = torch.tensor([True, True, True], device=DEVICE)
    nbl = build_neighborlist(slab.replace(periodic=all_axes), cn_d3.cutoff)

    with pytest.raises(ValueError, match="periodic_axes"):
        cn_d3(slab, pairs=nbl)

    own_axes = build_neighborlist(slab, cn_d3.cutoff)
    assert torch.allclose(
        cn_d3(slab, pairs=own_axes), cn_d3(slab), atol=1e-11, rtol=0
    )


def test_batched_cells_sparse_matches_dense() -> None:
    """Per-system batched cells and shared `(1, 3, 3)` cells match dense."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    model = CNModel(count=ErfCount(), cutoff=25.0)

    batch = bulk_and_slab(dd)
    nbl = build_neighborlist(batch, model.cutoff)
    assert torch.allclose(
        model(batch, pairs=nbl), model(batch), atol=1e-11, rtol=0
    )

    cell = load_structure("other", "periodic_cubic", dd)
    assert cell.lattice is not None and cell.periodic is not None
    shared = pack_structures([cell, cell, cell]).replace(
        lattice=cell.lattice.unsqueeze(0), periodic=cell.periodic
    )
    nbl_shared = build_neighborlist(shared, model.cutoff)
    assert torch.allclose(
        model(shared, pairs=nbl_shared), model(shared), atol=1e-11, rtol=0
    )


@pytest.mark.parametrize("model", [cn_d4, cn_eeq_en], ids=["d4", "eeq_en"])
@pytest.mark.parametrize("kind", ["molecule", "shared_cell", "bulk_and_slab"])
def test_sparse_multichunk_matches_one_chunk(
    monkeypatch: pytest.MonkeyPatch, model: CNModel, kind: str
) -> None:
    """Multi-chunk sparse CN matches single-chunk values and position/lattice grads."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    if kind == "molecule":
        structure = load_structure("mb16_43", "01", dd)
    elif kind == "shared_cell":
        structure = load_structure("other", "periodic_triclinic", dd)
    else:
        structure = bulk_and_slab(dd)
    nbl = build_neighborlist(structure, cutoff=model.cutoff)

    def eval_with_grads(chunk: int) -> list[Tensor]:
        set_chunk_size(monkeypatch, chunk)
        pos = structure.positions.clone().requires_grad_(True)
        inputs = [pos]
        lat = None
        if structure.lattice is not None:
            lat = structure.lattice.clone().requires_grad_(True)
            inputs.append(lat)
        cn = model(structure.replace(positions=pos, lattice=lat), nbl)
        w = torch.linspace(0.5, 1.5, cn.numel(), **dd).reshape(cn.shape)
        grads = torch.autograd.grad((cn * w).sum(), inputs)
        return [cn.detach(), *grads]

    expected = eval_with_grads(2**40)
    actual = eval_with_grads(37)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0)


def test_sparse_multichunk_vmap_jacrev_matches_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``vmap(jacrev(...))`` through multiple sparse chunks matches a Python loop."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    set_chunk_size(monkeypatch, 37)
    structure = load_structure("mb16_43", "01", dd)
    nbl = build_neighborlist(structure, cutoff=cn_d4.cutoff, skin=1.0)

    def cn_of_positions(positions: Tensor) -> Tensor:
        return cn_d4(structure.replace(positions=positions), nbl)

    batch = torch.stack([structure.positions + 0.01 * k for k in range(3)])
    batched = vmap(jacrev(cn_of_positions))(batch)
    looped = torch.stack([jacrev(cn_of_positions)(pos) for pos in batch])

    torch.testing.assert_close(batched, looped, atol=1e-12, rtol=0)


@pytest.mark.grad
def test_sparse_multichunk_gradcheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finite-difference ``dgradcheck`` holds across sparse chunk boundaries."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    set_chunk_size(monkeypatch, 3)
    structure = load_structure("mb16_43", "SiH4", dd)
    nbl = build_neighborlist(structure, cutoff=cn_eeq_en.cutoff, skin=1.0)

    def cn_of_positions(positions: Tensor) -> Tensor:
        return cn_eeq_en(structure.replace(positions=positions), nbl)

    positions = structure.positions.clone().requires_grad_(True)
    assert dgradcheck(cn_of_positions, positions)


def test_lookup_table_sentinel_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry appended to the lookup tables while compiling is never read:
    the coordination numbers stay the same."""
    structure = load_structure(
        "mb16_43", "01", {"device": DEVICE, "dtype": torch.double}
    )
    nbl = build_neighborlist(structure, 30.0)
    want = cn_d4(structure, nbl)

    monkeypatch.setattr(_sparse, "is_compiling", lambda: True)
    assert _sparse._materialize_lut(torch.ones(4)).shape == (5,)
    torch.testing.assert_close(cn_d4(structure, nbl), want)

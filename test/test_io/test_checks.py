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
Test the checks for the numbers and positions given to the reader and writer.
"""

import pytest
import torch

from tad_mctc.exceptions import (
    DeviceError,
    DtypeError,
    StructureError,
    StructureWarning,
)
from tad_mctc.io import checks
from tad_mctc.io.structure import Structure, pack_structures

natoms = 4
ncart = 3


def _molecule(numbers: list[int], positions: list[list[float]]) -> Structure:
    return Structure(
        numbers=torch.tensor(numbers), positions=torch.tensor(positions)
    )


def test_coldfusion() -> None:
    # distances above threshold
    apart = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert checks.coldfusion_check(apart)

    # distances below threshold
    close = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])
    with pytest.raises(StructureError):
        checks.coldfusion_check(close, threshold=0.5)
    assert checks.coldfusion_check(close, threshold=0.0)


def test_coldfusion_default_threshold() -> None:
    # atoms 0.1 Bohr apart must be caught with no explicit `threshold`
    close = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])

    with pytest.raises(StructureError):
        checks.coldfusion_check(close)


def test_coldfusion_threshold_already_a_tensor() -> None:
    # `threshold` given as a Tensor must be used as-is, not re-wrapped
    close = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])

    with pytest.raises(StructureError):
        checks.coldfusion_check(close, threshold=torch.tensor(0.5))


def test_coldfusion_cutoff_smaller_than_threshold() -> None:
    # `cutoff` must not limit the check: a clash beyond it is still caught
    close = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    with pytest.raises(StructureError):
        checks.coldfusion_check(close, threshold=5.0, cutoff=0.1)


def test_coldfusion_tiny_molecule_uses_broadcast_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny non-periodic molecules use ``distance_kernel="broadcast"`` so
    checking them never loads or compiles the native extension."""
    from tad_mctc import neighbor

    seen: list[str | None] = []
    real_build = neighbor.build_neighborlist

    def spy(structure: Structure, cutoff: float, **kwargs: object) -> object:
        seen.append(kwargs.get("distance_kernel"))  # type: ignore[arg-type]
        return real_build(structure, cutoff, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(neighbor, "build_neighborlist", spy)
    close = _molecule([1, 2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])

    assert not checks.coldfusion_uses_native(close)
    with pytest.raises(StructureError):
        checks.coldfusion_check(close)

    assert seen == ["broadcast"]


def test_coldfusion_float32_far_from_origin() -> None:
    """The neighbour-list check stays translation-invariant in float32 far from
    the origin, where mm-based ``cdist`` would suffer catastrophic cancellation.
    """
    shift = 1.0e5
    apart = Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor(
            [[shift, 0.0, 0.0], [shift + 2.0, 0.0, 0.0]], dtype=torch.float32
        ),
    )
    assert checks.coldfusion_check(apart)

    close = Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor(
            [[shift, 0.0, 0.0], [shift + 0.1, 0.0, 0.0]], dtype=torch.float32
        ),
    )
    with pytest.raises(StructureError):
        checks.coldfusion_check(close)


def test_coldfusion_sparse_matches_dense_on_padded_batch() -> None:
    # a padded batch and its individual systems must agree on a passing
    # case with real padding
    numbers = torch.tensor([[1, 8, 0], [1, 1, 1]])
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 1.5, 0.0]],
        ]
    )
    assert checks.coldfusion_check(
        Structure(numbers=numbers, positions=positions)
    )
    for n, p in zip(numbers, positions):
        assert checks.coldfusion_check(Structure(numbers=n, positions=p))


def test_coldfusion_sparse_ignores_zero_padding_clash() -> None:
    # a single, unbatched structure with a zero-padded row must not compare
    # that phantom row against a real atom sitting at the origin
    padded = _molecule(
        [1, 8, 0], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 0.0]]
    )
    assert checks.coldfusion_check(padded)


def test_coldfusion_sparse_moderate_scale() -> None:
    # a molecule large enough to use automatic kernel dispatch
    torch.manual_seed(0)
    nat = 1500
    assert nat > checks.structure._COLDFUSION_BROADCAST_MAX_ATOMS
    numbers = torch.ones(nat, dtype=torch.long)

    # Jittered grid, 2.5 Bohr apart: random positions at this density would
    # themselves put some pair closer than the default threshold (0.5 Bohr).
    axis = torch.arange(12, dtype=torch.double)
    grid = torch.cartesian_prod(axis, axis, axis)[:nat]
    jitter = 0.5 * (torch.rand((nat, 3), dtype=torch.double) - 0.5)
    positions = 2.5 * grid + jitter
    structure = Structure(numbers=numbers, positions=positions)
    on_cpu = positions.device.type == "cpu"
    assert checks.coldfusion_uses_native(structure) == on_cpu
    assert checks.coldfusion_check(structure)

    positions[1] = positions[0]
    with pytest.raises(StructureError):
        checks.coldfusion_check(Structure(numbers=numbers, positions=positions))


def _cell_with_contact_across_boundary(periodic: list[bool]) -> Structure:
    """Two atoms 0.2 Bohr apart through the x boundary of a 10 Bohr cell,
    but 9.8 Bohr apart inside it."""
    return Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor(
            [[0.1, 5.0, 5.0], [9.9, 5.0, 5.0]], dtype=torch.double
        ),
        lattice=10.0 * torch.eye(3, dtype=torch.double),
        periodic=torch.tensor(periodic),
    )


def test_coldfusion_catches_contact_across_periodic_boundary() -> None:
    with pytest.raises(StructureError):
        checks.coldfusion_check(_cell_with_contact_across_boundary(3 * [True]))


def test_coldfusion_ignores_boundary_along_open_axis() -> None:
    """Along a non-periodic axis there is no image, so no contact."""
    wire_along_y = _cell_with_contact_across_boundary([False, True, True])
    assert checks.coldfusion_check(wire_along_y)


def test_coldfusion_ignores_nonfinite_inactive_lattice_rows() -> None:
    """Non-finite inactive rows do not mask contacts on active periodic axes."""
    slab = _cell_with_contact_across_boundary([True, True, False])
    assert slab.lattice is not None
    lat_nan = slab.lattice.clone()
    lat_nan[2] = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], dtype=torch.double
    )
    with pytest.raises(StructureError):
        checks.coldfusion_check(slab.replace(lattice=lat_nan))


def test_coldfusion_catches_contact_in_batch_of_cells() -> None:
    fine = _cell_with_contact_across_boundary([False, True, True])
    fused = _cell_with_contact_across_boundary(3 * [True])

    assert checks.coldfusion_check(pack_structures([fine, fine]))
    with pytest.raises(StructureError):
        checks.coldfusion_check(pack_structures([fine, fused]))


def test_coldfusion_batch_sharing_one_cell() -> None:
    """One `(1, 3, 3)` cell is shared by every system of the batch."""
    fused = _cell_with_contact_across_boundary(3 * [True])
    lattice = fused.lattice
    assert lattice is not None
    fine_positions = fused.positions.clone()
    fine_positions[1, 0] = 5.0  # 4.9 Bohr from atom 0, also across the cell

    def shared(*positions: torch.Tensor) -> Structure:
        return Structure(
            numbers=torch.tensor([[1, 1]] * len(positions)),
            positions=torch.stack(positions),
            lattice=lattice.unsqueeze(0),
            periodic=fused.periodic,
        )

    assert checks.coldfusion_check(shared(*[fine_positions] * 3))
    with pytest.raises(StructureError):
        checks.coldfusion_check(
            shared(fine_positions, fused.positions, fine_positions)
        )


def test_coldfusion_large_batch_of_small_molecules_is_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The all-pairs matrix of a whole trajectory is not built: past the
    size of one large molecule, the batch takes the neighbour list."""
    frames = 300
    atoms = 100  # 300 * 100**2 entries, past 1024**2 / 3
    numbers = torch.ones(frames, atoms, dtype=torch.long)
    positions = torch.zeros(frames, atoms, 3, dtype=torch.double)
    positions[..., 0] = 2.0 * torch.arange(atoms, dtype=torch.double)
    ok = Structure(numbers=numbers, positions=positions)
    on_cpu = positions.device.type == "cpu"
    assert checks.coldfusion_uses_native(ok) == on_cpu

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the dense all-pairs matrix was built")

    monkeypatch.setattr(torch, "cdist", fail)
    assert checks.coldfusion_check(ok)

    fused = positions.clone()
    fused[-1, 1, 0] = fused[-1, 0, 0] + 0.1
    with pytest.raises(StructureError):
        checks.coldfusion_check(Structure(numbers=numbers, positions=fused))


def test_content() -> None:
    # Valid case
    numbers = torch.tensor([1, 8])
    assert checks.content_checks(numbers)

    # Invalid case: atomic number too large (larger than pse.MAX_ELEMENT)
    numbers_large = torch.tensor([1, 200])
    with pytest.raises(StructureError):
        checks.content_checks(numbers_large)

    # Invalid case: atomic number too small
    numbers_small = torch.tensor([1, 0])
    with pytest.raises(StructureError):
        checks.content_checks(numbers_small, allow_batched=False)


def test_deflatable() -> None:
    positions = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 0.0]])

    with pytest.warns(StructureWarning):
        checks.deflatable_check(positions, raise_padding_warning=True)


def test_deflatable_skip_warning() -> None:
    positions = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 0.0]])
    assert checks.deflatable_check(positions, raise_padding_warning=False)


def test_structure_check_cartesian_last_dim() -> None:
    numbers = torch.randint(1, 118, (natoms,))
    positions_bad = torch.zeros((natoms, ncart - 1))
    with pytest.raises(RuntimeError, match="Cartesian"):
        checks.structure_check(numbers, positions_bad)

    batched_numbers = torch.randint(1, 118, (2, natoms))
    batched_positions_bad = torch.zeros((2, natoms, ncart + 1))
    with pytest.raises(RuntimeError, match="Cartesian"):
        checks.structure_check(batched_numbers, batched_positions_bad)


def test_structure_check_allow_batched_false() -> None:
    nbatch = 4
    numbers = torch.randint(1, 118, (nbatch, natoms))
    positions = torch.zeros((nbatch, natoms, ncart))

    assert checks.structure_check(numbers, positions, allow_batched=True)
    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, positions, allow_batched=False)

    unbatched_numbers = torch.randint(1, 118, (natoms,))
    unbatched_positions = torch.zeros((natoms, ncart))
    assert checks.structure_check(
        unbatched_numbers, unbatched_positions, allow_batched=False
    )
    with pytest.raises(RuntimeError):
        checks.structure_check(
            unbatched_numbers,
            unbatched_positions,
            charge=torch.zeros(nbatch),
            allow_batched=False,
        )
    with pytest.raises(RuntimeError):
        checks.structure_check(
            unbatched_numbers,
            unbatched_positions,
            lattice=torch.eye(3).expand(nbatch, 3, 3),
            allow_batched=False,
        )


def test_dimensions() -> None:

    numbers = torch.tensor([1, 8])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
    charge = torch.tensor(0.0)

    assert checks.dimension_check(numbers, min_ndim=1, max_ndim=2)
    assert checks.dimension_check(positions, min_ndim=2, max_ndim=3)
    assert checks.dimension_check(charge, min_ndim=0, max_ndim=1)


def test_dimensions_fail() -> None:
    with pytest.raises(TypeError):
        checks.dimension_check(1, min_ndim=1, max_ndim=1)

    numbers = torch.tensor([[[1]]])
    with pytest.raises(RuntimeError):
        checks.dimension_check(numbers, max_ndim=2)

    positions = torch.tensor([0.0, 0.0, 0.0])
    with pytest.raises(RuntimeError):
        checks.dimension_check(positions, min_ndim=2)


###############################################################################
# structure_check (replaces the removed `Mol.checks`)
###############################################################################


def test_structure_check_valid() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    assert checks.structure_check(numbers, positions) is True


def test_structure_check_shape_mismatch() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))

    with pytest.raises(RuntimeError):
        checks.structure_check(torch.randint(1, 118, (1,)), positions)

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, torch.randn((4, 3)))


def test_structure_check_too_many_dimensions() -> None:
    positions = torch.randn((5, 3))
    numbers = torch.randint(1, 118, (5,))

    with pytest.raises(RuntimeError):
        checks.structure_check(torch.randint(1, 118, (1, 2, 3)), positions)

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, torch.randn(1, 2, 3, 4))


def test_structure_check_wrong_numbers_dtype() -> None:
    numbers = torch.randint(1, 118, (5,)).type(torch.float32)
    positions = torch.randn((5, 3))

    with pytest.raises(DtypeError):
        checks.structure_check(numbers, positions)


def test_structure_check_device_mismatch() -> None:
    """Reject tensors residing on different devices."""
    numbers = torch.randint(1, 118, (5,), device=torch.device("cpu"))
    positions = torch.empty((5, 3), device="meta")

    with pytest.raises(DeviceError):
        checks.structure_check(numbers, positions)


def test_structure_check_lattice_wrong_shape() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bad_lattice = torch.eye(4)

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, positions, lattice=bad_lattice)


def test_structure_check_periodic_wrong_shape() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bad_periodic = torch.tensor([True, True])

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, positions, periodic=bad_periodic)


def test_structure_check_periodic_wrong_dtype() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bad_periodic = torch.ones(3)

    with pytest.raises(DtypeError):
        checks.structure_check(numbers, positions, periodic=bad_periodic)


def test_structure_check_bonds_valid() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bonds = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.long)
    bond_orders = torch.tensor([1.0, 2.0, 1.0])

    assert checks.structure_check(
        numbers, positions, bonds=bonds, bond_orders=bond_orders
    )


def test_structure_check_bonds_alone_valid() -> None:
    """`bond_orders` is optional even when `bonds` is given -- unordered
    connectivity alone is a valid use case."""
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bonds = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

    assert checks.structure_check(numbers, positions, bonds=bonds)


def test_structure_check_bonds_wrong_last_dim() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bad_bonds = torch.tensor([[0, 1, 2]], dtype=torch.long)

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, positions, bonds=bad_bonds)


def test_structure_check_bonds_wrong_dtype() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bad_bonds = torch.tensor([[0, 1], [1, 2]], dtype=torch.float32)

    with pytest.raises(DtypeError):
        checks.structure_check(numbers, positions, bonds=bad_bonds)


def test_structure_check_bond_orders_without_bonds() -> None:
    """A bond order without the corresponding connectivity is meaningless."""
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bond_orders = torch.tensor([1.0, 2.0])

    with pytest.raises(RuntimeError):
        checks.structure_check(numbers, positions, bond_orders=bond_orders)


def test_structure_check_bond_orders_count_mismatch() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    bonds = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.long)
    bond_orders = torch.tensor([1.0, 2.0])

    with pytest.raises(RuntimeError):
        checks.structure_check(
            numbers, positions, bonds=bonds, bond_orders=bond_orders
        )


def test_structure_check_lattice_periodic_valid() -> None:
    numbers = torch.randint(1, 118, (5,))
    positions = torch.randn((5, 3))
    lattice = 20.0 * torch.eye(3)
    periodic = torch.tensor([True, True, True])

    assert checks.structure_check(
        numbers, positions, lattice=lattice, periodic=periodic
    )


###############################################################################
# functorch short-circuit branches
###############################################################################


def test_coldfusion_functorch_via_jacrev() -> None:
    """
    Inside torch.func.jacrev, positions is a grad-tracking functorch tensor.
    coldfusion_check must short-circuit and return True rather than raising,
    even though the atoms are far too close to pass normally.
    """
    numbers = torch.tensor([1, 2])
    positions_close = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1e-10]])

    def f(pos: torch.Tensor) -> torch.Tensor:
        structure = Structure(numbers=numbers, positions=pos)
        assert checks.coldfusion_check(structure) is True
        return pos.sum()

    _ = torch.func.jacrev(f)(positions_close)


def test_coldfusion_functorch_via_vmap() -> None:
    """
    Inside torch.func.vmap, numbers is a batched functorch tensor.
    coldfusion_check must short-circuit on numbers before ever inspecting
    positions, so dangerously-close atoms do not raise.
    """
    numbers_batch = torch.tensor([[1, 2], [1, 2]], dtype=torch.long)
    positions_close = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1e-10]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1e-10]],
        ]
    )

    def f(nums: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        structure = Structure(numbers=nums, positions=pos)
        assert checks.coldfusion_check(structure) is True
        return pos.sum()

    _ = torch.func.vmap(f)(numbers_batch, positions_close)


def test_content_functorch_via_vmap() -> None:
    """
    Inside torch.func.vmap, numbers is a batched functorch tensor.
    `content_checks` must skip the element-range guards so that an oversized
    atomic number or padding atom does not raise inside a transform.
    """
    numbers_batch = torch.tensor([[0, 2], [1, 999]], dtype=torch.long)

    def f(nums: torch.Tensor) -> torch.Tensor:
        assert checks.content_checks(nums) is True
        assert checks.content_checks(nums, allow_batched=False) is True
        return nums.sum()

    _ = torch.func.vmap(f)(numbers_batch)


def test_content_checks_empty_tensor() -> None:
    """Empty atomic-number tensors do not crash inside ``content_checks``."""
    empty = torch.empty(0, dtype=torch.long)
    assert checks.content_checks(empty) is True
    assert checks.content_checks(empty, allow_batched=False) is True

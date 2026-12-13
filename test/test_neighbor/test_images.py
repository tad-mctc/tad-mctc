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
Test the periodic images: `count_image_rings_cp2k`,
`count_image_rings_mctclib`, `build_periodic_shifts` and
`wrap_to_central_cell`.

The unit tests check each ring-count formula against an independent,
literal port of its own source (CP2K's while-loop, mctc-lib's Fortran
subroutine), plus a brute-force comparison between the two, and the shift
table built from them directly.
"""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc.neighbor.images import (
    PeriodicShifts,
    build_periodic_shifts,
    count_image_rings_cp2k,
    count_image_rings_mctclib,
    lattice_shifts_mctclib,
    wrap_to_central_cell,
)
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD as DDType
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, hydrogens

DD: DDType = {"device": DEVICE, "dtype": torch.double}


##############################################################################
# count_image_rings_cp2k / count_image_rings_mctclib
##############################################################################


def _cross(u: list[float], v: list[float]) -> list[float]:
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def _unit(u: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in u))
    return [x / n for x in u]


def _dot(u: list[float], v: list[float]) -> float:
    return sum(x * y for x, y in zip(u, v))


def _reference_pbc_copies(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> list[int]:
    """
    Literal, independent port of CP2K's while-loop
    ``nnp_compute_pbc_copies`` (``cp2k/src/nnp_cell_list.F``), used as
    ground truth for :func:`count_image_rings_cp2k`'s closed-form
    (``floor``-based) version of the same formula.
    """
    a, b, c = lattice[0].tolist(), lattice[1].tolist(), lattice[2].tolist()

    bxc, axc, axb = _cross(b, c), _cross(a, c), _cross(a, b)
    proja = 0.5 * abs(_dot(a, _unit(bxc)))
    projb = 0.5 * abs(_dot(b, _unit(axc)))
    projc = 0.5 * abs(_dot(c, _unit(axb)))

    copies = [0, 0, 0]
    for axis, proj in enumerate((proja, projb, projc)):
        while (copies[axis] + 1) * proj <= cutoff:
            copies[axis] += 1

    periodic_list = periodic.tolist()
    return [n if p else 0 for n, p in zip(copies, periodic_list)]


def _reference_get_translations(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> list[int]:
    """
    Literal, independent port of mctc-lib's ``get_translations``
    (``src/mctc/cutoff.f90``), used as ground truth for
    :func:`count_image_rings_mctclib`'s (full-spacing, ``ceil``-based)
    version of the same formula.
    """
    a, b, c = lattice[0].tolist(), lattice[1].tolist(), lattice[2].tolist()

    bxc, axc, axb = _cross(b, c), _cross(a, c), _cross(a, b)
    proja = abs(_dot(a, _unit(bxc)))
    projb = abs(_dot(b, _unit(axc)))
    projc = abs(_dot(c, _unit(axb)))

    reps = [math.ceil(cutoff / proj) for proj in (proja, projb, projc)]

    periodic_list = periodic.tolist()
    return [n if p else 0 for n, p in zip(reps, periodic_list)]


_CUBIC = 12.0 * torch.eye(3, dtype=torch.double)
_SMALL_CUBIC = 6.0 * torch.eye(3, dtype=torch.double)
_TRICLINIC = torch.tensor(
    [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.8, 1.2, 5.0]], dtype=torch.double
)
_SLAB = torch.tensor(
    [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 40.0]], dtype=torch.double
)


@pytest.mark.parametrize(
    "lattice, periodic, cutoff",
    [
        (_CUBIC, [True, True, True], 14.0),
        (_CUBIC, [True, True, True], 5.0),
        (_SMALL_CUBIC, [True, True, True], 10.0),
        (_TRICLINIC, [True, True, True], 9.0),
        (_SLAB, [True, True, False], 8.0),
    ],
)
def test_count_image_rings_cp2k_matches_reference_loop(
    lattice: Tensor, periodic: list[bool], cutoff: float
) -> None:
    """The vectorised, `floor`-based ring count agrees exactly with a
    literal port of CP2K's own while-loop version of the same formula."""
    periodic_t = torch.tensor(periodic, device=DEVICE)
    rings = count_image_rings_cp2k(lattice.to(DEVICE), periodic_t, cutoff)
    expected = _reference_pbc_copies(lattice, periodic_t, cutoff)
    assert rings.tolist() == expected


@pytest.mark.parametrize(
    "lattice, periodic, cutoff",
    [
        (_CUBIC, [True, True, True], 14.0),
        (_CUBIC, [True, True, True], 5.0),
        (_SMALL_CUBIC, [True, True, True], 10.0),
        (_TRICLINIC, [True, True, True], 9.0),
        (_SLAB, [True, True, False], 8.0),
    ],
)
def test_count_image_rings_mctclib_matches_reference_loop(
    lattice: Tensor, periodic: list[bool], cutoff: float
) -> None:
    """The vectorised, `ceil`-based ring count agrees exactly with a
    literal port of mctc-lib's own `get_translations` formula."""
    periodic_t = torch.tensor(periodic, device=DEVICE)
    rings = count_image_rings_mctclib(lattice.to(DEVICE), periodic_t, cutoff)
    expected = _reference_get_translations(lattice, periodic_t, cutoff)
    assert rings.tolist() == expected


@pytest.mark.parametrize(
    "lattice, periodic, cutoff",
    [
        (_CUBIC, [True, True, True], 6.0),
        (_CUBIC, [True, True, True], 12.0),
        (_CUBIC, [True, True, True], 18.0),
        (_CUBIC, [True, True, True], 25.0),
        (_SMALL_CUBIC, [True, True, True], 10.0),
        (_TRICLINIC, [True, True, True], 9.0),
        (_SLAB, [True, True, False], 8.0),
    ],
)
def test_count_image_rings_mctclib_never_looser_than_cp2k(
    lattice: Tensor, periodic: list[bool], cutoff: float
) -> None:
    """mctc-lib's formula is the tighter (or equal) one everywhere it's
    been checked -- never more rings than CP2K's, which is the whole
    reason `build_periodic_shifts` prefers it."""
    periodic_t = torch.tensor(periodic, device=DEVICE)
    cp2k = count_image_rings_cp2k(lattice.to(DEVICE), periodic_t, cutoff)
    mctclib = count_image_rings_mctclib(lattice.to(DEVICE), periodic_t, cutoff)
    assert bool((mctclib <= cp2k).all())


def test_count_image_rings_zero_on_nonperiodic_axis() -> None:
    """A non-periodic axis gets zero rings, however large the cutoff, for
    either formula."""
    lattice = _SLAB.to(DEVICE)
    periodic = torch.tensor([True, True, False], device=DEVICE)

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        rings = count_image_rings(lattice, periodic, cutoff=50.0)
        assert rings[2].item() == 0
        assert rings[0].item() > 0
        assert rings[1].item() > 0


def test_count_image_rings_accepts_batched_lattice() -> None:
    """A batch of lattices, `(..., 3, 3)`, gives each one its own ring
    count, matching calling the unbatched function once per lattice, for
    either formula."""
    periodic = torch.tensor([True, True, True], device=DEVICE)
    batch = torch.stack(
        [_CUBIC.to(DEVICE), _SMALL_CUBIC.to(DEVICE), _TRICLINIC.to(DEVICE)]
    )

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        batched_rings = count_image_rings(batch, periodic, cutoff=9.0)
        expected = torch.stack(
            [count_image_rings(lat, periodic, cutoff=9.0) for lat in batch]
        )
        assert torch.equal(batched_rings, expected)


def test_count_image_rings_rejects_degenerate_cell() -> None:
    """A cell with zero volume cannot define an interplanar spacing, so it
    is rejected rather than looping forever or dividing by zero, for
    either formula."""
    lattice = torch.zeros(3, 3, device=DEVICE, dtype=torch.double)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        with pytest.raises(RuntimeError):
            count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_rejects_malformed_lattice_shape() -> None:
    """A lattice that is not `(..., 3, 3)` cannot define interplanar
    spacings, so it is rejected before any determinant is taken."""
    lattice = torch.zeros(3, 2, device=DEVICE, dtype=torch.double)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        with pytest.raises(RuntimeError):
            count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_rejects_malformed_periodic_shape() -> None:
    """`periodic` must broadcast against the lattice batch, either as a
    bare `(3,)` mask or one matching the batch shape exactly."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, True], device=DEVICE)

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        with pytest.raises(RuntimeError):
            count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_left_handed_cell() -> None:
    """Swapping two lattice vectors flips the cell's handedness but not
    its geometry, so the ring counts swap along with the vectors."""
    lattice = _TRICLINIC.to(DEVICE)
    left_handed = lattice[[1, 0, 2]]
    assert torch.linalg.det(left_handed) < 0
    periodic = torch.tensor([True, True, True], device=DEVICE)

    for count_image_rings in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
    ):
        rings = count_image_rings(lattice, periodic, cutoff=9.0)
        swapped = count_image_rings(left_handed, periodic, cutoff=9.0)
        assert torch.equal(swapped, rings[[1, 0, 2]])


##############################################################################
# build_periodic_shifts
##############################################################################


def test_build_periodic_shifts_forces_minimum_one_ring() -> None:
    """Even when the projection formula alone would call for zero rings,
    a periodic axis still gets one: an atom right at a cell boundary can
    have a real neighbour arbitrarily close on the other side of it,
    however small ``cutoff`` is.

    mctc-lib's ``ceil``-based formula already returns at least one ring
    for any ``cutoff > 0`` on its own -- unlike CP2K's ``floor``-based one,
    see :func:`count_image_rings_cp2k`'s docstring -- so the only case
    where the formula itself calls for zero rings is ``cutoff == 0.0``
    exactly.
    """
    lattice = _CUBIC.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    rings = count_image_rings_mctclib(lattice, periodic, cutoff=0.0)
    assert rings.tolist() == [0, 0, 0]

    bundle = build_periodic_shifts(lattice, periodic, cutoff=0.0)
    assert bundle.shifts.shape[0] == 27  # 3 ** 3: one forced ring per axis


def test_build_periodic_shifts_single_cell_equals_batch_of_one() -> None:
    """A cell and a batch holding only that cell give the same table."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, False, True], device=DEVICE)

    single = build_periodic_shifts(lattice, periodic, cutoff=9.0)
    batch = build_periodic_shifts(
        lattice.unsqueeze(0), periodic.unsqueeze(0), cutoff=9.0
    )

    assert torch.equal(single.shifts, batch.shifts)
    assert torch.equal(single.periodic_axes, batch.periodic_axes)


def test_build_periodic_shifts_includes_zero_shift() -> None:
    """The primary cell itself (the zero translation) is always one of
    the returned shifts, however small `cutoff` is."""
    lattice = _CUBIC.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    bundle = build_periodic_shifts(lattice, periodic, cutoff=1.0)

    zero = torch.zeros(3, dtype=torch.long, device=DEVICE)
    assert bool((bundle.shifts == zero).all(-1).any())


def test_build_periodic_shifts_batch_matches_elementwise_max() -> None:
    """For a batch of lattices with genuinely different sizes (not just
    uniform scaling), the shared table's ring count in each axis equals
    the max of calling `count_image_rings_mctclib` on each lattice
    individually and taking the elementwise max by hand."""
    periodic = torch.tensor([True, True, True], device=DEVICE)
    lattices = [
        _CUBIC.to(DEVICE),
        _SMALL_CUBIC.to(DEVICE),
        _TRICLINIC.to(DEVICE),
    ]
    batch = torch.stack(lattices)
    cutoff = 9.0

    bundle = build_periodic_shifts(batch, periodic, cutoff)

    per_lattice_rings = torch.stack(
        [count_image_rings_mctclib(lat, periodic, cutoff) for lat in lattices]
    )
    expected_max_rings = per_lattice_rings.amax(dim=0)
    expected_max_rings = torch.maximum(expected_max_rings, periodic.long())

    actual_max_rings = bundle.shifts.amax(dim=0)
    assert torch.equal(actual_max_rings, expected_max_rings)


def test_build_periodic_shifts_batch_covers_the_more_demanding_lattice() -> (
    None
):
    """A batch where one lattice needs strictly more rings than another:
    the shared table still contains every shift the more-demanding
    lattice needs."""
    periodic = torch.tensor([True, True, True], device=DEVICE)
    small = _SMALL_CUBIC.to(DEVICE)  # needs more rings at a fixed cutoff
    large = _CUBIC.to(DEVICE)
    batch = torch.stack([small, large])
    cutoff = 9.0

    shared = build_periodic_shifts(batch, periodic, cutoff)
    demanding = build_periodic_shifts(small, periodic, cutoff)

    shared_set = {tuple(row.tolist()) for row in shared.shifts}
    demanding_set = {tuple(row.tolist()) for row in demanding.shifts}
    assert demanding_set.issubset(shared_set)
    # The small (more demanding) lattice needs strictly more rings than
    # the large one at this cutoff, so the shared table is strictly
    # larger than what the large lattice alone would need.
    assert (
        shared.shifts.shape[0]
        > build_periodic_shifts(large, periodic, cutoff).shifts.shape[0]
    )


##############################################################################
# PeriodicShifts
##############################################################################


def test_periodic_shifts_rejects_malformed_shifts_shape() -> None:
    periodic = torch.tensor([True, True, True], device=DEVICE)
    with pytest.raises(RuntimeError):
        PeriodicShifts(
            shifts=torch.zeros(3, dtype=torch.long, device=DEVICE),
            periodic_axes=periodic,
            cutoff=10.0,
        )


def test_periodic_shifts_rejects_non_long_shifts_dtype() -> None:
    periodic = torch.tensor([True, True, True], device=DEVICE)
    with pytest.raises(RuntimeError):
        PeriodicShifts(
            shifts=torch.zeros(1, 3, dtype=torch.double, device=DEVICE),
            periodic_axes=periodic,
            cutoff=10.0,
        )


def test_periodic_shifts_rejects_malformed_periodic_shape() -> None:
    with pytest.raises(RuntimeError):
        PeriodicShifts(
            shifts=torch.zeros(1, 3, dtype=torch.long, device=DEVICE),
            periodic_axes=torch.tensor([True, True], device=DEVICE),
            cutoff=10.0,
        )


def test_periodic_shifts_rejects_non_bool_periodic_dtype() -> None:
    with pytest.raises(RuntimeError):
        PeriodicShifts(
            shifts=torch.zeros(1, 3, dtype=torch.long, device=DEVICE),
            periodic_axes=torch.tensor([1, 1, 1], device=DEVICE),
            cutoff=10.0,
        )


def test_periodic_shifts_replace_swaps_fields_and_revalidates() -> None:
    """`.replace()` is a thin wrapper around `dataclasses.replace`: it
    both swaps the given fields and re-runs `__post_init__` on the
    result, same as the constructor."""
    bundle = PeriodicShifts(
        shifts=torch.zeros(1, 3, dtype=torch.long, device=DEVICE),
        periodic_axes=torch.tensor([True, True, True], device=DEVICE),
        cutoff=10.0,
    )

    new_periodic = torch.tensor([True, False, True], device=DEVICE)
    replaced = bundle.replace(periodic_axes=new_periodic)

    assert replaced is not bundle
    assert torch.equal(replaced.periodic_axes, new_periodic)
    assert torch.equal(replaced.shifts, bundle.shifts)
    assert replaced.cutoff == bundle.cutoff

    with pytest.raises(RuntimeError):
        bundle.replace(periodic_axes=torch.tensor([True, True], device=DEVICE))


def test_build_periodic_shifts_returns_matching_bundle() -> None:
    """`build_periodic_shifts`'s returned `.shifts`/`.periodic_axes`/`.cutoff`
    match its inputs and the shifts it computes."""
    lattice = _SMALL_CUBIC.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)
    cutoff = 10.0

    bundle = build_periodic_shifts(lattice, periodic, cutoff)

    assert isinstance(bundle, PeriodicShifts)
    assert torch.equal(bundle.periodic_axes, periodic)
    assert bundle.cutoff == cutoff
    assert bundle.shifts.dtype == torch.long
    # Every shift once.
    assert torch.unique(bundle.shifts, dim=0).shape == bundle.shifts.shape


##############################################################################
# wrap_to_central_cell
##############################################################################


def test_wrap_to_central_cell_reports_the_offset_it_applied() -> None:
    """The returned integer offset is the whole contract: a caller
    reconstructs pair vectors from its *own* coordinates plus a stored
    shift, so `wrapped == positions + cell_shift @ lattice` has to hold
    exactly, not approximately."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    torch.manual_seed(3)
    fractional = torch.rand(12, 3, **DD) + torch.randint(-4, 5, (12, 3), **DD)
    positions = fractional @ lattice

    wrapped, cell_shift = wrap_to_central_cell(positions, lattice, periodic)

    assert cell_shift.dtype == torch.long
    assert torch.allclose(
        wrapped, positions + cell_shift.to(positions.dtype) @ lattice
    )

    wrapped_fractional = wrapped @ torch.linalg.inv(lattice)
    assert bool((wrapped_fractional >= -1e-12).all())
    assert bool((wrapped_fractional < 1.0).all())


def test_wrap_to_central_cell_leaves_a_non_periodic_axis_alone() -> None:
    """A slab is periodic in two axes only, and folding the third would
    move an atom to a physically different place. This is a deliberate
    departure from the Fortran original, which folds all three components
    as soon as any axis is periodic."""
    lattice = _CUBIC.to(DEVICE)
    periodic = torch.tensor([True, True, False], device=DEVICE)

    # `_CUBIC` has a 12 Bohr edge.
    positions = torch.tensor([[13.0, -3.0, 21.0]], **DD)
    wrapped, cell_shift = wrap_to_central_cell(positions, lattice, periodic)

    assert cell_shift.tolist() == [[-1, 1, 0]]
    assert wrapped.tolist() == [[1.0, 9.0, 21.0]]


def test_wrap_to_central_cell_guards_the_cell_boundary() -> None:
    """An atom whose fractional coordinate should be exactly 0 or exactly
    1 but lands a rounding error off it must not be thrown a whole cell
    the wrong way -- the epsilon guard carried over from the Fortran
    `shift_back_abc`.

    Rounding *down* to just under the far face folds to the near one
    (both are the same point); rounding *below* the near face does not
    fold at all, which is what keeps the two cases from disagreeing.
    """
    edge = 10.0
    lattice = edge * torch.eye(3, **DD)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    positions = torch.tensor(
        [
            [edge, 0.0, 0.0],  # fractional exactly 1
            [edge - 1e-15, 0.0, 0.0],  # a rounding error under it
            [-1e-15, 0.0, 0.0],  # a rounding error under 0
        ],
        **DD,
    )
    _, cell_shift = wrap_to_central_cell(positions, lattice, periodic)

    assert cell_shift[:, 0].tolist() == [-1, -1, 0]


@pytest.mark.cuda
def test_build_periodic_shifts_stays_on_input_device() -> None:
    """`build_periodic_shifts` must place every tensor it builds on
    ``lattice``'s own device, never relying on the ambient default device,
    which this test never touches."""
    lattice = 5.0 * torch.eye(3, dtype=torch.double, device="cuda")
    periodic = torch.tensor([True, True, True], device="cuda")

    bundle = build_periodic_shifts(lattice, periodic, cutoff=8.0)

    assert bundle.shifts.device.type == "cuda"
    assert bundle.periodic_axes.device.type == "cuda"


##############################################################################
# Subspace-aware 0D / 1D / 2D periodic lattices
##############################################################################


def test_subspace_ring_counts_ignore_inactive_rows() -> None:
    """
    1D and 2D ring counts are identical for zero, orthogonal, or tilted
    placeholder rows on non-periodic axes.
    """
    periodic_2d = torch.tensor([True, True, False], device=DEVICE)
    lat_2d_zero = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    lat_2d_orth = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 40.0]], **DD
    )
    lat_2d_tilt = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [12.0, 4.0, 0.5]], **DD
    )

    for fn in (count_image_rings_cp2k, count_image_rings_mctclib):
        ref = fn(lat_2d_orth, periodic_2d, cutoff=10.0)
        assert ref[2].item() == 0
        assert torch.equal(fn(lat_2d_zero, periodic_2d, cutoff=10.0), ref)
        assert torch.equal(fn(lat_2d_tilt, periodic_2d, cutoff=10.0), ref)

    periodic_1d = torch.tensor([False, True, False], device=DEVICE)
    lat_1d_zero = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    lat_1d_tilt = torch.tensor(
        [[2.0, 2.0, 0.0], [3.0, 4.0, 0.0], [9.0, 1.0, 0.2]], **DD
    )
    for fn in (count_image_rings_cp2k, count_image_rings_mctclib):
        r_zero = fn(lat_1d_zero, periodic_1d, cutoff=12.0)
        r_tilt = fn(lat_1d_tilt, periodic_1d, cutoff=12.0)
        assert torch.equal(r_zero, r_tilt)
        assert r_zero[0].item() == 0 and r_zero[2].item() == 0
        assert r_zero[1].item() > 0

    # 0D cell with all-zero lattice is valid and yields zero rings.
    periodic_0d = torch.tensor([False, False, False], device=DEVICE)
    lat_0d = torch.zeros((3, 3), **DD)
    for fn in (count_image_rings_cp2k, count_image_rings_mctclib):
        assert fn(lat_0d, periodic_0d, cutoff=12.0).tolist() == [0, 0, 0]


def test_subspace_validation_rejects_degenerate_active_rows() -> None:
    """Collinear, zero, or non-finite active rows raise RuntimeError."""
    cases = [
        # 2D slab with collinear active rows
        (
            torch.tensor(
                [[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 5.0]], **DD
            ),
            torch.tensor([True, True, False], device=DEVICE),
        ),
        # 1D wire with zero active row
        (
            torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], **DD
            ),
            torch.tensor([True, False, False], device=DEVICE),
        ),
        # NaN in an active row
        (
            torch.tensor(
                [[float("nan"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
                **DD,
            ),
            torch.tensor([True, True, False], device=DEVICE),
        ),
        # Inf in an active row
        (
            torch.tensor(
                [[float("inf"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
                **DD,
            ),
            torch.tensor([True, True, False], device=DEVICE),
        ),
        # Overflowing active Gram metric
        (
            torch.tensor(
                [[1e200, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]], **DD
            ),
            torch.tensor([True, True, False], device=DEVICE),
        ),
    ]
    for lat, per in cases:
        with pytest.raises(RuntimeError):
            count_image_rings_mctclib(lat, per, cutoff=5.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_subspace_validation_is_scale_and_dtype_invariant(
    dtype: torch.dtype,
) -> None:
    """Small valid cells are accepted identically across float32 and float64."""
    dd: DDType = {"device": DEVICE, "dtype": dtype}
    scale = 1e-5
    cutoff = 2.5 * scale

    lat_3d = scale * torch.eye(3, **dd)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    assert count_image_rings_mctclib(lat_3d, per_3d, cutoff).tolist() == [
        3,
        3,
        3,
    ]
    assert count_image_rings_cp2k(lat_3d, per_3d, cutoff).tolist() == [5, 5, 5]

    lat_1d = torch.tensor(
        [[scale, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    assert count_image_rings_mctclib(lat_1d, per_1d, cutoff).tolist() == [
        3,
        0,
        0,
    ]
    assert count_image_rings_cp2k(lat_1d, per_1d, cutoff).tolist() == [5, 0, 0]

    # Non-finite inactive rows are ignored in ring counts, shifts, and wrap.
    lat_nan = torch.tensor(
        [
            [6.0, 0.0, 0.0],
            [1.5, 5.5, 0.0],
            [float("nan"), float("inf"), -float("inf")],
        ],
        **dd,
    )
    lat_zero = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    for fn in (count_image_rings_cp2k, count_image_rings_mctclib):
        assert torch.equal(
            fn(lat_nan, per_2d, 10.0), fn(lat_zero, per_2d, 10.0)
        )

    shifts_nan = build_periodic_shifts(lat_nan, per_2d, 10.0)
    shifts_zero = build_periodic_shifts(lat_zero, per_2d, 10.0)
    assert torch.equal(shifts_nan.shifts, shifts_zero.shifts)

    pos = torch.tensor([[13.5, -2.5, 7.25]], **dd)
    lat_grad = lat_nan.clone().requires_grad_(True)
    wrapped, cell_shift = wrap_to_central_cell(pos, lat_grad, per_2d)
    ref_wrapped, ref_shift = wrap_to_central_cell(pos, lat_zero, per_2d)
    assert torch.equal(cell_shift, ref_shift)
    assert torch.allclose(wrapped, ref_wrapped)

    (grad,) = torch.autograd.grad(wrapped.sum(), lat_grad)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[2], torch.zeros(3, **dd))


def test_cutoff_and_shift_overflow_validation() -> None:
    """
    Invalid cutoffs, negative/malformed repetitions, and overflowing ring
    counts or shift tables raise ValueError.
    """
    lat = 5.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_0d = torch.tensor([False, False, False], device=DEVICE)
    valid_shifts = build_periodic_shifts(lat, per_3d, cutoff=5.0)
    cell = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0]], **DD), lattice=lat, periodic=per_3d
    )

    # Negative, non-finite, and boolean cutoffs fail even for 0D periodicity.
    bad_cutoffs: list[float] = [
        -1.0,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
    ]
    for bad in bad_cutoffs:
        for per in (per_3d, per_0d):
            for fn in (
                count_image_rings_cp2k,
                count_image_rings_mctclib,
                build_periodic_shifts,
            ):
                with pytest.raises(ValueError, match="cutoff"):
                    fn(lat, per, bad)

        with pytest.raises(ValueError, match="cutoff"):
            PeriodicShifts(
                shifts=valid_shifts.shifts,
                periodic_axes=valid_shifts.periodic_axes,
                cutoff=bad,
            )

        with pytest.raises(ValueError, match="cutoff"):
            valid_shifts.check_compatible(cell, bad)

    # Tiny valid 1D cell: scaled cutoff works, huge cutoff overflows rings.
    lat_tiny = torch.tensor(
        [[1e-12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    assert count_image_rings_mctclib(lat_tiny, per_1d, 5e-12).tolist() == [
        5,
        0,
        0,
    ]
    for fn in (
        count_image_rings_cp2k,
        count_image_rings_mctclib,
        build_periodic_shifts,
    ):
        with pytest.raises(ValueError, match="integer range"):
            fn(lat_tiny, per_1d, 5.0)

    # Per-axis repetition validation and 3D shift-table overflow (1301^3).
    for bad_rep in ((-1, 0, 0), (1, 2), (True, 0, 0), (650, 650, 650)):
        with pytest.raises(ValueError):
            lattice_shifts_mctclib(bad_rep)  # type: ignore[arg-type]

    # Per-axis ring count fits int32, but total shift box (1301^3) overflows.
    unit = torch.eye(3, **DD)
    assert count_image_rings_mctclib(unit, per_3d, 650.0).tolist() == [
        650,
        650,
        650,
    ]
    with pytest.raises(ValueError, match="integer range"):
        build_periodic_shifts(unit, per_3d, 650.0)


def test_subspace_shifts_and_check_compatible_zero_rows() -> None:
    """
    `build_periodic_shifts` and `check_compatible` work on 1D/2D zero rows
    and empty batches.
    """
    lat_2d = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    shifts = build_periodic_shifts(lat_2d, per_2d, cutoff=8.0)

    slab = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 2.0]], **DD),
        lattice=lat_2d,
        periodic=per_2d,
    )
    shifts.check_compatible(slab, cutoff=8.0)

    # Empty batch does not fail in shift construction or compatibility check.
    empty_lat = torch.empty((0, 3, 3), **DD)
    empty_per = torch.empty((0, 3), dtype=torch.bool, device=DEVICE)
    empty_shifts = build_periodic_shifts(empty_lat, empty_per, cutoff=8.0)
    assert empty_shifts.shifts.shape == (1, 3)
    empty_struct = hydrogens(
        torch.empty((0, 1, 3), **DD), lattice=empty_lat, periodic=empty_per
    )
    empty_shifts.check_compatible(empty_struct, cutoff=8.0)


def test_check_compatible_under_jacrev_and_forward_ad() -> None:
    """
    `check_compatible` still validates inactive wrappers under `jacrev`
    and skips active transforms under `jacrev`/`forward_ad.dual_level()`.
    """
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD)
    lat_small = 4.0 * torch.eye(3, **DD)
    lat_large = 20.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_2d = torch.tensor([True, True, False], device=DEVICE)

    ok_shifts = build_periodic_shifts(lat_small, per_3d, cutoff=8.0)
    small_ring_shifts = build_periodic_shifts(lat_large, per_3d, cutoff=8.0)
    missing_axis_shifts = build_periodic_shifts(lat_small, per_2d, cutoff=8.0)

    def check_fn(
        pos: Tensor, lat: Tensor, per: Tensor, *, shifts: PeriodicShifts
    ) -> Tensor:
        shifts.check_compatible(
            hydrogens(pos, lattice=lat, periodic=per), cutoff=8.0
        )
        return pos.square().sum()

    # Positions-only `jacrev`: `lattice` and `periodic` carry inactive
    # grad-tracking wrappers, so compatibility checks still run and catch
    # mismatched axes or insufficient image rings.
    grad_ok = jacrev(partial(check_fn, shifts=ok_shifts), argnums=0)(
        positions, lat_small, per_3d
    )
    assert torch.allclose(grad_ok, 2.0 * positions)

    with pytest.raises(ValueError, match="image rings"):
        jacrev(partial(check_fn, shifts=small_ring_shifts), argnums=0)(
            positions, lat_small, per_3d
        )

    with pytest.raises(ValueError, match="periodic_axes"):
        jacrev(partial(check_fn, shifts=missing_axis_shifts), argnums=0)(
            positions, lat_small, per_3d
        )

    # Differentiating w.r.t. `lattice` makes `lattice` an active transform,
    # so the ring check is skipped while axis compatibility still runs.
    grad_lat = jacrev(partial(check_fn, shifts=small_ring_shifts), argnums=1)(
        positions, lat_small, per_3d
    )
    assert torch.equal(grad_lat, torch.zeros_like(lat_small))

    # Eager `forward_ad.dual_level()`: plain `lattice` is still validated,
    # whereas a dual `lattice` is an active transform and skips ring checks.
    with torch.autograd.forward_ad.dual_level():
        dual_pos = torch.autograd.forward_ad.make_dual(
            positions, torch.ones_like(positions)
        )
        struct_plain_lat = hydrogens(
            dual_pos, lattice=lat_small, periodic=per_3d
        )
        ok_shifts.check_compatible(struct_plain_lat, cutoff=8.0)
        with pytest.raises(ValueError, match="image rings"):
            small_ring_shifts.check_compatible(struct_plain_lat, cutoff=8.0)

        dual_lat = torch.autograd.forward_ad.make_dual(
            lat_small, torch.ones_like(lat_small)
        )
        struct_dual_lat = hydrogens(
            positions, lattice=dual_lat, periodic=per_3d
        )
        small_ring_shifts.check_compatible(struct_dual_lat, cutoff=8.0)

    # Under `vmap`, `periodic` is an active transform so axis/ring checks skip.
    vmap_out = vmap(partial(check_fn, shifts=missing_axis_shifts))(
        positions.unsqueeze(0), lat_small.unsqueeze(0), per_3d.unsqueeze(0)
    )
    assert torch.allclose(vmap_out, positions.square().sum().unsqueeze(0))


def test_wrap_subspace_inactive_rows_zero_grad() -> None:
    """Wrapping 1D/2D cells ignores inactive rows and gives them zero grad."""
    positions = torch.tensor([[13.5, -2.5, 7.25], [-4.0, 12.0, -3.5]], **DD)
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    lat_zero = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    lat_tilt = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [4.0, 3.0, 10.0]], **DD
    )

    w_zero, s_zero = wrap_to_central_cell(positions, lat_zero, per_2d)
    w_tilt, s_tilt = wrap_to_central_cell(positions, lat_tilt, per_2d)
    assert torch.equal(s_zero, s_tilt)
    assert torch.allclose(w_zero, w_tilt, atol=1e-13, rtol=0)
    assert (s_zero[:, 2] == 0).all()
    assert torch.allclose(w_zero[:, 2], positions[:, 2], atol=1e-13, rtol=0)

    # Batched mixed-periodicity wrapping matches `vmap`.
    lat_1d = torch.tensor(
        [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    lat_b = torch.stack((lat_zero, lat_1d))
    per_b = torch.stack((per_2d, per_1d))
    pos_b = positions.unsqueeze(0).expand(2, -1, -1)
    wb, _ = wrap_to_central_cell(pos_b, lat_b, per_b)

    # Inactive lattice rows get identically zero gradient in jacrev & jacfwd.
    def wrap_sum(lat: Tensor) -> Tensor:
        return wrap_to_central_cell(positions, lat, per_2d)[0].sum()

    for lat in (lat_zero, lat_tilt):
        g_rev = jacrev(wrap_sum)(lat)
        g_fwd = jacfwd(wrap_sum)(lat)
        assert torch.allclose(g_rev, g_fwd, atol=1e-12, rtol=0)
        assert torch.equal(g_rev[2], torch.zeros(3, **DD))
        assert torch.equal(g_fwd[2], torch.zeros(3, **DD))

    # vmap over mixed-periodicity zero-row lattices.
    def wrap_one(p: Tensor, lat: Tensor, per: Tensor) -> Tensor:
        return wrap_to_central_cell(p, lat, per)[0]

    out_vmap = vmap(wrap_one)(pos_b, lat_b, per_b)
    assert torch.allclose(out_vmap, wb, atol=1e-13, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wrap_subspace_compile(dtype: torch.dtype) -> None:
    """Subspace-aware `wrap_to_central_cell` compiles on 2D zero rows."""
    dd: DDType = {"device": DEVICE, "dtype": dtype}
    positions = torch.tensor([[13.5, -2.5, 7.25]], **dd)
    lattice = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    periodic = torch.tensor([True, True, False], device=DEVICE)

    def fn(p: Tensor, lat: Tensor) -> Tensor:
        return wrap_to_central_cell(p, lat, periodic)[0]

    ref = fn(positions, lattice)
    out = compile_fullgraph(fn)(positions, lattice)
    assert torch.allclose(
        out, ref, atol=1e-6 if dtype == torch.float32 else 1e-13
    )

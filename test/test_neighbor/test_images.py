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
Test the periodic images: `count_image_rings`, `build_periodic_shifts` and
`wrap_to_central_cell`.

The unit tests check the ring-count formula against an independent, literal
port of mctc-lib's Fortran subroutine, and test the shift table and cell
wrapping built on top of it.
"""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

from tad_mctc.autograd import no_vmap_fallback
from tad_mctc.neighbor import active_lattice
from tad_mctc.neighbor.images import (
    PeriodicShifts,
    build_periodic_shifts,
    count_image_rings,
    lattice_shifts_mctclib,
    reduce_basis,
    wrap_to_central_cell,
)
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD as DDType
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, hydrogens

DD: DDType = {"device": DEVICE, "dtype": torch.double}


##############################################################################
# count_image_rings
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


def _reference_get_translations(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> list[int]:
    """
    Literal, independent port of mctc-lib's ``get_translations``
    (``src/mctc/cutoff.f90``), used as ground truth for
    :func:`count_image_rings`.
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
_SLAB_ZERO = torch.tensor(
    [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 0.0]], dtype=torch.double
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
def test_count_image_rings_matches_reference_loop(
    lattice: Tensor, periodic: list[bool], cutoff: float
) -> None:
    """The vectorised, `ceil`-based ring count agrees exactly with a
    literal port of mctc-lib's own `get_translations` formula."""
    periodic_t = torch.tensor(periodic, device=DEVICE)
    rings = count_image_rings(lattice.to(DEVICE), periodic_t, cutoff)
    expected = _reference_get_translations(lattice, periodic_t, cutoff)
    assert rings.tolist() == expected


def test_count_image_rings_zero_on_nonperiodic_axis() -> None:
    """A non-periodic axis gets zero rings, however large the cutoff."""
    lattice = _SLAB.to(DEVICE)
    periodic = torch.tensor([True, True, False], device=DEVICE)

    rings = count_image_rings(lattice, periodic, cutoff=50.0)
    assert rings[2].item() == 0
    assert rings[0].item() > 0
    assert rings[1].item() > 0


def test_count_image_rings_accepts_batched_lattice() -> None:
    """A batch of lattices, `(..., 3, 3)`, gives each one its own ring
    count, matching calling the unbatched function once per lattice."""
    periodic = torch.tensor([True, True, True], device=DEVICE)
    batch = torch.stack(
        [_CUBIC.to(DEVICE), _SMALL_CUBIC.to(DEVICE), _TRICLINIC.to(DEVICE)]
    )

    batched_rings = count_image_rings(batch, periodic, cutoff=9.0)
    expected = torch.stack(
        [count_image_rings(lat, periodic, cutoff=9.0) for lat in batch]
    )
    assert torch.equal(batched_rings, expected)


def test_count_image_rings_rejects_degenerate_cell() -> None:
    """A cell with zero volume cannot define an interplanar spacing, so it
    is rejected rather than looping forever or dividing by zero."""
    lattice = torch.zeros(3, 3, device=DEVICE, dtype=torch.double)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    with pytest.raises(RuntimeError):
        count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_rejects_malformed_lattice_shape() -> None:
    """A lattice that is not `(..., 3, 3)` cannot define interplanar
    spacings, so it is rejected before any determinant is taken."""
    lattice = torch.zeros(3, 2, device=DEVICE, dtype=torch.double)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    with pytest.raises(RuntimeError):
        count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_rejects_malformed_periodic_shape() -> None:
    """`periodic` must broadcast against the lattice batch, either as a
    bare `(3,)` mask or one matching the batch shape exactly."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, True], device=DEVICE)

    with pytest.raises(RuntimeError):
        count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_left_handed_cell() -> None:
    """Swapping two lattice vectors flips the cell's handedness but not
    its geometry, so the ring counts swap along with the vectors."""
    lattice = _TRICLINIC.to(DEVICE)
    left_handed = lattice[[1, 0, 2]]
    assert torch.linalg.det(left_handed) < 0
    periodic = torch.tensor([True, True, True], device=DEVICE)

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
    for any ``cutoff > 0`` on its own, so the only case where the formula
    itself calls for zero rings is ``cutoff == 0.0`` exactly.
    """
    lattice = _CUBIC.to(DEVICE)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    rings = count_image_rings(lattice, periodic, cutoff=0.0)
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
    the max of calling `count_image_rings` on each lattice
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
        [count_image_rings(lat, periodic, cutoff) for lat in lattices]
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
    """
    A slab is periodic in two axes only, and folding the third would move an
    atom to a physically different place, so non-periodic axes remain
    untouched.
    """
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
    lat_2d_zero = _SLAB_ZERO.to(**DD)
    lat_2d_orth = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.0, 0.0, 40.0]], **DD
    )
    lat_2d_tilt = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [12.0, 4.0, 0.5]], **DD
    )

    ref = count_image_rings(lat_2d_orth, periodic_2d, cutoff=10.0)
    assert ref[2].item() == 0
    assert torch.equal(
        count_image_rings(lat_2d_zero, periodic_2d, cutoff=10.0), ref
    )
    assert torch.equal(
        count_image_rings(lat_2d_tilt, periodic_2d, cutoff=10.0), ref
    )

    periodic_1d = torch.tensor([False, True, False], device=DEVICE)
    lat_1d_zero = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    lat_1d_tilt = torch.tensor(
        [[2.0, 2.0, 0.0], [3.0, 4.0, 0.0], [9.0, 1.0, 0.2]], **DD
    )
    r_zero = count_image_rings(lat_1d_zero, periodic_1d, cutoff=12.0)
    r_tilt = count_image_rings(lat_1d_tilt, periodic_1d, cutoff=12.0)
    assert torch.equal(r_zero, r_tilt)
    assert r_zero[0].item() == 0 and r_zero[2].item() == 0
    assert r_zero[1].item() > 0

    # 0D cell with all-zero lattice is valid and yields zero rings.
    periodic_0d = torch.tensor([False, False, False], device=DEVICE)
    lat_0d = torch.zeros((3, 3), **DD)
    assert count_image_rings(lat_0d, periodic_0d, cutoff=12.0).tolist() == [
        0,
        0,
        0,
    ]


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
            count_image_rings(lat, per, cutoff=5.0)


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
    assert count_image_rings(lat_3d, per_3d, cutoff).tolist() == [3, 3, 3]

    lat_1d = torch.tensor(
        [[scale, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **dd
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    assert count_image_rings(lat_1d, per_1d, cutoff).tolist() == [3, 0, 0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_subspace_ops_ignore_nonfinite_inactive_rows(
    dtype: torch.dtype,
) -> None:
    """Non-finite inactive rows are ignored by rings, shifts, and wrapping."""
    dd: DDType = {"device": DEVICE, "dtype": dtype}
    lat_nan = torch.tensor(
        [
            [6.0, 0.0, 0.0],
            [1.5, 5.5, 0.0],
            [float("nan"), float("inf"), -float("inf")],
        ],
        **dd,
    )
    lat_zero = _SLAB_ZERO.to(**dd)
    per_2d = torch.tensor([True, True, False], device=DEVICE)

    assert torch.equal(
        count_image_rings(lat_nan, per_2d, 10.0),
        count_image_rings(lat_zero, per_2d, 10.0),
    )
    assert torch.equal(
        build_periodic_shifts(lat_nan, per_2d, 10.0).shifts,
        build_periodic_shifts(lat_zero, per_2d, 10.0).shifts,
    )

    pos = torch.tensor([[13.5, -2.5, 7.25]], **dd)
    lat_grad = lat_nan.clone().requires_grad_(True)
    wrapped, cell_shift = wrap_to_central_cell(pos, lat_grad, per_2d)
    ref_wrapped, ref_shift = wrap_to_central_cell(pos, lat_zero, per_2d)
    assert torch.equal(cell_shift, ref_shift)
    assert torch.allclose(wrapped, ref_wrapped)

    (grad,) = torch.autograd.grad(wrapped.sum(), lat_grad)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[2], torch.zeros(3, **dd))


@pytest.mark.parametrize(
    "bad_cutoff",
    [-1.0, float("nan"), float("inf"), -float("inf"), True],
    ids=["negative", "nan", "inf", "neg-inf", "bool"],
)
def test_rejects_invalid_cutoffs(bad_cutoff: float) -> None:
    """Negative, non-finite, and boolean cutoffs fail across all image APIs."""
    lat = 5.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_0d = torch.tensor([False, False, False], device=DEVICE)
    valid_shifts = build_periodic_shifts(lat, per_3d, cutoff=5.0)
    cell = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0]], **DD), lattice=lat, periodic=per_3d
    )

    for per in (per_3d, per_0d):
        for fn in (count_image_rings, build_periodic_shifts):
            with pytest.raises(ValueError, match="cutoff"):
                fn(lat, per, bad_cutoff)

    with pytest.raises(ValueError, match="cutoff"):
        PeriodicShifts(
            shifts=valid_shifts.shifts,
            periodic_axes=valid_shifts.periodic_axes,
            cutoff=bad_cutoff,
        )

    with pytest.raises(ValueError, match="cutoff"):
        valid_shifts.check_compatible(cell, bad_cutoff)


def test_rejects_ring_and_shift_box_overflow() -> None:
    """Overflowing per-axis rings or total 3D shift tables raise ValueError."""
    lat_tiny = torch.tensor(
        [[1e-12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    per_1d = torch.tensor([True, False, False], device=DEVICE)
    assert count_image_rings(lat_tiny, per_1d, 5e-12).tolist() == [5, 0, 0]
    for fn in (count_image_rings, build_periodic_shifts):
        with pytest.raises(ValueError, match="integer range"):
            fn(lat_tiny, per_1d, 5.0)

    # Per-axis ring count fits int32, but total shift box (1301^3) overflows.
    unit = torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    assert count_image_rings(unit, per_3d, 650.0).tolist() == [650, 650, 650]
    with pytest.raises(ValueError, match="integer range"):
        build_periodic_shifts(unit, per_3d, 650.0)


def test_lattice_shifts_mctclib_rejects_invalid_repetitions() -> None:
    """Negative, wrong-length, boolean, and overflowing repetitions fail."""
    for bad_rep in ((-1, 0, 0), (1, 2), (True, 0, 0), (650, 650, 650)):
        with pytest.raises(ValueError):
            lattice_shifts_mctclib(bad_rep)  # type: ignore[arg-type]


def test_subspace_shifts_and_check_compatible_zero_rows() -> None:
    """
    `build_periodic_shifts` and `check_compatible` work on 1D/2D zero rows
    and empty batches.
    """
    lat_2d = _SLAB_ZERO.to(**DD)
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
    assert count_image_rings(empty_lat, empty_per, 8.0).shape == (0, 3)
    assert count_image_rings(empty_lat.float(), per_2d, 8.0).shape == (0, 3)
    empty_struct = hydrogens(
        torch.empty((0, 1, 3), **DD), lattice=empty_lat, periodic=empty_per
    )
    empty_shifts.check_compatible(empty_struct, cutoff=8.0)


def _check_compatible_loss(
    pos: Tensor, lat: Tensor, per: Tensor, *, shifts: PeriodicShifts
) -> Tensor:
    """Validate `shifts` compatibility and return a scalar of `pos`."""
    shifts.check_compatible(hydrogens(pos, lattice=lat, periodic=per), 8.0)
    return pos.square().sum()


def _check_compatible_setup() -> (
    tuple[
        Tensor, Tensor, Tensor, PeriodicShifts, PeriodicShifts, PeriodicShifts
    ]
):
    """Shared cell and valid/incompatible `PeriodicShifts` fixtures."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD)
    lat_small = 4.0 * torch.eye(3, **DD)
    lat_large = 20.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_2d = torch.tensor([True, True, False], device=DEVICE)

    ok_shifts = build_periodic_shifts(lat_small, per_3d, cutoff=8.0)
    small_ring_shifts = build_periodic_shifts(lat_large, per_3d, cutoff=8.0)
    missing_axis_shifts = build_periodic_shifts(lat_small, per_2d, cutoff=8.0)
    return (
        positions,
        lat_small,
        per_3d,
        ok_shifts,
        small_ring_shifts,
        missing_axis_shifts,
    )


def test_check_compatible_under_jacrev() -> None:
    """
    Under `jacrev`, inactive wrappers are still validated while active
    differentiated `lattice` skips the ring check.
    """
    (
        positions,
        lat_small,
        per_3d,
        ok_shifts,
        small_ring_shifts,
        missing_axis_shifts,
    ) = _check_compatible_setup()

    # Positions-only `jacrev`: `lattice` and `periodic` carry inactive
    # grad-tracking wrappers, so compatibility checks still run.
    grad_ok = jacrev(partial(_check_compatible_loss, shifts=ok_shifts))(
        positions, lat_small, per_3d
    )
    assert torch.allclose(grad_ok, 2.0 * positions)

    with pytest.raises(ValueError, match="image rings"):
        jacrev(partial(_check_compatible_loss, shifts=small_ring_shifts))(
            positions, lat_small, per_3d
        )

    with pytest.raises(ValueError, match="periodic_axes"):
        jacrev(partial(_check_compatible_loss, shifts=missing_axis_shifts))(
            positions, lat_small, per_3d
        )

    # Differentiating w.r.t. `lattice` makes it active, skipping ring checks.
    grad_lat = jacrev(
        partial(_check_compatible_loss, shifts=small_ring_shifts), argnums=1
    )(positions, lat_small, per_3d)
    assert torch.equal(grad_lat, torch.zeros_like(lat_small))


def test_check_compatible_under_forward_ad() -> None:
    """
    Under `forward_ad.dual_level()`, plain `lattice` is still validated while
    a dual `lattice` skips ring checks.
    """
    positions, lat_small, per_3d, ok_shifts, small_ring_shifts, _ = (
        _check_compatible_setup()
    )

    with torch.autograd.forward_ad.dual_level():
        dual_pos = torch.autograd.forward_ad.make_dual(
            positions, torch.ones_like(positions)
        )
        plain_lat_cell = hydrogens(dual_pos, lattice=lat_small, periodic=per_3d)
        ok_shifts.check_compatible(plain_lat_cell, cutoff=8.0)
        with pytest.raises(ValueError, match="image rings"):
            small_ring_shifts.check_compatible(plain_lat_cell, cutoff=8.0)

        dual_lat = torch.autograd.forward_ad.make_dual(
            lat_small, torch.ones_like(lat_small)
        )
        dual_lat_cell = hydrogens(positions, lattice=dual_lat, periodic=per_3d)
        small_ring_shifts.check_compatible(dual_lat_cell, cutoff=8.0)


def test_check_compatible_skips_under_vmap() -> None:
    """Under `vmap`, batched `periodic` is active so axis/ring checks skip."""
    positions, lat_small, per_3d, _, _, missing_axis_shifts = (
        _check_compatible_setup()
    )

    out = vmap(partial(_check_compatible_loss, shifts=missing_axis_shifts))(
        positions.unsqueeze(0), lat_small.unsqueeze(0), per_3d.unsqueeze(0)
    )
    assert torch.allclose(out, positions.square().sum().unsqueeze(0))


def test_wrap_subspace_ignores_inactive_rows_and_zero_grad() -> None:
    """Wrapping 2D cells ignores inactive rows and gives them zero grad."""
    positions = torch.tensor([[13.5, -2.5, 7.25], [-4.0, 12.0, -3.5]], **DD)
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    lat_zero = _SLAB_ZERO.to(**DD)
    lat_tilt = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [4.0, 3.0, 10.0]], **DD
    )

    w_zero, s_zero = wrap_to_central_cell(positions, lat_zero, per_2d)
    w_tilt, s_tilt = wrap_to_central_cell(positions, lat_tilt, per_2d)
    assert torch.equal(s_zero, s_tilt)
    assert torch.allclose(w_zero, w_tilt, atol=1e-13, rtol=0)
    assert (s_zero[:, 2] == 0).all()
    assert torch.allclose(w_zero[:, 2], positions[:, 2], atol=1e-13, rtol=0)

    def wrap_sum(lat: Tensor) -> Tensor:
        return wrap_to_central_cell(positions, lat, per_2d)[0].sum()

    for lat in (lat_zero, lat_tilt):
        g_rev = jacrev(wrap_sum)(lat)
        g_fwd = jacfwd(wrap_sum)(lat)
        assert torch.allclose(g_rev, g_fwd, atol=1e-12, rtol=0)
        assert torch.equal(g_rev[2], torch.zeros(3, **DD))
        assert torch.equal(g_fwd[2], torch.zeros(3, **DD))


def test_wrap_subspace_batched_matches_vmap() -> None:
    """Batched mixed-periodicity wrapping with zero rows matches `vmap`."""
    positions = torch.tensor([[13.5, -2.5, 7.25], [-4.0, 12.0, -3.5]], **DD)
    lat_2d = _SLAB_ZERO.to(**DD)
    lat_1d = torch.tensor(
        [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], **DD
    )
    per_b = torch.tensor(
        [[True, True, False], [True, False, False]], device=DEVICE
    )
    lat_b = torch.stack((lat_2d, lat_1d))
    pos_b = positions.unsqueeze(0).expand(2, -1, -1)

    wrapped_batch, _ = wrap_to_central_cell(pos_b, lat_b, per_b)

    def wrap_one(p: Tensor, lat: Tensor, per: Tensor) -> Tensor:
        return wrap_to_central_cell(p, lat, per)[0]

    assert torch.allclose(
        vmap(wrap_one)(pos_b, lat_b, per_b), wrapped_batch, atol=1e-13, rtol=0
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_wrap_subspace_compile() -> None:
    """Subspace-aware `wrap_to_central_cell` compiles on 2D zero rows."""
    dd: DDType = {"device": DEVICE, "dtype": torch.float32}
    positions = torch.tensor([[13.5, -2.5, 7.25]], **dd)
    lattice = _SLAB_ZERO.to(**dd)
    periodic = torch.tensor([True, True, False], device=DEVICE)

    def fn(p: Tensor, lat: Tensor) -> Tensor:
        return wrap_to_central_cell(p, lat, periodic)[0]

    ref = fn(positions, lattice)
    out = compile_fullgraph(fn)(positions, lattice)
    assert torch.allclose(out, ref, atol=1e-6)


##############################################################################
# reduce_basis
##############################################################################


def _sheared_3d_ref() -> tuple[Tensor, Tensor]:
    """Triclinic reference basis and a strongly sheared unimodular version."""
    a1 = torch.tensor([4.0, 1.0, 0.0], **DD)
    a2 = torch.tensor([0.5, 5.0, 0.5], **DD)
    a3 = torch.tensor([-0.5, 0.5, 6.0], **DD)
    ref = torch.stack((a1, a2, a3))
    lat = ref.clone()
    lat[1] = lat[1] + 5.0 * lat[0]
    lat[2] = lat[2] - 4.0 * lat[0] + 3.0 * lat[1]
    lat[0] = lat[0] - 2.0 * lat[2]
    return ref, lat


def _cutoff_points(lattice: Tensor, periodic: Tensor, rcut: float) -> Tensor:
    """Lattice points within ``rcut`` for comparing equivalent bases."""
    shifts = build_periodic_shifts(lattice, periodic, cutoff=rcut).shifts
    pts = shifts.to(lattice.dtype) @ active_lattice(lattice, periodic)
    return pts[pts.norm(dim=-1) <= rcut]


def _same_point_set(pts1: Tensor, pts2: Tensor, tol: float = 1e-11) -> bool:
    """True iff two point clouds contain the same vectors within ``tol``."""
    if pts1.shape != pts2.shape:
        return False

    dists = torch.cdist(pts1, pts2)
    return bool(
        (dists.amin(dim=-1) < tol).all() and (dists.amin(dim=0) < tol).all()
    )


@pytest.mark.parametrize("kind", ["3d-sheared", "2d-xz", "2d-xy", "1d", "0d"])
def test_reduce_basis_invariants_and_lattice_equivalence(kind: str) -> None:
    """Basis reduction preserves lattice, covolume, and unimodular transform."""
    ref3, sheared3 = _sheared_3d_ref()
    if kind == "3d-sheared":
        ref, lat = ref3, sheared3
        periodic = torch.tensor([True, True, True], device=DEVICE)
    elif kind == "2d-xz":
        ref = torch.stack((ref3[0], torch.zeros(3, **DD), ref3[2]))
        lat = ref.clone()
        lat[1] = torch.tensor([99.0, -77.0, 123.0], **DD)
        lat[2] = lat[2] + 7.0 * lat[0]
        periodic = torch.tensor([True, False, True], device=DEVICE)
    elif kind == "2d-xy":
        ref = torch.tensor(
            [[3.0, 2.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], **DD
        )
        lat = torch.tensor(
            [[5.0, 0.0, 0.0], [14.0, 1.0, 0.0], [0.0, 0.0, 0.0]], **DD
        )
        periodic = torch.tensor([True, True, False], device=DEVICE)
    elif kind == "1d":
        ref = torch.stack((torch.zeros(3, **DD), ref3[1], torch.zeros(3, **DD)))
        lat = ref.clone()
        periodic = torch.tensor([False, True, False], device=DEVICE)
    else:
        ref = torch.zeros((3, 3), **DD)
        lat = torch.zeros((3, 3), **DD)
        periodic = torch.tensor([False, False, False], device=DEVICE)

    reduced, transform = reduce_basis(lat, periodic)
    assert transform.dtype == torch.long
    assert round(float(torch.linalg.det(transform.double()))) == 1
    assert torch.allclose(
        reduced,
        transform.to(lat.dtype) @ active_lattice(lat, periodic),
        atol=1e-12,
        rtol=0,
    )

    # Inactive rows are zeroed and untouched by the basis-change matrix.
    eye = torch.eye(3, dtype=torch.long, device=DEVICE)
    for k in range(3):
        if not bool(periodic[k]):
            assert torch.equal(reduced[k], torch.zeros(3, **DD))
            assert torch.equal(transform[k], eye[k])
            assert torch.equal(transform[:, k], eye[:, k])

    # Pairwise size-reduction invariant on all active pairs.
    thr2 = math.sqrt(torch.finfo(torch.float64).eps)
    for i in range(3):
        for j in range(3):
            if i != j and bool(periodic[i]) and bool(periodic[j]):
                dot = abs(float(reduced[i] @ reduced[j]))
                norm2_j = float(reduced[j] @ reduced[j])
                assert dot <= (0.5 + thr2) * norm2_j

    if kind in ("3d-sheared", "2d-xz", "2d-xy"):
        rcut = 10.1
        assert _same_point_set(
            _cutoff_points(ref, periodic, rcut),
            _cutoff_points(reduced, periodic, rcut),
        )


def test_reduce_basis_ties_and_already_reduced_terminate() -> None:
    """Exact 60-degree ties and already-reduced cells terminate cleanly."""
    hex_lat = torch.tensor(
        [[6.0, 0.0, 0.0], [3.0, 3.0 * math.sqrt(3.0), 0.0], [0.0, 0.0, 0.0]],
        **DD,
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    reduced, transform = reduce_basis(hex_lat, per_2d)
    assert torch.equal(transform, torch.eye(3, dtype=torch.long, device=DEVICE))
    assert torch.allclose(reduced, hex_lat, atol=1e-13, rtol=0)


def test_reduce_basis_batched_vmap_and_float32() -> None:
    """Batched, empty-batch, `vmap`, and `float32` basis reduction agree."""
    ref3, sheared3 = _sheared_3d_ref()
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    batch = torch.stack((ref3, sheared3))

    red_b, u_b = reduce_basis(batch, per_3d)
    for idx, lat in enumerate((ref3, sheared3)):
        red_i, u_i = reduce_basis(lat, per_3d)
        assert torch.allclose(red_b[idx], red_i, atol=1e-12, rtol=0)
        assert torch.equal(u_b[idx], u_i)

    def reduce_one(lat: Tensor) -> tuple[Tensor, Tensor]:
        return reduce_basis(lat, per_3d)

    with no_vmap_fallback():
        red_v, u_v = vmap(reduce_one)(batch)

    assert torch.equal(red_v, red_b)
    assert torch.equal(u_v, u_b)

    # Empty batch and float32 dtype propagation.
    empty_red, empty_u = reduce_basis(torch.empty((0, 3, 3), **DD), per_3d)
    assert empty_red.shape == (0, 3, 3)
    assert empty_u.shape == (0, 3, 3)

    red32, u32 = reduce_basis(sheared3.float(), per_3d)
    assert red32.dtype == torch.float32
    assert torch.equal(u32, u_b[1])


def test_reduce_basis_autograd_and_nonfinite_inactive() -> None:
    """`jacrev` and `jacfwd` agree and zero out non-finite inactive rows."""
    lat = torch.tensor(
        [
            [5.0, 0.0, 0.0],
            [14.0, 1.0, 0.0],
            [float("nan"), float("inf"), -float("inf")],
        ],
        **DD,
    )
    per_2d = torch.tensor([True, True, False], device=DEVICE)

    def reduced_only(cell: Tensor) -> Tensor:
        return reduce_basis(cell, per_2d)[0]

    g_rev = jacrev(reduced_only)(lat)
    g_fwd = jacfwd(reduced_only)(lat)
    assert torch.isfinite(g_rev).all()
    assert torch.allclose(g_rev, g_fwd, atol=1e-12, rtol=0)
    assert torch.equal(g_rev[..., 2, :], torch.zeros_like(g_rev[..., 2, :]))


def test_reduce_basis_rejects_degenerate_and_malformed() -> None:
    """Collinear active rows and malformed shapes raise `RuntimeError`."""
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    collinear = torch.tensor(
        [[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 5.0]], **DD
    )
    with pytest.raises(RuntimeError):
        reduce_basis(collinear, per_2d)

    def reduce_one(lat: Tensor) -> Tensor:
        return reduce_basis(lat, per_2d)[0]

    with pytest.raises(RuntimeError):
        vmap(reduce_one)(collinear.unsqueeze(0))

    with pytest.raises(RuntimeError):
        reduce_basis(torch.zeros((3, 2), **DD), per_2d)

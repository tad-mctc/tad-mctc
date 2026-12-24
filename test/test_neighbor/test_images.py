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
from tad_mctc.neighbor import cell as _cell
from tad_mctc.neighbor.cell import ActiveCell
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


def test_count_image_rings_rejects_malformed_lattice_shape() -> None:
    """A lattice that is not `(..., 3, 3)` cannot define interplanar
    spacings, so it is rejected before any determinant is taken."""
    lattice = torch.zeros(3, 2, device=DEVICE, dtype=torch.double)
    periodic = torch.tensor([True, True, True], device=DEVICE)

    with pytest.raises(RuntimeError):
        count_image_rings(lattice, periodic, cutoff=10.0)


def test_count_image_rings_rejects_malformed_periodic_shape() -> None:
    """`periodic` must have trailing size 3 and broadcast against the lattice
    batch."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, True], device=DEVICE)

    with pytest.raises(RuntimeError):
        count_image_rings(lattice, periodic, cutoff=10.0)

    # Incompatible batch dimensions `(2,)` vs `(3,)` are also rejected.
    with pytest.raises(RuntimeError):
        count_image_rings(
            lattice.expand(2, 3, 3),
            torch.ones((3, 3), dtype=torch.bool, device=DEVICE),
            cutoff=10.0,
        )


def test_count_image_rings_broadcasts_shared_lattice_against_periodic() -> None:
    """A shared `(3, 3)` lattice broadcasts cleanly against a `(B, 3)` mask."""
    lattice = _TRICLINIC.to(DEVICE)
    mixed = torch.tensor(
        [[True, True, True], [True, False, False]], device=DEVICE
    )
    rings = count_image_rings(lattice, mixed, cutoff=10.0)
    expected = torch.stack(
        [count_image_rings(lattice, row, cutoff=10.0) for row in mixed]
    )
    assert torch.equal(rings, expected)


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


def test_build_periodic_shifts_returns_matching_bundle() -> None:
    """`build_periodic_shifts`'s returned `.shifts`/`.periodic_axes`/`.cutoff`
    match its inputs, include the zero shift, hold every shift once, and
    agree between a single cell and a batch of one."""
    lattice = _TRICLINIC.to(DEVICE)
    periodic = torch.tensor([True, False, True], device=DEVICE)
    cutoff = 9.0

    bundle = build_periodic_shifts(lattice, periodic, cutoff)
    batch_one = build_periodic_shifts(
        lattice.unsqueeze(0), periodic.unsqueeze(0), cutoff
    )

    assert isinstance(bundle, PeriodicShifts)
    assert torch.equal(bundle.periodic_axes, periodic)
    assert bundle.cutoff == cutoff
    assert bundle.shifts.dtype == torch.long
    assert torch.unique(bundle.shifts, dim=0).shape == bundle.shifts.shape
    zero = torch.zeros(3, dtype=torch.long, device=DEVICE)
    assert bool((bundle.shifts == zero).all(-1).any())
    assert torch.equal(bundle.shifts, batch_one.shifts)
    assert torch.equal(bundle.periodic_axes, batch_one.periodic_axes)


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


##############################################################################
# PeriodicShifts
##############################################################################


@pytest.mark.parametrize(
    "shifts_spec,periodic_spec",
    [
        pytest.param((3,), (True, True, True), id="shifts-shape"),
        pytest.param("float", (True, True, True), id="shifts-dtype"),
        pytest.param((1, 3), (True, True), id="periodic-shape"),
        pytest.param((1, 3), (1, 1, 1), id="periodic-dtype"),
    ],
)
def test_periodic_shifts_rejects_invalid_fields(
    shifts_spec: tuple[int, ...] | str,
    periodic_spec: tuple[bool | int, ...],
) -> None:
    """`PeriodicShifts` rejects malformed `shifts` or `periodic_axes`."""
    shifts = (
        torch.zeros(1, 3, dtype=torch.double, device=DEVICE)
        if isinstance(shifts_spec, str)
        else torch.zeros(shifts_spec, dtype=torch.long, device=DEVICE)
    )
    periodic = torch.tensor(periodic_spec, device=DEVICE)
    with pytest.raises(RuntimeError):
        PeriodicShifts(shifts=shifts, periodic_axes=periodic, cutoff=10.0)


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
        (
            [[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            [True, True, False],
        ),
        (
            [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            [True, False, False],
        ),
        (
            [[float("nan"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
            [True, True, False],
        ),
        (
            [[float("inf"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
            [True, True, False],
        ),
        (
            [[1e200, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]],
            [True, True, False],
        ),
    ]
    for lat_rows, per_flags in cases:
        with pytest.raises(RuntimeError):
            count_image_rings(
                torch.tensor(lat_rows, **DD),
                torch.tensor(per_flags, device=DEVICE),
                cutoff=5.0,
            )


def test_subspace_validation_is_scale_and_dtype_invariant() -> None:
    """Small valid cells are accepted even in float32 (no eps determinant
    floor)."""
    dd: DDType = {"device": DEVICE, "dtype": torch.float32}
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


def _slab_with_inactive_rows() -> tuple[Tensor, Tensor, Tensor]:
    """2D slab with zero, tilted, and non-finite inactive row variants."""
    lat_zero = _SLAB_ZERO.to(**DD)
    lat_tilt = torch.tensor(
        [[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [4.0, 3.0, 10.0]], **DD
    )
    lat_nan = torch.tensor(
        [
            [6.0, 0.0, 0.0],
            [1.5, 5.5, 0.0],
            [float("nan"), float("inf"), -float("inf")],
        ],
        **DD,
    )
    return lat_zero, lat_tilt, lat_nan


def test_subspace_ops_ignore_inactive_rows() -> None:
    """Tilted and non-finite inactive rows are ignored by rings, shifts, and
    wrapping."""
    lat_zero, lat_tilt, lat_nan = _slab_with_inactive_rows()
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    positions = torch.tensor([[13.5, -2.5, 7.25], [-4.0, 12.0, -3.5]], **DD)

    ref_rings = count_image_rings(lat_zero, per_2d, 10.0)
    ref_shifts = build_periodic_shifts(lat_zero, per_2d, 10.0).shifts
    ref_wrap, ref_cell_shift = wrap_to_central_cell(positions, lat_zero, per_2d)
    assert (ref_cell_shift[:, 2] == 0).all()
    assert torch.allclose(ref_wrap[:, 2], positions[:, 2], atol=1e-13, rtol=0)

    for lat in (lat_tilt, lat_nan):
        assert torch.equal(count_image_rings(lat, per_2d, 10.0), ref_rings)
        assert torch.equal(
            build_periodic_shifts(lat, per_2d, 10.0).shifts, ref_shifts
        )
        wrapped, cell_shift = wrap_to_central_cell(positions, lat, per_2d)
        assert torch.equal(cell_shift, ref_cell_shift)
        assert torch.allclose(wrapped, ref_wrap, atol=1e-13, rtol=0)


def test_wrap_inactive_rows_have_zero_grad() -> None:
    """Wrapping 2D cells gives finite matching `jacrev`/`jacfwd` gradients and
    zero gradient on tilted or non-finite inactive rows."""
    _, lat_tilt, lat_nan = _slab_with_inactive_rows()
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    positions = torch.tensor([[13.5, -2.5, 7.25], [-4.0, 12.0, -3.5]], **DD)

    def wrap_sum(lat: Tensor) -> Tensor:
        return wrap_to_central_cell(positions, lat, per_2d)[0].sum()

    for lat in (lat_tilt, lat_nan):
        g_rev = jacrev(wrap_sum)(lat)
        g_fwd = jacfwd(wrap_sum)(lat)
        assert torch.isfinite(g_rev).all()
        assert torch.allclose(g_rev, g_fwd, atol=1e-12, rtol=0)
        assert torch.equal(g_rev[2], torch.zeros(3, **DD))
        assert torch.equal(g_fwd[2], torch.zeros(3, **DD))


def test_rejects_invalid_cutoffs() -> None:
    """Negative, non-finite, and boolean cutoffs fail across all image APIs."""
    lat = 5.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_0d = torch.tensor([False, False, False], device=DEVICE)
    valid_shifts = build_periodic_shifts(lat, per_3d, cutoff=5.0)
    cell = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0]], **DD), lattice=lat, periodic=per_3d
    )

    for bad_cutoff in (-1.0, float("nan"), float("inf"), -float("inf"), True):
        with pytest.raises(ValueError, match="cutoff"):
            count_image_rings(lat, per_3d, bad_cutoff)

    with pytest.raises(ValueError, match="cutoff"):
        count_image_rings(lat, per_0d, -1.0)
    with pytest.raises(ValueError, match="cutoff"):
        build_periodic_shifts(lat, per_3d, -1.0)
    with pytest.raises(ValueError, match="cutoff"):
        PeriodicShifts(
            shifts=valid_shifts.shifts,
            periodic_axes=valid_shifts.periodic_axes,
            cutoff=-1.0,
        )
    with pytest.raises(ValueError, match="cutoff"):
        valid_shifts.check_compatible(cell, -1.0)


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


def test_check_compatible_accepts_2d_zero_rows() -> None:
    """`build_periodic_shifts` and `check_compatible` accept 2D zero rows."""
    lat_2d = _SLAB_ZERO.to(**DD)
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    shifts = build_periodic_shifts(lat_2d, per_2d, cutoff=8.0)

    slab = hydrogens(
        torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 2.0]], **DD),
        lattice=lat_2d,
        periodic=per_2d,
    )
    shifts.check_compatible(slab, cutoff=8.0)


def test_empty_batch_image_ops() -> None:
    """Empty batches succeed in ring counting, shift building, and
    compatibility checks."""
    per_2d = torch.tensor([True, True, False], device=DEVICE)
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


def test_check_compatible_under_jacrev() -> None:
    """Under `jacrev`, inactive `lattice`/`periodic` are validated while active
    differentiated `lattice` skips ring checks."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD)
    lat_small = 4.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_2d = torch.tensor([True, True, False], device=DEVICE)

    ok_shifts = build_periodic_shifts(lat_small, per_3d, cutoff=8.0)
    small_ring = build_periodic_shifts(20.0 * torch.eye(3, **DD), per_3d, 8.0)
    missing_axis = build_periodic_shifts(lat_small, per_2d, cutoff=8.0)

    grad_ok = jacrev(partial(_check_compatible_loss, shifts=ok_shifts))(
        positions, lat_small, per_3d
    )
    assert torch.allclose(grad_ok, 2.0 * positions)
    with pytest.raises(ValueError, match="image rings"):
        jacrev(partial(_check_compatible_loss, shifts=small_ring))(
            positions, lat_small, per_3d
        )
    with pytest.raises(ValueError, match="periodic_axes"):
        jacrev(partial(_check_compatible_loss, shifts=missing_axis))(
            positions, lat_small, per_3d
        )

    grad_lat = jacrev(
        partial(_check_compatible_loss, shifts=small_ring), argnums=1
    )(positions, lat_small, per_3d)
    assert torch.equal(grad_lat, torch.zeros_like(lat_small))


def test_check_compatible_under_forward_ad() -> None:
    """Under `forward_ad`, plain `lattice` is validated while dual `lattice`
    skips ring checks."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD)
    lat_small = 4.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    ok_shifts = build_periodic_shifts(lat_small, per_3d, cutoff=8.0)
    small_ring = build_periodic_shifts(20.0 * torch.eye(3, **DD), per_3d, 8.0)

    with torch.autograd.forward_ad.dual_level():
        dual_pos = torch.autograd.forward_ad.make_dual(
            positions, torch.ones_like(positions)
        )
        plain_cell = hydrogens(dual_pos, lattice=lat_small, periodic=per_3d)
        ok_shifts.check_compatible(plain_cell, cutoff=8.0)
        with pytest.raises(ValueError, match="image rings"):
            small_ring.check_compatible(plain_cell, cutoff=8.0)

        dual_lat = torch.autograd.forward_ad.make_dual(
            lat_small, torch.ones_like(lat_small)
        )
        small_ring.check_compatible(
            hydrogens(positions, lattice=dual_lat, periodic=per_3d), cutoff=8.0
        )


def test_check_compatible_skips_under_vmap() -> None:
    """Under `vmap`, active batched `periodic` skips axis and ring checks."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], **DD)
    lat_small = 4.0 * torch.eye(3, **DD)
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    missing_axis = build_periodic_shifts(lat_small, per_2d, cutoff=8.0)

    out = vmap(partial(_check_compatible_loss, shifts=missing_axis))(
        positions.unsqueeze(0), lat_small.unsqueeze(0), per_3d.unsqueeze(0)
    )
    assert torch.allclose(out, positions.square().sum().unsqueeze(0))

    # `count_image_rings` rejects `vmap`-batched lattice via `outside_transforms`.
    def rings_of_lat(lat: Tensor) -> Tensor:
        return torch.tensor(count_image_rings(lat, per_3d, 8.0), device=DEVICE)

    with pytest.raises(RuntimeError, match="vmap"):
        vmap(rings_of_lat)(lat_small.unsqueeze(0))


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


def _assert_size_reduced(reduced: Tensor, periodic: Tensor) -> None:
    """Assert active pairs satisfy ``|a_i . a_j| <= 0.5 |a_j|^2``."""
    thr2 = math.sqrt(torch.finfo(torch.float64).eps)
    for i in range(3):
        for j in range(3):
            if i != j and bool(periodic[i]) and bool(periodic[j]):
                dot = abs(float(reduced[i] @ reduced[j]))
                assert dot <= (0.5 + thr2) * float(reduced[j] @ reduced[j])


@pytest.mark.parametrize("ndim", [3, 2], ids=["3d", "2d-placeholder"])
def test_reduce_basis_sheared(ndim: int) -> None:
    """3D and 2D basis reduction size-reduce active rows and ignore
    non-periodic placeholders."""
    ref3, sheared3 = _sheared_3d_ref()
    if ndim == 3:
        lat = sheared3
        periodic = torch.tensor([True, True, True], device=DEVICE)
    else:
        lat = torch.stack(
            (
                ref3[0],
                torch.tensor([99.0, -77.0, 123.0], **DD),
                ref3[2] + 7.0 * ref3[0],
            )
        )
        periodic = torch.tensor([True, False, True], device=DEVICE)

    reduced, transform = reduce_basis(lat, periodic)
    assert transform.dtype == torch.long
    assert round(float(torch.linalg.det(transform.double()))) == 1
    assert torch.allclose(
        reduced,
        transform.to(lat.dtype) @ active_lattice(lat, periodic),
        atol=1e-12,
        rtol=0,
    )
    assert float(reduced[periodic].norm(dim=-1).max()) < float(
        lat[periodic].norm(dim=-1).max()
    )
    _assert_size_reduced(reduced, periodic)

    if ndim == 2:
        eye = torch.eye(3, dtype=torch.long, device=DEVICE)
        assert torch.equal(reduced[1], torch.zeros(3, **DD))
        assert torch.equal(transform[1], eye[1])
        assert torch.equal(transform[:, 1], eye[:, 1])


@pytest.mark.parametrize("kind", ["0d", "1d", "2d-hex-tie"])
def test_reduce_basis_noop_cases(kind: str) -> None:
    """0D, 1D, and exact 60-degree tie lattices leave the basis unchanged."""
    if kind == "0d":
        lat = torch.zeros((3, 3), **DD)
        periodic = torch.tensor([False, False, False], device=DEVICE)
    elif kind == "1d":
        lat = torch.tensor(
            [[0.0, 0.0, 0.0], [0.5, 5.0, 0.5], [0.0, 0.0, 0.0]], **DD
        )
        periodic = torch.tensor([False, True, False], device=DEVICE)
    else:
        lat = torch.tensor(
            [
                [6.0, 0.0, 0.0],
                [3.0, 3.0 * math.sqrt(3.0), 0.0],
                [0.0, 0.0, 0.0],
            ],
            **DD,
        )
        periodic = torch.tensor([True, True, False], device=DEVICE)

    reduced, transform = reduce_basis(lat, periodic)
    assert torch.equal(transform, torch.eye(3, dtype=torch.long, device=DEVICE))
    assert torch.allclose(
        reduced, active_lattice(lat, periodic), atol=1e-13, rtol=0
    )


def test_reduce_basis_batched() -> None:
    """Batched `reduce_basis` matches unbatched reduction lane-by-lane."""
    ref3, sheared3 = _sheared_3d_ref()
    per_3d = torch.tensor([True, True, True], device=DEVICE)

    red_b, u_b = reduce_basis(torch.stack((ref3, sheared3)), per_3d)
    for idx, lat in enumerate((ref3, sheared3)):
        red_i, u_i = reduce_basis(lat, per_3d)
        assert torch.allclose(red_b[idx], red_i, atol=1e-12, rtol=0)
        assert torch.equal(u_b[idx], u_i)


def test_reduce_basis_vmap() -> None:
    """`reduce_basis` runs under `vmap` without fallback."""
    ref3, sheared3 = _sheared_3d_ref()
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    batch = torch.stack((ref3, sheared3))

    def reduce_one(lat: Tensor) -> tuple[Tensor, Tensor]:
        return reduce_basis(lat, per_3d)

    with no_vmap_fallback():
        red_v, u_v = vmap(reduce_one)(batch)

    red_b, u_b = reduce_basis(batch, per_3d)
    assert torch.equal(red_v, red_b)
    assert torch.equal(u_v, u_b)


def test_reduce_basis_float32() -> None:
    """`reduce_basis` preserves `float32` dtype and integer transform."""
    _, sheared3 = _sheared_3d_ref()
    per_3d = torch.tensor([True, True, True], device=DEVICE)
    _, u64 = reduce_basis(sheared3, per_3d)
    red32, u32 = reduce_basis(sheared3.float(), per_3d)
    assert red32.dtype == torch.float32
    assert torch.equal(u32, u64)


def test_reduce_basis_rejects_degenerate_under_vmap() -> None:
    """Collinear active rows raise `RuntimeError` even inside `vmap`."""
    per_2d = torch.tensor([True, True, False], device=DEVICE)
    collinear = torch.tensor(
        [[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 5.0]], **DD
    )

    def reduce_2d(lat: Tensor) -> Tensor:
        return reduce_basis(lat, per_2d)[0]

    with pytest.raises(RuntimeError):
        vmap(reduce_2d)(collinear.unsqueeze(0))


def test_reduce_basis_jacrev_matches_jacfwd() -> None:
    """`jacrev` and `jacfwd` agree on a sheared 3D lattice reduction."""
    _, sheared3 = _sheared_3d_ref()
    per_3d = torch.tensor([True, True, True], device=DEVICE)

    def reduced_only(cell: Tensor) -> Tensor:
        return reduce_basis(cell, per_3d)[0]

    g_rev = jacrev(reduced_only)(sheared3)
    g_fwd = jacfwd(reduced_only)(sheared3)
    assert torch.isfinite(g_rev).all()
    assert torch.allclose(g_rev, g_fwd, atol=1e-12, rtol=0)


def test_reduce_basis_inactive_row_has_zero_grad() -> None:
    """Non-finite inactive rows stay finite and get zero gradient under
    `jacrev` and `jacfwd`."""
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
    assert torch.isfinite(g_fwd).all()
    assert torch.equal(g_rev[..., 2, :], torch.zeros_like(g_rev[..., 2, :]))
    assert torch.equal(g_fwd[..., 2, :], torch.zeros_like(g_fwd[..., 2, :]))


def test_reduce_basis_and_from_reduced_lattice_cpu_offload_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lattice CPU offload triggers only for non-CPU/non-meta devices outside
    transforms/compile, and preserves exact values and 1st/2nd-order grads."""
    assert not _cell._can_offload_lattice_to_cpu(torch.device("cpu"))
    assert not _cell._can_offload_lattice_to_cpu(torch.device("meta"))
    assert _cell._can_offload_lattice_to_cpu(torch.device("cuda", 0))

    # Inside `vmap` / `jacrev` or `is_compiling()`, offload stays disabled.
    inside_vmap: list[bool] = []

    def check_inside(x: Tensor) -> Tensor:
        inside_vmap.append(
            _cell._can_offload_lattice_to_cpu(torch.device("cuda", 0))
        )
        return x

    vmap(check_inside)(torch.zeros(2))
    assert inside_vmap == [False]

    with monkeypatch.context() as mp:
        mp.setattr(_cell, "is_compiling", lambda: True)
        assert not _cell._can_offload_lattice_to_cpu(torch.device("cuda", 0))

    # Exercise the offload branch across 0D/1D/2D/3D and batched lattices.
    cpu = torch.device("cpu")
    dd: DDType = {"device": cpu, "dtype": torch.double}
    sheared3 = _sheared_3d_ref()[1].to(cpu)
    cases = [
        (sheared3, torch.tensor([True, True, True], device=cpu)),
        (
            torch.tensor(
                [[5.0, 0.0, 0.0], [14.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                **dd,
            ),
            torch.tensor([True, True, False], device=cpu),
        ),
        (
            torch.tensor(
                [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                **dd,
            ),
            torch.tensor([True, False, False], device=cpu),
        ),
        (
            torch.zeros(3, 3, **dd),
            torch.tensor([False, False, False], device=cpu),
        ),
        (
            torch.stack([sheared3, sheared3 * 1.1]),
            torch.tensor([[True, True, True], [True, True, False]], device=cpu),
        ),
    ]
    for lat, per in cases:
        cell_ref, u_ref = ActiveCell.from_reduced_lattice(lat, per)
        red_ref, u_rb_ref = reduce_basis(lat, per)
        with monkeypatch.context() as mp:
            mp.setattr(_cell, "_can_offload_lattice_to_cpu", lambda _d: True)
            cell_off, u_off = ActiveCell.from_reduced_lattice(lat, per)
            red_off, u_rb_off = reduce_basis(lat, per)
        assert torch.equal(u_off, u_ref)
        assert torch.equal(u_rb_off, u_rb_ref)
        assert torch.allclose(red_off, red_ref)
        assert torch.allclose(cell_off.a_act, cell_ref.a_act)
        assert torch.allclose(cell_off.pinv, cell_ref.pinv)
        assert torch.allclose(cell_off.spacing, cell_ref.spacing)

    # 1st and 2nd order gradients through `reduce_basis` stay intact with offload.
    lat_grad = sheared3.detach().clone().requires_grad_()
    per_3d = torch.tensor([True, True, True], device=cpu)
    with monkeypatch.context() as mp:
        mp.setattr(_cell, "_can_offload_lattice_to_cpu", lambda _d: True)
        assert torch.autograd.gradcheck(
            lambda c: reduce_basis(c, per_3d)[0], (lat_grad,)
        )
        assert torch.autograd.gradgradcheck(
            lambda c: reduce_basis(c, per_3d)[0], (lat_grad,)
        )

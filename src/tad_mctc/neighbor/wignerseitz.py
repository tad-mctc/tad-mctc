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
Neighbour search: Wigner-Seitz cell
===================================

The nearest periodic image(s) of every pair of atoms, i.e., the images
inside the Wigner-Seitz cell around the first atom of the pair. A lattice
sum truncated at a fixed number of cells (as the Ewald sums of
multicharge and tblite) is centred on these images, so that the
truncation is the same for every pair.

Images that compete for the nearest one are averaged with smooth weights:
an image whose squared distance exceeds the nearest one by :math:`\\Delta`
gets the weight :math:`f(\\Delta / \\tau)`, with the C2 switching function
:math:`f(x) = 1 - 10 x^3 + 15 x^4 - 6 x^5` and :math:`\\tau = 0.3` Bohr²,
normalised over the images. Images on the boundary of the Wigner-Seitz
cell have equal weights, and an image enters or leaves with zero weight,
so the weights are continuous in the positions and the lattice and
differentiable (autograd gives ``dwdr`` and ``dwdL`` of the Fortran
code).

Port of ``new_wignerseitz_cell``, ``get_wignerseitz_translations``, and
``get_wignerseitz_weights`` of mctc-lib (``src/mctc/wignerseitz.f90``).
The active lattice basis is size-reduced with
:func:`~tad_mctc.neighbor.images.reduce_basis` and candidate translations
are sized adaptively from the pair separations and switching interval, so
skewed cells and unwrapped coordinates are handled directly. Shifts are
returned in the caller's original lattice basis so translations remain
differentiable with respect to ``lattice``.

Example
-------
>>> import torch
>>> from tad_mctc.neighbor.wignerseitz import wignerseitz_cell
>>>
>>> lattice = 4.0 * torch.eye(3, dtype=torch.double)
>>> periodic = torch.tensor([True, True, True])
>>> positions = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
>>> wsc = wignerseitz_cell(positions.double(), lattice, periodic)
>>> wsc.shifts[wsc.weights[0, 1] > 0]
tensor([[ 0,  0,  0],
        [-1,  0,  0]])
>>> (wsc.weights[0, 0] > 0).sum()  # six equally near images of the atom
tensor(6)
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from ..autograd.unwrap import unwrap_all, unwrap_primal, without_transforms
from ..typing import Tensor
from ._distance_kernels import active_lattice
from .images import (
    _ActiveCell,
    _reduce_basis_transform,
    _validate_active_cell,
    lattice_shifts_mctclib,
)

__all__ = ["WignerSeitzCell", "wignerseitz_cell"]


_THRESHOLD = math.sqrt(torch.finfo(torch.float64).eps)
"""Squared distance below which an image is the atom itself, and not a
neighbour (``thr`` of mctc-lib's ``wignerseitz.f90``)."""

_TOLERANCE = 0.3
"""Squared-distance interval, in Bohr², over which the weight of a
competing image goes to zero (``tol`` of mctc-lib's ``wignerseitz.f90``)."""

_MAX_WSC_TRANS = 100_000
"""Maximum number of candidate translations, matching ``max_wsc_trans`` of
mctc-lib's ``wignerseitz.f90``."""


class WignerSeitzCell(NamedTuple):
    """The nearest periodic images of all pairs of atoms."""

    shifts: Tensor
    """Integer lattice shifts searched in the caller's original ``lattice``
    basis, shape ``(..., n_shift, 3)`` (``(n_shift, 3)`` for an unbatched
    lattice), ``torch.long``, ordered by :func:`.lattice_shifts_mctclib` in
    the reduced basis."""

    weights: Tensor
    """Weight of each shift for pair ``(i, j)``, i.e., of the image
    ``x_j - x_i + shift @ lattice``, shape ``(..., nat, nat, n_shift)``. The
    weights of a pair sum to one."""


def _switch(x: Tensor) -> Tensor:
    """C2 switching function from one at ``x = 0`` to zero at ``x = 1``."""
    # Factored form of `1 - 10*x^3 + 15*x^4 - 6*x^5` avoids catastrophic
    # cancellation near `x = 1`, keeping edge weights non-negative.
    t = 1.0 - x
    return t * t * t * (1.0 + x * (3.0 + 6.0 * x))


@torch.no_grad()
def _wsc_repetitions(
    positions: Tensor, reduced64: Tensor, cell: _ActiveCell
) -> tuple[int, int, int]:
    """
    Per-axis repetition counts in the reduced basis covering every competing
    nearest image within :data:`_TOLERANCE` for every atom pair.

    Port of ``get_wignerseitz_translations`` (``mctc-lib/src/mctc/
    wignerseitz.f90``). For a batch or ``vmap`` call, returns the elementwise
    maximum across all cells so a single reduced-basis box covers every lane.
    """
    with without_transforms():
        if (
            unwrap_all(positions).numel() == 0
            or unwrap_all(reduced64).numel() == 0
        ):
            return (0, 0, 0)

    pos64 = positions.to(dtype=torch.float64)
    periodic = cell.periodic

    # Fractional coordinates in the reduced periodic subspace and the
    # perpendicular remainder; pair quantities are their differences.
    frac = pos64 @ cell.pinv
    perp = pos64 - frac @ reduced64

    sij = frac[..., :, None, :] - frac[..., None, :, :]
    perp_diff = perp[..., :, None, :] - perp[..., None, :, :]
    perp2 = (perp_diff * perp_diff).sum(-1)

    # Rounding gives a nearby reduced-lattice point as candidate image.
    diff = sij - torch.round(sij)
    lat_exp = reduced64.unsqueeze(-3)
    par2 = ((diff @ lat_exp) ** 2).sum(-1)

    # Shortest active reduced lattice vector, used to step away from self
    # images (`perp2 + par2 < 4 * thr`, including `i == j`).
    lengths = reduced64.norm(dim=-1)
    active_lengths = torch.where(periodic, lengths, math.inf)
    kmin = active_lengths.argmin(dim=-1)
    min_length = active_lengths.gather(-1, kmin.unsqueeze(-1)).squeeze(-1)
    has_pbc = periodic.any(dim=-1)
    safe_min_length = torch.where(has_pbc, min_length, 1.0)

    self_mask = (perp2 + par2) < (4.0 * _THRESHOLD)
    step = (
        torch.trunc(
            (2.0 * math.sqrt(_THRESHOLD) + par2.sqrt())
            / safe_min_length[..., None, None]
        )
        + 1.0
    )
    axis_idx = torch.arange(3, device=reduced64.device)
    kmin_mask = axis_idx == kmin[..., None, None, None]
    diff_stepped = torch.where(
        self_mask.unsqueeze(-1) & kmin_mask,
        diff + step.unsqueeze(-1),
        diff,
    )
    par2 = ((diff_stepped @ lat_exp) ** 2).sum(-1)

    # Cauchy-Schwarz ellipsoid bound per reduced axis, widened for round-off
    # so distant unwrapped pairs do not lose edge images.
    pair_bound = (
        sij.abs()
        + (
            (par2 + _TOLERANCE).unsqueeze(-1)
            * cell.ginv_diag[..., None, None, :]
        ).sqrt()
    )
    bound = pair_bound.amax(dim=(-3, -2))
    bound = bound + _THRESHOLD * (1.0 + bound)

    with without_transforms():
        bound_max = unwrap_all(bound).reshape(-1, 3).amax(dim=0).tolist()

    rep_ok = all(math.isfinite(b) for b in bound_max) and (
        math.prod(2.0 * math.trunc(b) + 1.0 for b in bound_max)
        <= _MAX_WSC_TRANS
    )
    if not rep_ok:
        raise ValueError(
            "Too many candidate translations for the Wigner-Seitz cell."
        )

    return (int(bound_max[0]), int(bound_max[1]), int(bound_max[2]))


def wignerseitz_cell(
    positions: Tensor, lattice: Tensor, periodic: Tensor
) -> WignerSeitzCell:
    """
    Find the nearest periodic images of every pair of atoms and weight
    them.

    The active periodic basis is size-reduced with
    :func:`~tad_mctc.neighbor.images.reduce_basis` and candidate translations
    are generated over an adaptive reduced-basis shift box large enough to
    cover every competing image within :data:`_TOLERANCE` (0.3 Bohr²),
    handling skewed cells and unwrapped coordinates directly without wrapping
    first. The candidate shifts are mapped back into the caller's original
    ``lattice`` basis via the unimodular reduction matrix. An atom is not its
    own neighbour, but its images at a non-zero shift are. A shift along an
    axis that is not periodic is never an image, and inactive lattice rows are
    ignored and receive zero gradient.

    The weights are differentiable in ``positions`` and ``lattice``. The
    squared distances are measured from the first nearest image in the
    order of ``shifts``, as in mctc-lib, which also fixes the derivative
    where two images are exactly equally near.

    Padding atoms are treated as any other atom; the consumer masks their
    pairs. Because the number of candidate shifts depends on the geometry,
    this function is eager/``vmap``-compatible rather than ``torch.compile``
    graph-traceable.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates, shape ``(..., nat, 3)``.
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr. Inactive
        rows may be zero or arbitrary placeholders.
    periodic : Tensor
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic.

    Returns
    -------
    WignerSeitzCell
        The shifts searched (in the original ``lattice`` basis) and the
        weight of each for every pair. A pair without an image (an atom with
        itself in a molecule) has zero weights.

    Raises
    ------
    RuntimeError
        ``lattice`` or ``periodic`` has an invalid shape, or active lattice
        vectors are non-finite or linearly dependent.
    ValueError
        The adaptive candidate box exceeds :data:`_MAX_WSC_TRANS`
        (``100_000``) translations or yields non-finite bounds.
    """
    a_act = active_lattice(lattice, periodic)
    with torch.no_grad():
        per_det = unwrap_primal(periodic)
        cell = _validate_active_cell(unwrap_primal(lattice), per_det)
        with without_transforms():
            has_any_pbc = bool(unwrap_all(per_det).any())

        if not has_any_pbc:
            eye = torch.eye(3, dtype=torch.long, device=cell.a_act.device)
            transform = torch.zeros_like(cell.a_act, dtype=torch.long) + eye
            rep = (0, 0, 0)
        else:
            a_act64 = cell.a_act.to(dtype=torch.float64)
            transform = _reduce_basis_transform(a_act64)
            reduced64 = transform.to(dtype=torch.float64) @ a_act64
            reduced_cell = _validate_active_cell(reduced64, per_det)
            rep = _wsc_repetitions(
                unwrap_primal(positions), reduced64, reduced_cell
            )

        n_red = lattice_shifts_mctclib(
            rep, origin=True, device=positions.device
        )
        shifts = n_red @ transform

    # (..., n_shift, 3): `a_act` masks inactive rows so non-periodic axes
    # never leak values or gradients.
    translations = shifts.to(positions.dtype) @ a_act

    # entry `(i, j, k)` points from atom `i` to image `k` of atom `j`
    vectors = positions[..., None, :, :] - positions[..., :, None, :]
    images = vectors[..., None, :] + translations[..., None, None, :, :]
    distance_squared = (images * images).sum(-1)  # (..., nat, nat, n_shift)

    # A shift along an axis that is not periodic does not exist.
    open_axis = (shifts != 0) & ~periodic[..., None, :]  # (..., n_shift, 3)
    exists = ~open_axis.any(-1)[..., None, None, :]  # (..., 1, 1, n_shift)

    candidate = exists & (distance_squared >= _THRESHOLD)

    # The first nearest image is the reference, `tridx(1)` in Fortran.
    masked = torch.where(candidate, distance_squared, math.inf)
    nearest = masked.argmin(-1, keepdim=True)
    reference = torch.take_along_dim(distance_squared, nearest, dim=-1)

    delta = distance_squared - reference
    selected = candidate & (delta <= _TOLERANCE)

    # A nearer image than the reference (only at a tie) has weight one; clamp
    # at one so distant unselected images never overflow `_switch` or its grad.
    x = (delta / _TOLERANCE).clamp(min=0.0, max=1.0)
    shape = torch.where(selected, _switch(x), 0.0)

    # The reference has weight one, unless the pair has no image at all.
    total = shape.sum(-1, keepdim=True)
    weights = shape / torch.where(total > 0, total, 1.0)
    return WignerSeitzCell(shifts=shifts, weights=weights)

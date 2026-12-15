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
    _validate_active_cell,
    lattice_shifts_mctclib,
    reduce_basis,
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
    basis, shape ``(..., n_shift, 3)`` (``(n_shift, 3)`` for unbatched
    inputs), ``torch.long``, ordered by :func:`.lattice_shifts_mctclib` in
    the reduced basis. In heterogeneous batches, shorter lanes are
    zero-padded to ``max(n_shift)`` with zero weight on padded slots."""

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


def _decode_mctclib_axis(
    offset: Tensor, block: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Decode one ``(|n|, n_signs, remainder)`` axis in mctc-lib order."""
    mag = (offset // block + 1) // 2
    n_signs = torch.where(mag > 0, 2, 1)
    rem = offset - (2 * mag - 1).clamp_min(0) * block
    return mag, n_signs, rem


def _mctclib_shifts_batched(rep: Tensor, max_n: int) -> tuple[Tensor, Tensor]:
    """
    Per-lane reduced-basis shifts in :func:`.lattice_shifts_mctclib` order,
    padded to ``max_n`` with a boolean validity mask.
    """
    width = 2 * rep + 1
    w1, w2 = width[..., 1:2], width[..., 2:3]
    n_lane = width.prod(dim=-1)
    idx = torch.arange(max_n, dtype=torch.long, device=rep.device)
    valid = idx < n_lane.unsqueeze(-1)
    k = torch.where(valid, idx, 0)

    # Invert mctc-lib's `(ix, iy, iz, jx, jy, jz)` loop order per lane:
    # magnitude 0 emits 1 sign (+), every magnitude > 0 emits 2 (+, -).
    ix, s0, off0 = _decode_mctclib_axis(k, w1 * w2)
    iy, s1, off1 = _decode_mctclib_axis(off0, s0 * w2)
    iz, s2, off2 = _decode_mctclib_axis(off1, s0 * s1)

    jz = torch.where((off2 % s2) == 0, 1, -1)
    r1 = off2 // s2
    jy = torch.where((r1 % s1) == 0, 1, -1)
    jx = torch.where((r1 // s1) == 0, 1, -1)
    return torch.stack((ix * jx, iy * jy, iz * jz), dim=-1), valid


@torch.no_grad()
def _wsc_reduced_shifts(
    positions: Tensor, cell: _ActiveCell
) -> tuple[Tensor, Tensor | None]:
    """
    Reduced-basis candidate shifts covering every competing nearest image
    within :data:`_TOLERANCE` for every atom pair, plus an optional per-lane
    validity mask for heterogeneous batches.

    Port of ``get_wignerseitz_translations`` (``mctc-lib/src/mctc/
    wignerseitz.f90``). For a batch or ``vmap`` call, validates the
    :data:`_MAX_WSC_TRANS` limit per lane and pads heterogeneous lanes to
    ``max(n_lane)`` instead of taking the Cartesian product of per-axis
    maxima across lanes.
    """
    reduced64 = cell.a_act
    periodic = cell.periodic
    with without_transforms():
        per_u = unwrap_all(periodic)
        if (
            unwrap_all(positions).numel() == 0
            or unwrap_all(reduced64).numel() == 0
            or not bool(per_u.any())
        ):
            n_red = lattice_shifts_mctclib(
                (0, 0, 0), origin=True, device=positions.device
            )
            return n_red, None

        all_pbc = bool(per_u.all())

    pos64 = positions.to(dtype=torch.float64)

    # Fractional coordinates in the reduced periodic subspace and rounded
    # reduced-lattice candidate offsets. `torch.round` rounds half-to-even
    # (vs. Fortran `anint`, half away from zero); both give valid upper bounds.
    frac = pos64 @ cell.pinv
    sij = frac[..., :, None, :] - frac[..., None, :, :]
    diff = sij - torch.round(sij)
    par_vec = diff @ reduced64.unsqueeze(-3)
    par2 = (par_vec * par_vec).sum(-1)

    if all_pbc:
        self_mask = par2 < (4.0 * _THRESHOLD)
    else:
        perp = pos64 - frac @ reduced64
        perp_diff = perp[..., :, None, :] - perp[..., None, :, :]
        perp2 = (perp_diff * perp_diff).sum(-1)
        self_mask = (perp2 + par2) < (4.0 * _THRESHOLD)

    # Shortest active reduced lattice vector, used to step away from self
    # images (`perp2 + par2 < 4 * thr`, including `i == j`).
    lengths = reduced64.norm(dim=-1)
    active_lengths = torch.where(periodic, lengths, math.inf)
    min_length, kmin = active_lengths.min(dim=-1)
    safe_min_length = torch.where(periodic.any(dim=-1), min_length, 1.0)

    step = (
        torch.trunc(
            (2.0 * math.sqrt(_THRESHOLD) + par2.sqrt())
            / safe_min_length[..., None, None]
        )
        + 1.0
    )
    a_min = reduced64.gather(
        -2, kmin[..., None, None].expand(*kmin.shape, 1, 3)
    )
    step_par2 = ((par_vec + step.unsqueeze(-1) * a_min.unsqueeze(-3)) ** 2).sum(
        -1
    )
    par2 = torch.where(self_mask, step_par2, par2)

    # Cauchy-Schwarz ellipsoid bound per reduced axis (`radius / spacing`),
    # widened for round-off so distant unwrapped pairs do not lose edge images.
    inv_spacing = torch.where(periodic, 1.0 / cell.spacing, 0.0)
    pair_bound = (
        sij.abs()
        + (par2 + _TOLERANCE).sqrt().unsqueeze(-1)
        * inv_spacing[..., None, None, :]
    )
    bound = pair_bound.amax(dim=(-3, -2))
    bound = bound + _THRESHOLD * (1.0 + bound)

    with without_transforms():
        bound_u = unwrap_all(bound).reshape(-1, 3)
        rep_u = bound_u.trunc()
        counts_u = (2.0 * rep_u + 1.0).prod(dim=-1)
        lanes_ok = torch.isfinite(bound_u).all(dim=-1) & (
            counts_u <= _MAX_WSC_TRANS
        )
        if not bool(lanes_ok.all()):
            raise ValueError(
                "Too many candidate translations for the Wigner-Seitz cell."
            )

        rep_int = rep_u.long()
        rep_min = rep_int.amin(dim=0).tolist()
        rep_max = rep_int.amax(dim=0).tolist()
        max_n = int(counts_u.max().item())

    if rep_min == rep_max:
        n_red = lattice_shifts_mctclib(
            (rep_max[0], rep_max[1], rep_max[2]),
            origin=True,
            device=positions.device,
        )
        return n_red, None

    return _mctclib_shifts_batched(bound.trunc().long(), max_n)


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
        The adaptive candidate box of any lane exceeds :data:`_MAX_WSC_TRANS`
        (``100_000``) translations or yields non-finite bounds.
    """
    a_act = active_lattice(lattice, periodic)
    batch = torch.broadcast_shapes(
        positions.shape[:-2], lattice.shape[:-2], periodic.shape[:-1]
    )
    with torch.no_grad():
        per_det = unwrap_primal(periodic)
        reduced64, transform = reduce_basis(
            unwrap_primal(lattice).to(dtype=torch.float64), per_det
        )
        reduced_cell = _validate_active_cell(reduced64, per_det)
        n_red, shift_valid = _wsc_reduced_shifts(
            unwrap_primal(positions), reduced_cell
        )
        shifts = n_red @ transform

    # (..., n_shift, 3): `a_act` masks inactive rows so non-periodic axes
    # never leak values or gradients.
    translations = shifts.to(positions.dtype) @ a_act

    # entry `(i, j, k)` points from atom `i` to image `k` of atom `j`
    vectors = positions[..., None, :, :] - positions[..., :, None, :]
    images = vectors[..., None, :] + translations[..., None, None, :, :]
    distance_squared = (images * images).sum(-1)  # (..., nat, nat, n_shift)

    # Non-periodic axes have `rep == 0` per lane, so only padded slots of
    # heterogeneous batches need masking out of the nearest-image search.
    candidate = distance_squared >= _THRESHOLD
    if shift_valid is not None:
        candidate = candidate & shift_valid[..., None, None, :]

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
    return WignerSeitzCell(shifts=shifts.expand(*batch, -1, 3), weights=weights)

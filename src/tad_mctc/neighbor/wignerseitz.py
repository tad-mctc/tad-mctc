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
    _active_metric,
    _mctclib_shifts_batched,
    _reduce_basis_transform,
    _validate_active_lattice,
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


def _norm2(vec: Tensor) -> Tensor:
    """Squared Euclidean norm along a trailing 3-vector axis."""
    x, y, z = vec.unbind(-1)
    return x * x + y * y + z * z


@torch.no_grad()
def _wsc_reduced_shifts(
    positions: Tensor,
    reduced64: Tensor,
    pinv: Tensor,
    inv_spacing: Tensor,
    periodic: Tensor,
    all_pbc: bool,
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
    pos64 = positions.to(dtype=torch.float64)

    # Fractional coordinates in the reduced periodic subspace and rounded
    # reduced-lattice candidate offsets. `torch.round` rounds half-to-even
    # (vs. Fortran `anint`, half away from zero); both give valid upper bounds.
    frac = pos64 @ pinv
    sij = frac[..., :, None, :] - frac[..., None, :, :]
    diff = sij - torch.round(sij)
    par_vec = diff @ reduced64.unsqueeze(-3)
    par2 = _norm2(par_vec)

    if all_pbc:
        self_mask = par2 < (4.0 * _THRESHOLD)
    else:
        perp = pos64 - frac @ reduced64
        perp2 = _norm2(perp[..., :, None, :] - perp[..., None, :, :])
        self_mask = (perp2 + par2) < (4.0 * _THRESHOLD)

    # Shortest active reduced lattice vector, used to step away from self
    # images (`perp2 + par2 < 4 * thr`, including `i == j`).
    lengths2 = _norm2(reduced64)
    active_lengths2 = torch.where(periodic, lengths2, math.inf)
    min_length2, kmin = active_lengths2.min(dim=-1)
    safe_min_length2 = torch.where(periodic.any(dim=-1), min_length2, 1.0)

    step = (
        torch.trunc(
            (2.0 * math.sqrt(_THRESHOLD) + par2.sqrt())
            / safe_min_length2.sqrt()[..., None, None]
        )
        + 1.0
    )
    a_min = torch.take_along_dim(reduced64, kmin[..., None, None], dim=-2)
    par_dot = (par_vec @ a_min.mT.unsqueeze(-3)).squeeze(-1)
    step_par2 = par2 + step * (
        2.0 * par_dot + step * safe_min_length2[..., None, None]
    )
    par2 = torch.where(self_mask, step_par2, par2)

    # Cauchy-Schwarz ellipsoid bound per reduced axis (`radius / spacing`),
    # widened for round-off so distant unwrapped pairs do not lose edge images.
    pair_bound = (
        sij.abs()
        + (par2 + _TOLERANCE).sqrt().unsqueeze(-1)
        * inv_spacing[..., None, None, :]
    )
    bound = pair_bound.amax(dim=(-3, -2))
    bound = bound + _THRESHOLD * (1.0 + bound)

    rep = bound.trunc()
    with without_transforms():
        rep_u = unwrap_all(rep).reshape(-1, 3)
        counts_u = (2.0 * rep_u + 1.0).prod(dim=-1)
        lanes_ok = torch.isfinite(rep_u).all(dim=-1) & (
            counts_u <= _MAX_WSC_TRANS
        )
        if not bool(lanes_ok.all()):
            raise ValueError(
                "Too many candidate translations for the Wigner-Seitz cell."
            )

        rep_int = rep_u.long()
        rep_min = rep_int.amin(dim=0).tolist()
        rep_max = rep_int.amax(dim=0).tolist()
        if rep_min == rep_max:
            n_red = lattice_shifts_mctclib(
                (rep_max[0], rep_max[1], rep_max[2]),
                origin=True,
                device=positions.device,
            )
            return n_red, None

        max_n = int(counts_u.max().item())

    return _mctclib_shifts_batched(rep.long(), max_n)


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
    with torch.no_grad():
        pos_det = unwrap_primal(positions)
        per_det = unwrap_primal(periodic)
        a_act64, _, _ = _validate_active_lattice(
            unwrap_primal(lattice), per_det
        )
        with without_transforms():
            per_u = unwrap_all(per_det)
            n_per = int(per_u.sum().item())
            empty_or_0d = (
                unwrap_all(pos_det).numel() == 0
                or unwrap_all(a_act64).numel() == 0
                or n_per == 0
            )
            all_pbc = n_per == per_u.numel()

        if empty_or_0d:
            shifts = torch.zeros(
                (1, 3), dtype=torch.long, device=positions.device
            )
            shift_valid: Tensor | None = None
        else:
            transform = _reduce_basis_transform(a_act64)
            reduced64 = transform.to(dtype=torch.float64) @ a_act64
            inv_metric = torch.linalg.inv(_active_metric(reduced64, per_det))
            pinv = reduced64.mT @ inv_metric
            inv_spacing = torch.where(
                per_det, inv_metric.diagonal(dim1=-2, dim2=-1).sqrt(), 0.0
            )
            n_red, shift_valid = _wsc_reduced_shifts(
                pos_det, reduced64, pinv, inv_spacing, per_det, all_pbc
            )
            shifts = n_red @ transform

    # (..., n_shift, 3): `active_lattice` masks inactive rows so non-periodic
    # axes never leak values or gradients.
    translations = shifts.to(positions.dtype) @ active_lattice(
        lattice, periodic
    )

    # entry `(i, j, k)` points from atom `i` to image `k` of atom `j`
    vectors = positions[..., None, :, :] - positions[..., :, None, :]
    images = vectors[..., None, :] + translations[..., None, None, :, :]
    distance_squared = _norm2(images)  # (..., nat, nat, n_shift)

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
    return WignerSeitzCell(
        shifts=shifts.expand(*weights.shape[:-3], -1, 3), weights=weights
    )

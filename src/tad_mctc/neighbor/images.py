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
Neighbour search: periodic images
=================================

Turns a lattice and a cutoff into the integer image shifts within reach
of the cutoff (:func:`build_periodic_shifts`). The dense periodic
coordination number sums over them directly. The neighbour search of
:mod:`.list` replicates the atoms of the cell at these shifts into a
*ghost pool*, plain Cartesian data that its tile search handles
unchanged -- the whole point of the ghost-pool route over the
modular-wrapping alternative used by LASP-D3 and NVIDIA's
``nvalchemiops`` is that nothing downstream has to learn about
periodicity at all.

Two, independently-sourced formulas answer the same question -- how many
image rings are needed along each lattice axis to cover a cutoff sphere
-- and both are kept, rather than one replacing the other:

:func:`count_image_rings_cp2k` is a direct port of CP2K's
``nnp_compute_pbc_copies`` (``cp2k/src/nnp_cell_list.F``): a *half*
interplanar spacing plus a ``floor``.

:func:`count_image_rings_mctclib` is a port of mctc-lib's own
``get_translations`` (``src/mctc/cutoff.f90``): the *full* interplanar
spacing plus a ``ceil``. Empirically tighter (fewer excess rings) than
the CP2K version while remaining just as safe -- see the module's own
test suite for the brute-force comparison -- so :func:`build_periodic_shifts`
uses this one; the CP2K version
stays available on its own for a caller that wants it specifically.

Both share the same active-subspace interplanar spacing,
``1 / sqrt(inv(G)[k, k])`` from the active Gram metric
``G = A_act A_act^T + diag(~periodic)``, which stays correct for triclinic
cells as well as 0D/1D/2D cells with zero or placeholder inactive rows.

Both functions here are data-dependent (a lattice determines how many
images exist at all) and are meant to run under ``torch.no_grad()`` as
part of neighbour-list *construction*, exactly like the tile search. The
ghost positions they produce are used only to decide *which* pairs exist;
the differentiable translation term is re-formed from ``positions`` and
the integer ``shift`` at *consumption* time (see ``ncoord/common.py``),
so a derivative with respect to ``lattice`` never has to pass through this
module.

Example
-------
>>> import torch
>>> from tad_mctc.neighbor.images import count_image_rings_mctclib
>>>
>>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
>>> periodic = torch.tensor([True, True, True])
>>> count_image_rings_mctclib(lattice, periodic, cutoff=14.0)
tensor([2, 2, 2])
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import torch

from ..autograd.checks import is_active_transform
from ..autograd.unwrap import unwrap_primal
from ..tree import Node, child, context
from ..typing import Tensor
from ._tiles import _integer_box

if TYPE_CHECKING:
    from ..io.structure import Structure

__all__ = [
    "count_image_rings_cp2k",
    "count_image_rings_mctclib",
    "build_periodic_shifts",
    "lattice_shifts_mctclib",
    "wrap_to_central_cell",
    "PeriodicShifts",
]


# Guards the `floor` below against a ratio that should land exactly on an
# integer (e.g. `cutoff` a whole multiple of the interplanar spacing) but
# lands one ULP under it instead, which would silently drop the outermost
# ring. Small enough to never promote a genuinely non-integer ratio.
_FLOOR_EPS = 1e-10


# Matches `p_pbc_eps` in mctc-lib's and s-dftd3's own `shift_back_abc`:
# a fractional coordinate that should be exactly 0 or exactly 1 but lands
# an ULP off must not be folded a whole cell in the wrong direction.
_WRAP_EPS = 1e-14

# Squared relative tolerance `(1e-12)^2` on the active Gram determinant
# `det(G) > _LINDEP_TOL_SQ * prod(diag(G))` to reject collinear or
# degenerate active lattice vectors.
_LINDEP_TOL_SQ = 1e-24


def _metric_dtype(lattice: Tensor) -> torch.dtype:
    """Use ``float64`` for subspace metric algebra except on MPS."""
    return lattice.dtype if lattice.device.type == "mps" else torch.float64


def _active_lattice(lattice: Tensor, periodic: Tensor) -> tuple[Tensor, Tensor]:
    """Broadcast ``lattice`` and ``periodic`` and zero inactive rows."""
    batch = torch.broadcast_shapes(lattice.shape[:-2], periodic.shape[:-1])
    periodic_b = periodic.expand(*batch, 3)
    a_act = torch.where(
        periodic_b.unsqueeze(-1), lattice.expand(*batch, 3, 3), 0.0
    )
    return a_act, periodic_b


def _active_metric(lattice: Tensor, periodic: Tensor) -> tuple[Tensor, Tensor]:
    """
    Active lattice rows ``A_act`` and Gram metric ``G`` on periodic axes.

    ``G = A_act @ A_act.mT + diag(~periodic)`` equals ``A @ A.mT`` for 3D
    periodic cells and places a unit diagonal on every non-periodic axis,
    so ``G`` is symmetric positive definite iff the active rows are
    linearly independent, regardless of zero or placeholder inactive rows.
    """
    a_act, periodic_b = _active_lattice(lattice, periodic)
    inactive = (~periodic_b).to(dtype=lattice.dtype)
    metric = a_act @ a_act.mT + torch.diag_embed(inactive)
    return a_act, metric


class PeriodicShifts(Node):
    """
    A shift table bundled with the periodic-axis mask and cutoff that
    produced it, so the three can never be supplied out of step with each
    other -- see :func:`build_periodic_shifts`, which constructs one.

    A frozen :class:`~tad_mctc.tree.Node`: a value, compared and hashed by
    identity, because comparing ``shifts``/``periodic_axes`` directly
    raises (a tensor's ``==`` returns another tensor, not a ``bool``).

    Parameters
    ----------
    shifts : Tensor
        Integer lattice-translation shifts, shape ``(n_shift, 3)``,
        ``torch.long``.
    periodic_axes : Tensor
        Boolean mask, shape ``(3,)``, which axes the table translates
        along.
    cutoff : float
        Real-space cutoff this table was built to cover, in Bohr. A plain
        Python float, never a traced tensor: a consumer compares it
        against a model's own ``cutoff`` (also a plain float) without
        reading any tensor's value, which is what keeps that comparison
        safe under ``torch.func.vmap`` over a batch of lattices.

    Raises
    ------
    RuntimeError
        ``shifts`` is not an ``(n_shift, 3)`` ``torch.long`` tensor, or
        ``periodic_axes`` is not a ``(3,)`` ``torch.bool`` tensor.
    """

    shifts: Tensor = child()
    periodic_axes: Tensor = child()
    cutoff: float = context()

    def _validate(self) -> None:
        if self.shifts.ndim != 2 or self.shifts.shape[-1] != 3:
            raise RuntimeError(
                "`shifts` must be an `(n_shift, 3)` tensor of integer "
                f"lattice translations, but shape is "
                f"{tuple(self.shifts.shape)}."
            )
        if self.shifts.dtype != torch.long:
            raise RuntimeError(
                f"`shifts` must be a `torch.long` tensor, but dtype is "
                f"'{self.shifts.dtype}'."
            )
        if self.periodic_axes.shape != (3,):
            raise RuntimeError(
                "`periodic_axes` must be a `(3,)` tensor, but shape is "
                f"{tuple(self.periodic_axes.shape)}."
            )
        if self.periodic_axes.dtype != torch.bool:
            raise RuntimeError(
                "`periodic_axes` must be a `torch.bool` tensor, but dtype "
                f"is '{self.periodic_axes.dtype}'."
            )

    def check_compatible(self, structure: Structure, cutoff: float) -> None:
        """
        Raise unless this table is compatible with ``structure`` and
        ``cutoff``, i.e. using it cannot silently drop a periodic image.

        Covering more axes than ``structure`` is periodic along is fine:
        a consumer drops the shifts along each system's open axes itself
        (see :func:`build_periodic_shifts`). So is covering more
        rings than ``structure.lattice`` needs at ``cutoff``, but not
        fewer: a table built for a larger cell (before an NPT step
        compressed it, or for another cell of a batch) misses the outer
        images of a smaller one.

        The axis and ring comparisons read the values of
        ``structure.periodic`` and ``structure.lattice``, so they are
        skipped when those tensors carry an active transform (such as
        ``torch.compile``, ``vmap``, or differentiation with respect to
        the lattice). Call this once eagerly before transforming an
        evaluation.

        Parameters
        ----------
        structure : Structure
            The system(s) the table is about to be used with.
        cutoff : float
            Real-space cutoff of the consumer, e.g. a model's ``cutoff``.

        Raises
        ------
        ValueError
            ``structure.lattice`` is ``None``; ``self.cutoff`` is smaller
            than ``cutoff``; the table misses a periodic axis of
            ``structure``; or it holds fewer image rings along an axis
            than ``structure.lattice`` needs at ``cutoff``.
        """
        if structure.lattice is None:
            raise ValueError(
                "`structure.lattice` is `None`; a `Structure` with no "
                "lattice has nothing periodic to evaluate."
            )

        if self.cutoff < cutoff:
            raise ValueError(
                f"`shifts.cutoff` ({self.cutoff}) is smaller than the "
                f"consumer's cutoff ({cutoff}); the table would silently "
                "drop periodic images. Build it with "
                "`build_periodic_shifts(lattice, periodic, cutoff=...)` "
                "at at least that cutoff."
            )

        # `Structure` fills in a mask whenever it has a lattice.
        periodic = structure.periodic
        assert periodic is not None
        if is_active_transform(periodic):
            return

        periodic_val = unwrap_primal(periodic)

        table_axes = self.periodic_axes.to(periodic_val.device)
        if bool(unwrap_primal((periodic_val & ~table_axes).any())):
            axes_list = [bool(v) for v in table_axes]
            per_list = [bool(v) for v in periodic_val.reshape(-1, 3).any(0)]
            raise ValueError(
                f"`shifts.periodic_axes` ({axes_list}) does not cover every "
                f"periodic axis of the structure ({per_list}); the images "
                "along the missing axes would be silently dropped. Build the "
                "table with the structure's own `periodic` mask."
            )

        lattice = structure.lattice
        if is_active_transform(lattice) or lattice.numel() == 0:
            return

        lattice_val = unwrap_primal(lattice)

        # The table spans `-rings..rings` along each axis (see
        # `build_periodic_shifts`). Every cell of a batch must fit in it.
        needed = count_image_rings_mctclib(lattice_val, periodic_val, cutoff)
        needed = needed.reshape(-1, 3).amax(0)
        table_rings = self.shifts.abs().amax(0).to(needed.device)
        if bool(unwrap_primal((table_rings < needed).any())):
            rings_list = [int(v) for v in table_rings]
            needed_list = [int(v) for v in needed]
            raise ValueError(
                f"`shifts` reaches {rings_list} image rings along each axis, "
                f"but the structure's lattice needs {needed_list} at a cutoff "
                f"of {cutoff}; the outer images would be silently dropped. "
                "Rebuild the table from this lattice."
            )


def wrap_to_central_cell(
    positions: Tensor, lattice: Tensor, periodic: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Fold every atom into the central cell along each periodic axis.

    Port of ``wrap_to_central_cell`` (``mctc-lib/src/mctc/cutoff.f90``,
    and the identical routine in ``s-dftd3/src/dftd3/utils.f90``), which
    s-dftd3 applies to every structure entering its API before any energy
    evaluation. The neighbour search (:mod:`.list`) needs it for the same
    reason: its ghost pool reaches a fixed number of image rings out from the
    cell, sized from ``lattice`` and the cutoff alone, so a pair between
    atoms written more than that many cells apart would simply not be in
    it -- the ordinary case for an unwrapped MD trajectory.

    Unlike the Fortran original, which folds all three components as soon
    as *any* axis is periodic, this wraps each axis independently: a slab
    must keep its non-periodic axis untouched.

    The integer cell offset applied is returned alongside the coordinates
    rather than discarded, because ``positions`` here is the caller's
    tensor, not a structure this function owns: a consumer reconstructs a
    pair vector from the caller's *original* coordinates plus the stored
    integer shift (see :mod:`tad_mctc.ncoord.common`), so whatever the
    wrap moved has to be added back into that shift.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates, shape ``(..., nat, 3)``.
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr. Inactive
        (non-periodic) rows may be zero or arbitrary placeholders and
        receive zero gradient.
    periodic : Tensor
        Boolean mask, shape ``(3,)``, ``(..., 3)`` or ``(..., 1, 3)``,
        which axes are periodic.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``wrapped``, shape ``(..., nat, 3)``: coordinates whose fractional
        components lie in ``[0, 1)`` along every periodic axis.

        ``cell_shift``, shape ``(..., nat, 3)``, ``torch.long``: the integer
        cell offset applied, so that ``wrapped == positions +
        cell_shift.to(positions.dtype) @ lattice`` along all periodic axes.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.images import wrap_to_central_cell
    >>>
    >>> lattice = 10.0 * torch.eye(3, dtype=torch.double)
    >>> periodic = torch.tensor([True, True, True])
    >>> positions = torch.tensor([[21.0, -5.0, 0.0]], dtype=torch.double)
    >>> wrapped, cell_shift = wrap_to_central_cell(
    ...     positions, lattice, periodic
    ... )
    >>> wrapped
    tensor([[1., 5., 0.]], dtype=torch.float64)
    >>> cell_shift
    tensor([[-2,  1,  0]])
    """
    # Callers such as `ncoord` pass atom-broadcast `(..., 1, 3)` masks.
    if periodic.ndim == positions.ndim and periodic.shape[-2] == 1:
        periodic_cell = periodic.squeeze(-2)
        periodic_atom = periodic
    else:
        periodic_cell = periodic
        periodic_atom = periodic.unsqueeze(-2)

    # Active lattice rows for the differentiable translation below so
    # inactive rows receive identically zero gradient.
    a_act, periodic_b = _active_lattice(lattice, periodic_cell)

    # The integer shift is piecewise constant, so none of this needs a
    # graph. Project purely onto the active periodic subspace via the
    # pseudoinverse `(G^{-1} A_act)^T`, independent of inactive rows.
    with torch.no_grad():
        calc_dtype = _metric_dtype(lattice)
        a_det = a_act.detach().to(dtype=calc_dtype)
        inactive = (~periodic_b.detach()).to(dtype=calc_dtype)
        metric = a_det @ a_det.mT + torch.diag_embed(inactive)
        pinv = (torch.linalg.inv(metric) @ a_det).mT
        fractional = positions.detach().to(dtype=calc_dtype) @ pinv

        # `-floor(frac + eps)` reproduces the Fortran `shift_back_abc`
        # branch-for-branch, including its epsilon guard: a coordinate a
        # hair under an integer folds with that integer rather than a cell
        # below it.
        cell_shift = -torch.floor(fractional + _WRAP_EPS).long()
        cell_shift = torch.where(
            periodic_atom, cell_shift, torch.zeros_like(cell_shift)
        )

    # Outside `no_grad`, so `wrapped` is differentiable like the plain
    # `positions + shift @ a_act` it is: the identity with respect to
    # `positions`, `cell_shift` with respect to active rows of `lattice`,
    # and identically zero for inactive rows. Reverse mode (`jacrev`) then
    # agrees with forward mode (`jacfwd`), which ignores `no_grad`.
    wrapped = positions + cell_shift.to(positions.dtype) @ a_act
    return wrapped, cell_shift


def _validate_lattice_periodic(lattice: Tensor, periodic: Tensor) -> Tensor:
    """
    Shape and active-subspace linear-independence checks shared by both
    ring-count formulas and periodic neighbour-list builds.

    Left-handed cells and 0D/1D/2D cells with zero or placeholder inactive
    rows are accepted as long as the active periodic rows are linearly
    independent with non-degenerate covolume. Returns the validated active
    Gram metric ``G`` in ``_metric_dtype(lattice)``.
    """
    if lattice.shape[-2:] != (3, 3):
        raise RuntimeError(
            "Lattice vectors must be a '(..., 3, 3)' tensor, but shape is "
            f"'{tuple(lattice.shape)}'."
        )
    if periodic.shape != (3,) and periodic.shape != lattice.shape[:-1]:
        raise RuntimeError(
            "Periodicity mask must be a '(3,)' or '(..., 3)' tensor "
            f"broadcasting against the lattice batch, but shape is "
            f"'{tuple(periodic.shape)}'."
        )

    if periodic.dtype != torch.bool:
        raise RuntimeError(
            "Periodicity mask must be a `torch.bool` tensor, but dtype is "
            f"'{periodic.dtype}'."
        )

    calc_dtype = _metric_dtype(lattice)
    if lattice.numel() == 0:
        return torch.empty(
            lattice.shape, dtype=calc_dtype, device=lattice.device
        )

    with torch.no_grad():
        lat_val = unwrap_primal(lattice).to(dtype=calc_dtype)
        per_val = unwrap_primal(periodic)
        _, metric = _active_metric(lat_val, per_val)
        det_g = torch.linalg.det(metric)
        g_diag = metric.diagonal(dim1=-2, dim2=-1)
        g_prod = g_diag[..., 0] * g_diag[..., 1] * g_diag[..., 2]
        covolume = torch.sqrt(det_g.clamp_min(0.0))
        min_covolume = math.sqrt(torch.finfo(lattice.dtype).eps)

        finite = torch.isfinite(det_g)
        indep = det_g > _LINDEP_TOL_SQ * g_prod
        ok = finite & indep & (covolume > min_covolume)
        if not bool(ok.all()):
            if not bool(finite.all()):
                raise RuntimeError(
                    "Active lattice vectors contain non-finite values."
                )

            if not bool(indep.all()):
                raise RuntimeError(
                    "Active lattice vectors must be linearly independent, "
                    f"but active metric determinant(s) are '{det_g}'."
                )

            raise RuntimeError(
                "Active lattice covolume is below numerical precision "
                f"threshold ({min_covolume:.3e})."
            )

    return metric


def _axis_spacing(metric: Tensor, dtype: torch.dtype) -> Tensor:
    """
    Full interplanar spacing along each active periodic axis via the
    active Gram metric ``G = A_act A_act^T + diag(~periodic)``.

    On every active axis ``k``, ``1 / sqrt(inv(G)[..., k, k])`` is the
    exact perpendicular spacing between adjacent periodic images in the
    active 1D, 2D or 3D subspace, independent of any inactive lattice rows.
    Inactive axes have unit diagonal in ``inv(G)`` and return spacing ``1``.

    Shared by both :func:`count_image_rings_cp2k` (which halves it) and
    :func:`count_image_rings_mctclib` (which uses it as-is).
    """
    inv_diag = torch.linalg.inv(metric).diagonal(dim1=-2, dim2=-1)
    return torch.rsqrt(inv_diag).to(dtype=dtype)


@torch.no_grad()
def count_image_rings_cp2k(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> Tensor:
    """
    Number of periodic image rings needed along each lattice axis to cover
    a sphere of radius ``cutoff`` around any point of the primary cell.

    Ported from CP2K's ``nnp_compute_pbc_copies``: half the interplanar
    spacing (:func:`_axis_spacing`), floored. See
    :func:`count_image_rings_mctclib` for an independently-sourced
    formula answering the same question, empirically tighter at the same
    safety margin -- :func:`build_periodic_shifts` uses that one; this one
    stays
    available on its own.

    A non-periodic axis always gets zero rings, regardless of ``cutoff``.
    A periodic axis can still come back zero here when ``cutoff`` does
    not reach past the cell's own boundary in that direction --
    :func:`build_periodic_shifts` raises that to one ring, because an atom
    sitting right at a periodic boundary can have a real neighbour
    arbitrarily close on the other side of it, however small ``cutoff``
    is.

    Accepts a batch of lattices, ``(..., 3, 3)`` (the unbatched ``(3, 3)``
    case still works, as ``...`` is then empty): each lattice in the batch
    gets its own ring count, independent of every other one -- this
    function does not combine them into a single shared count (see
    :func:`build_periodic_shifts` for that).

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    periodic : Tensor
        Boolean mask, shape ``(..., 3)`` or ``(3,)`` (broadcasting against
        the batch), which axes are periodic.
    cutoff : float
        Sphere radius to cover, in Bohr.

    Returns
    -------
    Tensor
        Number of image rings per axis, shape ``(..., 3)``, ``torch.long``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.images import count_image_rings_cp2k
    >>>
    >>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
    >>> periodic = torch.tensor([True, True, True])
    >>> count_image_rings_cp2k(lattice, periodic, cutoff=5.0)
    tensor([0, 0, 0])
    """
    metric = _validate_lattice_periodic(lattice, periodic)

    half_spacing = 0.5 * _axis_spacing(metric, lattice.dtype)
    rings = torch.floor(cutoff / half_spacing + _FLOOR_EPS).long()
    return torch.where(periodic, rings, torch.zeros_like(rings))


@torch.no_grad()
def count_image_rings_mctclib(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> Tensor:
    """
    Number of periodic image rings needed along each lattice axis to cover
    a sphere of radius ``cutoff`` around any point of the primary cell.

    Ported from mctc-lib's ``get_translations`` (``src/mctc/cutoff.f90``):
    the full interplanar spacing (:func:`_axis_spacing`), ``ceil``ed --
    as opposed to :func:`count_image_rings_cp2k`'s half-spacing-plus-
    ``floor``. Empirically tighter (fewer excess rings, so a smaller
    :func:`build_periodic_shifts` table) at the same safety margin: never
    observed to under-cover across randomized cubic, orthorhombic and
    triclinic lattices, including cutoffs set to exact spacing multiples.
    This is the formula :func:`build_periodic_shifts` uses.

    A non-periodic axis always gets zero rings, regardless of ``cutoff``.
    Unlike the CP2K version, a periodic axis only comes back zero here
    when ``cutoff`` is exactly zero -- ``ceil`` of any positive ratio is
    already at least one.

    Accepts a batch of lattices, ``(..., 3, 3)`` (the unbatched ``(3, 3)``
    case still works, as ``...`` is then empty): each lattice in the batch
    gets its own ring count, independent of every other one -- this
    function does not combine them into a single shared count (see
    :func:`build_periodic_shifts` for that).

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    periodic : Tensor
        Boolean mask, shape ``(..., 3)`` or ``(3,)`` (broadcasting against
        the batch), which axes are periodic.
    cutoff : float
        Sphere radius to cover, in Bohr.

    Returns
    -------
    Tensor
        Number of image rings per axis, shape ``(..., 3)``, ``torch.long``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.images import count_image_rings_mctclib
    >>>
    >>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
    >>> periodic = torch.tensor([True, True, True])
    >>> count_image_rings_mctclib(lattice, periodic, cutoff=5.0)
    tensor([1, 1, 1])
    """
    metric = _validate_lattice_periodic(lattice, periodic)

    spacing = _axis_spacing(metric, lattice.dtype)
    rings = torch.ceil(cutoff / spacing).long()
    return torch.where(periodic, rings, torch.zeros_like(rings))


def _image_rings(lattice: Tensor, periodic: Tensor, cutoff: float) -> Tensor:
    """
    The image rings of each lattice along each axis: those of
    :func:`count_image_rings_mctclib`, raised to at least one ring along a
    periodic axis. An atom sitting right at a periodic boundary can have a
    real neighbour arbitrarily close on the other side of it, however
    small ``cutoff`` is.

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    periodic : Tensor
        Boolean mask, shape ``(..., 3)`` or ``(3,)``, which axes are
        periodic.
    cutoff : float
        Sphere radius to cover, in Bohr.

    Returns
    -------
    Tensor
        Ring counts, shape ``(..., 3)``.
    """
    rings = count_image_rings_mctclib(lattice, periodic, cutoff)
    return torch.maximum(rings, periodic.long())


@torch.no_grad()
def build_periodic_shifts(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> PeriodicShifts:
    """
    Integer lattice-translation shifts covering every periodic image
    within reach of ``cutoff``, for one cell or a batch of cells.

    Every combination of per-axis rings from :func:`_image_rings`,
    including the zero shift for the primary cell itself. For a batch,
    one table covers every cell: it reaches the per-axis **maximum** ring
    count of the batch. A system that needs fewer rings just has its
    extra shift entries masked out downstream by the ordinary
    ``distance_squared <= cutoff**2`` check -- over-covering a periodic
    axis is free, under-covering is what silently drops real neighbours.
    This lets one dense-periodic batch evaluation (see
    :mod:`tad_mctc.ncoord.common`) use a single, fixed-shape ``shifts``
    tensor for every system in the batch, no ``torch.func.vmap`` required.

    The table is bundled with the ``periodic`` mask and ``cutoff`` that
    produced it (:class:`PeriodicShifts`) so the three can never be
    supplied out of step with each other. For a batch, its
    ``periodic_axes`` is the batch's per-axis ``.any()`` -- the union of
    what any system needs. A consumer must apply each system's own
    ``periodic`` mask, not this reduced one, both to fold positions into
    the central cell and to drop shifts along an axis that is not periodic
    for that system. The cutoff check does not remove those shifts: a
    non-periodic axis may carry a short placeholder lattice vector, which
    puts its images well inside the cutoff (see
    ``test_batch_matches_single_for_mixed_periodicity`` in
    ``test/test_ncoord/test_dense_periodic.py``).

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(3, 3)`` or ``(..., 3, 3)``, in
        Bohr.
    periodic : Tensor
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic.
    cutoff : float
        Sphere radius to cover, in Bohr, for every lattice in the batch.

    Returns
    -------
    PeriodicShifts
        ``shifts``, shape ``(n_shift, 3)``, ``torch.long``, bundled with
        the (batch-reduced) ``periodic`` mask and this call's ``cutoff``.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.images import build_periodic_shifts
    >>>
    >>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
    >>> periodic = torch.tensor([True, True, True])
    >>> bundle = build_periodic_shifts(lattice, periodic, cutoff=1.0)
    >>> bundle.shifts.shape
    torch.Size([27, 3])
    >>> batch = torch.stack([lattice, 2.0 * lattice])
    >>> build_periodic_shifts(batch, periodic, cutoff=20.0).shifts.shape
    torch.Size([125, 3])
    """
    rings = _image_rings(lattice, periodic, cutoff)
    if rings.numel() == 0:
        max_rings = torch.zeros(3, dtype=torch.long, device=lattice.device)
        periodic_axes = torch.zeros(3, dtype=torch.bool, device=lattice.device)
    else:
        max_rings = rings.reshape(-1, 3).amax(0)
        periodic_axes = periodic.reshape(-1, 3).any(0)

    return PeriodicShifts(
        shifts=_integer_box(max_rings),
        periodic_axes=periodic_axes,
        cutoff=cutoff,
    )


def lattice_shifts_mctclib(
    rep: tuple[int, int, int],
    *,
    origin: bool = True,
    device: torch.device | None = None,
) -> Tensor:
    """
    Every integer lattice shift from ``-rep`` to ``rep`` per axis, in the
    order of mctc-lib's ``get_lattice_points(lat, rep, origin, trans)``
    (``src/mctc/cutoff.f90``).

    The order is: the absolute values ``(|n1|, |n2|, |n3|)`` in row-major
    order (the first axis varies slowest), and for each the positive before
    the negative sign of every non-zero component. The zero shift, if
    included, comes first. A lattice sum does not depend on the order, but
    a port that indexes the translations of the Fortran code by position
    does (see :func:`~tad_mctc.neighbor.wignerseitz.wignerseitz_cell`).

    Parameters
    ----------
    rep : tuple[int, int, int]
        Number of shifts along each lattice axis in each direction.
    origin : bool, optional
        Include the zero shift. Defaults to ``True``.
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.

    Returns
    -------
    Tensor
        Integer shifts, shape ``(prod(2 * rep + 1), 3)`` (one less without
        the origin), ``torch.long``.

    Example
    -------
    >>> from tad_mctc.neighbor.images import lattice_shifts_mctclib
    >>> lattice_shifts_mctclib((0, 1, 1))
    tensor([[ 0,  0,  0],
            [ 0,  0,  1],
            [ 0,  0, -1],
            [ 0,  1,  0],
            [ 0, -1,  0],
            [ 0,  1,  1],
            [ 0,  1, -1],
            [ 0, -1,  1],
            [ 0, -1, -1]])
    """
    shifts: list[tuple[int, ...]] = []
    for n in itertools.product(*(range(r + 1) for r in rep)):
        if not origin and not any(n):
            continue
        for signs in itertools.product(*((1, -1) if k else (1,) for k in n)):
            shifts.append(tuple(k * sign for k, sign in zip(n, signs)))
    return torch.tensor(shifts, dtype=torch.long, device=device).reshape(-1, 3)

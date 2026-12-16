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

:func:`count_image_rings` ports mctc-lib's ``get_translations``
(``src/mctc/cutoff.f90``): ``ceil(cutoff / spacing)`` from the active-subspace
interplanar spacing ``1 / sqrt(inv(G)[k, k])`` of the active Gram metric
``G = A_act A_act^T + diag(~periodic)``, which stays exact for triclinic cells
as well as 0D/1D/2D cells with zero or placeholder inactive rows.
:func:`reduce_basis` ports mctc-lib's pairwise lattice basis reduction
(``reduce_basis`` in ``src/mctc/cutoff.f90``), returning both the shorter
reduced basis and the unimodular integer basis-change matrix.

The ring-count and shift-table functions are data-dependent (a lattice
determines how many images exist at all) and are meant to run under
``torch.no_grad()`` as part of neighbour-list *construction*, exactly like the
tile search. The ghost positions they produce are used only to decide *which*
pairs exist; the differentiable translation term is re-formed from
``positions`` and the integer ``shift`` at *consumption* time (see
``ncoord/common.py``), so a derivative with respect to ``lattice`` never has
to pass through this module.

Example
-------
>>> import torch
>>> from tad_mctc.neighbor.images import count_image_rings
>>>
>>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
>>> periodic = torch.tensor([True, True, True])
>>> count_image_rings(lattice, periodic, cutoff=14.0)
tensor([2, 2, 2])
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import TYPE_CHECKING, NamedTuple

import torch

from ..autograd.checks import is_active_transform
from ..autograd.unwrap import unwrap_all, unwrap_primal, without_transforms
from ..math import squared_norm
from ..tree import Node, child, context
from ..typing import Tensor
from ._distance_kernels import active_lattice
from ._tiles import _integer_box

if TYPE_CHECKING:
    from ..io.structure import Structure

__all__ = [
    "PeriodicShifts",
    "build_periodic_shifts",
    "count_image_rings",
    "lattice_shifts_mctclib",
    "reduce_basis",
    "wrap_to_central_cell",
]

# Matches `p_pbc_eps` in mctc-lib's and s-dftd3's own `shift_back_abc`:
# a fractional coordinate that should be exactly 0 or exactly 1 but lands
# an ULP off must not be folded a whole cell in the wrong direction.
_WRAP_EPS = 1e-14

# Squared relative tolerance `(1e-12)^2` on the active Gram determinant
# `det(G) > _LINDEP_TOL_SQ * prod(diag(G))` to reject collinear or
# degenerate active lattice vectors.
_LINDEP_TOL_SQ = 1e-24

# Maximum per-axis ring count and total shift-table size, matching
# mctc-lib's 32-bit default integer bound (`huge(k)` in `cutoff.f90`).
_MAX_SHIFTS = torch.iinfo(torch.int32).max

# Relative shrinkage threshold for pairwise lattice basis reduction
# (`reduce_basis` in `cutoff.f90`); prevents cycling on equal-length ties.
_REDUCE_TOL = 1e-12


def _check_cutoff(cutoff: float, name: str = "cutoff") -> None:
    """Reject boolean, non-finite, or negative distance radii."""
    if isinstance(cutoff, bool) or not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError(
            f"`{name}` must be finite and non-negative, got {cutoff!r}."
        )


def _check_shift_count(rep: tuple[int, int, int]) -> None:
    """Reject invalid or overflowing per-axis lattice repetition counts."""
    if len(rep) != 3 or any(
        isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in rep
    ):
        raise ValueError(
            "Lattice repetition counts must be three non-negative integers, "
            f"got {rep!r}."
        )

    n_shifts = math.prod(2 * r + 1 for r in rep)
    if n_shifts > _MAX_SHIFTS:
        raise ValueError(
            f"Number of lattice shifts ({n_shifts}) for repetitions {rep} "
            f"exceeds the integer range ({_MAX_SHIFTS})."
        )


def _checked_active_extent(extent: Tensor, periodic: Tensor) -> Tensor:
    """Mask inactive axes to zero and reject overflowing ring extents."""
    active = torch.where(periodic, extent, 0.0)
    if not bool((torch.isfinite(active) & (active < float(_MAX_SHIFTS))).all()):
        raise ValueError(
            "Number of image rings along a periodic axis exceeds the "
            f"integer range ({_MAX_SHIFTS})."
        )

    return active


class _ActiveCell(NamedTuple):
    """
    Validated active-subspace cell geometry derived from one Gram-metric
    inversion.
    """

    a_act: Tensor
    """Active lattice rows with inactive rows zeroed, ``(..., 3, 3)``."""

    pinv: Tensor
    """Active-subspace pseudoinverse ``(G^{-1} A_act)^T`` in ``float64``,
    ``(..., 3, 3)``."""

    spacing: Tensor
    """Interplanar spacing ``1 / sqrt(inv(G)[..., k, k])`` in ``float64``,
    ``(..., 3)``."""

    covolume: Tensor
    """Active-subspace covolume ``sqrt(det(G))`` in ``float64``,
    ``(...)``."""

    periodic: Tensor
    """Boolean periodicity mask, ``(3,)`` or ``(..., 3)``."""

    def slice_batch(self, start: int, stop: int) -> _ActiveCell:
        """Return the batch slice ``[start:stop]`` along dimension 0."""
        periodic = (
            self.periodic[start:stop]
            if self.periodic.ndim > 1
            else self.periodic
        )
        return _ActiveCell(
            self.a_act[start:stop],
            self.pinv[start:stop],
            self.spacing[start:stop],
            self.covolume[start:stop],
            periodic,
        )

    def unsqueeze_batch(self) -> _ActiveCell:
        """Prepend a leading batch dimension of size 1."""
        return _ActiveCell(
            self.a_act.unsqueeze(0),
            self.pinv.unsqueeze(0),
            self.spacing.unsqueeze(0),
            self.covolume.unsqueeze(0),
            self.periodic.unsqueeze(0),
        )

    def rings(self, cutoff: float) -> Tensor:
        """Image rings along each axis from precomputed interplanar spacings."""
        extent = cutoff / self.spacing
        return torch.ceil(_checked_active_extent(extent, self.periodic)).long()

    def image_rings(self, cutoff: float) -> Tensor:
        """
        Image rings raised to at least one along every periodic axis.

        An atom sitting right at a periodic boundary can have a real neighbour
        arbitrarily close on the other side of it, however small ``cutoff`` is.
        """
        return torch.maximum(self.rings(cutoff), self.periodic.long())

    def wrap(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Fold ``positions`` into the central cell using cached geometry."""
        return _wrap_with_pinv(positions, self.a_act, self.periodic, self.pinv)


def _active_metric(a_act: Tensor, periodic: Tensor) -> Tensor:
    """
    Gram metric ``G = A_act @ A_act.mT + diag(~periodic)`` on active axes.

    Equals ``A @ A.mT`` for 3D periodic cells and places a unit diagonal on
    every non-periodic axis, so ``G`` is symmetric positive definite iff the
    active rows are linearly independent, regardless of zero or placeholder
    inactive rows.
    """
    inactive = (~periodic).to(dtype=a_act.dtype)
    return a_act @ a_act.mT + torch.diag_embed(inactive)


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
    ValueError
        ``cutoff`` is negative or not finite.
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

        _check_cutoff(self.cutoff)

    @functools.cached_property
    def _table_rings(self) -> Tensor:
        """Maximum ring reach of ``self.shifts`` along each axis."""
        return self.shifts.abs().amax(0)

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

        _check_cutoff(cutoff)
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

        with without_transforms():
            periodic_val = unwrap_primal(periodic)
            table_axes = self.periodic_axes.to(periodic_val.device)
            if bool((periodic_val & ~table_axes).any()):
                axes_list = table_axes.tolist()
                per_list = periodic_val.reshape(-1, 3).any(0).tolist()
                raise ValueError(
                    f"`shifts.periodic_axes` ({axes_list}) does not cover "
                    f"every periodic axis of the structure ({per_list}); the "
                    "images along the missing axes would be silently dropped. "
                    "Build the table with the structure's own `periodic` mask."
                )

        lattice = structure.lattice
        if is_active_transform(lattice) or lattice.numel() == 0:
            return

        with without_transforms():
            # The table spans `-rings..rings` along each axis (see
            # `build_periodic_shifts`). Every cell of a batch must fit in it.
            cell = _validate_active_cell(unwrap_primal(lattice), periodic_val)
            needed = cell.rings(cutoff).reshape(-1, 3).amax(0)
            table_rings = self._table_rings.to(needed.device)
            if bool((table_rings < needed).any()):
                rings_list = table_rings.tolist()
                needed_list = needed.tolist()
                raise ValueError(
                    f"`shifts` reaches {rings_list} image rings along each "
                    f"axis, but the structure's lattice needs {needed_list} "
                    f"at a cutoff of {cutoff}; the outer images would be "
                    "silently dropped. Rebuild the table from this lattice."
                )


def _wrap_with_pinv(
    positions: Tensor,
    a_act: Tensor,
    periodic: Tensor,
    pinv: Tensor,
) -> tuple[Tensor, Tensor]:
    """
    Fold ``positions`` into the central cell using precomputed active lattice
    rows ``a_act`` and pseudoinverse ``pinv = (G^{-1} A_act)^T`` in ``float64``.
    """
    # The integer shift is piecewise constant, so none of this needs a
    # graph. Project purely onto the active periodic subspace via `pinv`,
    # independent of inactive rows.
    with torch.no_grad():
        fractional = positions.detach().to(dtype=torch.float64) @ pinv

        # `-floor(frac + eps)` reproduces the Fortran `shift_back_abc`
        # branch-for-branch, including its epsilon guard: a coordinate a
        # hair under an integer folds with that integer rather than a cell
        # below it.
        cell_shift = -torch.floor(fractional + _WRAP_EPS).long()
        cell_shift = torch.where(periodic.unsqueeze(-2), cell_shift, 0)

    # Outside `no_grad`, so `wrapped` is differentiable like the plain
    # `positions + shift @ a_act` it is: the identity with respect to
    # `positions`, `cell_shift` with respect to active rows of `lattice`,
    # and identically zero for inactive rows. Reverse mode (`jacrev`) then
    # agrees with forward mode (`jacfwd`), which ignores `no_grad`.
    wrapped = positions + cell_shift.to(positions.dtype) @ a_act
    return wrapped, cell_shift


def wrap_to_central_cell(
    positions: Tensor,
    lattice: Tensor,
    periodic: Tensor,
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

    Each axis is wrapped independently along the active periodic subspace
    via the active Gram pseudoinverse, so a slab or wire keeps its
    non-periodic axes untouched even when inactive lattice rows are zero
    or arbitrary placeholders.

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
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic.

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
    a_act = active_lattice(lattice, periodic)
    with torch.no_grad():
        a_det = a_act.detach().to(dtype=torch.float64)
        metric = _active_metric(a_det, periodic.detach())
        pinv = torch.linalg.solve(metric, a_det).mT

    return _wrap_with_pinv(positions, a_act, periodic, pinv)


@torch.no_grad()
def _validate_active_lattice(
    lattice: Tensor, periodic: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Validate ``lattice``/``periodic`` shapes and active linear independence.

    Returns ``(a_act64, metric, det_g)`` in ``float64`` without inverting
    ``metric``, so callers like :func:`reduce_basis` avoid an unused inversion.
    """
    if lattice.shape[-2:] != (3, 3):
        raise RuntimeError(
            "Lattice vectors must be a '(..., 3, 3)' tensor, but shape is "
            f"'{tuple(lattice.shape)}'."
        )

    bad_periodic = periodic.ndim == 0 or periodic.shape[-1] != 3
    if not bad_periodic:
        try:
            torch.broadcast_shapes(lattice.shape[:-2], periodic.shape[:-1])
        except RuntimeError:
            bad_periodic = True

    if bad_periodic:
        raise RuntimeError(
            "Periodicity mask must be a '(3,)' or '(..., 3)' tensor "
            f"broadcasting against the lattice batch, but shape is "
            f"'{tuple(periodic.shape)}'."
        )

    a_act64 = active_lattice(lattice.to(dtype=torch.float64), periodic)
    metric = _active_metric(a_act64, periodic)
    det_g = torch.linalg.det(metric)
    g_diag = metric.diagonal(dim1=-2, dim2=-1)
    g_prod = g_diag[..., 0] * g_diag[..., 1] * g_diag[..., 2]
    ok = (
        torch.isfinite(det_g)
        & torch.isfinite(g_prod)
        & (det_g > _LINDEP_TOL_SQ * g_prod)
    )
    with without_transforms():
        if not bool(unwrap_all(ok).all()):
            det_val = unwrap_all(det_g)
            raise RuntimeError(
                "Active lattice vectors must be finite and linearly "
                "independent with non-degenerate covolume, but active metric "
                f"determinant(s) are '{det_val}'."
            )

    return a_act64, metric, det_g


@torch.no_grad()
def _validate_active_cell(lattice: Tensor, periodic: Tensor) -> _ActiveCell:
    """
    Shape and active-subspace linear-independence checks shared by ring
    counting and periodic neighbour-list builds.

    Expects plain (unwrapped) ``lattice`` and ``periodic`` tensors.
    Left-handed cells and 0D/1D/2D cells with zero or placeholder inactive
    rows are accepted as long as the active periodic rows are linearly
    independent with non-degenerate covolume. Returns an :class:`_ActiveCell`
    whose ``pinv`` and ``spacing`` share one Gram-metric inversion.
    """
    a_act64, metric, det_g = _validate_active_lattice(lattice, periodic)
    inv_metric = torch.linalg.inv(metric)
    pinv = a_act64.mT @ inv_metric
    spacing = torch.rsqrt(inv_metric.diagonal(dim1=-2, dim2=-1))
    covolume = det_g.sqrt()
    return _ActiveCell(
        a_act=a_act64.to(dtype=lattice.dtype),
        pinv=pinv,
        spacing=spacing,
        covolume=covolume,
        periodic=periodic,
    )


@torch.no_grad()
def _reduce_basis_transform(a_act64: Tensor) -> Tensor:
    """
    Unimodular integer matrix ``U`` (``torch.long``, ``det(U) == 1``) for
    pairwise size reduction of active lattice rows ``a_act64`` in ``float64``.
    """
    eye = torch.eye(3, dtype=torch.long, device=a_act64.device)
    rows = [a_act64[..., k, :] for k in range(3)]
    raw_norms2 = [squared_norm(row) for row in rows]
    active = [norm2 > 0.0 for norm2 in raw_norms2]
    safe_norms2 = [
        torch.where(is_act, norm2, 1.0)
        for is_act, norm2 in zip(active, raw_norms2)
    ]
    u_rows = [eye[k].expand(rows[k].shape) for k in range(3)]

    while True:
        changed = torch.zeros_like(active[0])
        for i, j in itertools.permutations(range(3), 2):
            # `torch.round` rounds half-to-even whereas mctc-lib's `anint`
            # rounds half away from zero; exact half-integer ties may pick
            # another equally short basis of the same lattice.
            q_f = torch.round((rows[i] * rows[j]).sum(-1) / safe_norms2[j])
            cand = rows[i] - q_f.unsqueeze(-1) * rows[j]
            cand_norm2 = squared_norm(cand)
            accept = (
                active[i]
                & active[j]
                & (cand_norm2 < (1.0 - _REDUCE_TOL) * safe_norms2[i])
            )
            changed = changed | accept

            mask = accept.unsqueeze(-1)
            rows[i] = torch.where(mask, cand, rows[i])
            safe_norms2[i] = torch.where(accept, cand_norm2, safe_norms2[i])
            q_i = torch.where(accept, q_f, 0.0).to(dtype=torch.long)
            u_rows[i] = u_rows[i] - q_i.unsqueeze(-1) * u_rows[j]

        with without_transforms():
            if not bool(unwrap_all(changed).any()):
                break

    return torch.stack(u_rows, dim=-2)


def reduce_basis(lattice: Tensor, periodic: Tensor) -> tuple[Tensor, Tensor]:
    """
    Pairwise size reduction of the active periodic lattice vectors.

    Port of ``reduce_basis`` (``mctc-lib/src/mctc/cutoff.f90``): repeatedly
    replaces an active lattice vector ``a_i`` with ``a_i - round(a_i . a_j /
    |a_j|^2) * a_j`` whenever that strictly shortens ``a_i`` by more than
    ``1e-12``, producing a shorter, more orthogonal basis of the same lattice.

    Inactive (non-periodic) rows are zeroed in ``reduced`` and untouched by
    ``transform`` (identity row and column on non-periodic axes). Because
    ``reduced = transform.to(lattice.dtype) @ active_lattice(lattice,
    periodic)``, ``reduced`` stays differentiable with respect to the active
    rows of ``lattice`` and receives zero gradient on inactive rows.

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr. Inactive
        rows may be zero or arbitrary placeholders.
    periodic : Tensor
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``reduced``, shape ``(..., 3, 3)``: reduced active lattice rows with
        inactive rows zeroed, same dtype and device as ``lattice``.

        ``transform``, shape ``(..., 3, 3)``, ``torch.long``: unimodular
        integer basis-change matrix (``det(transform) == 1``) such that
        ``reduced == transform.to(lattice.dtype) @ active_lattice(lattice,
        periodic)``. A shift ``n_red`` in the reduced basis corresponds to
        ``n_red @ transform`` in the original lattice basis.

    Raises
    ------
    RuntimeError
        ``lattice`` or ``periodic`` has an invalid shape, or active lattice
        vectors are non-finite or linearly dependent.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.images import reduce_basis
    >>>
    >>> lattice = torch.tensor(
    ...     [[5.0, 0.0, 0.0], [14.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    ...     dtype=torch.double,
    ... )
    >>> periodic = torch.tensor([True, True, False])
    >>> reduced, transform = reduce_basis(lattice, periodic)
    >>> reduced
    tensor([[ 3.,  2.,  0.],
            [-1.,  1.,  0.],
            [ 0.,  0.,  0.]], dtype=torch.float64)
    >>> transform
    tensor([[-5,  2,  0],
            [-3,  1,  0],
            [ 0,  0,  1]])
    """
    with torch.no_grad():
        a_act64, _, _ = _validate_active_lattice(
            unwrap_primal(lattice), unwrap_primal(periodic)
        )
        transform = _reduce_basis_transform(a_act64)

    reduced = transform.to(lattice.dtype) @ active_lattice(lattice, periodic)
    return reduced, transform


def _unwrap_active_cell(lattice: Tensor, periodic: Tensor) -> _ActiveCell:
    """Unwrap ``lattice``/``periodic`` primals and validate active geometry."""
    return _validate_active_cell(
        unwrap_primal(lattice), unwrap_primal(periodic)
    )


@torch.no_grad()
def count_image_rings(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> Tensor:
    """
    Number of periodic image rings needed along each lattice axis to cover
    a sphere of radius ``cutoff`` around any point of the primary cell.

    Ported from mctc-lib's ``get_translations`` (``src/mctc/cutoff.f90``):
    ``ceil(cutoff / spacing)`` using the full active-subspace interplanar
    spacing. A non-periodic axis always gets zero rings regardless of
    ``cutoff``; a periodic axis only returns zero when ``cutoff == 0``.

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
    >>> from tad_mctc.neighbor.images import count_image_rings
    >>>
    >>> lattice = 12.0 * torch.eye(3, dtype=torch.double)
    >>> periodic = torch.tensor([True, True, True])
    >>> count_image_rings(lattice, periodic, cutoff=5.0)
    tensor([1, 1, 1])
    """
    _check_cutoff(cutoff)
    with without_transforms():
        return _unwrap_active_cell(lattice, periodic).rings(cutoff)


@torch.no_grad()
def build_periodic_shifts(
    lattice: Tensor, periodic: Tensor, cutoff: float
) -> PeriodicShifts:
    """
    Integer lattice-translation shifts covering every periodic image
    within reach of ``cutoff``, for one cell or a batch of cells.

    Every combination of per-axis rings from :func:`count_image_rings`
    (raised to at least one along each periodic axis), including the zero
    shift for the primary cell itself. For a batch, one table covers every
    cell: it reaches the per-axis **maximum** ring count of the batch. A
    system that needs fewer rings just has its extra shift entries masked out
    downstream by the ordinary ``distance_squared <= cutoff**2`` check --
    over-covering a periodic axis is free, under-covering is what silently
    drops real neighbours. This lets one dense-periodic batch evaluation (see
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
    _check_cutoff(cutoff)
    with without_transforms():
        cell = _unwrap_active_cell(lattice, periodic)
        rings = cell.image_rings(cutoff)
        device = cell.a_act.device
        if rings.numel() == 0:
            rep = (0, 0, 0)
            periodic_axes = torch.zeros(3, dtype=torch.bool, device=device)
        else:
            r0, r1, r2 = rings.reshape(-1, 3).amax(0).tolist()
            rep = (r0, r1, r2)
            periodic_axes = cell.periodic.reshape(-1, 3).any(0)

        _check_shift_count(rep)
        shifts = _integer_box(rep, device=device)

    return PeriodicShifts(
        shifts=shifts,
        periodic_axes=periodic_axes,
        cutoff=cutoff,
    )


def _decode_mctclib_axis(
    offset: Tensor, block: Tensor | int
) -> tuple[Tensor, Tensor, Tensor]:
    """Decode one ``(|n|, n_signs, remainder)`` axis in mctc-lib order."""
    mag = (offset // block + 1) // 2
    n_signs = torch.where(mag > 0, 2, 1)
    rem = offset - (2 * mag - 1).clamp_min(0) * block
    return mag, n_signs, rem


def _decode_mctclib_shifts(
    k: Tensor, w1: Tensor | int, w2: Tensor | int
) -> Tensor:
    """
    Invert mctc-lib's ``(ix, iy, iz, jx, jy, jz)`` loop order for flat indices
    ``k``: magnitude 0 emits 1 sign (``+``), every magnitude > 0 emits 2
    (``+``, ``-``).
    """
    ix, s0, off0 = _decode_mctclib_axis(k, w1 * w2)
    iy, s1, off1 = _decode_mctclib_axis(off0, s0 * w2)
    iz, s2, off2 = _decode_mctclib_axis(off1, s0 * s1)

    jz = torch.where((off2 % s2) == 0, 1, -1)
    r1 = off2 // s2
    jy = torch.where((r1 % s1) == 0, 1, -1)
    jx = torch.where((r1 // s1) == 0, 1, -1)
    return torch.stack((ix * jx, iy * jy, iz * jz), dim=-1)


def _mctclib_shifts_batched(rep: Tensor, max_n: int) -> tuple[Tensor, Tensor]:
    """
    Per-lane lattice shifts in :func:`lattice_shifts_mctclib` order, padded to
    ``max_n`` with a boolean validity mask.
    """
    width = 2 * rep + 1
    n_lane = width.prod(dim=-1)
    idx = torch.arange(max_n, dtype=torch.long, device=rep.device)
    valid = idx < n_lane.unsqueeze(-1)
    k = torch.where(valid, idx, 0)
    return _decode_mctclib_shifts(k, width[..., 1:2], width[..., 2:3]), valid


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

    Raises
    ------
    ValueError
        ``rep`` does not hold three non-negative integers or the resulting
        shift count exceeds the 32-bit integer range.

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
    _check_shift_count(rep)
    w0, w1, w2 = (2 * r + 1 for r in rep)
    k = torch.arange(
        0 if origin else 1, w0 * w1 * w2, dtype=torch.long, device=device
    )
    return _decode_mctclib_shifts(k, w1, w2)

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
Neighbour search: Active-subspace cell geometry
===============================================

Unified 0D/1D/2D/3D periodic cell geometry shared by neighbour search
(:mod:`.images`, :mod:`.wignerseitz`, :mod:`._search`), reciprocal-space
grids (:mod:`tad_mctc.kpoints`), and Ewald summation (:mod:`tad_mctc.ewald`).

Every routine treats non-periodic axes uniformly via the active lattice rows
:math:`A_{\\mathrm{act}}` (inactive rows masked with ``torch.where`` so
placeholder or non-finite rows never leak values or gradients) and the
active Gram metric

.. math::

    G = A_{\\mathrm{act}} A_{\\mathrm{act}}^T
        + \\operatorname{diag}(\\neg \\text{periodic}),

which is symmetric positive definite iff the active rows are linearly
independent.
"""

from __future__ import annotations

import itertools
import math
import numbers
from typing import NamedTuple

import torch

from ..autograd.checks import in_transform
from ..autograd.unwrap import (
    host_all,
    host_any,
    outside_transforms,
    unwrap_primal,
)
from ..exceptions import StructureError
from ..math import squared_norm
from ..tools.compile import is_compiling
from ..typing import Tensor

__all__ = [
    "ActiveCell",
    "active_lattice",
    "active_metric",
    "reciprocal_lattice",
    "reduce_basis",
    "wrap_to_central_cell",
]

# Matches `p_pbc_eps` in mctc-lib's and s-dftd3's own `shift_back_abc`:
# a fractional coordinate that should be exactly 0 or exactly 1 but lands
# an ULP off must not be folded a whole cell in the wrong direction.
_WRAP_EPS = 1e-14

# Squared relative tolerance `(1e-7)^2` on the active Gram determinant
# `det(G) > _LINDEP_TOL_SQ * prod(diag(G))` to reject collinear or
# degenerate active lattice vectors. It has to exceed the rounding errors of
# the determinant (about 1e-16) and those of a lattice in float32 (about 4e-15).
_LINDEP_TOL_SQ = 1e-14

# Maximum per-axis ring count and total shift-table size, matching
# mctc-lib's 32-bit default integer bound (`huge(k)` in `cutoff.f90`).
_MAX_SHIFTS = torch.iinfo(torch.int32).max

# Relative shrinkage threshold for pairwise lattice basis reduction
# (`reduce_basis` in `cutoff.f90`); prevents cycling on equal-length ties.
_REDUCE_TOL = 1e-12


def check_cutoff(cutoff: float, name: str = "cutoff") -> float:
    """
    Check that a distance radius is finite and non-negative.

    Parameters
    ----------
    cutoff : float
        The radius, also as a scalar of NumPy.
    name : str, optional
        Name of the argument, for the error message. Defaults to ``"cutoff"``.

    Returns
    -------
    float
        The radius as a Python number. The integers of NumPy would overflow in
        its square.

    Raises
    ------
    ValueError
        The radius is boolean, non-numeric, non-finite, or negative.
    """
    if (
        isinstance(cutoff, bool)
        or not isinstance(cutoff, (int, float, numbers.Real))
        or not math.isfinite(cutoff)
        or cutoff < 0.0
    ):
        raise ValueError(
            f"`{name}` must be finite and non-negative, got {cutoff!r}."
        )

    return float(cutoff)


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


def _is_forward(shifts: Tensor) -> Tensor:
    """
    Whether each integer image shift, shape ``(n, 3)``, is the zero shift
    or points *forward*: its first non-zero component is positive.

    For every non-zero shift ``n``, exactly one of ``n`` and ``-n`` is
    forward. :func:`._search._ghost_pool` relies on this to find every bond
    once, and :mod:`.tile_triangles` uses it for canonical periodic self-tile
    shifts.
    """
    x, y, z = shifts.unbind(-1)
    forward_x = x > 0
    forward_y = (x == 0) & (y > 0)
    forward_z_or_zero = (x == 0) & (y == 0) & (z >= 0)
    return forward_x | forward_y | forward_z_or_zero


def _integer_box(
    half_widths: tuple[int, int, int],
    *,
    device: torch.device | None = None,
) -> Tensor:
    """
    Every integer offset from ``-half_widths`` to ``half_widths`` per axis,
    in row-major order (the first axis varies slowest).

    Parameters
    ----------
    half_widths : tuple[int, int, int]
        Three non-negative integers.
    device : torch.device | None, optional
        Device of the output. Defaults to ``None``.

    Returns
    -------
    Tensor
        Offsets, shape ``(prod(2 * half_widths + 1), 3)``.
    """
    axis_ranges = [
        torch.arange(-width, width + 1, device=device) for width in half_widths
    ]
    return torch.cartesian_prod(*axis_ranges)


def active_lattice(lattice: Tensor, periodic: Tensor) -> Tensor:
    """
    Zero inactive (non-periodic) lattice rows without multiplying by zero.

    Uses ``torch.where`` rather than multiplication so placeholder or
    non-finite inactive rows never leak ``0 * NaN`` values or gradients.

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``.
    periodic : Tensor
        Boolean mask over the three lattice axes, shape ``(3,)`` or
        ``(..., 3)``.

    Returns
    -------
    Tensor
        ``lattice`` with inactive rows replaced by zero.
    """
    return torch.where(periodic.unsqueeze(-1), lattice, 0.0)


def active_metric(a_act: Tensor, periodic: Tensor) -> Tensor:
    """
    Gram metric ``G = A_act @ A_act.mT + diag(~periodic)`` on active axes.

    Equals ``A @ A.mT`` for 3D periodic cells and places a unit diagonal on
    every non-periodic axis, so ``G`` is symmetric positive definite iff the
    active rows are linearly independent, regardless of zero or placeholder
    inactive rows.

    Parameters
    ----------
    a_act : Tensor
        Active lattice rows with inactive rows zeroed, shape ``(..., 3, 3)``.
    periodic : Tensor
        Boolean periodicity mask, shape ``(3,)`` or ``(..., 3)``.

    Returns
    -------
    Tensor
        Metric of shape ``(..., 3, 3)``.
    """
    inactive = (~periodic).to(dtype=a_act.dtype)
    return a_act @ a_act.mT + torch.diag_embed(inactive)


def reciprocal_lattice(
    lattice: Tensor, periodic: Tensor | None = None
) -> Tensor:
    """
    Reciprocal lattice vectors as rows, so that
    :math:`\\mathbf{a}_i \\cdot \\mathbf{b}_j = 2\\pi \\delta_{ij}` on every
    periodic axis.

    Without ``periodic``, computes :math:`2\\pi \\mathbf{A}^{-T}` directly
    for 3D periodic cells. When ``periodic`` is given, computes the active
    subspace reciprocal basis :math:`2\\pi \\mathbf{G}^{-1} \\mathbf{A}_{\\mathrm{act}}`,
    which equals :math:`2\\pi \\mathbf{A}^{-T}` in 3D and is zero (with zero
    gradient) on open axes, accepting zero or placeholder inactive lattice rows.

    Parameters
    ----------
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    periodic : Tensor | None, optional
        Boolean mask over the three lattice axes, shape ``(3,)`` or
        ``(..., 3)``. Defaults to ``None`` (all three axes periodic).

    Returns
    -------
    Tensor
        Reciprocal lattice vectors as rows, shape ``(..., 3, 3)``, in 1/Bohr.
    """
    if periodic is None:
        return 2.0 * math.pi * torch.linalg.inv(lattice).mT

    # The metric has the squared condition number of the lattice, which is too
    # much for float32.
    active = active_lattice(lattice, periodic)
    a_act = active.to(torch.float64)
    metric = active_metric(a_act, periodic)

    # Not `torch.linalg.solve`: its nested forward derivatives, and those under
    # `vmap`, are wrong (PyTorch 2.7 to 2.14).
    reciprocal = 2.0 * math.pi * torch.linalg.inv(metric) @ a_act
    return reciprocal.to(active.dtype)


def _checked_active_extent(extent: Tensor, periodic: Tensor) -> Tensor:
    """Mask inactive axes to zero and reject overflowing ring extents."""
    active = torch.where(periodic, extent, 0.0)
    if not bool((torch.isfinite(active) & (active < float(_MAX_SHIFTS))).all()):
        raise ValueError(
            "Number of image rings along a periodic axis exceeds the "
            f"integer range ({_MAX_SHIFTS})."
        )

    return active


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
    metric = active_metric(a_act64, periodic)
    det_g = torch.linalg.det(metric)
    g_diag = metric.diagonal(dim1=-2, dim2=-1)
    g_prod = g_diag[..., 0] * g_diag[..., 1] * g_diag[..., 2]
    ok = (
        torch.isfinite(det_g)
        & torch.isfinite(g_prod)
        & (det_g > _LINDEP_TOL_SQ * g_prod)
    )
    if not host_all(ok):
        with outside_transforms(det_g, all_layers=True) as det_val:
            raise StructureError(
                "Active lattice vectors must be finite and linearly "
                "independent with non-degenerate covolume, but active metric "
                f"determinant(s) are '{det_val}'."
            )

    return a_act64, metric, det_g


def _can_offload_lattice_to_cpu(device: torch.device) -> bool:
    """
    Whether small `(..., 3, 3)` lattice reduction should run on CPU to
    avoid hundreds of tiny GPU kernel launches and per-sweep syncs.
    """
    return (
        device.type not in ("cpu", "meta")
        and not is_compiling()
        and not in_transform()
    )


@torch.no_grad()
def _reduce_basis_transform(a_act64: Tensor) -> Tensor:
    """
    Unimodular integer matrix ``U`` (``torch.long``, ``det(U) == 1``) for
    pairwise size reduction of active lattice rows ``a_act64`` in ``float64``.
    """
    orig_device = a_act64.device
    offload = _can_offload_lattice_to_cpu(orig_device)
    work = a_act64.detach().cpu() if offload else a_act64

    eye = torch.eye(3, dtype=torch.long, device=work.device)
    rows = [work[..., k, :] for k in range(3)]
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

        if not host_any(changed):
            break

    transform = torch.stack(u_rows, dim=-2)
    return transform.to(device=orig_device) if offload else transform


def _cell_from_validated(
    a_act64: Tensor,
    metric: Tensor,
    det_g: Tensor,
    periodic: Tensor,
    dtype: torch.dtype,
) -> ActiveCell:
    """
    Build an :class:`ActiveCell` from a validated active lattice in one
    Gram-metric inversion.
    """
    inv_metric = torch.linalg.inv(metric)
    pinv = a_act64.mT @ inv_metric
    diag_inv = inv_metric.diagonal(dim1=-2, dim2=-1)
    spacing = torch.rsqrt(diag_inv)
    inv_spacing = torch.where(periodic, diag_inv.sqrt(), 0.0)
    covolume = det_g.sqrt()
    return ActiveCell(
        a_act=a_act64.to(dtype=dtype),
        pinv=pinv,
        spacing=spacing,
        inv_spacing=inv_spacing,
        covolume=covolume,
        periodic=periodic,
    )


class ActiveCell(NamedTuple):
    """
    Validated active-subspace cell geometry derived from one Gram-metric
    inversion.
    """

    a_act: Tensor
    """Active lattice rows with inactive rows zeroed, ``(..., 3, 3)``."""

    pinv: Tensor
    """
    Active-subspace pseudoinverse ``(G^{-1} A_act)^T`` in ``float64``,
    ``(..., 3, 3)``.
    """

    spacing: Tensor
    """
    Interplanar spacing ``1 / sqrt(inv(G)[..., k, k])`` in ``float64``,
    ``(..., 3)``.
    """

    inv_spacing: Tensor
    """
    Inverse interplanar spacing ``sqrt(inv(G)[..., k, k])`` in ``float64``,
    zeroed on inactive axes, ``(..., 3)``.
    """

    covolume: Tensor
    """Active-subspace covolume ``sqrt(det(G))`` in ``float64``, ``(...)``."""

    periodic: Tensor
    """Boolean periodicity mask, ``(3,)`` or ``(..., 3)``."""

    @classmethod
    @torch.no_grad()
    def from_lattice(cls, lattice: Tensor, periodic: Tensor) -> ActiveCell:
        """
        Validate a cell and compute its geometry from one Gram-metric inversion.

        Left-handed cells and 0D/1D/2D cells with zero or placeholder inactive
        rows are accepted as long as the active periodic rows are linearly
        independent with non-degenerate covolume.

        Parameters
        ----------
        lattice : Tensor
            Lattice vectors as rows, shape ``(..., 3, 3)``.
        periodic : Tensor
            Boolean periodicity mask, shape ``(3,)`` or ``(..., 3)``.

        Returns
        -------
        ActiveCell
            The validated cell.

        Raises
        ------
        RuntimeError
            A shape is wrong.
        StructureError
            The active lattice vectors are not finite and linearly independent.
        """
        a_act64, metric, det_g = _validate_active_lattice(lattice, periodic)
        return _cell_from_validated(
            a_act64, metric, det_g, periodic, lattice.dtype
        )

    @classmethod
    @torch.no_grad()
    def from_reduced_lattice(
        cls, lattice: Tensor, periodic: Tensor
    ) -> tuple[ActiveCell, Tensor]:
        """
        Validate a cell and size-reduce its active basis.

        Reduces via :func:`reduce_basis`, with a single Gram-metric inversion on
        the reduced basis.

        Parameters
        ----------
        lattice : Tensor
            Lattice vectors as rows, shape ``(..., 3, 3)``.
        periodic : Tensor
            Boolean periodicity mask, shape ``(3,)`` or ``(..., 3)``.

        Returns
        -------
        tuple[ActiveCell, Tensor]
            The reduced cell and the unimodular transformation to it, shape
            ``(..., 3, 3)``.

        Raises
        ------
        RuntimeError
            A shape is wrong.
        StructureError
            The active lattice vectors are not finite and linearly independent.
        """
        orig_device = lattice.device
        offload = (
            orig_device == periodic.device
            and _can_offload_lattice_to_cpu(orig_device)
        )
        lat_w = lattice.detach().cpu() if offload else lattice
        per_w = periodic.detach().cpu() if offload else periodic

        a_act64, _, det_g = _validate_active_lattice(lat_w, per_w)
        transform = _reduce_basis_transform(a_act64)
        reduced64 = transform.to(dtype=torch.float64) @ a_act64
        # `transform` is unimodular (`det(U) == 1`), so the covolume is unchanged.
        reduced_metric = active_metric(reduced64, per_w)
        cell = _cell_from_validated(
            reduced64, reduced_metric, det_g, per_w, torch.float64
        )
        if offload:
            cell = ActiveCell(
                a_act=cell.a_act.to(device=orig_device),
                pinv=cell.pinv.to(device=orig_device),
                spacing=cell.spacing.to(device=orig_device),
                inv_spacing=cell.inv_spacing.to(device=orig_device),
                covolume=cell.covolume.to(device=orig_device),
                periodic=periodic,
            )
            transform = transform.to(device=orig_device)
        return cell, transform

    def slice_batch(self, start: int, stop: int) -> ActiveCell:
        """
        Select consecutive cells of a batch.

        Parameters
        ----------
        start : int
            First cell.
        stop : int
            End of the range (exclusive).

        Returns
        -------
        ActiveCell
            The cells ``[start:stop]`` along dimension 0.
        """
        periodic = (
            self.periodic[start:stop]
            if self.periodic.ndim > 1
            else self.periodic
        )
        return ActiveCell(
            self.a_act[start:stop],
            self.pinv[start:stop],
            self.spacing[start:stop],
            self.inv_spacing[start:stop],
            self.covolume[start:stop],
            periodic,
        )

    def rings(self, cutoff: float) -> Tensor:
        """
        Image rings along each axis from precomputed interplanar spacings.

        Parameters
        ----------
        cutoff : float
            Real-space cutoff.

        Returns
        -------
        Tensor
            Integer rings of shape ``(..., 3)``, zero along inactive axes.

        Raises
        ------
        ValueError
            The number of rings exceeds the integer range.
        """
        extent = cutoff / self.spacing
        return torch.ceil(_checked_active_extent(extent, self.periodic)).long()

    def image_rings(self, cutoff: float) -> Tensor:
        """
        Image rings raised to at least one along every periodic axis.

        An atom sitting right at a periodic boundary can have a real neighbour
        arbitrarily close on the other side of it, however small ``cutoff`` is.

        Parameters
        ----------
        cutoff : float
            Real-space cutoff.

        Returns
        -------
        Tensor
            Integer rings of shape ``(..., 3)``, zero along inactive axes.

        Raises
        ------
        ValueError
            The number of rings exceeds the integer range.
        """
        return torch.maximum(self.rings(cutoff), self.periodic.long())

    def wrap(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """
        Fold ``positions`` into the central cell using cached geometry.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of shape ``(..., nat, 3)``.

        Returns
        -------
        tuple[Tensor, Tensor]
            The wrapped positions, and the integer cell offset that was added to
            each atom.
        """
        return _wrap_with_pinv(positions, self.a_act, self.periodic, self.pinv)


def wrap_to_central_cell(
    positions: Tensor,
    lattice: Tensor,
    periodic: Tensor,
) -> tuple[Tensor, Tensor]:
    """
    Fold every atom into the central cell along each periodic axis.

    Port of ``wrap_to_central_cell`` (``mctc-lib/src/mctc/cutoff.f90``,
    and the identical routine in ``s-dftd3/src/dftd3/utils.f90``). Each axis is
    wrapped independently along the active periodic subspace via the active
    Gram pseudoinverse, so a slab or wire keeps its non-periodic axes untouched
    even when inactive lattice rows are zero or arbitrary placeholders.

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
    >>> from tad_mctc.neighbor.cell import wrap_to_central_cell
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
        metric = active_metric(a_det, periodic.detach())
        pinv = torch.linalg.solve(metric, a_det).mT

    return _wrap_with_pinv(positions, a_act, periodic, pinv)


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
        periodic)``.

    Raises
    ------
    RuntimeError
        ``lattice`` or ``periodic`` has an invalid shape.
    StructureError
        Active lattice vectors are non-finite or linearly dependent.

    Example
    -------
    >>> import torch
    >>> from tad_mctc.neighbor.cell import reduce_basis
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

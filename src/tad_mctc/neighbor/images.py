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
import math
from typing import NamedTuple

import torch

from ..autograd.checks import is_active_transform
from ..autograd.unwrap import outside_transforms
from ..batch import real_pairs
from ..io.structure import Structure
from ..tree import Node, child, context
from ..typing import Tensor
from ._tiles import _integer_box
from .cell import (
    _MAX_SHIFTS,
    ActiveCell,
    active_lattice,
    check_cutoff,
    reduce_basis,
    wrap_to_central_cell,
)

__all__ = [
    "PeriodicImages",
    "PeriodicShifts",
    "build_periodic_shifts",
    "count_image_rings",
    "lattice_shifts_mctclib",
    "periodic_images",
    "reduce_basis",
    "wrap_to_central_cell",
]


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

        check_cutoff(self.cutoff)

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

        check_cutoff(cutoff)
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

        with outside_transforms(periodic) as periodic_val:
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

        with outside_transforms(lattice) as lattice_val:
            # The table spans `-rings..rings` along each axis (see
            # `build_periodic_shifts`). Every cell of a batch must fit in it.
            cell = ActiveCell.from_lattice(lattice_val, periodic_val)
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
    check_cutoff(cutoff)
    with outside_transforms((lattice, periodic)) as (lat, per):
        return ActiveCell.from_lattice(lat, per).rings(cutoff)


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
    check_cutoff(cutoff)
    with outside_transforms((lattice, periodic)) as (lat, per):
        cell = ActiveCell.from_lattice(lat, per)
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


class PeriodicImages(NamedTuple):
    """
    Dense periodic-image geometry for a cell over a shift table: folded atom
    positions, Cartesian image translations, and the ``(i, j, image)`` pair
    validity mask.
    """

    positions: Tensor
    """Cartesian coordinates folded into the central cell, shape ``(..., nat, 3)``."""

    translations: Tensor
    """Cartesian translation of each periodic image, shape ``(..., n_shift, 3)``."""

    valid: Tensor
    """``True`` for ``(i, j, image)`` entries that are real pairs, shape
    ``(..., nat, nat, n_shift)``."""


def _periodic_valid_pairs(
    numbers: Tensor, shifts: Tensor, periodic: Tensor
) -> Tensor:
    """
    Which ``(i, j, shift)`` entries of the dense periodic pair grid are real
    pairs: both atoms real, not an atom with itself at the zero shift, and no
    translation along an axis the system is not periodic along.

    An atom with its own image at a non-zero shift is a real pair. The
    self-pair test can use the raw ``shifts`` because for ``i == j`` the
    wrap's cell offsets cancel.
    """
    both_real = real_pairs(numbers, mask_diagonal=False)  # (..., nat, nat)
    both_real = both_real.unsqueeze(-1)  # (..., nat, nat, 1)

    is_same_atom = torch.eye(
        numbers.shape[-1], dtype=torch.bool, device=numbers.device
    )
    is_zero_shift = (shifts == 0).all(-1)  # (n_shift,)
    # (nat, nat, n_shift), shared by every system of a batch
    is_self_at_zero_shift = is_same_atom.unsqueeze(-1) & is_zero_shift

    # A batch shares one shift table, which may translate along an axis
    # that is periodic for another system but not for this one. Such an
    # image does not exist, and the cutoff check alone does not remove
    # it: a non-periodic axis may carry a short placeholder lattice
    # vector, so its images can land well inside the cutoff.
    moves_along_open_axis = (shifts != 0) & ~periodic.unsqueeze(-2)
    is_real_image = ~moves_along_open_axis.any(-1)  # (..., n_shift)
    is_real_image = is_real_image[..., None, None, :]  # (..., 1, 1, n_shift)

    return both_real & ~is_self_at_zero_shift & is_real_image


def periodic_images(
    numbers: Tensor,
    positions: Tensor,
    lattice: Tensor,
    shifts: Tensor | PeriodicShifts,
    periodic: Tensor,
) -> PeriodicImages:
    """
    The periodic images of a cell, one per entry of ``shifts``.

    Folds ``positions`` into the primary cell along periodic axes, converts
    integer lattice ``shifts`` to Cartesian image translations (masking open
    axes so inactive lattice rows never contribute values or gradients), and
    builds the ``(i, j, image)`` pair validity mask excluding batch padding,
    self-pairs at the zero shift, and translations along non-periodic axes.

    Differentiable in ``positions`` and ``lattice`` to any order: wrapping into
    the central cell only adds integer lattice offsets.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers, shape ``(..., nat)``. ``0`` marks batch padding.
    positions : Tensor
        Cartesian coordinates, shape ``(..., nat, 3)``.
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    shifts : Tensor | PeriodicShifts
        Integer lattice translations of shape ``(n_shift, 3)`` (shared by every
        system in ``(...)``), or a :class:`PeriodicShifts` bundle whose
        ``shifts`` tensor is read.
    periodic : Tensor
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic **per system**. Always each system's own mask, never a
        shared table's (possibly batch-wide) one: folding or translating
        along an axis that is not periodic for a system changes that
        system's physics.

    Returns
    -------
    PeriodicImages
        Named tuple ``(positions, translations, valid)`` holding the folded
        positions, Cartesian image translations, and valid-pair mask.
    """
    shift_table = (
        shifts.shifts if isinstance(shifts, PeriodicShifts) else shifts
    )

    # `shifts` only covers a cutoff sphere anchored at the primary cell
    # (see `build_periodic_shifts`), so it is only valid once every atom
    # lies inside that cell, the invariant mctc-lib's own
    # `wrap_to_central_cell` establishes. The wrapped positions are the
    # caller's `positions` plus whole-cell offsets, so they stay
    # differentiable in `positions` and `lattice`.
    folded_positions, _ = wrap_to_central_cell(
        positions, lattice, periodic
    )  # (..., nat, 3)

    # (..., n_shift, 3): mask inactive lattice rows so open axes never enter
    # translations or receive gradients in mixed-periodicity batches.
    translations = shift_table.to(positions.dtype) @ active_lattice(
        lattice, periodic
    )

    valid = _periodic_valid_pairs(numbers, shift_table, periodic)
    return PeriodicImages(folded_positions, translations, valid)

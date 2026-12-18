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
Neighbour search: the padded neighbour list
===========================================

A :class:`.NeighborList` holds integer index data only, so it carries no
gradient and can be built once and reused across many evaluations. It is
built by :func:`build_neighborlist` (one cutoff) or
:func:`build_neighborlists` (several cutoffs, one shared tile traversal).

The search never tests every atom pair. It runs in three steps (implemented
in :mod:`._search`, :mod:`._tiles`, and :mod:`._pair_filter`):

1. Atoms are grouped into spatially bounded tiles of at most ``tile``
   atoms, cut out of a fine grid of bins. A cut along a Morton (Z-order)
   curve would give a smaller *median* tile, but the curve jumps at
   octree boundaries, so a few tiles end up spanning most of the box, and
   the search stencil must be wide enough for the *largest* tile. Cutting
   from bins bounds every tile by one bin diagonal, so the stencil does
   not grow with system size.
2. Tile pairs within the cutoff are found by an exact bounding-box test,
   which rules out most of the system before any atom distance is
   computed.
3. Only atom pairs from surviving tile pairs are checked exactly, then
   compacted into the padded list.

The tiles are internal (:mod:`._tiles`), since they work on ghost pools
and concatenated batches rather than a :class:`.Structure`; the ``tile``
argument of :func:`build_neighborlist` is the only tuning knob.

The neighbour search has two halves. *Construction* (:mod:`._search`,
:mod:`._tiles`, :mod:`._pair_filter`) is data-dependent (`nonzero`,
boolean-mask indexing, a Python-level padding decision) and always runs
under ``torch.no_grad()``; the resulting :class:`.NeighborList` is then
meant to be *consumed* by fixed-shape tensor algebra (:mod:`.pairs`) that
never branches on its contents, so that it survives autograd, ``vmap`` and
``torch.compile(fullgraph=True)``.

Padded slots are routed to atom index ``nat`` -- one past the last real
atom -- rather than to a real atom index. The consumer appends one
phantom row to ``positions`` (a constant with no gradient path) before
indexing with ``idx_i``/``idx_j``, so a padded slot can never contaminate
a derivative. Indexing a real atom instead would make that atom's
gradient depend on how much padding happened to land on it, which is an
implementation detail of the list, not physics.

Example
-------
>>> import torch
>>> from tad_mctc.io.structure import Structure
>>> from tad_mctc.neighbor.list import build_neighborlist
>>>
>>> structure = Structure(
...     numbers=torch.tensor([8, 1, 1, 2]),
...     positions=torch.tensor([
...         [0.0, 0.0, 0.0],
...         [1.0, 0.0, 0.0],
...         [0.0, 1.0, 0.0],
...         [10.0, 10.0, 10.0],
...     ]),
... )
>>> nbl = build_neighborlist(structure, cutoff=2.0, tile=2)
>>> bool(nbl.mask.sum() > 0)
True
>>> bool((nbl.idx_i[~nbl.mask] == structure.numbers.shape[0]).all())
True
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..autograd.checks import is_functorch_tensor
from ..autograd.unwrap import outside_transforms
from ..batch import rank_in_groups, real_atoms
from ..io.structure import Structure
from ..tree import Node, child, context
from ..tree.utils import combine
from ..typing import DD, Tensor
from ._pair_filter import (
    _IDX_DTYPE,
    _SHIFT_DTYPE,
    SearchKernelName,
    StageHook,
    _check_index_range,
    _no_stage_hook,
    _Pairs,
)
from ._search import (
    _VMAP_BUILD_ERROR,
    _check_search_arguments,
    search_structure,
)

__all__ = [
    "NeighborList",
    "SearchKernelName",
    "StageHook",
    "build_neighborlist",
    "build_neighborlists",
    "estimate_neighborlist_memory",
    "split_by_system",
]


class NeighborList(Node):
    """
    Fixed-capacity, padded neighbour list.

    Holds integer index data only (plus detached snapshots of the build
    state), so it carries no gradient and can be built once and reused
    across many evaluations. It is a frozen :class:`~tad_mctc.tree.Node`:
    construct it with :meth:`create`, which derives the fields that follow
    from the others.

    Consumer rule: each entry stands for the pair in both directions,
    ``(idx_i, idx_j, +shift)`` and ``(idx_j, idx_i, -shift)``, and each
    pair is stored once. Which of its two atoms is ``idx_i`` is not
    specified. For a self-image entry (``idx_i == idx_j``, only possible
    in a periodic list), the two directions are the two distinct
    neighbours on either side of the atom, both held by the one stored
    entry -- see :func:`._search._ghost_pool`. A consumer must add its
    per-pair contribution to both ``idx_i`` and ``idx_j`` unconditionally,
    with no special case for ``idx_i == idx_j``, or a self-image
    neighbour silently contributes only half of what it should.

    Padding atoms (``numbers == 0``) have no pairs, in a single structure
    as in a batch. A list for a batched structure (``numbers`` of shape
    ``(batch, nat)``) indexes its padded atoms flattened: atom ``i`` of
    system ``b`` is ``b * nat + i``, and a consumer finds the system of a
    pair as ``idx_i // nat``.

    Attributes
    ----------
    idx_i : Tensor
        ``(capacity,)``, dtype :data:`._pair_filter._IDX_DTYPE`
        (``torch.int32``), first atom of each pair. Padding is routed to
        the index one past the last atom (``nat``, or the flattened batch's
        atom count). Stored as ``int32`` to halve the memory of the list. A
        consumer slices it and passes the slice through :func:`.gather_index`
        before any gather, ``index_select``, ``index_add`` or advanced
        indexing: the backward pass of PyTorch before 2.8 needs ``int64``
        indices there. ``.long()`` on the slice is always correct, but
        copies on every version. Never widen the whole list.
    idx_j : Tensor
        ``(capacity,)``, dtype :data:`._pair_filter._IDX_DTYPE`, second
        atom of each pair. Widened per slice like ``idx_i``.
    shift : Tensor
        ``(capacity, 3)``, dtype :data:`._pair_filter._SHIFT_DTYPE`
        (``torch.int16``), integer image shift. For a molecular list it is
        all zeros, stored as a zero-stride view of a single row (see
        :func:`_molecular_shift`), so it takes no memory per pair. Never
        reaches ``gather``/``index_add`` (it is read, not used as an
        index), so it is not widened like ``idx_i``/``idx_j`` and carries
        none of their ``int64`` constraint.
    mask : Tensor
        ``(capacity,)``, ``True`` for a real pair.
    periodic : bool
        Whether this list was built with a lattice. A plain Python
        ``bool``, fixed at construction, so a consumer can branch on it
        (as :meth:`check_compatible` does to decide whether a lattice is
        required) without reading any tensor's value. The lattice itself
        is stored only as the detached snapshot ``build_lattice``:
        consumers take it as a call-time argument (see
        :mod:`tad_mctc.ncoord.common`), so that differentiating with respect
        to it sees the argument, not a build-time snapshot with no gradient
        history.
    build_positions : Tensor
        Detached copy of the positions the list was built from, for
        :meth:`stale`.
    build_lattice : Tensor | None
        Detached copy of the lattice the list was built from, ``None`` for
        a molecular list.
    periodic_axes : Tensor | None
        Boolean mask of the axes the list was built periodic along, the
        structure's own ``periodic`` (``(3,)`` or per system
        ``(batch, 3)``), ``None`` for a molecular list. The pairs'
        ``shift`` already encodes these axes (including the fold into the
        central cell), so the list only describes a structure with exactly
        this mask.
    cutoff : float
        Real-space cutoff this list was built for.
    skin : float
        Extra radius searched beyond ``cutoff``, so that a small drift in
        ``positions`` does not immediately invalidate the list.
    numbers_shape : tuple[int, ...]
        Shape of the ``numbers`` of the structure the list was built
        from, ``(nat,)`` or ``(batch, nat)`` for a batch. A plain Python
        tuple, so :meth:`check_compatible` compares it under any
        transform.
    build_real_mask : Tensor
        Detached copy of which atoms were real (``numbers != 0``) at
        build time.
    overflow : bool
        ``True`` when an explicitly requested ``capacity`` was too small
        to hold every real pair. The list is then truncated silently
        *for physics*, but not for the caller: check this flag and
        rebuild with a larger capacity rather than trusting the energy.
    """

    idx_i: Tensor = child()
    idx_j: Tensor = child()
    shift: Tensor = child()
    mask: Tensor = child()
    # Copied, not referenced (see `create`): an MD step that updates the
    # caller's positions in place (`positions += velocity * dt`) would
    # otherwise move this snapshot along with them, and `stale()` would
    # never see any drift.
    build_positions: Tensor = child()
    build_real_mask: Tensor = child()
    build_lattice: Tensor | None = child(default=None)
    periodic_axes: Tensor | None = child(default=None)
    cutoff: float = context()
    skin: float = context()
    overflow: bool = context()
    periodic: bool = context()
    numbers_shape: tuple[int, ...] = context()

    @classmethod
    def create(
        cls,
        idx_i: Tensor,
        idx_j: Tensor,
        shift: Tensor,
        mask: Tensor,
        build_positions: Tensor,
        build_real_mask: Tensor,
        cutoff: float,
        skin: float,
        overflow: bool,
        lattice: Tensor | None = None,
        periodic_axes: Tensor | None = None,
    ) -> NeighborList:
        """
        Build a list from its pair data and the state it was built from.

        The fields ``periodic``, ``numbers_shape`` and the detached build
        snapshots are derived here, so the constructor of the class itself
        takes them as they are stored.

        Parameters
        ----------
        idx_i, idx_j : Tensor
            First and second atom of each pair, ``torch.int32`` (what a
            build produces) or ``torch.long`` (an existing list; checked
            against the ``int32`` range, then stored as ``int32``).
        shift : Tensor
            Integer image shift of each pair.
        mask : Tensor
            ``True`` for a real pair.
        build_positions : Tensor
            Positions the list was built from. Detached and copied.
        build_real_mask : Tensor
            Boolean mask of which atoms were real (``numbers != 0``) at
            build time. Detached and copied.
        cutoff : float
            Real-space cutoff the list was built for.
        skin : float
            Extra radius searched beyond ``cutoff``.
        overflow : bool
            Whether an explicit capacity was too small.
        lattice : Tensor | None, optional
            Lattice the list was built from; its presence makes the list
            periodic. Detached and copied.
        periodic_axes : Tensor | None, optional
            Axes the list was built periodic along. Detached and copied.

        Returns
        -------
        NeighborList
            The new list.
        """
        idx_i = _stored_indices(idx_i, "idx_i", build_positions)
        idx_j = _stored_indices(idx_j, "idx_j", build_positions)

        # Detached and copied, like `build_positions`: the lattice snapshot
        # exists only for `stale()`'s own cell-change check, never as a
        # gradient path, and must not follow an in-place change of the
        # caller's lattice. Consumers receive the lattice as a call-time
        # argument instead (`tad_mctc.ncoord.common`), which is what makes
        # `jacrev` with respect to it see a live argument rather than this
        # snapshot.
        return cls(
            idx_i=idx_i,
            idx_j=idx_j,
            shift=shift,
            mask=mask,
            build_positions=build_positions.detach().clone(),
            build_real_mask=build_real_mask.detach().clone(),
            build_lattice=None if lattice is None else lattice.detach().clone(),
            periodic_axes=(
                None
                if periodic_axes is None
                else periodic_axes.detach().clone()
            ),
            cutoff=cutoff,
            skin=skin,
            overflow=overflow,
            # Derived, not a separate argument: a periodic list is exactly
            # one built with a lattice, and the two must never disagree.
            periodic=lattice is not None,
            numbers_shape=tuple(build_positions.shape[:-1]),
        )

    def _validate(self) -> None:
        if self.periodic != (self.build_lattice is not None):
            raise ValueError(
                f"`periodic` is {self.periodic}, but `build_lattice` is "
                f"{'set' if self.build_lattice is not None else 'None'}; a "
                "list is periodic exactly if it was built with a lattice."
            )

        if self.numbers_shape != tuple(self.build_positions.shape[:-1]):
            raise ValueError(
                f"`numbers_shape` {self.numbers_shape} does not match "
                "`build_positions`, whose atoms have shape "
                f"{tuple(self.build_positions.shape[:-1])}."
            )

        if self.build_real_mask.dtype != torch.bool:
            raise ValueError("`build_real_mask` must have dtype `bool`.")

        if tuple(self.build_real_mask.shape) != self.numbers_shape:
            raise ValueError(
                "`build_real_mask` shape does not match the atoms the "
                "list was built for."
            )

        for name in ("idx_i", "idx_j"):
            dtype = getattr(self, name).dtype
            if dtype != _IDX_DTYPE:
                raise ValueError(
                    f"`{name}` must be a `{_IDX_DTYPE}` tensor, but dtype is "
                    f"'{dtype}'."
                )

        if self.mask.dtype != torch.bool:
            raise ValueError(
                f"`mask` must be a `torch.bool` tensor, but dtype is "
                f"'{self.mask.dtype}'."
            )

    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        # Moving a zero-stride view copies it into a full tensor, so a
        # molecular list's shift is created anew on the target device.
        if name == "shift" and not self.periodic and device is not None:
            target = torch.device(device)
            # "cuda" (no index) is the same device as "cuda:0"
            same = target.type == value.device.type and (
                target.index is None or target.index == value.device.index
            )
            if not same:
                # zero-stride for any leading (batch) dimensions
                zero = torch.zeros(3, dtype=value.dtype, device=target)
                return zero.expand(value.shape)

        return super()._convert_child(name, value, device, dtype)

    def check_compatible(self, structure: Structure, cutoff: float) -> None:
        """
        Raise unless this list is compatible with ``structure`` and
        ``cutoff``, i.e. summing over it cannot silently drop or add a
        pair.

        The periodic axes must match ``structure.periodic`` exactly, not
        just cover it: each pair's ``shift`` already contains the fold
        into the central cell along every axis the list was built
        periodic along, so extra axes add images that do not exist.

        The axis comparison reads the values of ``structure.periodic``,
        so it is skipped under ``torch.compile``, ``vmap`` and ``jacrev``.
        The real-atom mask comparison is skipped under the same transforms.
        Call this once eagerly before transforming an evaluation. Every
        other check reads plain Python values and always runs.

        Parameters
        ----------
        structure : Structure
            The system the list is about to be used with.
        cutoff : float
            Real-space cutoff of the consumer, e.g. a model's ``cutoff``.

        Raises
        ------
        ValueError
            ``structure.numbers`` has a different shape than at build
            time or a different real-atom mask; the list is periodic while
            ``structure`` has no lattice,
            or the reverse; ``self.cutoff`` is smaller than ``cutoff``;
            ``self.overflow`` is ``True``; or the list's periodic axes
            differ from ``structure.periodic``.
        """
        if tuple(structure.numbers.shape) != self.numbers_shape:
            raise ValueError(
                f"`nbl` was built for atoms of shape {self.numbers_shape}, "
                "but `structure.numbers` has shape "
                f"{tuple(structure.numbers.shape)}; its indices would point "
                "at the wrong atoms. Rebuild it from this `Structure`."
            )

        real_mask = real_atoms(structure.numbers)
        if not is_functorch_tensor(real_mask):
            build_real_mask = self.build_real_mask.to(real_mask.device)
            if (real_mask != build_real_mask).any():
                raise ValueError(
                    "`structure.numbers` has a different real-atom mask "
                    "than this neighbour list; rebuild it after changing "
                    "padding."
                )

        if self.periodic and structure.lattice is None:
            raise ValueError(
                "`nbl` was built with a lattice, but `structure.lattice` is "
                "`None`; use the `Structure` the list was built from."
            )
        if not self.periodic and structure.lattice is not None:
            raise ValueError(
                "`structure.lattice` is set, but `nbl` is a molecular list "
                "(built without a lattice); rebuild it from this "
                "`Structure`."
            )

        if self.cutoff < cutoff:
            raise ValueError(
                f"`nbl.cutoff` ({self.cutoff}) is smaller than the "
                f"consumer's cutoff ({cutoff}); such a list is missing "
                "pairs. Rebuild it with at least this cutoff."
            )

        if self.overflow:
            raise ValueError(
                "`nbl.overflow` is `True`: the explicit `capacity` it was "
                "built with was too small to hold every real pair, so its "
                "list is silently truncated. Rebuild it with a "
                "larger `capacity`, or omit `capacity` to let it auto-size."
            )

        if not self.periodic:
            return

        # `Structure` fills in a mask whenever it has a lattice, and a
        # periodic list always records its axes.
        periodic = structure.periodic
        assert periodic is not None and self.periodic_axes is not None
        if is_functorch_tensor(periodic):
            return

        list_axes = self.periodic_axes.to(periodic.device)
        if (periodic != list_axes).any():
            raise ValueError(
                f"`nbl.periodic_axes` ({list_axes.tolist()}) differ from "
                f"the structure's periodic axes ({periodic.tolist()}); the "
                "list would silently add or drop periodic images. Rebuild "
                "it from this `Structure`."
            )

    @torch.no_grad()
    def stale(self, structure: Structure) -> Tensor:
        """
        Whether this list should be rebuilt: any atom has drifted more
        than ``skin / 2`` since it was built, or, for a periodic list,
        the cell or its periodic axes have changed at all.

        With ``skin == 0.0``, this always returns ``True``: there is no
        buffer to spend, so every evaluation should rebuild.

        Parameters
        ----------
        structure : Structure
            The current state of the system the list was built from, with
            the same atoms. Its ``positions`` are compared with those at
            build time, and for a periodic list its ``lattice`` too (a
            changed cell moves every pair distance, even where atoms have
            not moved in fractional coordinates).

        Returns
        -------
        Tensor
            Scalar boolean, one for the whole batch of a batched list.

        Raises
        ------
        ValueError
            The list is periodic and ``structure.lattice`` is ``None``.
        """
        positions = structure.positions
        if self.skin == 0.0:
            return torch.tensor(True, device=positions.device)

        real_mask = real_atoms(structure.numbers)
        if tuple(real_mask.shape) != self.numbers_shape:
            return torch.tensor(True, device=positions.device)

        real_mask_changed = torch.tensor(False, device=positions.device)
        if not is_functorch_tensor(real_mask):
            build_real_mask = self.build_real_mask.to(real_mask.device)
            real_mask_changed = (real_mask != build_real_mask).any()

        displacement = positions - self.build_positions
        lattice_changed = torch.tensor(False, device=positions.device)

        if self.periodic:
            lattice = structure.lattice
            if lattice is None:
                raise ValueError(
                    "`structure.lattice` is `None`, but this neighbour list "
                    "is periodic; pass the current state of the `Structure` "
                    "it was built from."
                )

            periodic = structure.periodic
            assert (
                periodic is not None
                and self.periodic_axes is not None
                and self.build_lattice is not None
            ), "a periodic list always records its axes and lattice"

            # `displacement` is deliberately *not* wrapped to its minimum
            # image: `shift` counts cells relative to the caller's own
            # positions, so an atom re-wrapped into the cell (moved by a
            # whole lattice vector) leaves every stored shift of its pairs
            # off by that vector. The skin guarantee holds for the raw
            # displacement a consumer actually sees, so re-wrapping costs
            # one rebuild; a trajectory that never re-wraps its atoms
            # keeps the full benefit of the skin.
            # Conservative: any change to the periodic-axis mask or to an
            # active cell vector counts as stale, since activating/changing
            # periodicity or straining a cell alters the image topology and
            # pair distances. Inactive rows are masked so placeholder or
            # non-finite entries are ignored while periodicity is unchanged.
            list_axes = self.periodic_axes.to(lattice.device)
            periodic_changed = torch.any(periodic != list_axes)
            active = list_axes.unsqueeze(-1)
            lattice_changed = periodic_changed | torch.any(
                torch.where(active, lattice != self.build_lattice, False)
            )

        drift = displacement.norm(dim=-1).max()
        return (drift > self.skin / 2) | lattice_changed | real_mask_changed

    def real_entries(self) -> tuple[Tensor, Tensor, Tensor]:
        """
        The real (unpadded) entries of the list.

        Data-dependent in size, so for construction-side code only, not
        for a ``vmap``-ed or compiled consumer.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            ``idx_i`` and ``idx_j``, both ``(n_real,)`` and in the stored
            ``int32`` dtype (:data:`._pair_filter._IDX_DTYPE`; pass them
            through :func:`.gather_index` before indexing with them, see
            :class:`NeighborList`), and ``shift``,
            ``(n_real, 3)``. A molecular list's shift is again a zero-stride
            view of one zero row.
        """
        # One `nonzero` shared by every gather, instead of one per masked
        # index.
        real = self.mask.nonzero().squeeze(-1)
        idx_i = self.idx_i.index_select(0, real)
        idx_j = self.idx_j.index_select(0, real)
        if self.periodic:
            shift = self.shift.index_select(0, real)
        else:
            shift = _molecular_shift(real.shape[0], self.device)

        return idx_i, idx_j, shift


def _stored_indices(idx: Tensor, name: str, build_positions: Tensor) -> Tensor:
    """
    ``idx`` in the stored dtype. A freshly built list is ``int32`` already.
    An ``int64`` list (an existing one being loaded or validated) is
    checked against the ``int32`` range, by its actual values and by the
    phantom index of its atom count, before it is cast.
    """
    if idx.dtype == _IDX_DTYPE:
        return idx
    if idx.dtype != torch.long:
        raise ValueError(
            f"`{name}` must be a `{_IDX_DTYPE}` or `torch.long` tensor, but "
            f"dtype is '{idx.dtype}'."
        )

    n_flat = math.prod(build_positions.shape[:-1])
    largest = max(n_flat, int(idx.max()) if idx.numel() > 0 else 0)
    _check_index_range(largest)
    return idx.to(_IDX_DTYPE)


# Bytes per capacity slot: `idx_i` + `idx_j` (`_IDX_DTYPE`, 4 B each) and
# `mask` (torch.bool, 1 B), plus `shift` (`_SHIFT_DTYPE`, 3 x 2 B) for a
# periodic list only -- a molecular list's all-zero shift is a zero-stride
# view (see `_molecular_shift`). Exact and independent of
# `positions.dtype`, since none of these is a floating dtype. Kept in sync
# with `_IDX_DTYPE`/`_SHIFT_DTYPE` by hand, so that they stay plain,
# checkable constants.
_MOLECULAR_BYTES_PER_SLOT = 9
_PERIODIC_BYTES_PER_SLOT = 15


def _molecular_shift(capacity: int, device: torch.device) -> Tensor:
    """
    The all-zero ``(capacity, 3)`` shift of a molecular list, as a
    zero-stride view of one row: it reads like a full tensor but stores
    one row, instead of one per pair.
    """
    zero_row = torch.zeros(1, 3, dtype=_SHIFT_DTYPE, device=device)
    return zero_row.expand(capacity, 3)


def estimate_neighborlist_memory(capacity: int, *, periodic: bool) -> int:
    """
    Exact size, in bytes, of a padded neighbor list's own tensors.

    ``capacity`` is the padded list size -- the number of
    ``idx_i``/``idx_j``/``shift``/``mask`` slots (e.g. an already-built
    list's ``nbl.idx_i.shape[0]``, or a size chosen up front via
    ``build_neighborlist(..., capacity=...)``), not the number of real
    pairs (``nbl.mask.sum()``): padded slots are allocated too.

    Covers only ``NeighborList``'s own ``capacity``-length tensors, not
    the memory ``build_neighborlist`` transiently uses while constructing
    them, nor whatever a consumer (e.g. ``cn_eeq``) allocates on top of
    the list afterwards -- both depend on the consumer and on
    implementation details that can change independently of this exact
    arithmetic. It also excludes the build-time position snapshot
    (``NeighborList``'s ``build_positions``), which scales with
    ``nat``, not ``capacity``.

    This function does not predict ``capacity`` from ``positions`` and
    ``cutoff``. Pairs-per-atom depends on conformer shape, not just atom
    count and cutoff: a near-linear chain thinner than the cutoff sees a
    long cylinder of neighbours along its whole length, an order of
    magnitude more pairs per atom than a globular structure at the same
    cutoff would. Measure or bound ``capacity`` first (build once at a
    representative size, or use a prior run's ``idx_i.shape[0]``) rather
    than guessing it here.

    Parameters
    ----------
    capacity : int
        Padded list capacity, i.e. ``idx_i.shape[0]``.
    periodic : bool
        Whether the list is periodic (``nbl.periodic``). Only a periodic
        list stores a shift per pair.

    Returns
    -------
    int
        Exact combined size of ``idx_i``, ``idx_j``, ``shift`` and
        ``mask`` at this capacity, in bytes, apart from the constant
        six bytes of a molecular list's single zero shift row.

    Raises
    ------
    ValueError
        If ``capacity`` is negative.

    Example
    -------
    >>> from tad_mctc.neighbor.list import estimate_neighborlist_memory
    >>> estimate_neighborlist_memory(11_735_040, periodic=False)
    105615360
    >>> estimate_neighborlist_memory(11_735_040, periodic=True)
    176025600
    """
    if capacity < 0:
        raise ValueError(f"`capacity` must be >= 0, got {capacity}")

    if periodic:
        return capacity * _PERIODIC_BYTES_PER_SLOT
    return capacity * _MOLECULAR_BYTES_PER_SLOT


def _neighbor_list(
    pairs: _Pairs,
    cutoff: float,
    skin: float,
    build_positions: Tensor,
    build_real_mask: Tensor,
    dd: DD,
    shift_raw: Tensor | None = None,
    lattice: Tensor | None = None,
    periodic_axes: Tensor | None = None,
) -> NeighborList:
    """
    A :class:`NeighborList` from pairs already padded to their capacity.

    ``shift_raw`` (defaulting to ``pairs.shift``) is the periodic image
    shift per found pair, shape ``(n_found, 3)``, or already padded with
    zero shifts to ``(capacity, 3)``; ``None`` (the molecular case) gives
    all-zero shifts. ``lattice``, when given, is stored only as a detached
    build-time snapshot for :meth:`NeighborList.stale`; consumers receive
    it as a call-time argument instead (``tad_mctc.ncoord.common``).
    """
    if shift_raw is None:
        shift_raw = pairs.shift

    # A build produces `_IDX_DTYPE` throughout. Not cast here on purpose:
    # that would hide a stage that built `int64` and keep its peak memory.
    assert pairs.idx_i.dtype == _IDX_DTYPE == pairs.idx_j.dtype, (
        f"a build must produce {_IDX_DTYPE} indices, got "
        f"{pairs.idx_i.dtype} and {pairs.idx_j.dtype}"
    )
    capacity = pairs.idx_i.shape[0]
    npair = min(pairs.n_found, capacity)

    # A dropped pair is a wrong energy, not a slow one: flag it rather than
    # silently discarding the ones that do not fit. The caller must check
    # `overflow` and rebuild with more capacity before trusting anything
    # computed from this list.
    overflow = pairs.n_found > capacity

    if shift_raw is not None and shift_raw.dtype != _SHIFT_DTYPE and npair > 0:
        # A value outside `_SHIFT_DTYPE`'s range would be truncated
        # silently by the assignment into `shift` below, turning a wrong
        # image into a wrong distance with no error -- see `_SHIFT_DTYPE`
        # for what the shift counts.
        shift_min, shift_max = (
            torch.iinfo(_SHIFT_DTYPE).min,
            torch.iinfo(_SHIFT_DTYPE).max,
        )
        # Only the kept pairs are stored, so a discarded pair must not
        # raise here and hide `overflow`. Both bounds are compared, since
        # the range is asymmetric: `shift_min` fits, `-shift_min` does not.
        # One `tolist` reads both, a single device sync.
        lowest, highest = torch.aminmax(shift_raw[:npair])
        lowest, highest = torch.stack((lowest, highest)).tolist()
        if lowest < shift_min or highest > shift_max:
            bad = lowest if lowest < shift_min else highest
            raise ValueError(
                f"Periodic image shift {bad} lies outside what "
                f"`NeighborList.shift` ({_SHIFT_DTYPE}, range "
                f"[{shift_min}, {shift_max}]) can hold. The shift counts "
                "the cells between the two atoms of a pair as written in "
                "`positions`, plus the image rings `cutoff` reaches: "
                "either atoms are written that many cells apart (wrap "
                "`positions` into the cell first) or `cutoff` is very "
                "large relative to the cell (check `lattice`)."
            )

    mask = torch.empty(capacity, dtype=torch.bool, device=dd["device"])
    mask[:npair] = True
    mask[npair:] = False

    if shift_raw is None:
        shift = _molecular_shift(capacity, pairs.idx_i.device)
    elif shift_raw.shape[0] == capacity and shift_raw.dtype == _SHIFT_DTYPE:
        # Already padded with zero shifts (or exactly full), in its final
        # dtype.
        shift = shift_raw
    else:
        shift = torch.zeros(
            capacity, 3, dtype=_SHIFT_DTYPE, device=pairs.idx_i.device
        )
        shift[:npair] = shift_raw[:npair]

    return NeighborList.create(
        idx_i=pairs.idx_i,
        idx_j=pairs.idx_j,
        shift=shift,
        mask=mask,
        build_positions=build_positions,
        build_real_mask=build_real_mask,
        cutoff=cutoff,
        skin=skin,
        overflow=overflow,
        lattice=lattice,
        periodic_axes=periodic_axes,
    )


@torch.compiler.disable
@torch.no_grad()
def build_neighborlists(
    structure: Structure,
    cutoffs: tuple[float, ...],
    *,
    tile: int = 32,
    skin: float = 0.0,
    capacity: int | None = None,
    min_capacity: tuple[int, ...] = (),
    distance_kernel: SearchKernelName | None = None,
    stage: StageHook = _no_stage_hook,
) -> tuple[NeighborList, ...]:
    """
    Build one :class:`.NeighborList` per cutoff in ``cutoffs``, sharing a
    single :class:`.Tiles` build and a single tile-pair search at the
    largest cutoff.

    This is data-dependent (`argsort`, `nonzero`, boolean-mask indexing,
    a Python-level padding decision) and runs under ``torch.no_grad()``:
    it belongs to list *construction*, never to the differentiated
    consumption path.

    D3 needs the coordination number at one cutoff and the two-body sum
    at a larger one; the pair count goes as cutoff cubed, so the smaller
    list holds only a fraction of the larger one's pairs. Carrying both
    cutoffs inside one list would size the smaller one at the larger
    cutoff and throw that saving away, so each returned list is
    compacted, and its capacity bucketed, to its own cutoff, even though
    the tile traversal that finds the candidates is shared.

    When ``structure`` has a lattice, the search pairs every atom of the
    cell with a ghost pool of its periodic images (:func:`._search._ghost_pool`)
    instead of searching ``positions`` directly, and each resulting pair
    carries the integer lattice ``shift`` that reaches it. Positions need
    not lie inside the cell: they are folded into it first
    (:func:`.wrap_to_central_cell`, as s-dftd3 does on every structure
    entering its API) and the fold is carried back out through each
    pair's ``shift``, so an unwrapped trajectory gives the same list as
    its wrapped equivalent. The list is built periodic along exactly
    ``structure.periodic``.

    A batched ``structure`` (``numbers`` of shape ``(batch, nat)``) gives
    one list over its padded atoms, flattened: atom ``i`` of system ``b``
    is index ``b * nat + i`` (see :class:`.NeighborList`). A batch of
    molecules is searched at once, and so is a batch of cells, each with
    its own lattice and ``periodic`` mask.

    Parameters
    ----------
    structure : Structure
        One system, ``numbers`` of shape ``(nat,)``, or a batch,
        ``(batch, nat)``, with ``0`` marking padding atoms in either. Its
        ``positions``, ``lattice`` and ``periodic`` are read.
    cutoffs : tuple[float, ...]
        Real-space cutoffs, one :class:`.NeighborList` returned per
        entry, in the same order.
    tile : int, optional
        Maximum atoms per tile, passed to :class:`.Tiles`.
    skin : float, optional
        Extra radius searched beyond each cutoff.
    capacity : int | None, optional
        Fixed capacity for every returned list. ``None`` (default) rounds
        each list's own pair count up to a multiple of 4096 instead.
    min_capacity : tuple[int, ...], optional
        The least capacity of each list, one per entry of ``cutoffs``, where
        ``capacity`` is not fixed: its pair count is rounded up as without,
        but to at least this, e.g. the capacities of the lists of the step
        before in a molecular dynamics, so that the shapes stay while the
        counts go down (and a compiled step is not traced again). Empty
        (default) for none.
    distance_kernel : SearchKernelName | None, optional
        Force the exact-distance filter to use one named kernel instead
        of the automatic, device/dtype/tile-based choice: one of the
        pure-Python path (``"triton"``, ``"baddbmm"`` or ``"broadcast"``,
        see :func:`._distance_kernels.select_kernel`), e.g. to compare
        kernels in a benchmark, or the native CPU extension
        (``"native"``), which is then compiled on first use if need be,
        without ``TAD_MCTC_NATIVE`` (see :mod:`._native`). ``None``
        (default) is the automatic choice: the native extension if it is
        requested by the environment or a pre-built module, else the
        pure-Python path. Raises ``ValueError`` if the named kernel is
        not applicable on this device/dtype, or the native extension is
        disabled or does not load, rather than silently using a different
        one.
    stage : StageHook, optional
        Context manager factory entered around each step of the build,
        labelled ``"tiles"``, ``"tile pairs"``, ``"pair filter"`` and so
        on, so that a profiling tool (the ``tad_mctc --timing`` command
        line) can time the steps of the one real build instead of
        re-assembling it. The default does nothing.

    Returns
    -------
    tuple[NeighborList, ...]
        One list per entry of ``cutoffs``, in the same order.

    Raises
    ------
    ValueError
        ``structure`` has more than one batch dimension; a cutoff or
        ``skin`` is negative; ``tile < 1``; a batched ``structure`` is
        searched with ``max(cutoffs) + skin == 0``; or ``min_capacity`` is
        not one per cutoff.
    RuntimeError
        ``structure`` is batched by ``torch.func.vmap``. Inside ``jacrev``,
        ``jacfwd``, ``hessian``, ``jvp`` and ``grad`` the build works: it
        reads the values of the tensors, and the list holds only integer
        and boolean data, so it is a constant to the transform. (``jacfwd``
        batches only the tangents, not the primal positions the build
        reads.) The build is a graph break under ``torch.compile``, and
        PyTorch returns an all-zero gradient for ``torch.compile(jacrev(f))``
        when ``f`` has any graph break; use ``grad``, or build outside.
    """
    _check_search_arguments(cutoffs, skin, tile)
    if min_capacity and len(min_capacity) != len(cutoffs):
        raise ValueError(
            f"{len(min_capacity)} least capacities given for "
            f"{len(cutoffs)} cutoffs."
        )
    if structure.numbers.ndim > 2:
        raise ValueError(
            "A structure has at most one batch dimension, got `numbers` of "
            f"shape {tuple(structure.numbers.shape)}."
        )
    # The largest stored index is the phantom of the padded slots, the
    # flattened (batched) atom count, so one check covers every offset and
    # lookup table of the build.
    _check_index_range(math.prod(structure.numbers.shape))

    thresholds = tuple(cutoff + skin for cutoff in cutoffs)
    with outside_transforms(structure, vmap_error=_VMAP_BUILD_ERROR) as plain:
        per_threshold_pairs, is_real = search_structure(
            plain,
            thresholds,
            tile=tile,
            capacity=capacity,
            min_capacity=min_capacity or (0,) * len(cutoffs),
            distance_kernel=distance_kernel,
            stage=stage,
        )
        dd: DD = {
            "device": plain.positions.device,
            "dtype": plain.positions.dtype,
        }
        with stage("finalize"):
            return tuple(
                _neighbor_list(
                    pairs,
                    cutoff,
                    skin,
                    plain.positions,
                    is_real,
                    dd,
                    lattice=plain.lattice,
                    periodic_axes=plain.periodic,
                )
                for cutoff, pairs in zip(cutoffs, per_threshold_pairs)
            )


def build_neighborlist(
    structure: Structure,
    cutoff: float,
    *,
    tile: int = 32,
    skin: float = 0.0,
    capacity: int | None = None,
    min_capacity: int = 0,
    distance_kernel: SearchKernelName | None = None,
    stage: StageHook = _no_stage_hook,
) -> NeighborList:
    """
    Build a :class:`.NeighborList` for a single cutoff.

    One-cutoff form of :func:`build_neighborlists`; see there for the
    parameters and for why list construction runs under
    ``torch.no_grad()``.

    Parameters
    ----------
    structure : Structure
        One system or a batch, see :func:`build_neighborlists`. Its
        ``positions``, ``lattice`` and ``periodic`` are read.
    cutoff : float
        Real-space cutoff.
    tile : int, optional
        Maximum atoms per tile, passed to :class:`.Tiles`.
    skin : float, optional
        Extra radius searched beyond ``cutoff``.
    capacity : int | None, optional
        Fixed capacity. ``None`` (default) rounds the pair count up to a
        multiple of 4096 instead.
    min_capacity : int, optional
        The least capacity where it is not fixed, see
        :func:`build_neighborlists`. Defaults to zero.
    distance_kernel : SearchKernelName | None, optional
        Force the exact-distance filter to use one named kernel, including
        the native extension (``"native"``), instead of the automatic
        choice; see :func:`build_neighborlists`.

    Returns
    -------
    NeighborList
        The padded neighbour list.
    """
    (neighbor_list,) = build_neighborlists(
        structure,
        (cutoff,),
        tile=tile,
        skin=skin,
        capacity=capacity,
        min_capacity=(min_capacity,),
        distance_kernel=distance_kernel,
        stage=stage,
    )
    return neighbor_list


def _bucket_capacity(n: int) -> int:
    """`n` rounded up to a sixteenth of its power of two, so that a count
    that varies by a few percent between rebuilds keeps its capacity."""
    step = max(1, 1 << max(0, n.bit_length() - 5))
    return -(-n // step) * step


@torch.no_grad()
def split_by_system(
    nbl: NeighborList, *, capacity: int | None = None, min_capacity: int = 0
) -> NeighborList:
    """
    The pairs of each system of the list of a batch, as the list of that
    system on its own, padded to one capacity and stacked along a leading
    dimension: for ``vmap`` over the systems, with the list as one of the
    batched arguments.

    The list of a batch numbers atom ``i`` of system ``b`` as
    ``b * nat + i`` (see :class:`NeighborList`). Here each system's pairs
    are numbered from zero, padding is routed to the index ``nat`` and
    masked, and the lattice and periodic axes of the batch, shared or per
    system, are given to each system, so that each entry along the leading
    dimension holds the pairs :func:`build_neighborlist` finds for the
    system alone (in another order, and at another capacity). No search: the
    pairs of the one search of the batch are split.

    Parameters
    ----------
    nbl : NeighborList
        The list of a batch, ``numbers`` of shape ``(batch, nat)``.
    capacity : int | None, optional
        Fixed capacity of every system. ``None`` (default) rounds the pair
        count of the system with the most pairs up to a sixteenth of its
        power of two, so that it keeps its value while the counts vary by a
        few percent (e.g. over a molecular dynamics). A smaller capacity
        than a system's pair count truncates that system's pairs and sets
        :attr:`NeighborList.overflow`.
    min_capacity : int, optional
        The least capacity where it is not fixed, e.g. that of the lists of
        the step before in a molecular dynamics, so that the shapes stay
        while the counts go down. Defaults to zero.

    Returns
    -------
    NeighborList
        The lists of the systems, every tensor with a leading dimension of
        ``batch``. Only inside ``vmap`` over that dimension (or for each
        system, indexed, see :func:`torch.utils._pytree.tree_map`) is it
        a list: its metadata are those of one system, so outside, methods
        that read the shapes of its tensors (e.g.
        :meth:`NeighborList.real_entries`) do not apply. Only
        :meth:`~tad_mctc.neighbor.triangles.Triangles.build` takes the stack
        as a whole.

    Raises
    ------
    ValueError
        If `nbl` is not the list of a batch, or `capacity` is negative.
    """
    if len(nbl.numbers_shape) != 2 or nbl.numbers_shape[0] == 0:
        raise ValueError(
            "`split_by_system` needs the list of a batch, `numbers` of shape "
            f"(batch, nat), not {nbl.numbers_shape}."
        )
    if capacity is not None and capacity < 0:
        raise ValueError(f"'capacity' must not be negative, not {capacity}.")
    n_system, nat = nbl.numbers_shape
    device = nbl.idx_i.device

    # The real pairs, grouped by system (stable: in the order of the list),
    # and the slot of each in its system's list; beyond `capacity`, dropped.
    real = nbl.mask.nonzero().squeeze(-1)
    system = torch.div(
        nbl.idx_i.index_select(0, real), nat, rounding_mode="floor"
    ).long()
    order = torch.argsort(system, stable=True)
    system, source = system[order], real[order]
    count = torch.bincount(system, minlength=n_system)
    slot = rank_in_groups(system, count)
    most = int(count.max().item())
    if capacity is None:
        capacity = max(_bucket_capacity(most), min_capacity)
    elif capacity < most:
        keep = slot < capacity
        system, slot, source = system[keep], slot[keep], source[keep]

    def scattered(values: Tensor, fill: int) -> Tensor:
        out = values.new_full((n_system, capacity, *values.shape[1:]), fill)
        out[system, slot] = values
        return out

    offset = (system * nat).to(_IDX_DTYPE)
    idx_i = scattered(nbl.idx_i.index_select(0, source) - offset, nat)
    idx_j = scattered(nbl.idx_j.index_select(0, source) - offset, nat)
    slots = torch.arange(capacity, device=device)
    mask = slots < count.unsqueeze(-1)  # `slots` stop at `capacity`

    lattice = periodic_axes = None
    if nbl.periodic:
        assert nbl.build_lattice is not None
        shift = scattered(nbl.shift.index_select(0, source), 0)
        lattice = nbl.build_lattice.expand(n_system, 3, 3).clone()
        if nbl.periodic_axes is not None:
            periodic_axes = nbl.periodic_axes.expand(n_system, 3).clone()
    else:
        zero = torch.zeros(3, dtype=_SHIFT_DTYPE, device=device)
        shift = zero.expand(n_system, capacity, 3)

    # The list of system 0 gives the layout, whose leaves are then replaced
    # by those of all systems: constructing the stack itself would check
    # it against the shapes of the list of one system.
    template = NeighborList.create(
        idx_i[0],
        idx_j[0],
        shift[0],
        mask[0],
        nbl.build_positions[0],
        nbl.build_real_mask[0],
        cutoff=nbl.cutoff,
        skin=nbl.skin,
        overflow=nbl.overflow or most > capacity,
        lattice=None if lattice is None else lattice[0],
        periodic_axes=None if periodic_axes is None else periodic_axes[0],
    )
    stacked = {
        "idx_i": idx_i,
        "idx_j": idx_j,
        "shift": shift,
        "mask": mask,
        "build_positions": nbl.build_positions,
        "build_real_mask": nbl.build_real_mask,
        "build_lattice": lattice,
        "periodic_axes": periodic_axes,
    }
    return combine(
        {f".{k}": v for k, v in stacked.items() if v is not None}, template
    )

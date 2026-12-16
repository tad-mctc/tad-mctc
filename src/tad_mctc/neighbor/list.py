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

The search never tests every atom pair. It runs in three steps:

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

The module has two halves. *Construction*, including the tile search
(:mod:`._tiles`), is data-dependent (`nonzero`, boolean-mask
indexing, a Python-level padding decision) and always runs under
``torch.no_grad()``; the resulting :class:`.NeighborList` is then meant to
be *consumed* by fixed-shape tensor algebra that never branches on its
contents, so that it survives autograd, ``vmap`` and
``torch.compile(fullgraph=True)``. See ``ncoord/common.py`` for the
consumer side of that split.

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

import contextlib
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

import torch

from ..autograd.checks import is_functorch_tensor, is_vmapped
from ..autograd.unwrap import unwrap_primal, without_transforms
from ..batch import rank_in_groups, real_atoms
from ..tree import Node, child, context
from ..tree.utils import combine
from ..typing import DD, Tensor
from . import _distance_kernels, _native
from ._distance_kernels import squared_threshold
from ._tiles import Tiles, tile_pairs
from .images import (
    _MAX_SHIFTS,
    _ActiveCell,
    _check_cutoff,
    _check_shift_count,
    _validate_active_cell,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..io.structure import Structure

__all__ = [
    "NeighborList",
    "SearchKernelName",
    "StageHook",
    "build_neighborlist",
    "build_neighborlists",
    "estimate_neighborlist_memory",
    "split_by_system",
]


SearchKernelName = Literal["native", "triton", "baddbmm", "broadcast"]
"""
The kernels a neighbour-list build can be told to use with its
``distance_kernel`` argument: the native CPU extension (see
:mod:`._native`) or one of the distance kernels of the pure-Python path
(:data:`._distance_kernels.DistanceKernelName`).
"""


# Pair counts are rounded up to a multiple of this many slots, so that a
# trajectory whose pair count wobbles from step to step reuses one
# compiled graph instead of recompiling on every rebuild.
_CAPACITY_BUCKET = 4096

# A batch of cells is searched in chunks of systems whose estimated pair
# count stays below this, so the peak memory of the search does not grow
# with the number of cells. It is a memory budget, not a speed setting, and
# never changes the result. The search holds integer index data only, so
# its peak per pair of the finished list is the same on every device and
# float dtype: 83 bytes on CPU and CUDA, float32 and float64, for batches
# of 864-atom cells at 15-40 Bohr. Only on CUDA at 10 Bohr, where fixed
# costs weigh more, does it rise to about 150 bytes. This budget thus keeps
# a chunk's peak near 170-300 MB. Smaller chunks only cost the per-search
# overhead of a few milliseconds.
_PAIRS_PER_CELL_SEARCH = 2_000_000


class StageHook(Protocol):
    """Context manager factory entered around one labelled step of a
    neighbour-list build (see :func:`build_neighborlists`)."""

    def __call__(
        self, label: str
    ) -> contextlib.AbstractContextManager[object]: ...


def _no_stage_hook(label: str) -> contextlib.AbstractContextManager[None]:
    """The default stage hook: runs each step as it is."""
    return contextlib.nullcontext()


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
    entry -- see :func:`._ghost_pool`. A consumer must add its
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
        ``(capacity,)``, dtype :data:`_IDX_DTYPE` (``torch.int32``), first
        atom of each pair. Padding is routed to the index one past the
        last atom (``nat``, or the flattened batch's atom count). Stored as
        ``int32`` to halve the memory of the list. A consumer slices it
        and passes the slice through :func:`.gather_index` before any
        gather, ``index_select``, ``index_add`` or advanced indexing: the
        backward pass of PyTorch before 2.8 needs ``int64`` indices there
        (see :data:`_IDX_DTYPE`). ``.long()`` on the slice is always
        correct, but copies on every version. Never widen the whole list.
    idx_j : Tensor
        ``(capacity,)``, dtype :data:`_IDX_DTYPE`, second atom of each
        pair. Widened per slice like ``idx_i``.
    shift : Tensor
        ``(capacity, 3)``, dtype :data:`_SHIFT_DTYPE` (``torch.int16``),
        integer image shift. For a molecular list it is all zeros, stored
        as a zero-stride view of a single row (see
        :func:`_molecular_shift`), so it takes no memory per pair. Never
        reaches ``gather``/``index_add`` (it is read, not used as an
        index), so it is not widened like ``idx_i``/``idx_j``
        and carries none of their ``int64`` constraint -- see
        :data:`_SHIFT_DTYPE` for its range.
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
        ``(batch, 3)``), ``None`` for a molecular list. The pairs' ``shift`` already
        encodes these axes (including the fold into the central cell), so
        the list only describes a structure with exactly this mask.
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
            ``int32`` dtype (:data:`_IDX_DTYPE`; pass them through
            :func:`.gather_index` before indexing with them, see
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


# Dtype in which `idx_i`/`idx_j` are *stored*: `int32`, 4 B per index
# instead of 8, which takes a list from 17 to 9 bytes per capacity slot. An
# atom index (the phantom `nat` included) stays far below 2**31 for any
# system that fits in memory, while the number of pairs, which does not, is
# only ever a tensor length, a slice bound or a native `int64_t`, never one
# of these indices.
#
# A consumer slices a chunk and passes it through `gather_index` (see
# `tad_mctc.ncoord.common.sum_over_neighborlist`) before any index use.
# From PyTorch 2.8 that is the slice itself, a view, so autograd keeps it
# for the backward pass at no cost. Before 2.8 (`setup.cfg` allows
# `torch>=2.4`), the backward pass threads the indices through `gather`
# (via `index_add`'s and `index_select`'s backward), which rejects a
# narrower index (`RuntimeError: gather(): Expected dtype int64 for index`)
# under `torch.autograd`, `jacrev` and `vmap`, so `gather_index` widens the
# chunk to `int64`. That copy is kept until the backward pass, 16 bytes per
# pair more than the views of an `int64` list were. Never widen the whole
# list. On CPU, an `int32` gather from rows of a table, like `(n, 3)`
# positions, has a much slower backward pass than an `int64` one, so the
# consumers gather from columns instead (see
# `pair_distance_squared_from_columns`). Every construction-side lookup table
# (`owner`, `real_atom_index`) is `int32` too, because an index operation
# returns the dtype of the table it reads, not of the index.
_IDX_DTYPE = torch.int32

# Largest value stored in `idx_i`/`idx_j`: the phantom index of padded slots,
# which is the number of atoms of the (flattened) system, or of a periodic
# search's ghost pool. A module constant, read at call time, so a test can
# lower it to exercise the guard without a huge system.
_IDX_MAX = torch.iinfo(_IDX_DTYPE).max


def _check_index_range(max_index: int, what: str = "atom") -> None:
    """
    Raise ``ValueError`` if ``max_index`` does not fit :data:`_IDX_DTYPE`.

    ``max_index`` is the largest value that will be stored: the phantom
    index of the padding, i.e. the (flattened, batched) atom count, or the
    size of a periodic search's ghost pool. There is no ``int64`` fallback:
    a system with more than ``2**31 - 1`` such entries would need far more
    memory than its list.
    """
    if max_index > _IDX_MAX:
        raise ValueError(
            f"The largest {what} index of this neighbour list would be "
            f"{max_index}, above the {_IDX_MAX} (int32 maximum) that "
            "`idx_i`/`idx_j` can store."
        )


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


# Dtype of `shift`. Never used as a `gather`/`index_add` index -- only
# read and added into positions -- so it carries none of `_IDX_DTYPE`'s
# `int64` constraint and can be as small as the values it holds allow.
# A shift is relative to the caller's own, unwrapped positions, so it
# counts the image rings the cutoff reaches *plus* how many cells apart
# the two atoms are written. The second part grows without bound in an
# unwrapped MD trajectory, where atoms diffuse through many cells, and
# `torch.int8` (up to 127 cells) is too narrow for it. `torch.int16`
# covers 32767 cells; `_neighbor_list` raises for anything beyond that
# rather than truncating a shift silently.
_SHIFT_DTYPE = torch.int16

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


def _separate_systems(
    positions: Tensor, batch: Tensor, cutoff: float
) -> tuple[Tensor, Tensor]:
    """
    Shift each system apart along one axis by more than any pair spans,
    so that a single (unbatched) :class:`.Tiles` built on the
    concatenated, shifted cloud cannot place atoms from two different
    systems in the same bin, and :func:`.tile_pairs`'s exact bounding-box
    screen rejects every cross-system tile pair on its own.

    Batching by folding a system id straight into the bin key would need
    :class:`.Tiles` and :func:`.tile_pairs` to know about system ids at
    all. Shifting the systems apart in space first needs neither: it
    reuses both entirely unchanged. Two systems in a batch can overlap in
    space in the caller's own coordinates -- binning that concatenated
    cloud directly would invent pairs between molecules that merely
    happen to sit on top of each other.

    Only used to decide *which* tile pairs to search; the exact
    atom-pair distance filter that follows always uses the caller's
    original, unshifted ``positions``, so the shift never reaches a real
    distance calculation.

    The shifted coordinates are float64 whatever the dtype of
    ``positions``. They grow with the number of systems, and the tile
    screen compares them directly: in float32, a batch of 20000 systems
    reaches coordinates of about 4e7 Bohr, spaced 4 Bohr apart, and a
    real pair whose ends round apart past the cutoff would be dropped.

    This shift's entire correctness argument rests on one invariant that
    it cannot enforce by itself: once :class:`.Tiles` bins the shifted
    cloud, no bin may contain atoms from two different systems. So the
    *guaranteed minimum gap* between two adjacent systems is returned
    alongside the coordinates, and :func:`_tiles_of_separated_systems`
    passes it to :class:`.Tiles` as a ``max_bin_width`` constraint: without it,
    :class:`.Tiles`' coarsening loop could widen a bin past the gap and
    silently merge atoms from two different systems into it.

    Writing ``extent`` for the whole cloud's own spread along axis 0, and
    ``gap`` for the value returned here, the shift is
    ``separation = extent + gap`` and the guarantee is

    ``gap_k = separation + min_{k+1} - max_k >= separation - extent == gap``

    (both ``min_{k+1}`` and ``max_k``, in unshifted coordinates, lie
    inside the cloud's own axis-0 range, so their difference is at most
    ``extent``). Equality is reachable: system ``k`` sitting entirely at
    the cloud's axis-0 maximum and system ``k + 1`` entirely at its
    minimum. Two details of that formula are load-bearing:

    * ``extent`` is this axis's own spread, **not** the largest spread
      over all three axes. Only axis 0 is ever shifted along, so only
      axis 0 bounds ``max_k - min_{k+1}``; using the three-axis maximum
      would let one atom far out along an unrelated axis inflate the
      shift, and with it the bin count forced by the constraint, without
      bound.
    * ``gap`` is floored at ``extent`` rather than being simply
      ``2 * cutoff``. Correctness only needs ``gap >= 2 * cutoff``, but
      cost needs ``gap`` not to be small next to ``extent``: the
      constrained axis is forced to hold about
      ``n_systems * (extent + gap) / gap`` bins, which is bounded by
      ``2 * n_systems`` exactly when ``gap >= extent``, and grows without
      limit as ``gap / extent`` shrinks. Widening the shift to buy a
      wider permitted bin is the cheaper trade.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates, shape ``(nat, 3)``, of every system
        concatenated together.
    batch : Tensor
        ``(nat,)``, the system index owning each atom.
    cutoff : float
        The largest cutoff this search will use. Must be positive: at
        zero there is no gap left to guarantee (see
        :func:`_check_batched_search_radius`).

    Returns
    -------
    tuple[Tensor, Tensor]
        Shifted coordinates, shape ``(nat, 3)``, float64, for binning
        only, and the guaranteed minimum gap between two adjacent systems
        along axis 0, a float64 scalar tensor, always ``>= 2 * cutoff``.
    """
    positions = positions.to(torch.float64)

    # A batch of padding atoms only (or an empty ghost pool) has no
    # extent to reduce over; `max()` of an empty tensor raises.
    if positions.shape[0] == 0:
        extent = positions.new_zeros(())
    else:
        extent = positions[:, 0].max() - positions[:, 0].min()

    gap = torch.clamp(extent, min=2.0 * cutoff)
    separation = extent + gap

    shift_axis = torch.zeros(3, dtype=positions.dtype, device=positions.device)
    shift_axis[0] = separation

    system = batch.unsqueeze(-1).to(positions.dtype)
    return positions + system * shift_axis, gap


class _Padding(NamedTuple):
    """
    How to pad the pairs of a list: to ``capacity`` slots (``None``: the pair
    count rounded up to a multiple of :data:`_CAPACITY_BUCKET`, but to at
    least ``minimum``), with ``value``, the phantom atom index, in every
    padded slot.
    """

    capacity: int | None
    value: int
    minimum: int = 0


class _Pairs(NamedTuple):
    """
    The atom pairs of one threshold.

    ``idx_i`` and ``idx_j`` start with ``min(n_found, len(idx_i))`` real
    pairs, followed by padding if the search was asked to pad. ``n_found``
    is how many pairs the search found; more than ``len(idx_i)`` means a
    fixed capacity was too small and the pairs are truncated.
    """

    idx_i: Tensor
    idx_j: Tensor
    n_found: int


def _capacity_for(n_found: int, capacity: int | None, minimum: int = 0) -> int:
    """
    Number of slots of a padded list that holds ``n_found`` pairs:
    ``capacity`` if fixed, otherwise ``n_found`` rounded up to a multiple
    of :data:`_CAPACITY_BUCKET`, but at least ``minimum``.
    ``_native_pairs.cpp`` applies the same rule.
    """
    if capacity is not None:
        return capacity
    return max(-(-n_found // _CAPACITY_BUCKET) * _CAPACITY_BUCKET, minimum)


def _join_pairs(
    fragments_i: list[Tensor],
    fragments_j: list[Tensor],
    padding: _Padding | None,
    device: torch.device,
) -> _Pairs:
    """
    Concatenate fragments of a list's pairs into one :class:`_Pairs`, padded
    to its capacity if ``padding`` is given.

    The padding is part of the same concatenation, so every pair is copied
    once. Each fragment list is emptied as soon as it is joined, to lower
    the peak memory of a large build.
    """
    # `torch.cat` promotes mixed integer dtypes without a warning, which
    # would silently rebuild the whole list as `int64` and keep its peak.
    for fragment in (*fragments_i, *fragments_j):
        assert (
            fragment.dtype == _IDX_DTYPE
        ), f"pair fragments must be {_IDX_DTYPE}, got {fragment.dtype}"
    n_found = sum(int(fragment.shape[0]) for fragment in fragments_i)
    empty = torch.zeros(0, dtype=_IDX_DTYPE, device=device)

    if padding is None:
        tail, n_kept = empty, n_found
    else:
        capacity = _capacity_for(n_found, padding.capacity, padding.minimum)
        n_kept = min(n_found, capacity)
        tail = torch.full(
            (capacity - n_kept,), padding.value, dtype=_IDX_DTYPE, device=device
        )

    def join(fragments: list[Tensor]) -> Tensor:
        # `empty` keeps `torch.cat` valid when there are no fragments.
        if n_kept < n_found:
            # Truncated to a too-small fixed capacity, so there is no tail.
            joined = torch.cat([empty, *fragments])[:n_kept]
        else:
            joined = torch.cat([empty, *fragments, tail])
        fragments.clear()
        return joined

    idx_i = join(fragments_i)
    idx_j = join(fragments_j)
    return _Pairs(idx_i, idx_j, n_found)


def _try_native_pair_filter(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    reference_positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    distance_kernel: SearchKernelName | None = None,
    anchor_atoms: Tensor | None = None,
    padding: _Padding | None = None,
    min_capacity: tuple[int, ...] = (),
    owner: Tensor | None = None,
    shift: Tensor | None = None,
) -> list[tuple[_Pairs, Tensor | None]] | None:
    """
    Attempt the optional CPU OpenMP C++ pair filter (and fused ghost remap
    when ``owner`` and ``shift`` are provided).

    Returns ``None`` when the caller should fall through to the pure-Python
    distance kernel path, and raises ``ValueError`` if ``distance_kernel ==
    "native"`` was requested explicitly but is inapplicable or unavailable.
    """
    want_native = distance_kernel == "native"
    if distance_kernel not in (None, "native"):
        return None

    native_applicable = (
        reference_positions.device.type == "cpu"
        and reference_positions.dtype in _native.SUPPORTED_DTYPES
    )
    if not native_applicable:
        if want_native:
            raise ValueError(
                "The native neighbour search was selected, but is not "
                "applicable: it is CPU-only and needs float32 or float64 "
                "positions, "
                f"got {reference_positions.device.type} and "
                f"{reference_positions.dtype}."
            )

        return None

    native_padding = (
        None if padding is None else (padding.capacity, padding.value)
    )
    native_result = _native.atom_pairs_within_thresholds_native(
        tiles.index,
        tiles.valid,
        tile_a,
        tile_b,
        reference_positions,
        thresholds,
        anchor_atoms,
        native_padding,
        _CAPACITY_BUCKET,
        min_capacity=min_capacity,
        owner=owner,
        shift=shift,
        selected=want_native,
    )
    if native_result is not None:
        return [
            (_Pairs(idx_i, idx_j, n_found), pair_shift)
            for idx_i, idx_j, pair_shift, n_found in native_result
        ]

    if want_native:
        info = _native.build_info(selected=True)
        raise ValueError(
            "The native neighbour search was selected, but it is "
            f"{info.origin}"
            + (f" ({info.error})" if info.error else "")
            + "; see tad_mctc.neighbor._native.build_info(selected=True)."
        )

    return None


def _python_atom_pairs_within_thresholds(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    reference_positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    max_block: int = 2_000_000,
    distance_kernel: _distance_kernels.DistanceKernelName | None = None,
    anchor_atoms: Tensor | None = None,
    padding: _Padding | None = None,
    min_capacity: tuple[int, ...] = (),
) -> list[_Pairs]:
    """Pure-Python chunked exact pair filter over candidate tile pairs."""
    tile_width = tiles.tile
    pairs_per_tile_pair = tile_width * tile_width
    chunk_size = max(1, max_block // pairs_per_tile_pair)

    slot_index = torch.arange(tile_width, device=reference_positions.device)
    strict_upper_triangle = slot_index.view(-1, 1) < slot_index.view(1, -1)

    # Which way to compute a chunk's exact squared distances is a solved,
    # separately-measured question -- see `._distance_kernels`'s module
    # docstring for the measurements behind each kernel's own
    # applicability check. Picked once here, outside the chunk loop.
    kernel = _distance_kernels.select_kernel(
        reference_positions.device, force=distance_kernel
    )

    # The distances are compared in the positions' dtype, against each
    # squared threshold (with a few ulps of slack, so that the kernels agree
    # on a pair right at it) rounded once to that dtype, exactly as the
    # native path compares them.
    thresholds_squared = [
        torch.tensor(
            squared_threshold(threshold, reference_positions.dtype),
            dtype=reference_positions.dtype,
            device=reference_positions.device,
        )
        for threshold in thresholds
    ]

    collected_i: list[list[Tensor]] = [[] for _ in thresholds]
    collected_j: list[list[Tensor]] = [[] for _ in thresholds]

    total_candidates = tile_a.shape[0]
    for start in range(0, total_candidates, chunk_size):
        chunk_a = tile_a[start : start + chunk_size]
        chunk_b = tile_b[start : start + chunk_size]

        atoms_a = tiles.index[chunk_a]  # (chunk, tile_width)
        atoms_b = tiles.index[chunk_b]  # (chunk, tile_width)

        positions_a = reference_positions[atoms_a]  # (chunk, tile_width, 3)
        positions_b = reference_positions[atoms_b]  # (chunk, tile_width, 3)

        distance_squared = kernel.compute(positions_a, positions_b)

        both_real = tiles.valid[chunk_a].unsqueeze(2) & tiles.valid[
            chunk_b
        ].unsqueeze(1)

        # Within one tile paired with itself, take the strict upper
        # triangle only: it excludes self-pairs and, since the two tiles
        # are the same atom set, avoids listing both (i, j) and (j, i).
        # Between two distinct tiles the full block is correct as is,
        # since the two atom sets are disjoint and each unordered tile
        # pair is enumerated exactly once by `tile_pairs`.
        same_tile = (chunk_a == chunk_b).view(-1, 1, 1)
        keep_shape = ~same_tile | strict_upper_triangle
        candidate = both_real & keep_shape
        if anchor_atoms is not None:
            has_anchor = anchor_atoms[atoms_a].unsqueeze(2) | anchor_atoms[
                atoms_b
            ].unsqueeze(1)
            candidate = candidate & has_anchor

        for k, threshold_squared in enumerate(thresholds_squared):
            keep = candidate & (distance_squared <= threshold_squared)
            block_sel, row_sel, col_sel = keep.nonzero(as_tuple=True)
            # Stored as `_IDX_DTYPE` from the start: `torch.cat` in
            # `_join_pairs` would otherwise promote the whole list to `int64`.
            collected_i[k].append(atoms_a[block_sel, row_sel].to(_IDX_DTYPE))
            collected_j[k].append(atoms_b[block_sel, col_sel].to(_IDX_DTYPE))

    return [
        _join_pairs(
            fragments_i,
            fragments_j,
            (
                None
                if padding is None
                else padding._replace(
                    minimum=min_capacity[k] if min_capacity else padding.minimum
                )
            ),
            reference_positions.device,
        )
        for k, (fragments_i, fragments_j) in enumerate(
            zip(collected_i, collected_j)
        )
    ]


def _atom_pairs_within_thresholds(
    tiles: Tiles,
    tile_a: Tensor,
    tile_b: Tensor,
    reference_positions: Tensor,
    thresholds: tuple[float, ...],
    max_block: int = 2_000_000,
    distance_kernel: SearchKernelName | None = None,
    anchor_atoms: Tensor | None = None,
    padding: _Padding | None = None,
    min_capacity: tuple[int, ...] = (),
) -> list[_Pairs]:
    """
    Exact atom pairs for every threshold in ``thresholds``, from
    one shared, chunked scan over the candidate tile pairs
    ``(tile_a, tile_b)``.

    Every threshold is checked against the same distance matrix inside
    each chunk, since a candidate tile pair surviving the search that
    produced ``tile_a``/``tile_b`` (at the largest threshold) is a
    superset of what any smaller threshold needs; recomputing distances
    per threshold would throw that sharing away.

    On CPU with ``distance_kernel`` left at ``None`` (or ``"native"``) and
    float32 or float64 positions, this delegates to
    :func:`tad_mctc.neighbor._native.atom_pairs_within_thresholds_native`,
    falling back to the pure-Python kernel path when unavailable.

    Parameters
    ----------
    tiles : Tiles
        Tiles built by :class:`.Tiles`.
    tile_a, tile_b : Tensor
        Candidate tile pairs from :func:`.tile_pairs`, ``a <= b``.
    reference_positions : Tensor
        Positions used for the exact distance filter. This is the
        caller's original geometry, even when ``tiles`` was built on a
        shifted copy for batching.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    max_block : int, optional
        Roughly how many atom-pair entries to materialise per chunk in the
        pure-Python path.
    distance_kernel : SearchKernelName | None, optional
        Force ``"native"`` (CPU OpenMP C++ extension) or a Python
        :class:`._distance_kernels.DistanceKernel` (``"triton"``,
        ``"baddbmm"``, ``"broadcast"``). ``None`` (default) picks
        automatically.
    anchor_atoms : Tensor | None, optional
        ``(n,)``, boolean. When given, only pairs with at least one anchor
        atom are returned.
    padding : _Padding | None, optional
        When given, every list is returned already padded to its capacity.

    Returns
    -------
    list[_Pairs]
        The pairs of each threshold, in the same order as ``thresholds``.

    Raises
    ------
    ValueError
        If ``distance_kernel="native"`` is selected where inapplicable or
        unavailable.
    """
    native_result = _try_native_pair_filter(
        tiles,
        tile_a,
        tile_b,
        reference_positions,
        thresholds,
        distance_kernel=distance_kernel,
        anchor_atoms=anchor_atoms,
        padding=padding,
        min_capacity=min_capacity,
    )
    if native_result is not None:
        return [pairs for pairs, _ in native_result]

    assert distance_kernel != "native"
    return _python_atom_pairs_within_thresholds(
        tiles,
        tile_a,
        tile_b,
        reference_positions,
        thresholds,
        max_block=max_block,
        distance_kernel=distance_kernel,
        anchor_atoms=anchor_atoms,
        padding=padding,
        min_capacity=min_capacity,
    )


def _ghost_pairs_to_atom_pairs(
    ghost_i: Tensor,
    ghost_j: Tensor,
    owner: Tensor,
    shift: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Turn pairs of ghost-pool indices into the ``(idx_i, idx_j, shift)``
    entries of a periodic :class:`.NeighborList`.

    ``ghost_i`` is already a primary ghost, guaranteed by pure primary/ghost
    tiles and anchor-first ordering in
    :func:`~tad_mctc.neighbor._tiles.tile_pairs`, so the entry's shift reaches
    from ``ghost_i`` to ``ghost_j``.

    Parameters
    ----------
    ghost_i, ghost_j : Tensor
        ``(n_pair,)``, indices into the ghost pool, ``ghost_i`` primary.
    owner : Tensor
        ``(n_ghost,)``, the atom each ghost is an image of.
    shift : Tensor
        ``(n_ghost, 3)``, the integer shift of each ghost relative to its
        atom's caller coordinates
        (:func:`_ghost_shift_in_original_coordinates`).

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``idx_i`` and ``idx_j``, both ``(n_pair,)``, and ``shift``,
        ``(n_pair, 3)``, in the dtype of the ghosts' ``shift``.
    """
    # `index_select` rather than advanced indexing: its CPU gather is about
    # twice as fast on pair-sized index tensors. `owner` is `_IDX_DTYPE`, so
    # `idx_i` and `idx_j` keep that dtype.
    idx_i = owner.index_select(0, ghost_i)
    idx_j = owner.index_select(0, ghost_j)
    pair_shift = shift.index_select(0, ghost_j) - shift.index_select(0, ghost_i)
    return idx_i, idx_j, pair_shift


def _pad_to_capacity(
    fragments_i: list[Tensor],
    fragments_j: list[Tensor],
    nat: int,
    cutoff: float,
    skin: float,
    capacity: int | None,
    minimum: int,
    build_positions: Tensor,
    build_real_mask: Tensor,
    dd: DD,
    shift_raw: Tensor | None = None,
    lattice: Tensor | None = None,
    periodic_axes: Tensor | None = None,
) -> NeighborList:
    """
    Pad raw, exact pairs, given as fragments (see :func:`_join_pairs`), out
    to a fixed capacity, or at least ``minimum``, with padded slots routed
    to the phantom atom ``nat``. See :func:`_neighbor_list` for the other
    parameters.
    """
    pairs = _join_pairs(
        fragments_i,
        fragments_j,
        _Padding(capacity, nat, minimum),
        build_positions.device,
    )
    return _neighbor_list(
        pairs,
        cutoff,
        skin,
        build_positions,
        build_real_mask,
        dd,
        shift_raw=shift_raw,
        lattice=lattice,
        periodic_axes=periodic_axes,
    )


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

    ``shift_raw`` is the periodic image shift per found pair, shape
    ``(n_found, 3)``, or already padded with zero shifts to ``(capacity,
    3)``; ``None`` (the molecular case) gives all-zero shifts.
    ``lattice``, when given, is stored only as a detached build-time
    snapshot for :meth:`NeighborList.stale`; consumers receive it as a
    call-time argument instead (``tad_mctc.ncoord.common``).
    """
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


@torch.no_grad()
def _tiles_of_separated_systems(
    positions: Tensor,
    system: Tensor,
    search_cutoff: float,
    *,
    tile: int,
    is_primary: Tensor | None = None,
) -> Tiles:
    """
    :class:`.Tiles` of the concatenated atoms of several independent
    systems, built so that no tile pair can hold atoms of two systems.

    The systems are shifted apart (see :func:`_separate_systems`) and the
    tiles are built on the shifted cloud; the exact distance filter that
    follows must still use the original ``positions``.

    Parameters
    ----------
    positions : Tensor
        Cartesian coordinates, shape ``(nat, 3)``, of every system
        concatenated together.
    system : Tensor
        ``(nat,)``, the system index owning each atom.
    search_cutoff : float
        The largest cutoff of the search, including skin.
    tile : int
        Maximum number of atoms per tile.
    is_primary : Tensor | None, optional
        Passed to :class:`.Tiles` so periodic batches keep primary and ghost
        atoms in separate tiles.
    """
    separated_positions, gap = _separate_systems(
        positions, system, search_cutoff
    )

    # `_separate_systems` only ever shifts along axis 0 (see its
    # docstring), so only that axis needs a bound, and the bound is
    # the minimum inter-system gap it guarantees: the coarsening loop
    # must never widen axis-0 bins past that gap, or a bin could
    # straddle it and mix atoms from two different systems. The other
    # two axes are unconstrained (`inf`), exactly like the
    # non-batched path.
    max_bin_width = torch.full(
        (3,),
        float("inf"),
        dtype=separated_positions.dtype,
        device=positions.device,
    )
    max_bin_width[0] = gap
    return Tiles(
        separated_positions,
        tile=tile,
        max_bin_width=max_bin_width,
        is_primary=is_primary,
    )


def _ghost_shift_in_original_coordinates(
    ghost_shift: Tensor, owner: Tensor, cell_shift: Tensor
) -> Tensor:
    """
    Back out of the fold into the central cell, once per ghost: a ghost
    sits at ``wrapped[owner] + ghost_shift @ lattice``, and
    ``wrapped == positions + cell_shift @ lattice``, so relative to its
    atom's caller coordinates it is shifted by
    ``ghost_shift + cell_shift[owner]``. The shift of a pair is the
    difference of its two ghosts' shifts (:func:`_ghost_pairs_to_atom_pairs`).

    The result is ``int16`` when every entry lies within half of
    ``int16``'s range, so that the difference of two cannot overflow.
    The narrow dtype makes the per-pair gathers and the range check in
    :func:`_neighbor_list` several times cheaper than in ``int64``. An
    atom written thousands of cells away keeps the input's dtype.

    Parameters
    ----------
    ghost_shift : Tensor
        ``(n_ghost, 3)``, the integer image shift of each ghost, between
        wrapped atoms.
    owner : Tensor
        ``(n_ghost,)``, the atom each ghost is an image of.
    cell_shift : Tensor
        ``(n_atoms, 3)``, the integer cell offset the fold applied to each
        atom (:func:`.wrap_to_central_cell`).

    Returns
    -------
    Tensor
        ``(n_ghost, 3)``, integer shifts.
    """
    shift = ghost_shift + cell_shift.index_select(0, owner)
    if shift.numel() == 0:
        return shift.to(_SHIFT_DTYPE)

    half_of_range = torch.iinfo(_SHIFT_DTYPE).max // 2
    lowest, highest = torch.stack(torch.aminmax(shift)).tolist()
    if max(abs(lowest), abs(highest)) <= half_of_range:
        return shift.to(_SHIFT_DTYPE)

    return shift


def _split_cells_by_pair_budget(
    is_real: Tensor,
    cell: _ActiveCell,
    cutoff: float,
) -> list[tuple[int, int]]:
    """
    Split a batch of cells into consecutive chunks of systems that are
    searched one after the other, each with an estimated pair count of at
    most :data:`_PAIRS_PER_CELL_SEARCH` (a chunk is never smaller than one
    system).

    For periodic dimensionality ``d`` (``0..3``) with active covolume
    ``V_d`` and ``d``-ball volume ``B_d(cutoff)``, a cell with ``n`` atoms
    has about ``n * (n / V_d) * B_d(cutoff) / 2`` pairs. Using the active
    subspace covolume works uniformly for 3D bulks, 2D slabs, 1D wires and
    0D cells with zero or placeholder inactive rows.

    Parameters
    ----------
    is_real : Tensor
        ``(n_systems, nat)``, ``False`` marking padding atoms.
    cell : _ActiveCell
        Validated active-cell geometry from :func:`._validate_active_cell`.
    cutoff : float
        Search radius, including skin.

    Returns
    -------
    list[tuple[int, int]]
        ``(first, stop)`` system index ranges covering the batch.
    """
    covolume = cell.covolume
    n_real = is_real.sum(-1).to(dtype=covolume.dtype)

    # Volume of a d-ball of radius `cutoff` for d = 0, 1, 2, 3.
    ball_volumes = torch.tensor(
        (
            1.0,
            2.0 * cutoff,
            math.pi * cutoff**2,
            4.0 / 3.0 * math.pi * cutoff**3,
        ),
        dtype=covolume.dtype,
        device=covolume.device,
    )
    ball = ball_volumes[cell.periodic.sum(dim=-1)]
    estimated_pairs = (n_real**2 * ball / covolume / 2.0).tolist()

    chunks = []
    first, chunk_pairs = 0, 0.0
    for system, pairs in enumerate(estimated_pairs):
        if system > first and chunk_pairs + pairs > _PAIRS_PER_CELL_SEARCH:
            chunks.append((first, system))
            first, chunk_pairs = system, 0.0
        chunk_pairs += pairs
    chunks.append((first, len(estimated_pairs)))
    return chunks


# Minimum fractional margin absorbed around each active cell boundary in
# `_ghost_pool`, combined with a dtype- and geometry-scaled Cartesian
# roundoff bound so strongly skewed or low-precision cells never drop pairs.
_GHOST_SHELL_SLACK = 1e-4


def _expand_extra_forward_shifts(
    lo_s: Tensor, hi_s: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Expand every non-zero forward shift in each atom's ``[lo_s, hi_s]`` box.

    Every forward shift has ``s_0 >= 0``, ``s_1 >= 0`` when ``s_0 == 0``,
    and ``s_2 >= 0`` when ``s_0 == s_1 == 0``. Since ``lo_s <= 0 <= hi_s``
    on every axis, clamping ``s_0`` to start at zero places all rejected
    non-forward shifts in a leading prefix of length ``skip``, followed
    immediately by the zero shift ``(0, 0, 0)`` at rank ``skip``. Skipping
    ``skip + 1`` entries enumerates every non-primary forward image directly
    in ``int32`` arithmetic.
    """
    lo1 = lo_s[:, 1].contiguous()
    lo2 = lo_s[:, 2].contiguous()
    d0 = hi_s[:, 0] + 1
    d1 = (hi_s[:, 1] - lo1 + 1).contiguous()
    d2 = (hi_s[:, 2] - lo2 + 1).contiguous()

    skip = (-lo1) * d2 - lo2
    n_extra = (d0 * d1 * d2 - skip - 1).to(torch.int64)
    ends = torch.cumsum(n_extra, dim=0)
    total_extra = int(ends[-1])
    if total_extra == 0:
        return n_extra.new_empty((0,)), lo_s.new_empty((0, 3))

    _check_index_range(lo_s.shape[0] + total_extra, "ghost pool")

    extra_atom = torch.repeat_interleave(n_extra, output_size=total_extra)

    # Combine `skip + 1 - run_start` at atom length so only one pair-sized
    # gather is needed for `rank`. Both `skip + 1` and `total_extra` fit in
    # `int32` (`_MAX_SHIFTS` and `_check_index_range` above).
    run_offset = (skip + 1) - (ends - n_extra).to(torch.int32)
    rank = torch.arange(total_extra, dtype=torch.int32, device=n_extra.device)
    rank.add_(run_offset.index_select(0, extra_atom))

    d1_g = d1.index_select(0, extra_atom)
    d2_g = d2.index_select(0, extra_atom)
    q = torch.div(rank, d2_g, rounding_mode="trunc")
    s2 = rank.sub_(d2_g.mul_(q)).add_(lo2.index_select(0, extra_atom))
    s0 = torch.div(q, d1_g, rounding_mode="trunc")
    s1 = q.sub_(d1_g.mul_(s0)).add_(lo1.index_select(0, extra_atom))
    return extra_atom, torch.stack((s0, s1, s2), dim=-1)


def _ghost_pool(
    is_real: Tensor,
    wrapped_positions: Tensor,
    cell: _ActiveCell,
    cutoff: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    The ghost pool of one or more cells: every real atom at the zero shift
    followed by every non-zero forward image shift (see
    :func:`._tiles._is_forward`) that can reach a primary-cell atom within
    ``cutoff``.

    A bond between atom ``i`` and image ``n`` of atom ``j`` is the same
    bond as the one between ``j`` and image ``-n`` of ``i``. Exactly one of
    ``n`` and ``-n`` is forward, so a search that pairs every primary atom
    with this pool finds each bond once, and needs no deduplication pass.
    A self-image bond (``i == j``) is then one entry that stands for both
    neighbours, ``+n`` and ``-n`` (see :class:`.NeighborList`).

    Images are pruned by the exact Cauchy-Schwarz dual-normal bound along
    every active periodic axis: with interplanar spacing ``h_k``, an image
    ``(a, s)`` can lie within ``cutoff`` of a primary atom ``p`` only if
    ``|f_{a,k} + s_k - f_{p,k}| <= cutoff / h_k``. When the cell is larger
    than ``cutoff``, only the boundary shell of atoms near each periodic
    face is replicated. Primary atoms are emitted directly without lattice
    translations; an open axis has zero rings and produces no images.

    Parameters
    ----------
    is_real : Tensor
        ``(n_systems, nat)``, ``False`` marking padding atoms.
    wrapped_positions : Tensor
        ``(n_systems, nat, 3)``, folded into each system's central cell.
    cell : _ActiveCell
        Pre-validated active-cell geometry from
        :func:`._validate_active_cell`.
    cutoff : float
        Sphere radius to cover.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
        ``ghost_positions`` ``(n_ghost, 3)``; ``owner`` ``(n_ghost,)``,
        the flattened atom index ``b * nat + i`` each ghost is an image
        of; ``shift`` ``(n_ghost, 3)`` (``int32``), its integer lattice
        translation; ``system`` ``(n_ghost,)``, the system it belongs to;
        and ``is_primary`` ``(n_ghost,)``, ``True`` for the leading primary
        atoms.
    """
    n_systems, nat = is_real.shape
    device = wrapped_positions.device
    rings = cell.image_rings(cutoff)  # (B, 3)
    rings_f = rings.to(dtype=torch.float64)
    bad_shifts = (2.0 * rings_f + 1.0).prod(dim=-1) > float(_MAX_SHIFTS)
    if bool(bad_shifts.any()):
        bad_idx = int(bad_shifts.nonzero()[0, 0])
        r0, r1, r2 = rings[bad_idx].tolist()
        _check_shift_count((r0, r1, r2))

    # Dual-normal bound along each active axis k:
    # `||r_a + s @ A - r_p|| >= |f_{a,k} + s_k - f_{p,k}| * h_k`.
    # With `f_{p,k} in [f_lo, f_hi]`, reachable shifts lie in
    # `[ceil(f_lo - f_a - margin), floor(f_hi - f_a + margin)]`.
    fractional = wrapped_positions.to(dtype=torch.float64) @ cell.pinv
    screen_cutoff = _tile_screen_cutoff(cutoff, wrapped_positions.dtype)

    if n_systems == 1 and nat > 0 and bool(is_real.all()):
        primary_pos = wrapped_positions[0]
        primary_owner = torch.arange(nat, device=device)
        primary_sys: Tensor | None = None
        f_real = fractional[0]  # (nat, 3)
        f_lo = f_real.amin(dim=0, keepdim=True)  # (1, 3)
        f_hi = f_real.amax(dim=0, keepdim=True)  # (1, 3)
        pos_scale = primary_pos.abs().amax().to(dtype=torch.float64)
    else:
        atom_system, real_atom = is_real.nonzero(as_tuple=True)
        if atom_system.numel() == 0:
            empty_pos = wrapped_positions.new_empty((0, 3))
            empty_idx = atom_system.new_empty((0,))
            empty_shift = torch.empty((0, 3), dtype=torch.int32, device=device)
            empty_primary = is_real.new_empty((0,))
            return empty_pos, empty_idx, empty_shift, empty_idx, empty_primary

        primary_owner = atom_system * nat + real_atom
        primary_pos = wrapped_positions.reshape(-1, 3).index_select(
            0, primary_owner
        )
        primary_sys = None if n_systems == 1 else atom_system
        real_3 = is_real.unsqueeze(-1)
        f_lo = torch.where(real_3, fractional, float("inf")).amin(dim=1)
        f_hi = torch.where(real_3, fractional, -float("inf")).amax(dim=1)
        f_real = fractional[atom_system, real_atom]
        pos_abs = torch.where(real_3, wrapped_positions.abs(), 0.0)
        pos_scale = (
            pos_abs.amax(dim=(1, 2)).unsqueeze(-1).to(dtype=torch.float64)
        )  # (B, 1)

    # Account for dtype roundoff in `wrapped + s @ A_act` and pair
    # distances, projected onto each active dual normal.
    eps = torch.finfo(wrapped_positions.dtype).eps
    a_norm = cell.a_act.to(dtype=torch.float64).norm(dim=-1)
    shift_scale = ((rings_f + 1.0) * a_norm).sum(dim=-1, keepdim=True)
    cart_slack = 8.0 * eps * (pos_scale + shift_scale)
    margin = (
        screen_cutoff + cart_slack
    ) / cell.spacing + _GHOST_SHELL_SLACK  # (B, 3)

    lo_bound = f_lo - margin  # (B, 3)
    hi_bound = f_hi + margin  # (B, 3)
    atom_rings = rings_f
    if primary_sys is not None:
        lo_bound = lo_bound.index_select(0, primary_sys)
        hi_bound = hi_bound.index_select(0, primary_sys)
        atom_rings = atom_rings.index_select(0, primary_sys)

    n_primary = primary_owner.shape[0]
    _check_index_range(n_primary, "ghost pool")

    lo_s = (
        torch.ceil(lo_bound - f_real)
        .clamp(-atom_rings, atom_rings)
        .to(torch.int32)
    )
    hi_s = (
        torch.floor(hi_bound - f_real)
        .clamp(-atom_rings, atom_rings)
        .to(torch.int32)
    )
    extra_atom, extra_shift = _expand_extra_forward_shifts(lo_s, hi_s)
    n_extra = extra_atom.shape[0]
    total = n_primary + n_extra

    if n_extra == 0:
        primary_shift = torch.zeros(
            (n_primary, 3), dtype=torch.int32, device=device
        )
        system = (
            torch.zeros((), dtype=torch.long, device=device).expand(n_primary)
            if primary_sys is None
            else primary_sys
        )
        is_primary = torch.ones(n_primary, dtype=torch.bool, device=device)
        return primary_pos, primary_owner, primary_shift, system, is_primary

    dtype = wrapped_positions.dtype
    active_lattices = cell.a_act.to(dtype=dtype)

    ghost_positions = torch.empty((total, 3), dtype=dtype, device=device)
    ghost_positions[:n_primary] = primary_pos
    extra_pos = ghost_positions[n_primary:]

    if primary_sys is None:
        torch.mm(extra_shift.to(dtype), active_lattices[0], out=extra_pos)
        extra_pos.add_(primary_pos.index_select(0, extra_atom))
        system = torch.zeros((), dtype=torch.long, device=device).expand(total)
    else:
        torch.index_select(primary_pos, 0, extra_atom, out=extra_pos)
        extra_sys = primary_sys.index_select(0, extra_atom)
        s0, s1, s2 = extra_shift.to(dtype).unbind(-1)
        for axis, s_axis in enumerate((s0, s1, s2)):
            lat_axis = active_lattices[:, axis].contiguous()
            extra_pos.addcmul_(
                s_axis.unsqueeze(-1), lat_axis.index_select(0, extra_sys)
            )

        system = torch.cat((primary_sys, extra_sys))

    owner = torch.empty(total, dtype=primary_owner.dtype, device=device)
    owner[:n_primary] = primary_owner
    torch.index_select(primary_owner, 0, extra_atom, out=owner[n_primary:])

    shift = torch.empty((total, 3), dtype=torch.int32, device=device)
    shift[:n_primary].zero_()
    shift[n_primary:] = extra_shift

    is_primary = torch.empty(total, dtype=torch.bool, device=device)
    is_primary[:n_primary] = True
    is_primary[n_primary:] = False
    return ghost_positions, owner, shift, system, is_primary


def _tile_screen_cutoff(cutoff: float, dtype: torch.dtype) -> float:
    """A conservative radius for the tile screen preceding the pair filter.

    The first squared-threshold margin matches the pair filter. A second
    covers rounding in its squared-distance sum, which the tile-box test
    evaluates at higher precision. ``nextafter`` keeps the square-root
    round trip from rounding the screen back below that threshold.
    """
    pair_cutoff = math.sqrt(squared_threshold(cutoff, dtype))
    screen_cutoff = math.sqrt(squared_threshold(pair_cutoff, dtype))
    return math.nextafter(screen_cutoff, math.inf)


def _search_molecules(
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    system: Tensor | None = None,
    padding: _Padding | None = None,
    min_capacity: tuple[int, ...] = (),
) -> list[_Pairs]:
    """
    The atom pairs within each threshold, for one molecule or several
    independent ones concatenated in ``positions``.

    Parameters
    ----------
    positions : Tensor
        ``(nat, 3)``, Cartesian coordinates.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    tile, distance_kernel
        See :func:`build_neighborlists`.
    stage : StageHook
        Wraps each step of the search, see :func:`build_neighborlists`.
    system : Tensor | None, optional
        ``(nat,)``, the system owning each atom. ``None`` (default) treats
        ``positions`` as one system.
    padding : _Padding | None, optional
        See :func:`_atom_pairs_within_thresholds`.

    Returns
    -------
    list[_Pairs]
        The pairs of each threshold, indexing ``positions``.
    """
    search_cutoff = max(thresholds)
    with stage("tiles"):
        if system is None:
            tiles = Tiles(positions, tile=tile)
        else:
            tiles = _tiles_of_separated_systems(
                positions, system, search_cutoff, tile=tile
            )

    with stage("tile pairs"):
        # Keep the pruning screen at least as permissive as the exact
        # pair filter below, including its dtype-specific cutoff slack.
        tile_cutoff = _tile_screen_cutoff(search_cutoff, positions.dtype)
        tile_a, tile_b = tile_pairs(tiles, tile_cutoff)

    with stage("pair filter"):
        return _atom_pairs_within_thresholds(
            tiles,
            tile_a,
            tile_b,
            positions,
            thresholds,
            distance_kernel=distance_kernel,
            padding=padding,
            min_capacity=min_capacity,
        )


def _search_cells(
    is_real: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    *,
    cell: _ActiveCell,
    tile: int,
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
    padding: _Padding | None = None,
    min_capacity: tuple[int, ...] = (),
) -> list[tuple[_Pairs, Tensor]]:
    """
    The pairs within each threshold and their image shifts, for one cell
    or several independent ones, from one ghost pool and one tile search.

    Parameters
    ----------
    is_real : Tensor
        ``(n_systems, nat)``, ``False`` marking padding atoms.
    positions : Tensor
        ``(n_systems, nat, 3)``, Cartesian coordinates, not necessarily
        inside the cell.
    thresholds : tuple[float, ...]
        One cutoff (already including any skin) per requested list.
    cell : _ActiveCell
        Pre-validated active-cell geometry from
        :func:`._validate_active_cell`.
    tile, distance_kernel
        See :func:`build_neighborlists`.
    stage : StageHook
        Wraps each step of the search, see :func:`build_neighborlists`.
    padding : _Padding | None, optional
        When given, the pairs and shifts of every list are returned
        already padded to its capacity, a padded slot holding
        ``padding.value`` twice and a zero shift. ``None`` (default)
        returns them unpadded.

    Returns
    -------
    list[tuple[_Pairs, Tensor]]
        Per threshold, the pairs, with atoms numbered ``b * nat + i`` like
        :class:`.NeighborList`, and the ``(n, 3)`` image shift of each.
    """
    n_systems, nat = is_real.shape
    search_cutoff = max(thresholds)

    # The ghost pool reaches a fixed number of image rings out from the
    # cell, sized from the lattice and the cutoff alone, so it only covers
    # pairs between atoms written within that many cells of each other.
    # Folding into the central cell first makes that unconditional, as
    # s-dftd3 does on every structure entering its API. The fold is added
    # back into each ghost's shift below, so the list still describes the
    # caller's own, unwrapped positions.
    with stage("wrap to cell"):
        wrapped_positions, cell_shift = cell.wrap(positions)
        cell_shift = cell_shift.reshape(n_systems * nat, 3)

    with stage("ghost pool"):
        ghost_positions, owner, ghost_shift, system, is_primary = _ghost_pool(
            is_real,
            wrapped_positions,
            cell,
            search_cutoff,
        )
        del wrapped_positions

    with stage("ghost shifts"):
        shift_from_original = _ghost_shift_in_original_coordinates(
            ghost_shift, owner, cell_shift
        )
        owner = owner.to(_IDX_DTYPE)
        del ghost_shift, cell_shift

    with stage("tiles"):
        if n_systems == 1:
            tiles = Tiles(ghost_positions, tile=tile, is_primary=is_primary)
        else:
            tiles = _tiles_of_separated_systems(
                ghost_positions,
                system,
                search_cutoff,
                tile=tile,
                is_primary=is_primary,
            )

        del system

    with stage("tile pairs"):
        tile_cutoff = _tile_screen_cutoff(search_cutoff, positions.dtype)

        # `is_primary` split puts primary and ghost atoms into disjoint tiles,
        # so slot 0 identifies the whole tile's anchor status. `tile_pairs`
        # keeps `tile_a` anchored, so every atom in `tile_a` is primary.
        primary_tiles = is_primary[tiles.index[:, 0]]
        tile_a, tile_b = tile_pairs(tiles, tile_cutoff, anchors=primary_tiles)

    # Pure primary/ghost tiles plus anchor-first `tile_a` mean every pair
    # already starts at a primary ghost and needs no per-atom anchor mask.
    # The native CPU path fuses atom-index remapping, shift subtraction, and
    # final padding into its single write pass.
    with stage("pair filter"):
        native_result = _try_native_pair_filter(
            tiles,
            tile_a,
            tile_b,
            ghost_positions,
            thresholds,
            distance_kernel=distance_kernel,
            padding=padding,
            min_capacity=min_capacity,
            owner=owner,
            shift=shift_from_original,
        )
        if native_result is not None:
            per_threshold_pairs: list[tuple[_Pairs, Tensor]] = []
            for pairs, pair_shift in native_result:
                assert pair_shift is not None
                per_threshold_pairs.append((pairs, pair_shift))

            return per_threshold_pairs

        # On the Python/GPU path, pad ghost pairs with a phantom ghost one
        # past the pool so remapping produces the final padded slots once.
        n_ghost = ghost_positions.shape[0]
        ghost_padding = (
            None if padding is None else padding._replace(value=n_ghost)
        )
        assert distance_kernel != "native"
        per_threshold_ghost_pairs = _python_atom_pairs_within_thresholds(
            tiles,
            tile_a,
            tile_b,
            ghost_positions,
            thresholds,
            distance_kernel=distance_kernel,
            padding=ghost_padding,
            min_capacity=min_capacity,
        )
        del tiles, tile_a, tile_b, ghost_positions

    if padding is not None:
        owner = torch.cat([owner, owner.new_full((1,), padding.value)])
        shift_from_original = torch.cat(
            [shift_from_original, shift_from_original.new_zeros(1, 3)]
        )

    with stage("ghost pairs to atoms"):
        per_threshold_pairs = []
        while per_threshold_ghost_pairs:
            ghost_pairs = per_threshold_ghost_pairs.pop(0)
            idx_i, idx_j, shift = _ghost_pairs_to_atom_pairs(
                ghost_pairs.idx_i,
                ghost_pairs.idx_j,
                owner,
                shift_from_original,
            )
            pairs = _Pairs(idx_i, idx_j, ghost_pairs.n_found)
            per_threshold_pairs.append((pairs, shift))

        return per_threshold_pairs


def _check_search_arguments(
    cutoffs: tuple[float, ...], skin: float, tile: int
) -> None:
    """Reject invalid cutoffs or skin, and a tile of fewer than one atom."""
    _check_cutoff(skin, "skin")
    for cutoff in cutoffs:
        _check_cutoff(cutoff)

    if isinstance(tile, bool) or tile < 1:
        raise ValueError(f"`tile` must be at least 1, got {tile!r}.")


def _check_batched_search_radius(search_cutoff: float) -> None:
    """
    A batched search keeps systems apart purely geometrically, and the gap
    it can guarantee is proportional to the search radius (see
    :func:`_separate_systems`). At a zero radius there is no gap left, and
    two coincident atoms in *different* systems would come back as a
    pair, so the request is rejected.
    """
    if search_cutoff == 0.0:
        raise ValueError(
            "A batched neighbour search needs a positive search "
            "radius to keep systems apart, but `max(cutoffs) + skin` "
            "is zero. Pass a positive `cutoff` (or `skin`), or search "
            "each system separately."
        )


def _build_single_neighborlists(
    structure: Structure,
    cutoffs: tuple[float, ...],
    *,
    tile: int,
    skin: float,
    capacity: int | None,
    min_capacity: tuple[int, ...],
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
) -> tuple[NeighborList, ...]:
    """
    :func:`build_neighborlists` for a single-system ``structure``, see
    :func:`build_neighborlists` for the arguments.
    """
    positions = structure.positions
    nat = positions.shape[0]
    thresholds = tuple(cutoff + skin for cutoff in cutoffs)
    dd: DD = {"device": positions.device, "dtype": positions.dtype}

    # Padding atoms (`numbers == 0`) must not get pairs, as in a batch.
    is_real = real_atoms(structure.numbers)

    if structure.lattice is None:
        if bool(is_real.all()):
            # The search pads each list itself, so its pairs are copied
            # into their final buffers only once.
            per_threshold_pairs = _search_molecules(
                positions,
                thresholds,
                tile=tile,
                distance_kernel=distance_kernel,
                stage=stage,
                padding=_Padding(capacity, nat),
                min_capacity=min_capacity,
            )
            with stage("finalize"):
                return tuple(
                    _neighbor_list(
                        pairs,
                        cutoff,
                        skin,
                        positions,
                        is_real,
                        dd,
                    )
                    for cutoff, pairs in zip(cutoffs, per_threshold_pairs)
                )

        # Search the real atoms only and renumber their pairs back into
        # `positions`. The phantom index `nat` of a padded slot has no
        # entry in `real_atom_index`, so the lists are padded only after
        # renumbering.
        real_atom_index = is_real.nonzero().squeeze(-1).to(_IDX_DTYPE)
        per_threshold_pairs = _search_molecules(
            positions[is_real],
            thresholds,
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
        )
        with stage("pad to capacity"):
            return tuple(
                _pad_to_capacity(
                    [real_atom_index.index_select(0, pairs.idx_i)],
                    [real_atom_index.index_select(0, pairs.idx_j)],
                    nat,
                    cutoff,
                    skin,
                    capacity,
                    minimum,
                    positions,
                    is_real,
                    dd,
                )
                for cutoff, pairs, minimum in zip(
                    cutoffs, per_threshold_pairs, min_capacity
                )
            )

    # `Structure` fills in a mask whenever it has a lattice.
    assert structure.periodic is not None

    # A singular cell would fail its inversion in `wrap_to_central_cell`
    # with an opaque linear-algebra error.
    cell = _validate_active_cell(structure.lattice, structure.periodic)

    # The cell search takes a batch of cells, here a batch of one.
    per_threshold_cell_pairs = _search_cells(
        is_real.unsqueeze(0),
        positions.unsqueeze(0),
        thresholds,
        cell=cell.unsqueeze_batch(),
        tile=tile,
        distance_kernel=distance_kernel,
        stage=stage,
        padding=_Padding(capacity, nat),
        min_capacity=min_capacity,
    )

    with stage("finalize"):
        return tuple(
            _neighbor_list(
                pairs,
                cutoff,
                skin,
                positions,
                is_real,
                dd,
                shift_raw=shift,
                lattice=structure.lattice,
                periodic_axes=structure.periodic,
            )
            for cutoff, (pairs, shift) in zip(cutoffs, per_threshold_cell_pairs)
        )


def _build_batched_neighborlists(
    structure: Structure,
    cutoffs: tuple[float, ...],
    *,
    tile: int,
    skin: float,
    capacity: int | None,
    min_capacity: tuple[int, ...],
    distance_kernel: SearchKernelName | None,
    stage: StageHook,
) -> tuple[NeighborList, ...]:
    """
    :func:`build_neighborlists` for a batched ``structure``: search its
    real atoms, number every pair in the padded, flattened layout
    ``b * nat + i``, and pad the result to one capacity. See
    :func:`build_neighborlists` for the arguments.
    """
    nat = structure.numbers.shape[-1]
    numbers = structure.numbers.reshape(-1, nat)  # (B, nat)
    positions = structure.positions.reshape(-1, nat, 3)
    n_systems = numbers.shape[0]
    is_real = real_atoms(numbers)

    thresholds = tuple(cutoff + skin for cutoff in cutoffs)
    _check_batched_search_radius(max(thresholds))

    # The indices stay in fragments, which `_pad_to_capacity` joins with
    # the padding in a single copy.
    per_threshold_pairs: list[
        tuple[list[Tensor], list[Tensor], Tensor | None]
    ] = []
    if structure.lattice is None:
        # One search over the real atoms of every system, kept apart by
        # their system index, then renumbered into the padded layout.
        flat_index = torch.arange(
            n_systems * nat, dtype=_IDX_DTYPE, device=positions.device
        )
        real_atom_index = flat_index.reshape(n_systems, nat)[is_real]
        system = torch.arange(n_systems, device=positions.device)
        system_of_atom = system.unsqueeze(-1).expand(n_systems, nat)

        for pairs in _search_molecules(
            positions[is_real],
            thresholds,
            tile=tile,
            distance_kernel=distance_kernel,
            stage=stage,
            system=system_of_atom[is_real],
        ):
            per_threshold_pairs.append(
                (
                    [real_atom_index.index_select(0, pairs.idx_i)],
                    [real_atom_index.index_select(0, pairs.idx_j)],
                    None,
                )
            )
    else:
        assert structure.periodic is not None
        batch_shape = structure.numbers.shape[:-1]
        lattices = structure.lattice.expand(*batch_shape, 3, 3)
        lattices = lattices.reshape(n_systems, 3, 3)
        periodics = structure.periodic.expand(*batch_shape, 3)
        periodics = periodics.reshape(n_systems, 3)
        # Before the split, whose pair estimate divides by the volume, and
        # the cell search, whose inversion fails on a singular cell.
        cell = _validate_active_cell(lattices, periodics)

        # Cells are searched in chunks, each with one shared ghost pool, to
        # bound the peak memory (see `_PAIRS_PER_CELL_SEARCH`).
        per_threshold_chunks: list[list[tuple[Tensor, Tensor, Tensor]]] = [
            [] for _ in thresholds
        ]
        for first, stop in _split_cells_by_pair_budget(
            is_real, cell, max(thresholds)
        ):
            searched = _search_cells(
                is_real[first:stop],
                positions[first:stop],
                thresholds,
                cell=cell.slice_batch(first, stop),
                tile=tile,
                distance_kernel=distance_kernel,
                stage=stage,
            )
            # The chunk numbers its atoms from zero. `idx + offset` stays in
            # `_IDX_DTYPE`, which cannot wrap: `build_neighborlists` has
            # checked that the flattened atom count fits it.
            offset = first * nat
            for chunks, (pairs, shift) in zip(per_threshold_chunks, searched):
                chunks.append(
                    (pairs.idx_i + offset, pairs.idx_j + offset, shift)
                )

        for chunks in per_threshold_chunks:
            fragments_i, fragments_j, shifts = map(list, zip(*chunks))
            # Only the fragment lists hold the pairs, so that joining them
            # frees each one.
            chunks.clear()
            per_threshold_pairs.append(
                (fragments_i, fragments_j, torch.cat(shifts))
            )

    dd: DD = {"device": positions.device, "dtype": positions.dtype}
    with stage("pad to capacity"):
        return tuple(
            _pad_to_capacity(
                fragments_i,
                fragments_j,
                n_systems * nat,
                cutoff,
                skin,
                capacity,
                minimum,
                structure.positions,
                is_real,
                dd,
                shift_raw=shift,
                lattice=structure.lattice,
                periodic_axes=structure.periodic,
            )
            for cutoff, (fragments_i, fragments_j, shift), minimum in zip(
                cutoffs, per_threshold_pairs, min_capacity
            )
        )


@contextlib.contextmanager
def _outside_transforms(structure: Structure) -> Generator[Structure]:
    """
    Run a build with the ``jacrev``/``grad`` layers of ``torch.func`` set
    aside, on a structure whose tensors are unwrapped from them.

    A list is index data and carries no gradient. Under ``jacrev`` the
    tensors a build creates (tile indices, masks) would be wrapped like its
    inputs, and the native search cannot read a wrapped tensor, so the
    build runs as plain eager code on the values underneath. A ``vmap``
    layer cannot be set aside: the size of the list depends on the data,
    which a batched tensor does not have.

    Yields
    ------
    Structure
        ``structure`` without the grad-tracking wrappers of its tensors.

    Raises
    ------
    RuntimeError
        A tensor of ``structure`` is batched by ``torch.func.vmap``.
    """
    fields = ("numbers", "positions", "lattice", "periodic")
    tensors = {n: getattr(structure, n) for n in fields}

    if any(t is not None and is_vmapped(t) for t in tensors.values()):
        raise RuntimeError(
            "A neighbour list cannot be built inside `torch.func.vmap`: its "
            "size depends on the data. Build the list(s) outside `vmap` (at "
            "a common `capacity` for lists that are stacked) and pass them "
            "in."
        )

    with without_transforms():
        unwrapped = {
            n: unwrap_primal(t) for n, t in tensors.items() if t is not None
        }
        if all(unwrapped[n] is tensors[n] for n in unwrapped):
            yield structure
            return

        yield structure.replace(**unwrapped)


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
    cell with a ghost pool of its periodic images (:func:`._ghost_pool`)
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

    with _outside_transforms(structure) as plain:
        build = (
            _build_batched_neighborlists
            if plain.numbers.ndim > 1
            else _build_single_neighborlists
        )
        return build(
            plain,
            cutoffs,
            tile=tile,
            skin=skin,
            capacity=capacity,
            min_capacity=min_capacity or (0,) * len(cutoffs),
            distance_kernel=distance_kernel,
            stage=stage,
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

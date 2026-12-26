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
Neighbour-list pair evaluation
==============================

Consumer-side primitives for evaluating differentiable pairwise quantities
over a built :class:`.list.NeighborList`:

- :class:`PairGeometry` prepares flattened coordinates (optionally padded with
  one phantom zero atom and phantom zero cell for padded list slots) and active
  lattice columns once per evaluation, exposing a three-argument
  :meth:`PairGeometry.distance_squared`.
- :func:`sum_over_neighborlist` walks a neighbour list in memory-bounded
  chunks (with ``mode="graph"`` or checkpointed ``mode="recompute"``) and
  accumulates per-pair contributions into one value per atom.
- Low-level index helpers (:func:`gather_index`, :func:`gather_index_dtype`,
  :func:`gather_rows`, :func:`add_rows`) hide PyTorch-version quirks (``int32``
  backward support from 2.8 and compiled derivatives of ``index_select`` and
  ``index_add``) behind one seam.

Everything in this module is pure, fixed-shape tensor algebra with no
``.item()`` or data-dependent control flow, so it composes with autograd to
any order, ``vmap``, ``jacrev``, ``jacfwd``, and ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.utils.checkpoint

from .._version import __tversion__
from ..autograd._runtime import traced_derivatives
from ..autograd.checks import in_transform
from ..io.structure import Structure
from ..tools import is_compiling
from ..typing import Tensor
from ._index import check_native_code
from .cell import active_lattice

if TYPE_CHECKING:
    from .list import NeighborList

__all__ = [
    "NeighborListMode",
    "PairGeometry",
    "add_rows",
    "gather_index",
    "gather_index_dtype",
    "gather_rows",
    "sum_over_neighborlist",
]

NeighborListMode = Literal["graph", "recompute"]
"""
How :func:`sum_over_neighborlist` evaluates chunks of a
:class:`.list.NeighborList`: ``"graph"`` keeps every chunk's intermediates for
backward; ``"recompute"`` checkpoints each chunk so memory stays bounded by one
chunk.
"""

_VALID_MODES: tuple[NeighborListMode, ...] = ("graph", "recompute")


def validate_neighborlist_mode(mode: NeighborListMode) -> None:
    """
    Check how a neighbour list is to be evaluated.

    Parameters
    ----------
    mode : NeighborListMode
        ``"graph"`` or ``"recompute"``.

    Raises
    ------
    ValueError
        The mode is unknown.
    """
    if mode not in _VALID_MODES:
        raise ValueError(
            "`mode` must be either 'graph' or 'recompute', got "
            f"'{mode}'. 'recompute' checkpoints the pair loop and is not "
            "compatible with `vmap`, which raises `RuntimeError: You "
            "tried to vmap over _NoopSaveInputs`."
        )


# The sparse pair loop evaluates a neighbour list in chunks of this many pairs
# (see `_chunk_size`). Unchunked, it materialises a dozen pair-sized
# temporaries. On CPU, a buffer beyond glibc's 32 MiB mmap threshold is fresh
# memory on every call, and its first-touch page faults cost more than the
# arithmetic. A chunk instead stays in cache and reuses the same memory.
#
# The devices need different sizes because a chunk costs them different things.
# On a GPU every chunk pays a dozen kernel launches, and must be large enough
# to fill the device: 131_072 pairs is about 2x slower there than the optimum
# near 524_288; the curve is flat towards larger chunks (1_048_576 is
# 1.07-1.2x off), so the GPU value errs on the large side.
#
# On CPU, 131_072 pairs is 1 MiB per float64 pair array, which stays
# cache-resident for a single thread. With multiple OpenMP threads, a fixed
# 131_072-pair chunk splits multi-million-pair lists into dozens of tiny chunks
# and hundreds of OpenMP barriers, causing eager multi-threaded execution to
# anti-scale. Scaling `_CHUNK_SIZE_CPU_PER_THREAD` by `torch.get_num_threads()`
# keeps ~1 MiB per float64 array per thread while cutting barrier overhead
# linearly with thread count. Capping at `_CHUNK_SIZE_CPU_MAX` (2_097_152
# pairs, 16 MiB per float64 array) keeps every single pair temporary below
# glibc's 32 MiB mmap threshold and bounds peak chunk memory to ~160 MiB (~10
# live pair temporaries in float64) even on high-core-count CPUs and in
# `mode="recompute"`.
_CHUNK_SIZE_CPU_PER_THREAD = 131_072
_CHUNK_SIZE_CPU_MAX = 2_097_152
_CHUNK_SIZE_GPU = 1_048_576


def _chunk_size(
    like: Tensor, *, capacity: int, mode: NeighborListMode = "graph"
) -> int:
    """
    Pair entries per chunk of the pair loop on ``like``'s device.

    In ``"graph"`` mode under ``torch.compile``, returns ``max(capacity, 1)``
    so the compiler fuses the pair kernel as a single chunk. Otherwise, on CPU,
    scales ``_CHUNK_SIZE_CPU_PER_THREAD`` by :func:`torch.get_num_threads`,
    capped at ``_CHUNK_SIZE_CPU_MAX`` (or falls back to
    ``_CHUNK_SIZE_CPU_PER_THREAD`` while tracing ``mode="recompute"``, since
    Dynamo does not trace ``get_num_threads``).
    """
    if mode == "graph" and is_compiling():
        # The compiler fuses the pair kernel itself; a chunk loop would only
        # be unrolled into a longer compile and a slower result.
        return max(capacity, 1)

    if like.device.type != "cpu":
        return _CHUNK_SIZE_GPU

    if is_compiling():
        return _CHUNK_SIZE_CPU_PER_THREAD

    return min(
        _CHUNK_SIZE_CPU_PER_THREAD * torch.get_num_threads(),
        _CHUNK_SIZE_CPU_MAX,
    )


# Whether the backward pass of `index_select` and `index_add` (and the
# batching rules of `vmap`, `jacrev` and `jacfwd`) accept an `int32` index.
# Before PyTorch 2.8 they thread it through `gather`, which raises
# `gather(): Expected dtype int64 for index`. A plain Python constant, read
# when a consumer runs, so it never becomes part of a traced graph.
_INT32_INDEX_BACKWARD = __tversion__ >= "2.8.0"


# `torch.compile(torch.func.jacrev(f))` returns wrong gradients (every output
# row is the sum of the rows, not the row of its own input) for an `f` that
# calls `Tensor.index_select`, on PyTorch 2.5 to 2.13 (2.14 is correct). Plain
# `torch.compile`, eager `jacrev` and `jacfwd` are fine, and so is `table[idx]`.
# Read when a consumer runs, like `_INT32_INDEX_BACKWARD`.
_COMPILED_INDEX_SELECT_JACREV_BUG = __tversion__ < "2.14.0"


def _row_index(index: Tensor, rows: Tensor) -> Tensor:
    """
    ``index`` as ``gather`` and ``scatter_add`` need it to address whole rows
    of ``rows``.
    """
    index = index.long().reshape(-1, *[1] * (rows.ndim - 1))
    return index.expand(-1, *rows.shape[1:])


def _traces_beyond_gradient(x: Tensor) -> bool:
    """
    Whether ``torch.compile`` traces more than a function of ``x`` and its
    gradient: a higher or forward-mode derivative, or a mapped function.

    Derivatives of a pullback by its cotangent are not visible if
    ``torch.func.vjp`` has already returned (see
    :func:`~tad_mctc.autograd.reject_nested_derivatives`).
    """
    if not is_compiling():
        return False

    traced = traced_derivatives(x)
    return (
        traced.autograd_ops
        or traced.nested > 1
        or "Jvp" in traced.layers
        or "Vmap" in traced.layers
    )


def gather_rows(table: Tensor, index: Tensor) -> Tensor:
    """
    ``table.index_select(0, index)``, but with other operations for compiled
    derivatives that need them.

    Some compiled derivatives of an ``index_select`` are wrong (the causes are
    in PyTorch, not here): before PyTorch 2.14 the one by ``jacrev``, for which
    ``table[index]`` is right, and in all versions those for which
    :func:`add_rows` needs ``scatter_add``. They need its counterpart ``gather``.
    ``index_select`` is kept everywhere else: on CUDA the backward pass of
    advanced indexing sorts all indices, and on CPU its gather is several times
    slower.

    Parameters
    ----------
    table : Tensor
        The values to gather from, indexed along dimension 0.
    index : Tensor
        One-dimensional indices, as :func:`gather_index` returns them.

    Returns
    -------
    Tensor
        ``(len(index), *table.shape[1:])``.
    """
    if _traces_beyond_gradient(table):
        return table.gather(0, _row_index(index, table))
    if _COMPILED_INDEX_SELECT_JACREV_BUG and is_compiling():
        return table[index]
    return table.index_select(0, index)


def add_rows(total: Tensor, index: Tensor, rows: Tensor) -> Tensor:
    """
    ``total.index_add(0, index, rows)``, but ``scatter_add`` for compiled
    derivatives beyond a gradient.

    Native code adds up the wrong rows if an ``index_add`` starts from zeros
    that have no memory of their own: those that all rows of a Jacobian or
    ``vmap`` share (before PyTorch 2.14), or those that stand for a missing
    tangent (PyTorch 2.16 raises an error instead). ``index_select`` is
    affected, too, since its derivative is such a sum, and so is
    ``table[index]`` in forward mode before PyTorch 2.14. ``scatter_add`` and
    ``gather`` are the derivatives of each other and not affected, but with
    several threads, a compiled ``scatter_add`` is slower.

    Two problems of native code before PyTorch 2.14 remain. It can read the
    sums of several systems too early, whatever the operation. A function with
    its own sums over a list therefore has to call
    :meth:`.list.NeighborList.check_compatible`, which raises an error in this
    case. And derivatives of a pullback by its cotangent are wrong if
    ``torch.func.vjp`` has already returned, since they are not visible here:
    ``_, pull = vjp(f, x); jacrev(pull)(v)``.

    Parameters
    ----------
    total : Tensor
        Start value of the sums. Not changed.
    index : Tensor
        Row of ``total`` that each row is added to, as :func:`gather_index`
        returns them.
    rows : Tensor
        Rows to add, shape ``(len(index), *total.shape[1:])``.

    Returns
    -------
    Tensor
        The sums, same shape as ``total``.
    """
    if _traces_beyond_gradient(rows):
        return total.scatter_add(0, _row_index(index, rows), rows)
    return total.index_add(0, index, rows)


def gather_index_dtype() -> torch.dtype:
    """
    Index dtype accepted by every gather and its backward pass.

    Returns
    -------
    torch.dtype
        ``torch.int32`` where its backward pass is supported, else
        ``torch.int64``.
    """
    return torch.int32 if _INT32_INDEX_BACKWARD else torch.int64


def gather_index(index: Tensor) -> Tensor:
    """
    A slice of a neighbour list's (``int32``) atom indices, in a dtype
    that every index operation and its backward pass accept.

    On PyTorch 2.8 and later this is ``index`` itself: an ``int32`` slice
    of a list is a view, so autograd keeps it for the backward pass
    without a copy. Before 2.8 it is ``index.long()``, a new ``int64``
    tensor. ``.long()`` is always correct; this only avoids the copy where
    PyTorch allows it. Call it on a chunk, never on a whole list.

    Parameters
    ----------
    index : Tensor
        Atom indices, ``int32`` or ``int64``.

    Returns
    -------
    Tensor
        ``index`` itself, or an ``int64`` copy on PyTorch before 2.8.
    """
    if _INT32_INDEX_BACKWARD:
        return index
    return index.long()


@dataclass(frozen=True)
class PairGeometry:
    """
    Prepared coordinates and cell geometry for evaluating pairs of a
    :class:`.list.NeighborList` (molecular or periodic, single or batched).

    Construct once per structure evaluation via :meth:`from_positions` or
    :meth:`from_structure`, then call :meth:`distance_squared` per pair chunk:

    - Flattens batched coordinates ``(..., nat, 3)`` into contiguous ``(x, y, z)``
      columns once so the backward pass of ``unbind`` runs once and CPU
      ``int32`` gathers stay fast.
    - When ``pad_phantom=True``, appends one constant zero atom at index
      ``total_atoms`` (and one zero cell for per-system lattices) so padded
      slots of a :class:`.list.NeighborList` stay in bounds without leaking
      gradients.
    - Masks inactive lattice rows via :func:`~tad_mctc.neighbor.cell.active_lattice`
      and pre-permutes per-system lattices into contiguous ``(3, 3, n_systems)``
      columns once.
    """

    columns: tuple[Tensor, Tensor, Tensor]
    shared_lattice: Tensor | None
    system_lattice_columns: Tensor | None
    atoms_per_system: int

    @classmethod
    def from_positions(
        cls,
        positions: Tensor,
        *,
        lattice: Tensor | None = None,
        periodic: Tensor | None = None,
        atoms_per_system: int | None = None,
        pad_phantom: bool = False,
    ) -> PairGeometry:
        """
        Prepare pair geometry from Cartesian coordinates and optional cell.

        Parameters
        ----------
        positions : Tensor
            Atomic coordinates of shape ``(..., nat, 3)`` (or already
            flattened ``(total_atoms, 3)`` if ``atoms_per_system`` is given).
        lattice : Tensor | None, optional
            Cell vectors as rows, shape ``(3, 3)`` or ``(..., 3, 3)``.
        periodic : Tensor | None, optional
            Boolean periodicity mask, required whenever ``lattice`` is set.
        atoms_per_system : int | None, optional
            Atoms per system in a batch; defaults to ``positions.shape[-2]``.
        pad_phantom : bool, optional
            Append one zero phantom atom (and phantom cell when per-system
            lattices are present) for consumers walking padded list slots.
            Defaults to ``False``.

        Returns
        -------
        PairGeometry
            The prepared geometry.

        Raises
        ------
        ValueError
            A tensor has the wrong shape, or ``lattice`` is given without
            ``periodic``.
        """
        if positions.ndim < 2 or positions.shape[-1] != 3:
            raise ValueError(
                "Expected `positions` of shape `(..., nat, 3)`, got "
                f"{tuple(positions.shape)}."
            )

        nat = (
            positions.shape[-2]
            if atoms_per_system is None
            else atoms_per_system
        )
        flat = positions.reshape(-1, 3)
        if pad_phantom:
            flat = torch.cat([flat, flat.new_zeros(1, 3)])

        shared_lattice: Tensor | None = None
        system_lattice_columns: Tensor | None = None
        if lattice is not None:
            if periodic is None:
                raise ValueError(
                    "`periodic` mask is required whenever `lattice` is "
                    "provided."
                )
            cells = active_lattice(lattice, periodic).reshape(-1, 3, 3)
            if cells.shape[0] == 1:
                shared_lattice = cells[0]
            else:
                if pad_phantom:
                    cells = torch.cat([cells, cells.new_zeros(1, 3, 3)])
                system_lattice_columns = cells.permute(1, 2, 0).contiguous()

        x, y, z = (column.contiguous() for column in flat.unbind(-1))
        return cls(
            columns=(x, y, z),
            shared_lattice=shared_lattice,
            system_lattice_columns=system_lattice_columns,
            atoms_per_system=nat,
        )

    @classmethod
    def from_structure(
        cls,
        structure: Structure,
        *,
        pad_phantom: bool = False,
    ) -> PairGeometry:
        """
        Prepare pair geometry from a structure.

        Parameters
        ----------
        structure : Structure
            Single or batched structure.
        pad_phantom : bool, optional
            Append a zero phantom atom, see :meth:`from_positions`. Defaults to
            ``False``.

        Returns
        -------
        PairGeometry
            The prepared geometry.
        """
        return cls.from_positions(
            structure.positions,
            lattice=structure.lattice,
            periodic=structure.periodic,
            pad_phantom=pad_phantom,
        )

    def distance_squared(
        self, idx_i: Tensor, idx_j: Tensor, shift: Tensor
    ) -> Tensor:
        """
        Squared distance from atom ``idx_i`` to the image of atom ``idx_j``
        at ``shift``, for each pair in a list or chunk.

        Each coordinate is gathered from its own ``(total_atoms,)`` column
        via :func:`gather_rows`, avoiding both CPU ``int32`` row-gather
        backward overhead and the slow length-3 reduction of ``.sum(-1)``.

        Parameters
        ----------
        idx_i, idx_j : Tensor
            Atom indices of each pair, shape ``(n,)``.
        shift : Tensor
            Integer image shift of each pair, shape ``(n, 3)``.

        Returns
        -------
        Tensor
            Squared distances of shape ``(n,)``.
        """
        # A no-op on PyTorch 2.8 and later; before, it widens the chunk (or
        # the real entries) it is handed, never a whole stored list.
        idx_i = gather_index(idx_i)
        idx_j = gather_index(idx_j)

        # Reuse freshly gathered chunk buffers in place during eager execution
        # outside transforms; `torch.compile` fuses out-of-place ops on its
        # own, and functorch / forward-AD can fail or alias on in-place ops.
        in_place = not in_transform()
        if in_place:
            x, y, z = (
                gather_rows(column, idx_j).sub_(gather_rows(column, idx_i))
                for column in self.columns
            )
        else:
            x, y, z = (
                gather_rows(column, idx_j) - gather_rows(column, idx_i)
                for column in self.columns
            )

        # The translation of each pair's lattice shift, one column at a time:
        # `sum_m shift[m] * cell[m, k]` for k = x, y, z. Chained `addcmul`
        # avoids `(n, 3)` temporaries while keeping full differentiability in
        # `lattice`.
        entry: Callable[[int, int], Tensor] | None = None
        if self.shared_lattice is not None:
            # One `(3, 3)` cell for every pair: nine scalars.
            shared = self.shared_lattice

            def _shared_entry(m: int, k: int) -> Tensor:
                return shared[m, k]

            entry = _shared_entry
        elif self.system_lattice_columns is not None:
            # Each pair takes the cell of its own system: nine `(n,)` columns.
            sys_cols = self.system_lattice_columns
            system = torch.div(
                idx_i, max(self.atoms_per_system, 1), rounding_mode="trunc"
            )

            def _system_entry(m: int, k: int) -> Tensor:
                return gather_rows(sys_cols[m, k], system)

            entry = _system_entry

        if entry is not None:
            shift_0, shift_1, shift_2 = (
                step.to(x.dtype) for step in shift.unbind(-1)
            )
            if in_place:
                for axis, diff in enumerate((x, y, z)):
                    diff.addcmul_(shift_0, entry(0, axis))
                    diff.addcmul_(shift_1, entry(1, axis))
                    diff.addcmul_(shift_2, entry(2, axis))
            else:
                translated = []
                for axis, diff in enumerate((x, y, z)):
                    diff = torch.addcmul(diff, shift_0, entry(0, axis))
                    diff = torch.addcmul(diff, shift_1, entry(1, axis))
                    diff = torch.addcmul(diff, shift_2, entry(2, axis))
                    translated.append(diff)

                x, y, z = translated

        # Sum three columns explicitly: `(diff**2).sum(-1)` over an axis of
        # length 3 is ~10x slower on CPU.
        if in_place:
            # `x.mul_(x)` overwrites `x`, which autograd saves for `d(x^2)/dx =
            # 2x`, so it only runs under `no_grad`. With grad enabled,
            # accumulate into a fresh `x * x` buffer (`addcmul_` backward is
            # slower on CPU than `add_(y * y)`).
            if not torch.is_grad_enabled():
                return x.mul_(x).addcmul_(y, y).addcmul_(z, z)

            return (x * x).add_(y * y).add_(z * z)

        return x * x + y * y + z * z


def sum_over_neighborlist(
    nbl: NeighborList,
    pair_contributions: Callable[
        [Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]
    ],
    positions: Tensor,
    *,
    mode: NeighborListMode = "graph",
) -> Tensor:
    """
    Sum a per-pair quantity over a :class:`.list.NeighborList` into one value
    per atom, in chunks of the list's pair slots that bound the memory.

    This is the generic pair reduction behind sparse coordination numbers and
    any other per-atom pair sum (dispersion coordination numbers, pairwise
    energies, ...): the caller supplies only the physics of a chunk of pairs.

    Consumption is pure, fixed-shape tensor algebra (given a
    ``pair_contributions`` that is): no ``nonzero``, no ``.item()``, no
    data-dependent control flow, so it survives autograd to any order,
    ``vmap`` and ``torch.compile(fullgraph=True)`` (mode ``"graph"``).

    Parameters
    ----------
    nbl : NeighborList
        The pre-built neighbour list to sum over. A batch is summed as one
        flat system, atom ``i`` of system ``b`` being ``b * nat + i``.
    pair_contributions : Callable
        ``pair_contributions(idx_i, idx_j, mask, shift) -> (to_i, to_j)``,
        called on one chunk of the list's slots: index, mask and shift
        tensors of shape ``(n,)``, ``(n,)``, ``(n,)`` and ``(n, 3)``. It
        returns the ``(n,)`` amounts that the pair adds to atom ``idx_i``
        and to atom ``idx_j`` (the same tensor twice for a symmetric
        quantity). Slots where ``mask`` is ``False`` are padding, which
        point at the phantom atom ``positions.shape[0]``: the function
        must give them zero, and may look the phantom atom up (e.g. via a
        :class:`PairGeometry` built with ``pad_phantom=True``). The indices
        come as :func:`gather_index` returns them: the list's ``int32``
        on PyTorch 2.8 and later, ``int64`` before.
    positions : Tensor
        Cartesian coordinates of the flattened batch, ``(total_atoms, 3)``.
        Sets the device, the dtype, ``total_atoms``, and the chunk size (the
        guaranteed at-least-one chunk call to ``pair_contributions`` keeps
        the result attached to the autograd graph on empty lists).
    mode : NeighborListMode, optional
        ``"graph"`` keeps every chunk's intermediates for the backward
        pass; ``"recompute"`` checkpoints each chunk and recomputes it
        there instead, so that memory stays at one chunk (not compatible
        with ``torch.compile``). Defaults to ``"graph"``.

    Returns
    -------
    Tensor
        The per-atom sums, shape ``(total_atoms,)``.

    Raises
    ------
    ValueError
        If ``mode`` is unknown or ``positions`` does not have shape
        ``(total_atoms, 3)``.
    RuntimeError
        If PyTorch before 2.14 would generate wrong or crashing native code,
        see :meth:`.list.NeighborList.check_compatible`.
    """
    validate_neighborlist_mode(mode)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError(
            "Expected flattened `positions` of shape `(total_atoms, 3)`, got "
            f"{tuple(positions.shape)}."
        )

    check_native_code(nbl.numbers_shape, positions.device)

    total_atoms = positions.shape[0]

    capacity = nbl.idx_i.shape[0]
    chunk = _chunk_size(positions, capacity=capacity, mode=mode)

    # One extra slot for the phantom atom, dropped at the end.
    counts = positions.new_zeros(total_atoms + 1)

    # At least one chunk, empty for a list without pairs, so that the result
    # is still part of the graph of `positions` (with a zero gradient).
    # A `range` over the capacity would fix it as a constant under
    # `torch.compile`, which then recompiles for every new list size. Without
    # one, a single chunk leaves it symbolic, and one graph serves all sizes.
    starts = range(0, capacity, chunk) if capacity > chunk else [0]
    for start in starts:
        stop = min(start + chunk, capacity)

        # The list stores `int32`. From PyTorch 2.8 the slices are used as
        # they are: views, so autograd keeps them for the backward pass at no
        # cost. Before 2.8 the backward pass needs `int64` indices, and
        # `gather_index` widens this slice (never the whole list); every
        # node that uses it then keeps the copy until the backward pass.
        chunk_i = gather_index(nbl.idx_i[start:stop])
        chunk_j = gather_index(nbl.idx_j[start:stop])
        chunk_mask = nbl.mask[start:stop]
        chunk_shift = nbl.shift[start:stop]

        if mode == "recompute":
            # Recomputed in the backward pass instead of stored, so memory
            # stays at one chunk.
            checkpoint_fn = torch.utils.checkpoint.checkpoint
            to_i, to_j = (
                checkpoint_fn(  # pyright: ignore[reportGeneralTypeIssues]
                    pair_contributions,
                    chunk_i,
                    chunk_j,
                    chunk_mask,
                    chunk_shift,
                    use_reentrant=False,
                )
            )
        else:
            to_i, to_j = pair_contributions(
                chunk_i, chunk_j, chunk_mask, chunk_shift
            )

        # Out of place, `index_add` copies all of `counts` per call, which
        # for a large system costs more than the pair kernel itself. In
        # place is not possible inside `torch.func` or `torch.compile`.
        if in_transform():
            counts = add_rows(counts, chunk_i, to_i)
            counts = add_rows(counts, chunk_j, to_j)
        else:
            counts.index_add_(0, chunk_i, to_i)
            counts.index_add_(0, chunk_j, to_j)

    return counts[:total_atoms]

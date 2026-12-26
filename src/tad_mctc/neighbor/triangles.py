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
Triangles
=========

The triangles of a neighbour list, for a three-body term: three atoms (or
images of atoms) of which each two are a pair of the list. They are not
stored. :class:`Triangles` holds an index of the pairs of the list, linear
in their number, from which a consumer enumerates the triangles in chunks
while it evaluates them (:meth:`Triangles.chunk`), and finds the slots of
their three sides, so that what depends on a pair (distance, coefficient,
radii) is formed once per slot and only looked up per triangle.

A point is an atom with an image shift, ``(atom, shift)``, and points are
ordered by atom, then by shift (a shift is larger than another if the first
non-zero component of the difference is positive). Each pair of the list
stands for the pair in both directions (see
:class:`~tad_mctc.neighbor.list.NeighborList`), and enters the index once,
from its smaller point, the *centre*, to its larger one. The candidates of a
centre are the pairs of its entries, and every triangle, up to a common
lattice translation, has exactly one smallest point: it is a candidate of
exactly one centre, once. A candidate is a triangle if its closing side is a
pair of the list, too, which it finds by a binary search of the entries'
keys.

The number of triangles per atom grows as the sixth power of the cutoff (at
a fixed density, in three dimensions), so they are never stored: the index is
linear in the number of pairs, and a chunk of candidates is decoded from it
as the consumer needs it, also again in the backward pass, inside a
checkpoint.

The index has a fixed shape as long as the list's capacity and the number
of candidates, rounded up (or given, see :meth:`Triangles.build`), do not
change: across rebuilds over a molecular dynamics, a compiled consumer is
not traced again. Its evaluation is fixed-shape tensor algebra (a
``searchsorted`` decodes a chunk of candidates), so it survives ``vmap``
and ``torch.compile(fullgraph=True)``. Only the build is data dependent.

The index is pure index math over the pairs: no three-body physics, which
is the consumer's (e.g. the Axilrod-Teller-Muto dispersion term; one form of
it has an optional native evaluation, :mod:`tad_mctc.neighbor.atm`). It can also
be built from bare pairs of other points than atoms
(:meth:`Triangles.from_pairs`), e.g. of clusters of atoms.

It replaces the triple list of earlier versions (``TripleList``,
``TripleIndex``, ``TripleChunk`` and ``triples_from_neighborlist`` of
``tad_mctc.neighbor.triples``), which stored the triples: build
:meth:`Triangles.build` from the list instead, and evaluate the triples
chunk by chunk, from :meth:`Triangles.chunk`.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import torch
from torch.utils import _pytree as pytree

from ..autograd.checks import is_vmapped
from ..autograd.unwrap import outside_transforms
from ..batch.sorting import rank_in_groups
from ..io.structure import Structure
from ..tree import Node, child, context
from ..tree.utils import combine
from ..typing import Tensor
from ._backends import native as _native
from ._index import (
    IDX_DTYPE,
    bucket_capacity,
    check_index_range,
    convert_broadcast_child,
    encode_pair_key,
    encode_shift,
    shift_base,
)
from .list import NeighborList

__all__ = ["TriangleChunk", "Triangles"]

_PAD_KEY = torch.iinfo(torch.int64).max
"""Sentinel key stored in padding entries of :attr:`Triangles.key`."""


class TriangleChunk(NamedTuple):
    """
    A chunk of candidate triangles ``(c, j, k)``, the centre ``c`` their
    smallest point and ``j`` smaller than ``k``, with their three sides as
    entries of the index: entry ``e`` is the slot ``Triangles.slot[e]`` of
    the list, so values of the slots, permuted to the entries once, are
    looked up directly. A candidate that is not a triangle of the list, or
    only fills the chunk, is not `valid`, and its sides are arbitrary
    entries, also padding slots of the list (e.g. at zero distance): a
    differentiable consumer replaces the values of its sides before any
    singular operation, not only masks its result, whose gradient would
    otherwise be NaN.

    Each side's entry runs from its smaller point to its larger one, so the
    closing side's from ``j`` to ``k``, and its shift is the difference of
    the shifts of the other two. An entry's direction need not be that of
    its slot of the list, which stores each pair in one direction of its
    own. For directed values of the slots (e.g. displacement vectors): the
    entry runs as its slot exactly if the slot's first atom is the entry's
    :attr:`~Triangles.centre` and, for a pair of an atom with its own image
    (both atoms the same), the slot's shift is forward, as the entry's is;
    otherwise in reverse, with the negated shift.
    """

    idx_c: Tensor
    """``(n,)``, the atom of the smallest point, the centre."""
    idx_j: Tensor
    """``(n,)``, the atom of the second point."""
    idx_k: Tensor
    """``(n,)``, the atom of the third point."""
    side_cj: Tensor
    """``(n,)``, entry of the side from the centre to ``j``."""
    side_ck: Tensor
    """``(n,)``, entry of the side from the centre to ``k``."""
    side_jk: Tensor
    """``(n,)``, entry of the closing side, from ``j`` to ``k``."""
    valid: Tensor
    """``(n,)``, whether the candidate is a triangle of the list."""


class Triangles(Node):
    """
    The triangles of the pairs of a neighbour list, as an index of its pairs
    (see the module docstring), linear in the number of pairs, with a fixed
    number of candidate triangles, :attr:`capacity`.

    Valid exactly as long as the list is: at the positions it was built
    from, the list holds every pair within ``cutoff + skin``, so the
    triangles are all triples with all three sides within that reach, and
    while no atom has moved by more than ``skin / 2`` (see :meth:`stale`),
    all with all sides within ``cutoff``. A consumer masks them at its own
    cutoff by the distances of their sides.

    The shift ``s`` of an entry is held as one integer, its *code*
    ``(s0 * base + s1) * base + s2``. With digits of at most
    ``(base - 1) / 2`` in magnitude, the code is unique, linear (the shift
    between two entries is the difference of their codes) and positive
    exactly if the shift is forward. The base is twice as wide as the shifts
    of the list, so that the difference of two of them still has a code.

    A frozen :class:`~tad_mctc.tree.Node` of integer index data, without a
    gradient. Built by :meth:`build`. Slots and atoms are ``int32``, as in
    the list; codes, keys and candidates ``int64``, and so are the atoms and
    entries of a chunk.

    Attributes
    ----------
    pairs : NeighborList | None
        The list, ``None`` for an index built from bare pairs (see
        :meth:`from_pairs`).
    slot : Tensor
        ``(n_slot,)``, the slot of the list of each entry, sorted by
        :attr:`key`. ``n_slot`` is the capacity of the list; the entries
        beyond its real pairs are padding.
    centre, other : Tensor
        ``(n_slot,)``, the atoms of the smaller and the larger point of each
        entry.
    code : Tensor
        ``(n_slot,)``, the code of the shift of :attr:`other` relative to
        :attr:`centre`; zeros (one, viewed) for a molecule.
    key : Tensor
        ``(n_slot,)``, the key of each entry, increasing, by centre, then
        other atom, then shift; the largest ``int64`` for padding.
    first : Tensor
        ``(n_slot + 1,)``, the number of the first candidate of each entry:
        the candidates of an entry are its pairs with the following entries
        of its centre. The last element is the number of candidates.
    base : Tensor
        Scalar, the base of the codes, one for a molecule.
    capacity : int
        The number of candidate triangles a consumer enumerates, at least
        the real ones; not the capacity of the list (its slots). More than
        the triangles: a candidate whose closing side is not in the list is
        none (in a solid, about half of them).
    n_point : int
        The number of atoms (or other points) the pairs are between.
    periodic : bool
        Whether the pairs have image shifts.
    """

    pairs: NeighborList | None = child()
    slot: Tensor = child()
    centre: Tensor = child()
    other: Tensor = child()
    code: Tensor = child()
    key: Tensor = child()
    first: Tensor = child()
    base: Tensor = child()
    capacity: int = context()
    n_point: int = context()
    periodic: bool = context()

    @property
    def entry_shape(self) -> tuple[int, ...]:
        """Leading shape of per-entry pair tensors ``(n_entry,)``."""
        return (int(self.slot.shape[-1]),)

    @classmethod
    @torch.no_grad()
    def build(
        cls, nbl: NeighborList, *, capacity: int | None = None
    ) -> Triangles:
        """
        The index of the triangles of `nbl`. Data dependent, so eagerly,
        outside any transform.

        A list of the systems of a batch stacked along a leading dimension
        (see :func:`~tad_mctc.neighbor.list.split_by_system`) gives the
        index of each system, stacked in the same way, at one capacity: for
        ``vmap`` over the systems. It is built at once, not system by
        system.

        Parameters
        ----------
        nbl : NeighborList
            The list, or the stacked lists of the systems of a batch.
        capacity : int | None, optional
            The number of candidate triangles to enumerate (of every
            system), fixed, e.g. to keep the shapes over a molecular
            dynamics. Defaults to their number (of the system with the
            most), rounded up to a sixteenth of its power of two.

        Returns
        -------
        Triangles
            The index, or the stacked indices of the systems.

        Raises
        ------
        ValueError
            If `capacity` is smaller than the number of candidates, or
            positive for a list without slots, or the points or slots
            cannot be numbered with 32-bit integers, or the pairs with
            64-bit ones.
        """
        stacked = nbl.idx_i.dim() == 2
        if stacked:
            # each system's atoms are numbered from zero
            n_system, n_slot = nbl.idx_i.shape
            n_point = nbl.numbers_shape[-1]
        else:
            n_system, n_slot = 1, nbl.idx_i.shape[0]
            n_point = math.prod(nbl.numbers_shape)

        # the real pairs, by their flat slot `system * n_slot + slot`
        real = nbl.mask.reshape(-1).nonzero().squeeze(-1)
        system = torch.div(real, n_slot, rounding_mode="floor")
        shift = None
        if nbl.periodic:
            shift = nbl.shift.reshape(-1, 3).index_select(0, real)

        fields, capacity = _index(
            nbl.idx_i.reshape(-1).index_select(0, real),
            nbl.idx_j.reshape(-1).index_select(0, real),
            shift,
            slot=real - system * n_slot,  # the slot of each pair in its system
            system=system,
            n_system=n_system,
            n_point=n_point,
            n_slot=n_slot,
            capacity=capacity,
        )

        return cls._from_fields(
            fields,
            pairs=nbl,
            capacity=capacity,
            n_point=n_point,
            periodic=shift is not None,
            stacked=stacked,
        )

    @classmethod
    def _from_fields(
        cls,
        fields: dict[str, Tensor],
        *,
        pairs: NeighborList | None,
        capacity: int,
        n_point: int,
        periodic: bool,
        stacked: bool,
    ) -> Triangles:
        """Build a single or stacked :class:`Triangles` from `_index` fields."""
        first_pairs = (
            pytree.tree_map(lambda t: t[0], pairs)
            if stacked and pairs is not None
            else pairs
        )
        index = cls(
            pairs=first_pairs,
            **_row(fields, 0),
            capacity=capacity,
            n_point=n_point,
            periodic=periodic,
        )
        if not stacked:
            return index

        # Stacked, `index` is that of system 0, whose leaves are replaced by
        # those of all systems: constructing the stack directly would check
        # it against the shapes of the index of one system.
        leaves = {f".{name}": value for name, value in fields.items()}
        if pairs is not None:
            for path, leaf in pytree.tree_flatten_with_path(pairs)[0]:
                leaves[".pairs" + pytree.keystr(path)] = leaf
        return combine(leaves, index)

    @classmethod
    @torch.no_grad()
    def from_pairs(
        cls,
        idx_i: Tensor,
        idx_j: Tensor,
        shift: Tensor | None,
        *,
        n_point: int,
        capacity: int | None = None,
        n_slot: int | None = None,
        system: Tensor | None = None,
        n_system: int = 1,
    ) -> Triangles:
        """
        The index of the triangles of bare pairs ``(idx_i, idx_j, shift)``,
        each stored once (see :class:`~tad_mctc.neighbor.list.NeighborList`),
        e.g. of clusters of atoms rather than of atoms. :attr:`slot` then
        numbers the given pairs (of each system).

        The entries beyond the pairs are padding, as those of a list's
        empty slots: slot, centre and other zero, never a side of a
        candidate.

        Parameters
        ----------
        idx_i, idx_j : Tensor
            The two points of each pair, ``(n,)``.
        shift : Tensor | None
            The image shift of each pair, ``(n, 3)``, ``None`` without.
        n_point : int
            The number of points (of each system).
        capacity : int | None, optional
            See :meth:`build`.
        n_slot : int | None, optional
            The number of entries (of every system), at least that of the
            pairs, fixed, e.g. to keep the shapes over a molecular
            dynamics. Defaults to the number of pairs (of the system with
            the most), rounded up as the capacity is.
        system : Tensor | None, optional
            The system of each pair, ``(n,)``, for the index of each system
            of a batch, stacked along a leading dimension as :meth:`build`
            gives them for stacked lists (for ``vmap``); the points of each
            system are numbered from zero. ``None`` for one system.
        n_system : int, optional
            The number of systems, with `system`. Defaults to one.

        Returns
        -------
        Triangles
            The index, or the stacked indices of the systems, without a
            list.

        Raises
        ------
        TypeError
            If the points, shifts or systems are not integers.
        ValueError
            If a point is not in ``[0, n_point)`` or a system not in
            ``[0, n_system)``, the pairs (of a system) are more than `n_slot`,
            or see :meth:`build`.
        """
        _check_pairs(
            idx_i, idx_j, shift, system, n_point=n_point, n_system=n_system
        )
        stacked = system is not None
        if system is None:
            most = idx_i.shape[0]
            system = torch.zeros(most, dtype=torch.long, device=idx_i.device)
            slot = torch.arange(most, device=idx_i.device)
        else:
            # by system, as the index stores them, in the given order within
            # each, which the slots number
            order = torch.argsort(system, stable=True)
            idx_i, idx_j, system = idx_i[order], idx_j[order], system[order]
            if shift is not None:
                shift = shift[order]

            counts = torch.bincount(system, minlength=n_system)
            most = int(counts.max()) if counts.numel() else 0
            slot = rank_in_groups(system, counts)

        if n_slot is None:
            n_slot = bucket_capacity(most)
        elif n_slot < most:
            raise ValueError(
                f"{most} pairs (of a system) do not fit into {n_slot} slots."
            )

        fields, capacity = _index(
            idx_i,
            idx_j,
            shift,
            slot=slot,
            system=system,
            n_system=n_system,
            n_point=n_point,
            n_slot=n_slot,
            capacity=capacity,
        )
        return cls._from_fields(
            fields,
            pairs=None,
            capacity=capacity,
            n_point=n_point,
            periodic=shift is not None,
            stacked=stacked,
        )

    def chunk(
        self, start: int, size: int, *, compact: bool = False
    ) -> TriangleChunk:
        """
        The candidates ``start`` to ``start + size``, fixed in shape: tensor
        algebra on the index, which survives ``vmap`` and
        ``torch.compile(fullgraph=True)``. Those beyond the real candidates,
        also beyond :attr:`capacity`, are not `valid`. On a CPU, the native
        extension decodes them if :func:`._backends.native.is_available` is true
        (including under ``vmap`` and ``torch.compile``), value for value the
        same.

        Parameters
        ----------
        start, size : int
            The first candidate and the number of candidates.
        compact : bool, optional
            Only the triangles among the candidates, all `valid`, in the
            order of the candidates. Their number depends on the data, so
            eagerly only, not under ``vmap`` or ``torch.compile``. On a
            CPU, the native extension decodes them if it is requested and
            loads (see :mod:`tad_mctc.neighbor._backends.native`), with the same
            result. Defaults to ``False``.

        Returns
        -------
        TriangleChunk
            The candidates, with their sides as entries.

        Raises
        ------
        ValueError
            If `start` or `size` is negative, or `size` positive for an
            index without entries.
        """
        if start < 0 or size < 0:
            raise ValueError(
                f"A chunk needs a non-negative 'start' and 'size', not "
                f"{start} and {size}."
            )

        n_entry = self.slot.shape[-1]
        if n_entry == 0 and size > 0:
            raise ValueError(
                "An index without entries has no candidates: only an empty "
                "chunk."
            )

        c, j, k, a, b, s, valid = decode_candidates(
            *self._raw_fields(),
            n_point=self.n_point,
            start=start,
            size=size,
            compact=compact,
        )
        if valid is None:
            valid = torch.ones_like(c, dtype=torch.bool)
        return TriangleChunk(c, j, k, a, b, s, valid)

    def _raw_fields(
        self,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor, Tensor]:
        """
        Raw index tensors ``(first, centre, other, code, key, base)``
        with ``code`` set to ``None`` for non-periodic indices.
        """
        return (
            self.first,
            self.centre,
            self.other,
            self.code if self.periodic else None,
            self.key,
            self.base,
        )

    @functools.cached_property
    def _n_code(self) -> int:
        """Shift-code radix ``base ** 3`` (``1`` for non-periodic indices)."""
        return _shift_code_count(
            self.base, self.code if self.periodic else None
        )

    def _kernel_args(
        self,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor, int, int]:
        """Unpacked index arguments for native CPU and CUDA Triton kernels."""
        return (
            self.first,
            self.centre,
            self.other,
            self.code if self.periodic else None,
            self.key,
            self.n_point,
            self._n_code,
        )

    @functools.cached_property
    def centre_offsets(self) -> tuple[Tensor, int]:
        """
        CSR offsets ``(n_point + 1,)`` of the real entries per centre
        (padding entries excluded) and the maximum real degree per centre.

        Computed lazily on first access and cached on this index; copies
        created by :meth:`to`, :meth:`replace`, or pytree unflattening
        recompute from their own tensors.
        """
        if self.centre.dim() != 1:
            raise ValueError(
                "centre_offsets is only defined for a single Triangles index, "
                f"not a stacked one of shape {tuple(self.centre.shape)}."
            )
        real = self.key != _PAD_KEY
        owner = torch.where(real, self.centre.long(), self.n_point)
        points = torch.arange(
            self.n_point + 1, device=owner.device, dtype=owner.dtype
        )
        begin = torch.searchsorted(owner, points)
        counts = begin[1:] - begin[:-1]
        most = int(counts.max().item()) if counts.numel() > 0 else 0
        return begin, most

    def _pair_weights(self, grad: Tensor) -> Tensor | None:
        """
        Per-entry weights ``(n_entry,)`` when every pair's two endpoints
        share one finite weight in `grad`, else ``None``.
        """
        if self.centre.numel() == 0:
            return grad.new_ones((0,))

        weight = grad.index_select(0, self.centre)
        other = grad.index_select(0, self.other)
        if not bool(((weight == other) & torch.isfinite(weight)).all()):
            return None

        return weight

    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        zero_trailing = () if (name == "code" and not self.periodic) else None
        return convert_broadcast_child(
            self, name, value, device, dtype, zero_trailing=zero_trailing
        )

    def check_compatible(self, structure: Structure, cutoff: float) -> None:
        """
        Check that the list can be used for a structure and a cutoff.

        See :meth:`~tad_mctc.neighbor.list.NeighborList.check_compatible`.

        Parameters
        ----------
        structure : Structure
            Structure the list is used with.
        cutoff : float
            Real-space cutoff of the consumer.

        Raises
        ------
        ValueError
            The list does not match the structure or does not cover the cutoff.
        RuntimeError
            ``torch.compile`` is used with its default backend before PyTorch
            2.14, and the code is a forward-mode derivative or, on the CPU, for
            several systems (a batch or ``vmap``). It could crash or be wrong.
        """
        self._list().check_compatible(structure, cutoff)

    def stale(self, structure: Structure) -> Tensor:
        """
        Whether the list, and with it this index, should be rebuilt.

        See :meth:`~tad_mctc.neighbor.list.NeighborList.stale`.

        Parameters
        ----------
        structure : Structure
            Current state of the structure the list was built from.

        Returns
        -------
        Tensor
            Scalar boolean tensor.
        """
        return self._list().stale(structure)

    def _list(self) -> NeighborList:
        if self.pairs is None:
            raise TypeError(
                "An index built from bare pairs (`Triangles.from_pairs`) has "
                "no neighbour list."
            )
        return self.pairs


def _decode_candidates_torch(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    *,
    n_point: int,
    start: int,
    size: int,
    compact: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """Pure-PyTorch candidate decoding (fixed-shape or compacted)."""
    last = max(centre.shape[-1] - 1, 0)
    if compact and first.device.type == "cpu":
        # Repeat each entry for its candidates in the chunk. Only the entries
        # from `lo` to `hi` have some, so that the costs of a chunk do not grow
        # with the index. The number of candidates depends on the data. On a
        # GPU, this is not faster than the search.
        stop = start + size
        lo = max(int(torch.searchsorted(first, start, right=True)) - 1, 0)
        hi = int(torch.searchsorted(first, stop, right=True))
        count = first[lo : hi + 1].clamp(start, stop).diff()
        a = torch.repeat_interleave(count) + lo
        flat = torch.arange(start, start + a.shape[0], device=first.device)
    else:
        # The entry whose candidates hold `flat`: the last one starting at or
        # before it. Entries without candidates start where the next one does,
        # and `right=True` passes them.
        flat = torch.arange(start, start + size, device=first.device)
        a = (torch.searchsorted(first, flat, right=True) - 1).clamp(0, last)

    b = (a + 1 + flat - first.index_select(0, a)).clamp(0, last)
    j = other.index_select(0, a).long()
    k = other.index_select(0, b).long()
    # The closing side, from `j` to `k`: entries of a centre are sorted by
    # their other point, so `(j, S_j) < (k, S_k)`, and the side is already
    # from its smaller point with shift `S_k - S_j`, by linearity of codes.
    shift = (
        code.index_select(0, b) - code.index_select(0, a)
        if code is not None
        else None
    )
    want = encode_pair_key(j, k, shift, n_point, base**3)
    s = torch.searchsorted(key, want).clamp(0, last)
    valid = (flat < first[-1]) & (key.index_select(0, s) == want)
    if compact:
        keep = valid.nonzero().squeeze(-1)
        a = a.index_select(0, keep)
        b = b.index_select(0, keep)
        s = s.index_select(0, keep)
        c = centre.index_select(0, a).long()
        j = j.index_select(0, keep)
        k = k.index_select(0, keep)
        return c, j, k, a, b, s, None
    c = centre.index_select(0, a).long()
    return c, j, k, a, b, s, valid


def _shift_code_count(base: Tensor, code: Tensor | None) -> int:
    """Number of distinct shift codes for ``code``, or ``1`` for a molecule."""
    return int(base.item()) ** 3 if code is not None else 1


def native_decode_available(first: Tensor) -> bool:
    """
    Whether native CPU triangle decoding can run for ``first``.

    Parameters
    ----------
    first : Tensor
        First candidate of each entry, see :attr:`Triangles.first`.

    Returns
    -------
    bool
        ``True`` on the CPU with the native extension loaded.
    """
    return first.device.type == "cpu" and _native.is_available()


def _triangles_native(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    *,
    n_point: int,
    start: int,
    size: int,
) -> Tensor | None:
    """
    Native OpenMP compact triangle decoding, or ``None`` to fall back to
    PyTorch (off CPU, under ``vmap``, or when the extension is unavailable).
    """
    if first.device.type != "cpu" or is_vmapped(first):
        return None

    module, _ = _native.load()
    if module is None:
        return None

    with outside_transforms((first, centre, other, code, key, base)) as (
        plain_first,
        plain_centre,
        plain_other,
        plain_code,
        plain_key,
        plain_base,
    ):
        n_code = _shift_code_count(plain_base, plain_code)
        return module.triangles_cpu(
            plain_first,
            plain_centre,
            plain_other,
            plain_code,
            plain_key,
            n_point,
            n_code,
            start,
            size,
        )


# `SymInt`: compiled code does not depend on the size of the index.
@torch.library.custom_op(
    "tad_mctc::triangle_candidates",
    mutates_args=(),
    schema=(
        "(Tensor first, Tensor centre, Tensor other, Tensor? code, "
        "Tensor key, Tensor base, SymInt n_point, SymInt start, SymInt size) "
        "-> (Tensor, Tensor)"
    ),
)
def _triangle_candidates(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[Tensor, Tensor]:
    """Fixed-shape native candidate decoding for ``vmap`` and ``torch.compile``."""
    module, _ = _native.load()
    assert module is not None, "checked by the caller"
    return module.triangle_candidates_cpu(
        first,
        centre,
        other,
        code,
        key,
        n_point,
        _shift_code_count(base, code),
        start,
        size,
    )


@_triangle_candidates.register_fake
def _(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[Tensor, Tensor]:
    return first.new_empty((6, size)), first.new_empty(size, dtype=torch.bool)


@_triangle_candidates.register_vmap
def _(
    info: Any,
    in_dims: tuple[int | None, ...],
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[tuple[Tensor, Tensor], tuple[int, int]]:
    if info.batch_size == 0:
        return (
            first.new_empty((0, 6, size)),
            first.new_empty((0, size), dtype=torch.bool),
        ), (0, 0)

    def system(t: Tensor | None, dim: int | None, i: int) -> Tensor | None:
        return t if t is None or dim is None else t.select(dim, i)

    tensors = (first, centre, other, code, key, base)
    rows, valid = zip(
        *(
            _triangle_candidates(
                *(system(t, d, i) for t, d in zip(tensors, in_dims[:6])),
                n_point,
                start,
                size,
            )
            for i in range(info.batch_size)
        )
    )
    return (torch.stack(rows), torch.stack(valid)), (0, 0)


def decode_candidates(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    *,
    n_point: int,
    start: int,
    size: int,
    compact: bool = False,
    use_native: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """
    Decode a range of candidate triangles from raw index tensors.

    Uses the native CPU extension when available.

    Parameters
    ----------
    first : Tensor
        First candidate of each entry, see :class:`Triangles`.
    centre, other : Tensor
        Atoms of each entry, see :class:`Triangles`.
    code : Tensor | None
        Shift code of each entry, ``None`` for a molecule.
    key : Tensor
        Sorted key of each entry.
    base : Tensor
        Base of the shift codes.
    n_point : int
        Number of points.
    start : int
        First candidate.
    size : int
        Number of candidates.
    compact : bool, optional
        Return only the triangles instead of all candidates. The length then
        depends on the data, so this works eagerly only; otherwise the shapes
        are fixed, which is safe under ``vmap`` and ``torch.compile``. Defaults
        to ``False``.
    use_native : bool | None, optional
        Whether to use the native extension. Defaults to ``None``, i.e.,
        whenever it is available.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]
        Points ``c``, ``j`` and ``k`` of each triangle, the entries of its sides
        ``cj``, ``ck`` and ``jk``, and the boolean mask of the candidates that
        are triangles (``None`` if ``compact``).
    """
    native_ok = (
        native_decode_available(first) if use_native is None else use_native
    )
    if native_ok:
        if compact:
            native = _triangles_native(
                first,
                centre,
                other,
                code,
                key,
                base,
                n_point=n_point,
                start=start,
                size=size,
            )
            if native is not None:
                c, j, k, a, b, s = native
                return c, j, k, a, b, s, None
        else:
            rows, valid = _triangle_candidates(
                first, centre, other, code, key, base, n_point, start, size
            )
            c, j, k, a, b, s = rows.unbind(0)
            return c, j, k, a, b, s, valid

    return _decode_candidates_torch(
        first,
        centre,
        other,
        code,
        key,
        base,
        n_point=n_point,
        start=start,
        size=size,
        compact=compact,
    )


def _check_pairs(
    idx_i: Tensor,
    idx_j: Tensor,
    shift: Tensor | None,
    system: Tensor | None,
    *,
    n_point: int,
    n_system: int,
) -> None:
    """
    Raise unless bare pairs are integers, between points below `n_point` and
    in systems below `n_system`: the key of a pair to a larger point or system
    could be that of another pair.
    """
    for name, values in (
        ("idx_i", idx_i),
        ("idx_j", idx_j),
        ("shift", shift),
        ("system", system),
    ):
        if values is not None and (
            values.is_floating_point()
            or values.is_complex()
            or values.dtype == torch.bool
        ):
            raise TypeError(f"'{name}' must be integers, not {values.dtype}.")

    if idx_i.numel() == 0:
        return

    ends = (idx_i.min(), idx_j.min(), idx_i.max(), idx_j.max())
    low_i, low_j, high_i, high_j = torch.stack(ends).tolist()
    if min(low_i, low_j) < 0 or max(high_i, high_j) >= n_point:
        raise ValueError(
            f"The points of the pairs must be in [0, {n_point}), not "
            f"[{min(low_i, low_j)}, {max(high_i, high_j)}]."
        )

    if system is None:
        return

    low, high = torch.stack(torch.aminmax(system)).tolist()
    if low < 0 or high >= n_system:
        raise ValueError(
            f"The systems of the pairs must be in [0, {n_system}), not "
            f"[{low}, {high}]."
        )


def _index(
    idx_i: Tensor,
    idx_j: Tensor,
    shift: Tensor | None,
    *,
    slot: Tensor,
    system: Tensor,
    n_system: int,
    n_point: int,
    n_slot: int,
    capacity: int | None,
) -> tuple[dict[str, Tensor], int]:
    """
    The fields of the index of the pairs ``(idx_i, idx_j, shift)`` of each
    of `n_system` systems, every one ``(n_system, ...)``, and the capacity.
    `system` is the system of each pair, in increasing order, and `slot` the
    value the index stores for it; the points of each system are numbered
    from zero, below `n_point`.
    """
    # The list stores narrow integers; the keys need 64 bits.
    idx_i, idx_j, slot, system = (
        t.long() for t in (idx_i, idx_j, slot, system)
    )
    device = idx_i.device
    n_pair = idx_i.shape[0]
    if n_slot == 0 and capacity:
        raise ValueError(
            f"The list has no slots, and no candidate triangles to fill the "
            f"'capacity' of {capacity}."
        )

    base = 1
    code = None
    if shift is not None:
        shift = shift.long()
        # Room for the difference of two shifts of the list.
        base = shift_base(int(shift.abs().max().item())) if n_pair else 1
        code = encode_shift(shift, base)

    n_code = base**3
    span = n_point * n_point * n_code
    check_index_range(max(n_point, n_slot), "point/slot")
    if n_system * span >= 2**63:
        raise ValueError(
            f"The pairs of {n_point} atoms with shifts of up to "
            f"{(base - 1) // 4} cells cannot be numbered with 64-bit "
            "integers; fold the positions into the cell before building "
            "the list."
        )

    # From the smaller point: `i < j`, or `i == j` with a forward shift
    # (an entry of an atom with itself has a non-zero one).
    flip = idx_i > idx_j
    if code is not None:
        flip = flip | ((idx_i == idx_j) & (code < 0))
        code = torch.where(flip, -code, code)
    centre = torch.where(flip, idx_j, idx_i)
    other = torch.where(flip, idx_i, idx_j)

    # By system, then by key; the systems are already in order.
    key = encode_pair_key(centre, other, code, n_point, n_code)
    order = torch.argsort(system * span + key)
    key, centre, other, slot = (
        values[order] for values in (key, centre, other, slot)
    )
    if code is not None:
        code = code[order]

    # The entries of a centre are consecutive; entry `a` of a centre of
    # degree `d` pairs with the `d - 1 - a` entries after it.
    group = system * n_point + centre
    degree = torch.bincount(group, minlength=n_system * n_point)
    count = degree[group] - 1 - rank_in_groups(group, degree)

    # The entries of each system, from the first, padded to `n_slot`. For
    # one system, they already are in order, from the first.
    if n_system == 1:

        def padded(values: Tensor, fill: int) -> Tensor:
            # not `pad`, whose fill is a float: the largest key is not one
            rest = values.new_full((n_slot - values.shape[0],), fill)
            return torch.cat([values, rest])[None]

    else:
        rank = rank_in_groups(
            system, torch.bincount(system, minlength=n_system)
        )

        def padded(values: Tensor, fill: int) -> Tensor:
            out = values.new_full((n_system, n_slot), fill)
            out[system, rank] = values
            return out

    first = torch.cumsum(padded(count, 0), dim=-1)
    first = torch.cat([first.new_zeros(n_system, 1), first], dim=-1)

    total = int(first[:, -1].max().item())
    if capacity is None:
        capacity = bucket_capacity(total)
    elif capacity < total:
        raise ValueError(
            f"The list has {total} candidate triangles, more than the "
            f"'capacity' of {capacity}."
        )

    fields = {
        "slot": padded(slot.to(IDX_DTYPE), 0),
        "centre": padded(centre.to(IDX_DTYPE), 0),
        "other": padded(other.to(IDX_DTYPE), 0),
        "code": (
            padded(code, 0)
            if code is not None
            else idx_i.new_zeros(1, 1).expand(n_system, n_slot)
        ),
        "key": padded(key, _PAD_KEY),
        "first": first,
        "base": torch.full((n_system,), base, device=device),
    }
    return fields, capacity


def _row(fields: dict[str, Tensor], i: int) -> dict[str, Any]:
    """The fields of system `i`."""
    return {name: value[i] for name, value in fields.items()}

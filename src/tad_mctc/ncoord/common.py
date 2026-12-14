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
Coordination number: Common helpers
===================================

A :class:`.CNModel` is a frozen value object holding everything one
coordination-number variant needs (the counting function and its
parameters, cutoff, radii and electronegativity tables, pair weight and
CN cap), so that ``cn_d3``, ``cn_d4``, ... (see ``ncoord/d3.py`` etc.) are
instances rather than separate hard-coded functions. A different variant
is obtained with :meth:`.CNModel.replace`, never a subclass.

One call, :meth:`.CNModel.__call__`, evaluates a molecule or a cell. Two
kernels sit behind it, chosen by how pairs are enumerated: the dense sum
over all pairs and their periodic images (:func:`_cn_dense`) and the sum
over a padded, pre-built neighbour list (:func:`_cn_sparse`). Each computes
its pair distances and sums the result; cutoff masking and safe distances
are shared (:func:`_masked_distance`).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal, NamedTuple

import torch
import torch.utils.checkpoint

from ..autograd import in_transform
from ..batch import real_pairs
from ..data import en as eneg
from ..data import radii
from ..data.table import resolve_table
from ..io.structure import Structure
from ..neighbor import (
    active_lattice,
    gather_index,
    gather_index_dtype,
    gather_rows,
    pair_distance_squared_from_columns,
    position_columns,
    split_lattice,
)
from ..neighbor.images import (
    PeriodicShifts,
    build_periodic_shifts,
    wrap_to_central_cell,
)
from ..neighbor.list import NeighborList
from ..tools import is_compiling
from ..tree import Node, child, context
from ..typing import CountingFunction, PairWeightFunction, TableFunction, Tensor
from . import defaults
from .count import ErfCount

__all__ = [
    "CNModel",
    "NeighborListMode",
    "cut_coordination_number",
    "sum_over_neighborlist",
]

NeighborListMode = Literal["graph", "recompute"]
"""How :meth:`CNModel.__call__` evaluates a :class:`.NeighborList`, see its
``mode`` argument."""

# The sparse kernel evaluates its neighbour list in chunks of this many
# pairs (see `_chunk_size`). Unchunked, it materialises a dozen pair-sized
# temporaries. On CPU, a buffer beyond glibc's 32 MiB mmap threshold is
# fresh memory on every call, and its first-touch page faults cost more
# than the arithmetic. A chunk instead stays in cache and reuses the same
# memory.
#
# The devices need different sizes because a chunk costs them different
# things. On a GPU every chunk pays a dozen kernel launches, and must be
# large enough to fill the device: 131_072 pairs is about 2x slower there
# than the optimum near 524_288; the curve is flat towards larger chunks
# (1_048_576 is 1.07-1.2x off), so the GPU value errs on the large side.
#
# On CPU, 131_072 pairs is 1 MiB per float64 pair array, which stays
# cache-resident for a single thread. With multiple OpenMP threads, a fixed
# 131_072-pair chunk splits multi-million-pair lists into dozens of tiny
# chunks and hundreds of OpenMP barriers, causing eager multi-threaded
# execution to anti-scale. Scaling `_CHUNK_SIZE_CPU_PER_THREAD` by
# `torch.get_num_threads()` keeps ~1 MiB per float64 array per thread while
# cutting barrier overhead linearly with thread count. Capping at
# `_CHUNK_SIZE_CPU_MAX` (2_097_152 pairs, 16 MiB per float64 array) keeps
# every single pair temporary below glibc's 32 MiB mmap threshold and bounds
# peak chunk memory to ~160 MiB (~10 live pair temporaries in float64) even
# on high-core-count CPUs and in `mode="recompute"`.
_CHUNK_SIZE_CPU_PER_THREAD = 131_072
_CHUNK_SIZE_CPU_MAX = 2_097_152
_CHUNK_SIZE_GPU = 1_048_576


def _chunk_size(
    like: Tensor, *, capacity: int, mode: NeighborListMode = "graph"
) -> int:
    """
    Pair entries per chunk of the pair loop on ``like``'s device.

    In ``"graph"`` mode under ``torch.compile``, returns ``max(capacity, 1)``
    so the compiler fuses the pair kernel as a single chunk. Otherwise, on
    CPU, scales ``_CHUNK_SIZE_CPU_PER_THREAD`` by
    :func:`torch.get_num_threads`, capped at ``_CHUNK_SIZE_CPU_MAX`` (or
    falls back to ``_CHUNK_SIZE_CPU_PER_THREAD`` while tracing
    ``mode="recompute"``, since Dynamo does not trace ``get_num_threads``).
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


def _species(numbers: Tensor) -> Tensor:
    """
    Map atomic numbers to per-element table indices, treating padding as
    atomic number 1.

    Padding atoms (``numbers == 0``) look up element 1, not 0: ``rcov[0]
    == 0`` makes ``r0**norm_exp`` non-differentiable, so table Jacobians
    would turn non-finite even though the padded pairs are masked out by
    ``real_pairs`` regardless of which species they resolve to here.
    """
    return torch.where(numbers == 0, 1, numbers)


def _validate_mode(
    mode: NeighborListMode, pairs: PeriodicShifts | NeighborList | None
) -> None:
    """
    The checks :meth:`CNModel.__call__` adds on top of ``check_compatible``:
    ``mode`` is a known value, and anything but ``"graph"`` has a
    :class:`.NeighborList` to apply to. It reads plain Python values, so it
    is safe under ``vmap`` and ``torch.compile``.
    """
    if mode not in ("graph", "recompute"):
        raise ValueError(
            "`mode` must be either 'graph' or 'recompute', got "
            f"'{mode}'. 'recompute' checkpoints the pair loop and is not "
            "compatible with `vmap`, which raises `RuntimeError: You "
            "tried to vmap over _NoopSaveInputs`."
        )

    if mode == "recompute" and not isinstance(pairs, NeighborList):
        raise ValueError(
            "`mode='recompute'` chunks the pair loop of a neighbour list; "
            "pass a `NeighborList` as `pairs`."
        )


class CNModel(Node):
    """
    One coordination-number variant, as a value.

    A variant (``cn_d3``, ``cn_d4``, ...) differs from another only in
    data: the counting function and its parameters, cutoff, radii and
    electronegativity tables, pair weight and CN cap. This class holds
    that data and is itself the callable that computes the coordination
    number, so ``cn_d3(structure)`` keeps working. A different variant is
    obtained with :meth:`replace` (``cn_d4.replace(cutoff=40.0)``), never
    a subclass.

    A frozen :class:`~tad_mctc.tree.Node`: a model is a value, compared and
    hashed by identity, because comparing the tensor fields would raise. A
    tensor in ``cn_max``, ``rcov`` or ``en``—or inside a
    :class:`~tad_mctc.tree.Node` passed as ``count`` or ``pair_weight`` (such
    as :class:`~tad_mctc.ncoord.count.ErfCount` or
    :class:`~tad_mctc.ncoord.d4.D4ENWeight`)—is a pytree leaf, so it moves
    with :meth:`to` and can be differentiated or batched with ``torch.func``.
    A table function, plain callable or Python number is static; plain
    callables are compared by identity in the pytree context.

    Parameters
    ----------
    count : CountingFunction
        Pair counting callable, ``(r, r0) -> Tensor``, such as
        :class:`~tad_mctc.ncoord.count.ErfCount`,
        :class:`~tad_mctc.ncoord.count.ExpCount`,
        :class:`~tad_mctc.ncoord.count.GFN2Count`, or a custom function.
        Parameters stored on a :class:`~tad_mctc.tree.Node` callable become
        pytree leaves.
    cutoff : float, optional
        Real-space cutoff. A hard, Python-level mask, so it is never
        differentiated.
    cn_max : Tensor | float | int | None, optional
        ``None`` (default) means no cap. Otherwise the smooth cap from
        :func:`cut_coordination_number`, applied after the sum. A scalar,
        like mctc-lib's ``cut``: a per-atom cap raises. A tensor is moved
        to the coordination number's device and dtype, so it can be
        differentiated.
    rcov, en : Tensor | TableFunction, optional
        Per-element tables, indexed by atomic number (entry 0 is the
        dummy). Either a :class:`~tad_mctc.typing.TableFunction` such as
        :func:`tad_mctc.data.radii.COV_D3` or a :class:`Tensor`, resolved
        on the input's device and dtype at call time. ``en`` is only read
        when ``pair_weight`` is set.
    pair_weight : PairWeightFunction | None, optional
        ``(en_i, en_j) -> Tensor``, elementwise and broadcastable: the
        weight on atom ``j``'s count as it is added to ``cn[i]``. Accepts
        either a :class:`~tad_mctc.tree.Node` callable (such as
        :class:`~tad_mctc.ncoord.d4.D4ENWeight` or
        :class:`~tad_mctc.ncoord.eeq.ENDifference`) or a plain function.
    """

    count: CountingFunction = child()
    cutoff: float = context(default=25.0)
    cn_max: Tensor | float | int | None = child(default=None)
    rcov: Tensor | TableFunction = child(default=radii.COV_D3)
    en: Tensor | TableFunction = child(default=eneg.PAULING)
    pair_weight: PairWeightFunction | None = child(default=None)

    def _validate(self) -> None:
        # Checked once when the model is built. `replace()` builds through
        # `__init__`, so every variant is checked too, also under `vmap`
        # where `cn_max` is a 0-d tensor per lane.
        if isinstance(self.cn_max, Tensor) and self.cn_max.ndim != 0:
            raise ValueError(
                "`cn_max` must be a scalar (0-d tensor); a per-atom cap is not "
                f"supported (got shape {tuple(self.cn_max.shape)})."
            )

    def __call__(
        self,
        structure: Structure,
        pairs: PeriodicShifts | NeighborList | None = None,
        *,
        mode: NeighborListMode = "graph",
    ) -> Tensor:
        """
        Compute the coordination number of one ``Structure`` or a batch of
        them (``structure.numbers.ndim > 1``).

        ``pairs`` says how the atom pairs are enumerated. A molecule
        (``structure.lattice is None``) and a cell are both handled; the
        structure decides which.

        - ``None`` (default): all pairs. A molecule needs no preparation.
          For a cell, periodic shifts are built from ``structure.lattice`` and
          ``structure.periodic`` at ``self.cutoff`` on every call, under
          ``torch.no_grad()``, so it follows the lattice as it changes
          (NPT, cell relaxation). Its shape is data-dependent, so for a
          cell this default does not work under ``torch.func.vmap``,
          ``jacrev`` over ``structure.lattice`` or ``torch.compile``.
        - :class:`~tad_mctc.neighbor.images.PeriodicShifts`: all pairs, over
          periodic shifts built ahead of time by
          :func:`~tad_mctc.neighbor.images.build_periodic_shifts`.
          Nothing data-dependent remains, so this works under ``vmap``,
          ``jacrev`` and ``torch.compile(fullgraph=True)``, also over
          ``structure.lattice``. A system that needs fewer image rings than
          a shared table has the extra shifts masked out.
        - :class:`~tad_mctc.neighbor.list.NeighborList`: only the listed
          pairs, memory ``O(n_pairs)`` instead of ``O(nat**2)``. Building
          the list is data-dependent (``nonzero``, Python-level padding), so
          build it once with
          :func:`~tad_mctc.neighbor.list.build_neighborlist` from the same
          ``structure`` and reuse it. Consuming it is fixed-shape tensor
          algebra, so it works under autograd of any order, ``vmap`` and
          ``torch.compile(fullgraph=True)``. Its pairs are masked at
          ``self.cutoff`` again, so a list built with extra skin (or for a
          larger cutoff shared with another model) never changes the
          result. A batched ``structure`` needs a list built from that
          same batch. ``structure.lattice`` supplies the image shifts of a
          periodic list, so differentiating with respect to it sees the
          argument, not a build-time snapshot.

        Parameters
        ----------
        structure : Structure
            The system(s) to evaluate. For a ``PeriodicShifts`` it must have
            a lattice; for a ``NeighborList``, the structure the list was
            built from.
        pairs : PeriodicShifts | NeighborList | None, optional
            How pairs are enumerated, see above.
        mode : NeighborListMode, optional
            How a ``NeighborList`` is evaluated. Both modes walk the list
            in fixed-size chunks. ``"graph"`` (default) keeps every
            chunk's intermediates for the backward pass, memory
            ``O(n_pairs)`` under autograd, and works with ``vmap``,
            ``fullgraph`` compilation and any derivative order. Under
            ``torch.compile`` it evaluates the list as one chunk, which
            the compiler fuses. ``"recompute"`` wraps each chunk in
            :func:`torch.utils.checkpoint.checkpoint`, so the backward
            pass also holds only one chunk at a time. It supports any
            derivative order, but **not** ``vmap``. Anything but
            ``"graph"`` needs a ``NeighborList`` as ``pairs``.

        Returns
        -------
        Tensor
            Coordination numbers, shape ``(..., nat)``.

        Raises
        ------
        ValueError
            ``mode`` is unknown, or is ``"recompute"`` without a
            ``NeighborList``; or ``pairs`` is not compatible with
            ``structure`` and this model's ``cutoff`` (see
            :meth:`~tad_mctc.neighbor.images.PeriodicShifts.check_compatible`
            and :meth:`~tad_mctc.neighbor.list.NeighborList.check_compatible`).
        """
        _validate_mode(mode, pairs)
        if pairs is not None:
            pairs.check_compatible(structure, self.cutoff)

        pos = structure.positions
        model = self.to(device=pos.device, dtype=pos.dtype)
        rcov = resolve_table(model.rcov, pos)
        en = (
            resolve_table(model.en, pos)
            if model.pair_weight is not None
            else None
        )

        if isinstance(pairs, NeighborList):
            cn = _cn_sparse(
                structure.numbers,
                pos,
                rcov=rcov,
                en=en,
                count=model.count,
                pair_weight=model.pair_weight,
                cutoff=model.cutoff,
                nbl=pairs,
                lattice=structure.lattice,
                periodic=structure.periodic,
                mode=mode,
            )
        else:
            images = _dense_images(structure, pairs, cutoff=model.cutoff)
            cn = _cn_dense(
                structure.numbers,
                images,
                rcov=rcov,
                en=en,
                count=model.count,
                pair_weight=model.pair_weight,
                cutoff=model.cutoff,
            )

        if model.cn_max is None:
            return cn

        return cut_coordination_number(cn, model.cn_max)


def _masked_distance(
    distance_squared: Tensor,
    valid: Tensor,
    cutoff: float,
) -> tuple[Tensor, Tensor]:
    """
    Cutoff mask and safe Euclidean distances with finite ``sqrt`` derivatives.

    Masking before ``sqrt`` avoids infinite derivatives at ``distance_squared
    == 0`` (self-pairs and padding slots).
    """
    within_cutoff = valid & (distance_squared <= cutoff**2)
    distance = torch.where(within_cutoff, distance_squared, 1.0).sqrt()
    return within_cutoff, distance


def _masked_pair_counts(
    distance_squared: Tensor,
    rcov_pair_sum: Tensor,
    valid: Tensor,
    *,
    count: CountingFunction,
    cutoff: float,
) -> Tensor:
    """
    The dense pair kernel: the unweighted count of each pair, zero wherever
    the pair is not ``valid`` or lies beyond ``cutoff``.

    All arguments are elementwise and broadcast against each other over the
    ``(..., nat, nat, n_shift)`` pair grid evaluated by :func:`_cn_dense`.

    Parameters
    ----------
    distance_squared : Tensor
        Squared pair distances.
    rcov_pair_sum : Tensor
        Sum of the two atoms' covalent radii.
    valid : Tensor
        ``True`` for a pair that exists: not padding and not an atom with
        itself at the zero shift.
    count : CountingFunction
        Pair counting function, ``(r, r0) -> Tensor``.
    cutoff : float
        Real-space cutoff.

    Returns
    -------
    Tensor
        Masked counts, broadcast shape of the arguments.
    """
    within_cutoff, distance = _masked_distance(distance_squared, valid, cutoff)
    return torch.where(within_cutoff, count(distance, rcov_pair_sum), 0.0)


class _Images(NamedTuple):
    """
    The geometry the dense kernel sums over: every atom paired with every
    periodic image of every atom. A molecule is the special case of one
    zero translation.
    """

    positions: Tensor
    """Cartesian coordinates, ``(..., nat, 3)``. Folded into the central
    cell for a cell (see :func:`_periodic_images`)."""

    translations: Tensor | None
    """Cartesian translation of each image, ``(..., n_shift, 3)``, or
    ``None`` for a molecule, whose single image is the zero translation."""

    valid: Tensor
    """``True`` for the ``(i, j, image)`` entries that are real pairs,
    ``(..., nat, nat, n_shift)`` (``n_shift == 1`` for a molecule)."""


def _molecular_images(numbers: Tensor, positions: Tensor) -> _Images:
    """
    The images of a molecule: the atoms themselves, at a single zero
    translation. Only padding and an atom with itself are not real pairs.
    """
    valid = real_pairs(numbers, mask_diagonal=True).unsqueeze(-1)
    return _Images(positions, None, valid)


def _periodic_images(
    numbers: Tensor,
    positions: Tensor,
    lattice: Tensor,
    shifts: Tensor,
    periodic: Tensor,
) -> _Images:
    """
    The images of a cell, one per entry of ``shifts``.

    Differentiable in ``positions`` and ``lattice``: the fold into the
    central cell only adds integer cell offsets.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers, shape ``(..., nat)``. ``0`` marks batch padding.
    positions : Tensor
        Cartesian coordinates, shape ``(..., nat, 3)``.
    lattice : Tensor
        Lattice vectors as rows, shape ``(..., 3, 3)``, in Bohr.
    shifts : Tensor
        Integer lattice translations, shape ``(n_shift, 3)``, shared by
        every system in ``(...)``, never batched itself.
    periodic : Tensor
        Boolean mask, shape ``(3,)`` or ``(..., 3)``, which axes are
        periodic **per system**. Always each system's own mask, never a
        shared table's (possibly batch-wide) one: folding or translating
        along an axis that is not periodic for a system changes that
        system's physics.

    Returns
    -------
    _Images
        The folded positions, the image translations and the valid pairs.
    """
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
    translations = shifts.to(positions.dtype) @ active_lattice(
        lattice, periodic
    )

    valid = _periodic_valid_pairs(numbers, shifts, periodic)
    return _Images(folded_positions, translations, valid)


def _dense_images(
    structure: Structure, shifts: PeriodicShifts | None, *, cutoff: float
) -> _Images:
    """
    The images for :func:`_cn_dense`: a molecule's own atoms, or a cell's
    images over ``shifts``, built here if not given.
    """
    if structure.lattice is None:
        return _molecular_images(structure.numbers, structure.positions)

    # `Structure` fills in a mask whenever it has a lattice.
    assert structure.periodic is not None
    if shifts is None:
        shifts = build_periodic_shifts(
            structure.lattice, structure.periodic, cutoff
        )
    return _periodic_images(
        structure.numbers,
        structure.positions,
        structure.lattice,
        shifts.shifts,
        structure.periodic,
    )


def _cn_dense(
    numbers: Tensor,
    images: _Images,
    *,
    rcov: Tensor,
    en: Tensor | None,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
    cutoff: float,
) -> Tensor:
    """
    Dense coordination number: every real pair evaluated at every image,
    masked at ``cutoff``. The same kernel serves molecules and cells.

    Batched over a leading ``(...)`` dimension: every intermediate inserts
    its new axes counted from the end of the shape, so no branch on the
    number of batch dimensions is needed. Consuming ``images`` is
    fixed-shape tensor algebra, so this stays differentiable to any order
    and ``vmap``-friendly as long as one shift table covers every batch
    element.

    An atom pairing with its own periodic image (``i == j`` at a non-zero
    shift) is a real pair; only the true self-pair is excluded.

    Distances come from direct position differences, not the quadratic
    expansion ``|x|^2 + |y|^2 - 2 x.y``: the expansion cancels large terms
    and loses about an order of magnitude of ``float32`` accuracy, while
    the difference tensor costs ``O(nat**2 * n_shift)`` memory either way
    once there are images. The neighbour-list path is the low-memory one.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers, shape ``(..., nat)``. ``0`` marks batch padding.
    images : _Images
        Geometry to sum over, see :func:`_molecular_images` and
        :func:`_periodic_images`.
    rcov, en : Tensor | None
        Resolved per-element tables; ``en`` is ``None`` unless
        ``pair_weight`` is set.
    count : CountingFunction
        Pair counting function.
    pair_weight : PairWeightFunction | None
        See :class:`CNModel`.
    cutoff : float
        Real-space cutoff.

    Returns
    -------
    Tensor
        Coordination numbers, shape ``(..., nat)``.
    """
    species = _species(numbers)
    rcov_species = rcov[species]  # (..., nat)
    rcov_pair_sum = rcov_species[..., :, None] + rcov_species[..., None, :]
    rcov_pair_sum = rcov_pair_sum.unsqueeze(-1)  # (..., nat, nat, 1)

    # Entry `(i, j, image)` points from atom `i` to that image of atom `j`.
    positions = images.positions
    pair_vector = positions[..., None, :, :] - positions[..., :, None, :]
    if images.translations is None:
        # The single image is the atom itself: nothing to add, and a view
        # spares a second `(..., nat, nat, 3)` tensor.
        difference = pair_vector.unsqueeze(-2)
    else:
        translations = images.translations[..., None, None, :, :]
        difference = pair_vector[..., None, :] + translations

    distance_squared = (difference * difference).sum(-1)
    del pair_vector, difference

    counts = _masked_pair_counts(
        distance_squared,
        rcov_pair_sum,
        images.valid,
        count=count,
        cutoff=cutoff,
    )

    # Not needed any more; free it before reducing over periodic images.
    del distance_squared

    # Sum over periodic images before applying the shift-independent pair
    # weight so `pair_weight` operates on `(..., nat, nat)` instead of
    # `(..., nat, nat, n_shift)`.
    counts = counts.sum(dim=-1)
    if pair_weight is not None:
        assert en is not None
        en_species = en[species]  # (..., nat)

        # Entry `(i, j)` is what atom `i` receives from atom `j` across all
        # periodic images.
        en_i = en_species[..., :, None]
        en_j = en_species[..., None, :]
        counts = pair_weight(en_i, en_j) * counts

    return counts.sum(dim=-1)


def _periodic_valid_pairs(
    numbers: Tensor, shifts: Tensor, periodic: Tensor
) -> Tensor:
    """
    Which ``(i, j, shift)`` entries of the pair grid :func:`_cn_dense` sums
    over are real pairs: both atoms real, not an atom with itself at the zero
    shift, and no translation along an axis the system is not periodic
    along.

    An atom with its own image at a non-zero shift is a real pair. The
    self-pair test can use the raw ``shifts`` because for ``i == j`` the
    wrap's cell offsets cancel.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers, shape ``(..., nat)``. ``0`` marks batch padding.
    shifts : Tensor
        Integer lattice translations, shape ``(n_shift, 3)``.
    periodic : Tensor
        Periodic axes of each system, shape ``(3,)`` or ``(..., 3)``.

    Returns
    -------
    Tensor
        Boolean mask, shape ``(..., nat, nat, n_shift)``.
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


def _materialize_lut(table: Tensor) -> Tensor:
    """
    Append one unused sentinel entry under ``torch.compile`` so
    TorchInductor materializes the small ``(n_species**2,)`` lookup table as
    a buffer instead of inlining its ``pow`` and pair-weight expressions
    into every pair loop.
    """
    if not is_compiling():
        return table

    return torch.cat([table, table.new_zeros(1)])


def _lut_symmetry(
    pair_weight: PairWeightFunction | None,
) -> Literal["symmetric", "antisymmetric"] | None:
    """
    Return the LUT symmetry tag for known-safe built-in pair weights, or
    ``None`` for unweighted models and custom callables (including subclasses
    that may override ``__call__``).
    """
    return type(pair_weight).__dict__.get("_lut_symmetry")


class _PairWeightLUT(NamedTuple):
    """
    Precomputed flattened ``(n_species, n_species)`` pair-weight table for
    LUT-safe built-in weighting functions.

    Symmetric weights (``w_ji == w_ij``) use ``sign = +1`` and
    antisymmetric weights (``w_ji == -w_ij``) use ``sign = -1``.
    """

    w_ij: Tensor
    sign: Literal[1, -1] = 1


class _DirectPairWeight(NamedTuple):
    """
    Per-atom electronegativities and callable for direct per-pair weight
    evaluation of custom ``pair_weight`` functions.
    """

    en_atoms: Tensor
    fn: PairWeightFunction


class _PairTable(NamedTuple):
    """
    Precomputed flattened ``(n_species, n_species)`` element-pair tables
    shared by all sparse coordination-number models.
    """

    species: Tensor
    """Per-atom species indices, ``(total_atoms + 1,)``, in the index
    dtype returned by :func:`gather_index_dtype`."""

    n_species: int
    """Side length of the flattened ``(n_species, n_species)`` pair tables."""

    rc_mat: Tensor
    """Flattened covalent radius sums ``R_A + R_B``."""

    alpha_mat: Tensor | None
    """Flattened :class:`ErfCount` ``alpha`` table, or ``None`` for other
    counting functions."""

    weights: _PairWeightLUT | _DirectPairWeight | None
    """Pair-weight representation (precomputed LUT for built-ins, direct
    evaluator for custom callables, or ``None`` for unweighted models)."""


def _build_pair_table(
    numbers: Tensor,
    *,
    rcov: Tensor,
    en: Tensor | None,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
) -> _PairTable:
    """
    Precompute flattened ``(n_el, n_el)`` species-pair tables for sparse
    evaluation so pair loops gather ``r0``, ``ErfCount`` ``alpha``, and
    known-safe built-in pair weights by species pair rather than
    recomputing them per pair.

    Custom ``pair_weight`` callables are evaluated per pair on the resolved
    per-atom electronegativities (with padding and the phantom atom mapped to
    species ``1``) rather than on the full ``(n_el, n_el)`` grid, so dummy
    ``Z = 0`` and other absent species cannot introduce non-finite
    derivatives.
    """
    lut_symmetry = _lut_symmetry(pair_weight)
    n_el = (
        rcov.shape[0]
        if lut_symmetry is None or en is None
        else min(rcov.shape[0], en.shape[0])
    )

    # On CPU eager, trim the species-pair table to the largest atomic number
    # present (at least 2 so dummy 0 and phantom H=1 exist). This shrinks the
    # `pow` / weight LUT build by ~50-130x on light-element systems without
    # adding a host sync on CUDA or data-dependent control flow under
    # `torch.compile` / `torch.func`.
    if (
        numbers.device.type == "cpu"
        and numbers.numel() > 0
        and not in_transform()
    ):
        max_z = int(numbers.max())
        n_el = min(n_el, max(max_z, 1) + 1)

    rc = rcov[:n_el]
    rc_sum = (rc[:, None] + rc[None, :]).reshape(-1)

    # Exact type check: subclasses may override `__call__`.
    alpha_mat = (
        _materialize_lut(count._alpha(rc_sum))
        if type(count) is ErfCount
        else None
    )
    rc_mat = _materialize_lut(rc_sum)

    # Append the phantom atom (species 1) at index `total_atoms`.
    atom_species = _species(numbers.to(dtype=gather_index_dtype()))
    species = torch.cat([atom_species, atom_species.new_ones(1)])

    weights: _PairWeightLUT | _DirectPairWeight | None = None
    if pair_weight is not None:
        assert en is not None
        if lut_symmetry is not None:
            en_sub = en[:n_el]
            en_i = en_sub[:, None]
            en_j = en_sub[None, :]
            w_ij = _materialize_lut(pair_weight(en_i, en_j).reshape(-1))
            sign: Literal[1, -1] = -1 if lut_symmetry == "antisymmetric" else 1
            weights = _PairWeightLUT(w_ij, sign=sign)
        else:
            weights = _DirectPairWeight(gather_rows(en, species), pair_weight)

    return _PairTable(
        species=species,
        n_species=n_el,
        rc_mat=rc_mat,
        alpha_mat=alpha_mat,
        weights=weights,
    )


class _PaddedAtoms(NamedTuple):
    """
    Per-atom geometry and species-pair tables of a (flattened) batch for the
    sparse path, with one phantom atom appended at index ``total_atoms``,
    where padded list slots point.

    The phantom's position is a constant with no gradient path back to
    the real atoms, and its species resolves element 1 (see
    :func:`_species`), so a padded slot never contaminates a value or a
    derivative, even before its contribution is masked to zero.
    """

    position_columns: tuple[Tensor, Tensor, Tensor]
    """Cartesian coordinates, split into the ``x``, ``y`` and ``z`` columns
    (``(total_atoms + 1,)`` each) that the pair distances gather from."""

    pair_table: _PairTable
    """Precomputed ``(n_species, n_species)`` species-pair tables."""

    shared_lattice: Tensor | None
    """One ``(3, 3)`` cell used by every pair, or ``None``."""

    system_lattices: Tensor | None
    """One cell per system, ``(n_systems + 1, 3, 3)`` with a phantom cell
    for the phantom atom's system, or ``None``. At most one of the two
    lattice fields is set; neither is for a molecule."""

    atoms_per_system: int
    """Atoms per system in the padded batch, so that atom ``k`` belongs
    to system ``k // atoms_per_system``."""


def _pad_atoms(
    numbers: Tensor,
    positions: Tensor,
    *,
    rcov: Tensor,
    en: Tensor | None,
    lattice: Tensor | None,
    periodic: Tensor | None,
    atoms_per_system: int,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
) -> _PaddedAtoms:
    """
    Build padded atom coordinates, lattice splits, and species-pair tables
    for the sparse path, appending one phantom atom (and phantom cell when
    per-system lattices are present).
    """
    padded_positions = torch.cat([positions, positions.new_zeros(1, 3)])

    shared_lattice, system_lattices = split_lattice(lattice, periodic)
    if system_lattices is not None:
        system_lattices = torch.cat(
            [system_lattices, system_lattices.new_zeros(1, 3, 3)]
        )

    pair_table = _build_pair_table(
        numbers,
        rcov=rcov,
        en=en,
        count=count,
        pair_weight=pair_weight,
    )
    return _PaddedAtoms(
        position_columns=position_columns(padded_positions),
        pair_table=pair_table,
        shared_lattice=shared_lattice,
        system_lattices=system_lattices,
        atoms_per_system=atoms_per_system,
    )


def _masked_erf_counts_2x(
    distance: Tensor,
    r0: Tensor,
    alpha: Tensor,
    within_cutoff: Tensor,
    *,
    in_place: bool,
    outside: Tensor | None,
) -> Tensor:
    """
    Evaluate masked ``1 + erf(alpha * (distance - r0))`` (twice
    :class:`ErfCount`), reusing chunk buffers in place where safe.
    """
    if outside is not None:
        return (
            distance.sub_(r0)
            .mul_(alpha)
            .erf_()
            .add_(1.0)
            .masked_fill_(outside, 0.0)
        )

    # Under autograd, `add_(1.0)` is safe because `erf`'s backward saves its
    # input `arg`, not its output.
    arg = alpha * (distance - r0)
    raw_counts = torch.erf(arg)
    raw_counts = raw_counts.add_(1.0) if in_place else 1.0 + raw_counts
    return torch.where(within_cutoff, raw_counts, 0.0)


def _sparse_pair_contributions(
    idx_i: Tensor,
    idx_j: Tensor,
    mask: Tensor,
    shift: Tensor,
    atoms: _PaddedAtoms,
    *,
    count: CountingFunction,
    cutoff: float,
) -> tuple[Tensor, Tensor]:
    """
    The amounts each pair of a neighbour list (or a chunk of one) adds to
    atom ``idx_i`` and to atom ``idx_j``.

    One list entry stands for the pair in both directions. Without a pair
    weight (or with a symmetric LUT weight), both atoms receive the same
    amount; with an antisymmetric LUT weight, ``j`` receives ``-to_i``;
    with a custom weight, each orientation is evaluated directly on the
    pair's electronegativities.

    For the ``ErfCount`` fast path (``atoms.pair_table.alpha_mat is not
    None``), returns twice the contribution (``1 + erf(...)``);
    :func:`_cn_sparse` applies the ``0.5`` factor once per atom.
    """
    distance_squared = pair_distance_squared_from_columns(
        idx_i,
        idx_j,
        shift,
        atoms.position_columns,
        shared_lattice=atoms.shared_lattice,
        system_lattices=atoms.system_lattices,
        atoms_per_system=atoms.atoms_per_system,
    )
    table = atoms.pair_table
    in_place = not in_transform()
    no_grad_in_place = in_place and not torch.is_grad_enabled()

    if no_grad_in_place:
        within_cutoff = mask & (distance_squared <= cutoff**2)
        outside_mask = ~within_cutoff
        distance = distance_squared.masked_fill_(outside_mask, 1.0).sqrt_()
        outside: Tensor | None = outside_mask
    else:
        within_cutoff, distance = _masked_distance(
            distance_squared, mask, cutoff
        )
        outside = None

    # Flat `(n_species, n_species)` index: `sp_i * n_species + sp_j`.
    sp_j = gather_rows(table.species, idx_j)
    sp_i = gather_rows(table.species, idx_i)
    if in_place:
        pair_key = sp_j.add_(sp_i, alpha=table.n_species)
    else:
        pair_key = torch.add(sp_j, sp_i, alpha=table.n_species)

    r0 = gather_rows(table.rc_mat, pair_key)
    if table.alpha_mat is not None:
        alpha = gather_rows(table.alpha_mat, pair_key)
        counts = _masked_erf_counts_2x(
            distance,
            r0,
            alpha,
            within_cutoff,
            in_place=in_place,
            outside=outside,
        )
    else:
        raw_counts = count(distance, r0)
        counts = torch.where(within_cutoff, raw_counts, 0.0)

    weights = table.weights
    if weights is None:
        return counts, counts

    # A masked count is exactly zero, so it stays zero for any finite
    # weight. The weight is taken as seen from the receiving atom.
    if isinstance(weights, _PairWeightLUT):
        w = gather_rows(weights.w_ij, pair_key)
        to_i = counts.mul_(w) if no_grad_in_place else w * counts
        if weights.sign < 0:
            return to_i, -to_i

        return to_i, to_i

    en_i = gather_rows(weights.en_atoms, idx_i)
    en_j = gather_rows(weights.en_atoms, idx_j)
    to_i = weights.fn(en_i, en_j) * counts
    to_j = weights.fn(en_j, en_i) * counts
    return to_i, to_j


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
    Sum a per-pair quantity over a :class:`.NeighborList` into one value
    per atom, in chunks of the list's pair slots that bound the memory.

    This is the walk behind the sparse coordination number, for any other
    per-atom pair sum (a dispersion coordination number, a pairwise
    energy, ...): the caller supplies only the physics of a chunk of
    pairs.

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
        must give them zero, and may look the phantom atom up. The indices
        come as :func:`.gather_index` returns them: the list's ``int32``
        on PyTorch 2.8 and later, ``int64`` before. Per-atom data gathered
        from them should be one column per quantity, not rows of a table
        (see :func:`.pair_distance_squared_from_columns`).
    positions : Tensor
        Cartesian coordinates of the flattened batch, ``(total_atoms, 3)``.
        Sets the device, the dtype and the chunk size, and ties the result
        to the graph of the positions.
    mode : NeighborListMode, optional
        ``"graph"`` keeps every chunk's intermediates for the backward
        pass; ``"recompute"`` checkpoints each chunk and recomputes it
        there instead, so that memory stays at one chunk (not compatible
        with ``torch.compile``, see :meth:`CNModel.__call__`). Defaults to
        ``"graph"``.

    Returns
    -------
    Tensor
        The per-atom sums, shape ``(total_atoms,)``.
    """
    total_atoms = positions.shape[0]

    # `capacity` is a plain Python int (a tensor's shape is always static),
    # so the chunk loop has a fixed trip count under tracing.
    capacity = nbl.idx_i.shape[0]
    chunk = _chunk_size(positions, capacity=capacity, mode=mode)

    # One extra slot for the phantom atom, dropped at the end.
    counts = positions.new_zeros(total_atoms + 1)

    # At least one chunk, empty for a list without pairs, so that the result
    # is still part of the graph of `positions` (with a zero gradient).
    for start in range(0, max(capacity, 1), chunk):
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
            to_i, to_j = (
                torch.utils.checkpoint.checkpoint(  # pyright: ignore[reportGeneralTypeIssues]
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
            counts = counts.index_add(0, chunk_i, to_i)
            counts = counts.index_add(0, chunk_j, to_j)
        else:
            counts.index_add_(0, chunk_i, to_i)
            counts.index_add_(0, chunk_j, to_j)

    return counts[:total_atoms]


def _cn_sparse(
    numbers: Tensor,
    positions: Tensor,
    *,
    rcov: Tensor,
    en: Tensor | None,
    count: CountingFunction,
    pair_weight: PairWeightFunction | None,
    cutoff: float,
    nbl: NeighborList,
    lattice: Tensor | None,
    periodic: Tensor | None,
    mode: NeighborListMode,
) -> Tensor:
    """
    Coordination number from a pre-built :class:`.NeighborList` instead of
    the dense all-pairs sum.

    Consumption is pure, fixed-shape tensor algebra: no ``nonzero``, no
    ``.item()``, no data-dependent control flow, so it survives autograd
    to any order, ``vmap`` and ``torch.compile(fullgraph=True)`` (mode
    ``"graph"``; see :meth:`CNModel.__call__`'s ``mode`` for why
    ``"recompute"`` does not).

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers, shape ``(nat,)`` or ``(..., nat)`` for a batch,
        ``0`` marking padding.
    positions : Tensor
        Cartesian coordinates, shape ``(..., nat, 3)``.
    rcov, en : Tensor | None
        Resolved per-element tables; ``en`` is ``None`` unless
        ``pair_weight`` is set.
    count : CountingFunction
        Pair counting function.
    pair_weight : PairWeightFunction | None
        See :class:`CNModel`.
    cutoff : float
        Real-space cutoff. Masked here even though ``nbl`` already
        truncated the search, because a list built with skin (or shared
        across variants at a larger cutoff) may hold pairs beyond this
        model's own cutoff.
    nbl : NeighborList
        The pre-built neighbour list to sum over.
    lattice : Tensor | None
        Lattice vectors as rows, shape ``(3, 3)`` or per system
        ``(..., 3, 3)``, forming the periodic image shift.
    periodic : Tensor | None, optional
        Boolean periodicity mask, shape ``(3,)`` or ``(..., 3)``, used to
        zero inactive lattice rows. Defaults to ``None``.
    mode : NeighborListMode
        ``"graph"`` or ``"recompute"``, see :meth:`CNModel.__call__`.

    Returns
    -------
    Tensor
        Coordination numbers, shape ``(..., nat)``.
    """
    # A batch is summed as one flat system: the list indexes atom `i` of
    # system `b` as `b * atoms_per_system + i` (see `NeighborList`).
    numbers_shape = numbers.shape
    atoms_per_system = numbers.shape[-1]
    numbers = numbers.reshape(-1)
    positions = positions.reshape(-1, 3)

    atoms = _pad_atoms(
        numbers,
        positions,
        rcov=rcov,
        en=en,
        lattice=lattice,
        periodic=periodic,
        atoms_per_system=atoms_per_system,
        count=count,
        pair_weight=pair_weight,
    )
    pair_contributions = partial(
        _sparse_pair_contributions,
        atoms=atoms,
        count=count,
        cutoff=cutoff,
    )

    counts = sum_over_neighborlist(
        nbl, pair_contributions, positions, mode=mode
    )

    # The `ErfCount` LUT fast path returns `1 + erf(...)` per pair; apply
    # its `0.5` factor once per atom after summing.
    if atoms.pair_table.alpha_mat is not None:
        counts = 0.5 * counts

    return counts.reshape(numbers_shape)


def cut_coordination_number(
    cn: Tensor, cn_max: Tensor | float | int = defaults.CUTOFF_EEQ_MAX
) -> Tensor:
    """
    Apply the smooth logarithmic cutoff used throughout mctc projects.

    Parameters
    ----------
    cn : Tensor
        Coordination numbers.
    cn_max : Tensor | float | int, optional
        Maximum coordination number. Large values disable the cutoff.

    Returns
    -------
    Tensor
        Cut coordination numbers.
    """
    if isinstance(cn_max, Tensor):
        cn_max_tensor = cn_max.to(device=cn.device, dtype=cn.dtype)
    else:
        # The `> 50` shortcut only applies to a plain Python number: it
        # disables the cap exactly. Branching on a *tensor's* value here
        # instead would read tensor data at trace time and break
        # `torch.compile(fullgraph=True)`.
        if cn_max > 50:
            return cn
        cn_max_tensor = torch.tensor(cn_max, device=cn.device, dtype=cn.dtype)

    zero = cn.new_zeros(())
    return torch.logaddexp(zero, cn_max_tensor) - torch.logaddexp(
        zero, cn_max_tensor - cn
    )

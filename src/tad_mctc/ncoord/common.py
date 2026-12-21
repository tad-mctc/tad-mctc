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
internal evaluators sit behind it, chosen by how pairs are enumerated:
dense all-pairs and periodic images (:mod:`._dense`) and chunked evaluation
over a pre-built neighbour list (:mod:`._sparse`).
"""

from __future__ import annotations

import torch

from ..data import en as eneg
from ..data import radii
from ..data.table import TableFunction, resolve_table
from ..io.structure import Structure
from ..neighbor import NeighborListMode, sum_over_neighborlist
from ..neighbor.cell import check_cutoff
from ..neighbor.images import PeriodicShifts
from ..neighbor.list import NeighborList
from ..neighbor.pairs import validate_neighborlist_mode
from ..tree import Node, child, context
from ..typing import Tensor
from . import defaults
from ._dense import PairWeightFunction, cn_dense
from ._sparse import cn_sparse
from .count import CountingFunction

__all__ = [
    "CNModel",
    "NeighborListMode",
    "PairWeightFunction",
    "cut_coordination_number",
    "sum_over_neighborlist",
]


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
        differentiated. Must be finite and non-negative.
    cn_max : Tensor | float | int | None, optional
        ``None`` (default) means no cap. Otherwise the smooth cap from
        :func:`cut_coordination_number`, applied after the sum. A scalar,
        like mctc-lib's ``cut``: a per-atom cap raises. A tensor is moved
        to the coordination number's device and dtype, so it can be
        differentiated.
    rcov, en : Tensor | TableFunction, optional
        Per-element tables, indexed by atomic number (entry 0 is the
        dummy). Either a :class:`~tad_mctc.data.TableFunction` such as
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
        # Checked once when the model is built (and on `replace()`). `cutoff`
        # is a static `context()` field, so `check_cutoff` is safe under
        # `vmap` and `torch.compile`.
        check_cutoff(self.cutoff, "cutoff")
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
        validate_neighborlist_mode(mode)
        if mode == "recompute" and not isinstance(pairs, NeighborList):
            raise ValueError(
                "`mode='recompute'` chunks the pair loop of a neighbour list; "
                "pass a `NeighborList` as `pairs`."
            )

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
            cn = cn_sparse(
                structure,
                pairs,
                rcov=rcov,
                en=en,
                count=model.count,
                pair_weight=model.pair_weight,
                cutoff=model.cutoff,
                mode=mode,
            )
        else:
            cn = cn_dense(
                structure,
                pairs,
                rcov=rcov,
                en=en,
                count=model.count,
                pair_weight=model.pair_weight,
                cutoff=model.cutoff,
            )

        if model.cn_max is None:
            return cn

        return cut_coordination_number(cn, model.cn_max)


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

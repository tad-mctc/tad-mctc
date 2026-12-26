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
Cluster-tile triangles
======================

Optional 8-atom cluster-tile three-body index (:class:`TileTriangles`) for
long-cutoff, high-fill GPU workloads such as Axilrod-Teller-Muto (ATM)
dispersion at ``cutoff ~ 40`` Bohr, molecular or periodic.

Atoms of each system are partitioned into spatially compact 8-atom clusters
by recursive coordinate bisection (RCB), and active tile pairs within
``cutoff + skin`` are stored in CSR order as ``(n_tile_pairs, 8, 8)`` blocks
in ``[pair, col(B), row(A)]`` layout so slices over atom ``t`` in cluster
``C`` are contiguous 8-element vectors. Diagonal zero-shift self-tiles
``(A, 0) -- (A, 0)`` carry a strict upper-triangle mask (``r < s``), so all
four cluster-triple cases (``P1 < P2 < P3``, ``P1 == P2 < P3``,
``P1 < P2 == P3``, ``P1 == P2 == P3``) share a single unified formula with
zero double counting.

Periodic boundary conditions wrap each atom into a size-reduced central cell
via :class:`~tad_mctc.neighbor.cell.ActiveCell`, storing constant integer
cell shifts and reduced-basis tile shifts. At evaluation time, displacements
and squared distances are formed differentiably in both ``positions`` and
``lattice`` (including 0D/1D/2D/3D triclinic cells and placeholder inactive
lattice rows).

Both :func:`~tad_mctc.neighbor.atm.atm_energy` (eager CUDA Triton 8x8x8
kernel, falling back to the general sum for transforms, higher orders,
determinism, or CPU) and :func:`~tad_mctc.neighbor.trisum.triangle_sum`
accept a :class:`TileTriangles` index directly.

Use :class:`~tad_mctc.neighbor.triangles.Triangles` instead for short cutoffs
(``cutoff <= 15`` Bohr) or sparse/elongated geometries where tile fill falls
below ~50%.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch

from ..autograd._runtime import has_functorch_stack
from ..autograd.unwrap import outside_transforms
from ..batch import real_atoms
from ..io.structure import Structure
from ..math import squared_norm
from ..tools.compile import is_compiling
from ..tree import Node, child, context
from ..typing import Tensor
from ._index import (
    IDX_DTYPE,
    SHIFT_DTYPE,
    VMAP_BUILD_ERROR,
    check_index_range,
    check_snapshot_compatible,
    convert_broadcast_child,
    snapshot_stale,
    validate_build_snapshot,
)
from ._tile_search import (
    TILE_SIZE,
    TilePairs,
    TileTripleTable,
    cluster_frame,
    enumerate_tile_triples,
    pair_lookup_table,
    rcb_clusters,
    search_tile_pairs,
)
from .cell import active_lattice, check_cutoff
from .pairs import gather_index, gather_rows

__all__ = ["TILE_SIZE", "TileTriangles"]


class TileTriangles(Node):
    """
    8-atom cluster-tile three-body index for a molecular or periodic
    :class:`~tad_mctc.io.structure.Structure` (single or flat-batched).

    Built eagerly via :meth:`build`. Holds integer and boolean index data
    only (plus detached build snapshots for :meth:`stale`), carrying no
    gradient. Pair factors have shape ``(n_tile_pairs, 8, 8)`` in
    ``[pair, col(B), row(A)]`` layout; use :meth:`distance_squared`,
    :meth:`displacements`, :meth:`pair_values`, and :meth:`pair_atoms` so
    consumer code never depends on the internal layout.

    For eager CUDA ATM evaluation (:func:`~tad_mctc.neighbor.atm.atm_energy`),
    tile triples are never materialized. Generic three-body sums
    (:func:`~tad_mctc.neighbor.trisum.triangle_sum`) and higher-order
    derivatives materialize tile triples lazily in eager mode; call
    :meth:`materialize_triples` beforehand when running under
    ``torch.compile(fullgraph=True)`` or ``torch.func.vmap``.

    Attributes
    ----------
    cluster_atoms : Tensor
        ``(n_tiles, 8)`` ``int32``, flat atom indices in ``[0, n_point)``
        with unused trailing slots set to the phantom index ``n_point``.
    cluster_valid : Tensor
        ``(n_tiles, 8)`` ``bool``, ``True`` for real atoms.
    tile_system : Tensor
        ``(n_tiles,)`` ``int32``, owning system index of each cluster.
    tp_a, tp_b : Tensor
        ``(n_tile_pairs,)`` ``int32``, primary cluster indices of each tile
        pair in canonical CSR order (``tp_a <= tp_b``).
    tp_shift : Tensor
        ``(n_tile_pairs, 3)`` ``int16``, reduced-basis integer lattice shift
        of ``tp_b`` relative to ``tp_a`` (zero-stride view for molecules).
    tp_code : Tensor
        ``(n_tile_pairs,)`` ``int64``, linear shift code of ``tp_shift``
        (zero-stride view for molecules).
    tp_key : Tensor
        ``(n_tile_pairs,)`` ``int64``, strictly increasing canonical key of
        each tile pair.
    row_ptr : Tensor
        ``(n_tiles + 1,)`` ``int32``, CSR row offsets by ``tp_a``.
    pair_mask : Tensor
        ``(n_tile_pairs, 8, 8)`` ``bool``, active atom-pair mask within
        ``cutoff + skin`` (strict upper-triangular on zero-shift self-tiles).
    pair_id : Tensor | None
        Optional ``(n_tiles, n_tiles)`` ``int32`` O(1) lookup table for
        molecular indices with ``n_tiles <= 2048``.
    cell_shift : Tensor | None
        ``(n_point, 3)`` ``int64`` per-atom reduced-basis wrap offset for
        periodic indices, ``None`` for molecules.
    basis_transform : Tensor | None
        ``(n_system, 3, 3)`` ``int64`` unimodular lattice reduction matrix
        for periodic indices, ``None`` for molecules.
    base : Tensor
        Scalar ``int64``, shift-code radix (``1`` for molecules).
    cutoff, skin : float
        Build cutoff and Verlet skin radius in Bohr.
    periodic : bool
        Whether this index was built with a lattice.
    numbers_shape : tuple[int, ...]
        Shape of ``structure.numbers`` at build time.
    n_point : int
        Total flattened atom slots ``prod(numbers_shape)``.
    fill : float
        Fraction of ``True`` entries in :attr:`pair_mask`.
    """

    cluster_atoms: Tensor = child()
    cluster_valid: Tensor = child()
    tile_system: Tensor = child()
    tp_a: Tensor = child()
    tp_b: Tensor = child()
    tp_shift: Tensor = child()
    tp_code: Tensor = child()
    tp_key: Tensor = child()
    row_ptr: Tensor = child()
    pair_mask: Tensor = child()
    base: Tensor = child()
    build_positions: Tensor = child()
    build_real_mask: Tensor = child()
    pair_id: Tensor | None = child(default=None)
    cell_shift: Tensor | None = child(default=None)
    basis_transform: Tensor | None = child(default=None)
    build_lattice: Tensor | None = child(default=None)
    periodic_axes: Tensor | None = child(default=None)
    triples: TileTripleTable | None = child(default=None)
    cutoff: float = context()
    skin: float = context()
    periodic: bool = context()
    numbers_shape: tuple[int, ...] = context()
    n_point: int = context()
    fill: float = context()

    @property
    def n_tiles(self) -> int:
        """Number of 8-atom spatial clusters."""
        return int(self.cluster_atoms.shape[0])

    @property
    def n_tile_pairs(self) -> int:
        """Number of active tile pairs."""
        return int(self.tp_a.shape[0])

    @property
    def entry_shape(self) -> tuple[int, ...]:
        """Leading shape of per-entry pair tensors ``(n_tile_pairs, 8, 8)``."""
        return (self.n_tile_pairs, TILE_SIZE, TILE_SIZE)

    def _validate(self) -> None:
        validate_build_snapshot(self, label="TileTriangles")
        for name in (
            "cluster_atoms",
            "tile_system",
            "tp_a",
            "tp_b",
            "row_ptr",
        ):
            if getattr(self, name).dtype != IDX_DTYPE:
                raise ValueError(
                    f"`{name}` must have dtype `{IDX_DTYPE}`, "
                    f"got `{getattr(self, name).dtype}`."
                )

        if self.pair_id is not None and self.pair_id.dtype != IDX_DTYPE:
            raise ValueError(
                f"`pair_id` must have dtype `{IDX_DTYPE}`, "
                f"got `{self.pair_id.dtype}`."
            )

        if self.tp_shift.dtype != SHIFT_DTYPE:
            raise ValueError(
                f"`tp_shift` must have dtype `{SHIFT_DTYPE}`, "
                f"got `{self.tp_shift.dtype}`."
            )

        for name in ("cluster_valid", "pair_mask"):
            if getattr(self, name).dtype != torch.bool:
                raise ValueError(f"`{name}` must have dtype `bool`.")

    @functools.cached_property
    def _n_code(self) -> int:
        """Shift-code radix ``base ** 3`` (``1`` for molecular indices)."""
        return int(self.base.item()) ** 3 if self.periodic else 1

    @functools.cached_property
    def _lazy_triples(self) -> TileTripleTable:
        """Lazily materialized tile triples for eager generic sums."""
        return enumerate_tile_triples(self)

    def _resolve_triples(self) -> TileTripleTable:
        """
        Return active tile triples, materializing lazily when eager or
        returning an empty table on ``meta``.
        """
        if self.triples is not None:
            return self.triples

        if self.device.type == "meta":
            return TileTripleTable.empty(self.device)

        if is_compiling() or has_functorch_stack():
            raise RuntimeError(
                "Call `tiles = tiles.materialize_triples()` eagerly before "
                "using `TileTriangles` inside `torch.compile` or "
                "`torch.func` transforms."
            )

        return self._lazy_triples

    def _pair_weights(self, grad: Tensor) -> Tensor | None:
        """
        Per-tile-pair weights ``(n_tile_pairs, 1, 1)`` when every cluster
        holds one finite weight and both clusters of every tile pair agree,
        else ``None``.
        """
        if self.n_tile_pairs == 0:
            return grad.new_ones((0, 1, 1))

        safe_atoms = torch.where(self.cluster_valid, self.cluster_atoms, 0)
        w_cluster = grad.index_select(0, safe_atoms.reshape(-1)).reshape(
            self.cluster_atoms.shape
        )
        w_tile = w_cluster[:, 0]
        tile_ok = (
            torch.isfinite(w_tile).all()
            & torch.where(
                self.cluster_valid, w_cluster == w_tile.unsqueeze(1), True
            ).all()
        )
        w_a = w_tile.index_select(0, self.tp_a)
        w_b = w_tile.index_select(0, self.tp_b)
        if not bool(tile_ok & (w_a == w_b).all()):
            return None

        return w_a[:, None, None]

    def _convert_child(
        self,
        name: str,
        value: Any,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> Any:
        zero_trailing: tuple[int, ...] | None = None
        if not self.periodic and name == "tp_shift":
            zero_trailing = (3,)
        elif not self.periodic and name == "tp_code":
            zero_trailing = ()

        return convert_broadcast_child(
            self, name, value, device, dtype, zero_trailing=zero_trailing
        )

    @classmethod
    @torch.compiler.disable
    @torch.no_grad()
    def build(
        cls,
        structure: Structure,
        cutoff: float,
        *,
        skin: float = 0.0,
        materialize_triples: bool = False,
    ) -> TileTriangles:
        """
        Build an 8x8 cluster-tile three-body index for `structure`.

        Data dependent, so runs eagerly under ``torch.no_grad()`` outside
        ``vmap``/``torch.compile``. An atom without finite coordinates has no
        pairs.

        Parameters
        ----------
        structure : Structure
            Single or flat-batched structure (molecular or periodic).
        cutoff : float
            Real-space three-body cutoff in Bohr.
        skin : float, optional
            Extra Verlet skin radius searched beyond `cutoff` in Bohr.
            Defaults to ``0.0``.
        materialize_triples : bool, optional
            Pre-enumerate active tile triples for ``torch.compile`` or
            ``vmap`` generic :func:`~tad_mctc.neighbor.trisum.triangle_sum`
            calls. Defaults to ``False``.

        Returns
        -------
        TileTriangles
            The built cluster-tile index.

        Raises
        ------
        ValueError
            If `cutoff` or `skin` is invalid, or the atom / shift counts
            exceed the index integer ranges.
        RuntimeError
            If `structure` is batched by ``torch.func.vmap``. Inside
            ``jacrev``, ``jacfwd``, ``hessian``, ``jvp`` and ``grad`` the
            build works: it reads the values of the tensors, and the index
            holds only integer and boolean data (plus detached snapshots),
            so it is a constant to the transform. (``jacfwd`` batches only
            the tangents, not the primal positions the build reads.) The
            build is a graph break under ``torch.compile``, and PyTorch
            returns an all-zero gradient for ``torch.compile(jacrev(f))``
            when ``f`` has any graph break; use ``grad``, or build outside.
        """
        cutoff = check_cutoff(cutoff)
        skin = check_cutoff(skin, "skin")

        if structure.numbers.ndim not in (1, 2):
            raise ValueError(
                "`structure.numbers` must be 1D or 2D, got shape "
                f"{tuple(structure.numbers.shape)}."
            )

        with outside_transforms(
            structure, vmap_error=VMAP_BUILD_ERROR
        ) as plain:
            numbers = plain.numbers.detach()
            n_point = math.prod(numbers.shape)
            check_index_range(n_point)

            real_mask = real_atoms(numbers)
            frame = cluster_frame(plain, real_mask)
            clusters = rcb_clusters(frame, real_mask.reshape(-1))
            pairs = search_tile_pairs(frame, clusters, cutoff + skin)
            row_ptr, fill = _row_statistics(pairs, clusters.n_tiles)

            periodic = plain.lattice is not None
            index = cls(
                cluster_atoms=clusters.atoms,
                cluster_valid=clusters.valid,
                tile_system=clusters.system,
                tp_a=pairs.a,
                tp_b=pairs.b,
                tp_shift=pairs.shift,
                tp_code=pairs.code,
                tp_key=pairs.key,
                row_ptr=row_ptr,
                pair_mask=pairs.mask,
                base=torch.tensor(
                    pairs.base, dtype=torch.int64, device=numbers.device
                ),
                build_positions=plain.positions.detach().clone(),
                build_real_mask=real_mask.clone(),
                pair_id=(
                    None
                    if periodic
                    else pair_lookup_table(pairs, clusters.n_tiles)
                ),
                cell_shift=frame.cell_shift,
                basis_transform=frame.basis_transform,
                build_lattice=_snapshot(plain.lattice),
                periodic_axes=_snapshot(plain.periodic) if periodic else None,
                cutoff=cutoff,
                skin=skin,
                periodic=periodic,
                numbers_shape=tuple(numbers.shape),
                n_point=n_point,
                fill=fill,
            )

            if materialize_triples:
                return index.materialize_triples()

            return index

    @torch.compiler.disable
    @torch.no_grad()
    def materialize_triples(self) -> TileTriangles:
        """
        Enumerate the active tile triples ``(ab, ac, bc)`` as child tensors.

        Call this once eagerly before tracing
        :func:`~tad_mctc.neighbor.trisum.triangle_sum` or
        :func:`~tad_mctc.neighbor.atm.atm_energy` under
        ``torch.compile(fullgraph=True)`` or ``torch.func.vmap``.

        Returns
        -------
        TileTriangles
            The index with its triples; the same object if it already has them.
        """
        if self.triples is not None:
            return self
        return self.replace(triples=self._lazy_triples)

    def _effective_lattice(
        self,
        lattice: Tensor,
        periodic: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        Active reduced lattice ``U @ active_lattice(lattice, periodic)``,
        shape ``(n_system, 3, 3)``, differentiable in active rows of
        `lattice`.
        """
        assert (
            self.basis_transform is not None and self.periodic_axes is not None
        )
        pbc = self.periodic_axes if periodic is None else periodic
        pbc = pbc.to(lattice.device)
        n_system = int(self.basis_transform.shape[0])
        lat_b = lattice.expand(n_system, 3, 3)
        pbc_b = pbc.expand(n_system, 3)
        a_act = active_lattice(lat_b, pbc_b).to(dtype)
        return self.basis_transform.to(dtype) @ a_act

    def displacements(
        self,
        positions: Tensor,
        *,
        lattice: Tensor | None = None,
        periodic: Tensor | None = None,
    ) -> Tensor:
        """
        Differentiable pair displacement vectors ``r_j - r_i`` of shape
        ``(n_tile_pairs, 8, 8, 3)`` in the index's tile-pair layout.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of shape ``(nat, 3)`` or ``(batch, nat, 3)``.
        lattice : Tensor | None, optional
            Cell vectors as rows, required iff :attr:`periodic` is ``True``.
        periodic : Tensor | None, optional
            Periodicity mask; defaults to :attr:`periodic_axes` when omitted.

        Returns
        -------
        Tensor
            Displacement vectors, shape ``(n_tile_pairs, 8, 8, 3)``.

        Raises
        ------
        ValueError
            ``lattice`` is missing for a periodic index or given for a molecular
            one.
        """
        flat_pos = positions.reshape(self.n_point, 3)
        a_eff: Tensor | None = None
        if self.periodic:
            if lattice is None:
                raise ValueError(
                    "`lattice` is required for a periodic `TileTriangles`."
                )
            assert self.cell_shift is not None
            a_eff = self._effective_lattice(lattice, periodic, flat_pos.dtype)
            n_system = int(a_eff.shape[0])
            if n_system == 0:
                pos_w = flat_pos
            elif n_system == 1:
                pos_w = flat_pos + self.cell_shift.to(flat_pos.dtype) @ a_eff[0]
            else:
                nat_s = self.numbers_shape[-1]
                cs_3d = self.cell_shift.reshape(n_system, nat_s, 3).to(
                    flat_pos.dtype
                )
                pos_w = (
                    flat_pos.reshape(n_system, nat_s, 3)
                    + torch.bmm(cs_3d, a_eff)
                ).reshape(self.n_point, 3)
        else:
            if lattice is not None:
                raise ValueError(
                    "`lattice` was given, but this `TileTriangles` is "
                    "molecular."
                )
            pos_w = flat_pos

        pos_a, pos_b = self.pair_values(pos_w.reshape(*self.numbers_shape, 3))
        if a_eff is not None:
            shift_f = self.tp_shift.to(flat_pos.dtype)
            if a_eff.shape[0] == 1:
                trans = shift_f @ a_eff[0]
            else:
                tp_sys = gather_index(
                    gather_rows(self.tile_system, gather_index(self.tp_a))
                )
                lat_tp = gather_rows(a_eff, tp_sys)
                trans = torch.bmm(shift_f.unsqueeze(1), lat_tp).squeeze(1)
            pos_b = pos_b + trans[:, None, None, :]

        # Layout [p, col(s in B), row(r in A), 3]
        return pos_b - pos_a

    def distance_squared(
        self,
        positions: Tensor,
        *,
        lattice: Tensor | None = None,
        periodic: Tensor | None = None,
        fill: float = 1.0,
    ) -> Tensor:
        """
        Differentiable squared pair distances of shape ``(n_tile_pairs, 8, 8)``.

        Inactive slots (``~self.pair_mask``) are filled with `fill` (default
        ``1.0``) so downstream ``sqrt`` / reciprocals never produce ``NaN``
        values or gradients.

        Parameters
        ----------
        positions : Tensor
            Cartesian coordinates of shape ``(nat, 3)`` or ``(batch, nat, 3)``.
        lattice : Tensor | None, optional
            Cell vectors as rows, required iff :attr:`periodic` is ``True``.
        periodic : Tensor | None, optional
            Periodicity mask; defaults to :attr:`periodic_axes` when omitted.
        fill : float, optional
            Safe value placed on inactive pair slots. Defaults to ``1.0``.

        Returns
        -------
        Tensor
            Squared distances, shape ``(n_tile_pairs, 8, 8)``.
        """
        diff = self.displacements(positions, lattice=lattice, periodic=periodic)
        u_raw = squared_norm(diff)
        return torch.where(self.pair_mask, u_raw, fill)

    def pair_atoms(self) -> tuple[Tensor, Tensor]:
        """
        Atom indices of the two sides of every tile pair.

        They broadcast to ``(n_tile_pairs, 8, 8)``. Padded cluster slots carry
        the phantom atom index :attr:`n_point`.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``idx_i`` of shape ``(n_tile_pairs, 1, 8)`` (row atom in cluster
            ``A``) and ``idx_j`` of shape ``(n_tile_pairs, 8, 1)`` (column atom
            in cluster ``B``).
        """
        idx_a = gather_index(self.tp_a)
        idx_b = gather_index(self.tp_b)
        atoms_a = gather_rows(self.cluster_atoms, idx_a)  # (n_tp, 8)
        atoms_b = gather_rows(self.cluster_atoms, idx_b)  # (n_tp, 8)
        return atoms_a.unsqueeze(1), atoms_b.unsqueeze(2)

    def pair_values(
        self, values: Tensor, *, fill: float | int = 0
    ) -> tuple[Tensor, Tensor]:
        """
        Gather a per-atom tensor onto both ends of every tile pair.

        This does not expand the values to ``(n_tile_pairs, 8, 8)``; they match
        :meth:`distance_squared` under standard broadcasting.

        Parameters
        ----------
        values : Tensor
            Values per atom, shape ``(..., nat, *trailing)``.
        fill : float | int, optional
            Value of the padded cluster slots. Defaults to ``0``.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``val_i`` of shape ``(n_tile_pairs, 1, 8, *trailing)`` and ``val_j``
            of shape ``(n_tile_pairs, 8, 1, *trailing)``.
        """
        tail = values.shape[len(self.numbers_shape) :]
        flat = values.reshape(self.n_point, *tail)
        pad_row = flat.new_full((1, *tail), fill)
        padded = torch.cat([flat, pad_row], dim=0)

        catoms = gather_index(self.cluster_atoms.reshape(-1))
        cvals = gather_rows(padded, catoms).reshape(
            self.n_tiles, TILE_SIZE, *tail
        )
        idx_a = gather_index(self.tp_a)
        idx_b = gather_index(self.tp_b)
        val_i = gather_rows(cvals, idx_a).unsqueeze(1)
        val_j = gather_rows(cvals, idx_b).unsqueeze(2)
        return val_i, val_j

    def check_compatible(self, structure: Structure, cutoff: float) -> None:
        """
        Check that this index can be used for a structure and a cutoff.

        Parameters
        ----------
        structure : Structure
            Structure the index is used with.
        cutoff : float
            Real-space cutoff of the consumer.

        Raises
        ------
        ValueError
            The index does not match the structure or does not cover the cutoff.
        RuntimeError
            ``torch.compile`` is used with its default backend before PyTorch
            2.14, and the code is a forward-mode derivative or, on the CPU, for
            several systems (a batch or ``vmap``). It could crash or be wrong.
        """
        check_snapshot_compatible(
            self,
            structure,
            cutoff,
            label="TileTriangles",
            kind="index",
        )

    @torch.no_grad()
    def stale(self, structure: Structure) -> Tensor:
        """
        Whether this index should be rebuilt.

        It is stale if any real atom has drifted more than ``skin / 2`` since it
        was built (or become non-finite), or, for a periodic index, if the cell
        or the periodic axes have changed.

        Parameters
        ----------
        structure : Structure
            Current state of the structure the index was built from.

        Returns
        -------
        Tensor
            Scalar boolean tensor.

        Raises
        ------
        ValueError
            Only one of the index and the structure is periodic.
        """
        return snapshot_stale(self, structure, label="TileTriangles")


def _snapshot(tensor: Tensor | None) -> Tensor | None:
    """A detached copy of an optional tensor of the structure."""
    return None if tensor is None else tensor.detach().clone()


def _row_statistics(pairs: TilePairs, n_tiles: int) -> tuple[Tensor, float]:
    """
    The CSR row offsets of the tile pairs, and the fraction of active entries
    in the pair mask.
    """
    row_ptr = torch.zeros(n_tiles + 1, dtype=IDX_DTYPE, device=pairs.a.device)
    if pairs.mask.numel() == 0:
        return row_ptr, 0.0

    counts = torch.bincount(pairs.a, minlength=n_tiles)
    row_ptr[1:] = counts.cumsum(0).to(IDX_DTYPE)
    return row_ptr, int(pairs.mask.sum()) / pairs.mask.numel()

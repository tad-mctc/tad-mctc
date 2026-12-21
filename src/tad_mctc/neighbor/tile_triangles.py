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
    _IDX_DTYPE,
    _SHIFT_DTYPE,
    _check_index_range,
    _check_shift_range,
    _encode_shift,
    _pair_key,
    _shift_base,
    box_distance_squared,
    check_snapshot_compatible,
    convert_broadcast_child,
    snapshot_stale,
    squared_threshold,
    validate_build_snapshot,
)
from ._search import _VMAP_BUILD_ERROR
from .cell import (
    ActiveCell,
    _check_shift_count,
    _integer_box,
    _is_forward,
    active_lattice,
    check_cutoff,
)
from .pairs import gather_index, gather_rows

__all__ = ["TILE_SIZE", "TileTriangles"]

TILE_SIZE = 8
"""Number of atoms per spatial cluster."""

_LUT_MAX_TILES = 2048
"""Maximum tile count for an O(1) dense ``(n_tiles, n_tiles)`` pair-id LUT."""

_FILTER_CHUNK = 65_536
"""Candidate tile pairs filtered per chunk during exact distance screening."""

_TRIPLE_CAND_CHUNK = 1_048_576
"""Candidate tile triples checked per chunk during :meth:`materialize_triples`."""

_BOX_SHIFT_BUDGET = 500_000
"""Maximum ``(shift_chunk * row_chunk * col_count)`` entries screened at once."""


class _TileTripleTable(Node):
    """Materialized active tile triples ``(ab, ac, bc)`` for generic
    three-body sums (:mod:`~tad_mctc.neighbor.trisum`)."""

    ab: Tensor = child()
    ac: Tensor = child()
    bc: Tensor = child()

    @classmethod
    def empty(cls, device: torch.device) -> _TileTripleTable:
        """Empty tile-triple table on `device`."""
        z = torch.empty(0, dtype=_IDX_DTYPE, device=device)
        return cls(ab=z, ac=z, bc=z)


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
    max_degree : int
        Maximum number of CSR entries in any single row of ``row_ptr``.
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
    triples: _TileTripleTable | None = child(default=None)
    cutoff: float = context()
    skin: float = context()
    periodic: bool = context()
    numbers_shape: tuple[int, ...] = context()
    n_point: int = context()
    max_degree: int = context()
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
            if getattr(self, name).dtype != _IDX_DTYPE:
                raise ValueError(
                    f"`{name}` must have dtype `{_IDX_DTYPE}`, "
                    f"got `{getattr(self, name).dtype}`."
                )

        if self.pair_id is not None and self.pair_id.dtype != _IDX_DTYPE:
            raise ValueError(
                f"`pair_id` must have dtype `{_IDX_DTYPE}`, "
                f"got `{self.pair_id.dtype}`."
            )

        if self.tp_shift.dtype != _SHIFT_DTYPE:
            raise ValueError(
                f"`tp_shift` must have dtype `{_SHIFT_DTYPE}`, "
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
    def _lazy_triples(self) -> _TileTripleTable:
        """Lazily materialized tile triples for eager generic sums."""
        if self.triples is not None:
            return self.triples
        return _enumerate_tile_triples(self)

    def _resolve_triples(self) -> _TileTripleTable:
        """Return active tile triples, materializing lazily when eager or
        returning an empty table on ``meta``."""
        if self.triples is not None:
            return self.triples

        if self.device.type == "meta":
            return _TileTripleTable.empty(self.device)

        if is_compiling() or has_functorch_stack():
            raise RuntimeError(
                "Call `tiles = tiles.materialize_triples()` eagerly before "
                "using `TileTriangles` inside `torch.compile` or "
                "`torch.func` transforms."
            )

        return self._lazy_triples

    def _pair_weights(self, grad: Tensor) -> Tensor | None:
        """Per-tile-pair weights ``(n_tile_pairs, 1, 1)`` when every cluster
        holds one finite weight and both clusters of every tile pair agree,
        else ``None``."""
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
        ``vmap``/``torch.compile``.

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
        check_cutoff(cutoff, "cutoff")
        check_cutoff(skin, "skin")

        with outside_transforms(
            structure, vmap_error=_VMAP_BUILD_ERROR
        ) as plain:
            search_cutoff = cutoff + skin
            positions = plain.positions.detach()
            numbers = plain.numbers.detach()
            device = positions.device
            numbers_shape = tuple(numbers.shape)
            n_point = math.prod(numbers_shape)
            _check_index_range(n_point)

            real_mask = real_atoms(numbers)
            flat_real = real_mask.reshape(-1)
            flat_pos = positions.reshape(n_point, 3)

            if numbers.ndim == 1:
                n_system = 1
                nat_per_sys = n_point
            elif numbers.ndim == 2:
                n_system, nat_per_sys = numbers.shape
            else:
                raise ValueError(
                    "`structure.numbers` must be 1D or 2D, got shape "
                    f"{numbers_shape}."
                )

            periodic = plain.lattice is not None
            lattice_snap: Tensor | None = None
            periodic_axes_snap: Tensor | None = None
            cell_shift_flat: Tensor | None = None
            basis_transform: Tensor | None = None

            if periodic:
                assert plain.lattice is not None and plain.periodic is not None
                lattice = plain.lattice.detach()
                pbc = plain.periodic.detach()
                lattice_snap = lattice.clone()
                periodic_axes_snap = pbc.clone()

                # Normalise lattice and periodic mask to
                # `(n_system, 3, 3)` / `(n_system, 3)`.
                lat_b = lattice.expand(n_system, 3, 3)
                pbc_b = pbc.expand(n_system, 3)
                reduced_cell, basis_transform = ActiveCell.from_reduced_lattice(
                    lat_b, pbc_b
                )
                pos_3d = positions.reshape(n_system, nat_per_sys, 3)
                wrapped_3d, cell_shift_3d = reduced_cell.wrap(
                    pos_3d.to(torch.float64)
                )
                cluster_pos = wrapped_3d.to(positions.dtype).reshape(n_point, 3)
                cell_shift_flat = cell_shift_3d.reshape(n_point, 3)
                # Zero cell shifts on padding atoms so they stay deterministic.
                cell_shift_flat = torch.where(
                    flat_real.unsqueeze(-1), cell_shift_flat, 0
                )
            else:
                cluster_pos = flat_pos

            cluster_atoms, cluster_valid, tile_system = _rcb_clusters(
                cluster_pos,
                flat_real,
                n_system=n_system,
                nat_per_sys=nat_per_sys,
            )
            n_tiles = int(cluster_atoms.shape[0])

            if n_tiles == 0 or search_cutoff == 0.0:
                tp_a = torch.empty(0, dtype=_IDX_DTYPE, device=device)
                tp_b = torch.empty(0, dtype=_IDX_DTYPE, device=device)
                tp_shift = torch.zeros(
                    1, 3, dtype=_SHIFT_DTYPE, device=device
                ).expand(0, 3)
                tp_code = torch.zeros(
                    1, dtype=torch.int64, device=device
                ).expand(0)
                tp_key = torch.empty(0, dtype=torch.int64, device=device)
                pair_mask = torch.empty(
                    (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
                )
                base_val = 1
                pair_id = (
                    torch.full(
                        (n_tiles, n_tiles), -1, dtype=_IDX_DTYPE, device=device
                    )
                    if (not periodic and n_tiles <= _LUT_MAX_TILES)
                    else None
                )
            elif not periodic:
                tp_a, tp_b, pair_mask = _build_molecular_pairs(
                    cluster_pos,
                    cluster_atoms,
                    cluster_valid,
                    tile_system,
                    search_cutoff,
                    n_system=n_system,
                )
                n_tp = int(tp_a.shape[0])
                _check_index_range(n_tp, "tile pair")
                tp_shift = torch.zeros(
                    1, 3, dtype=_SHIFT_DTYPE, device=device
                ).expand(n_tp, 3)
                tp_code = torch.zeros(
                    1, dtype=torch.int64, device=device
                ).expand(n_tp)
                tp_a_l = tp_a.long()
                tp_b_l = tp_b.long()
                tp_key = _pair_key(tp_a_l, tp_b_l, None, n_tiles, 1)
                base_val = 1
                if n_tiles <= _LUT_MAX_TILES:
                    pair_id = torch.full(
                        (n_tiles, n_tiles), -1, dtype=_IDX_DTYPE, device=device
                    )
                    if n_tp > 0:
                        pair_id[tp_a_l, tp_b_l] = torch.arange(
                            n_tp, dtype=_IDX_DTYPE, device=device
                        )
                else:
                    pair_id = None
            else:
                assert basis_transform is not None
                tp_a, tp_b, tp_shift, tp_code, tp_key, pair_mask, base_val = (
                    _build_periodic_pairs(
                        cluster_pos,
                        cluster_atoms,
                        cluster_valid,
                        tile_system,
                        reduced_cell,
                        search_cutoff,
                        n_system=n_system,
                    )
                )
                pair_id = None
                _check_index_range(int(tp_a.shape[0]), "tile pair")

            row_ptr = torch.zeros(n_tiles + 1, dtype=_IDX_DTYPE, device=device)
            if pair_mask.numel() > 0:
                counts = torch.bincount(tp_a, minlength=n_tiles)
                row_ptr[1:] = counts.cumsum(0).to(_IDX_DTYPE)
                max_degree, n_active = torch.stack(
                    (counts.max(), pair_mask.sum())
                ).tolist()
                fill = n_active / pair_mask.numel()
            else:
                max_degree = 0
                fill = 0.0

            index = cls(
                cluster_atoms=cluster_atoms,
                cluster_valid=cluster_valid,
                tile_system=tile_system,
                tp_a=tp_a,
                tp_b=tp_b,
                tp_shift=tp_shift,
                tp_code=tp_code,
                tp_key=tp_key,
                row_ptr=row_ptr,
                pair_mask=pair_mask,
                base=torch.tensor(base_val, dtype=torch.int64, device=device),
                build_positions=positions.clone(),
                build_real_mask=real_mask.detach().clone(),
                pair_id=pair_id,
                cell_shift=cell_shift_flat,
                basis_transform=basis_transform,
                build_lattice=lattice_snap,
                periodic_axes=periodic_axes_snap,
                triples=None,
                cutoff=cutoff,
                skin=skin,
                periodic=periodic,
                numbers_shape=numbers_shape,
                n_point=n_point,
                max_degree=max_degree,
                fill=fill,
            )
            if materialize_triples:
                return index.materialize_triples()
            return index

    @torch.compiler.disable
    @torch.no_grad()
    def materialize_triples(self) -> TileTriangles:
        """
        Return a :class:`TileTriangles` with active tile triples
        ``(ab, ac, bc)`` pre-enumerated as child tensors.

        Call this once eagerly before tracing
        :func:`~tad_mctc.neighbor.trisum.triangle_sum` or
        :func:`~tad_mctc.neighbor.atm.atm_energy` under
        ``torch.compile(fullgraph=True)`` or ``torch.func.vmap``.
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
        """Active reduced lattice ``U @ active_lattice(lattice, periodic)``,
        shape ``(n_system, 3, 3)``, differentiable in active rows of
        `lattice`."""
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
        Atom indices ``(idx_i, idx_j)`` of the two sides of every tile pair,
        broadcastable to ``(n_tile_pairs, 8, 8)``: ``idx_i`` has shape
        ``(n_tile_pairs, 1, 8)`` (row atom in cluster ``A``) and ``idx_j``
        has shape ``(n_tile_pairs, 8, 1)`` (column atom in cluster ``B``).

        Padded cluster slots carry the phantom atom index :attr:`n_point`.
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
        Gather a per-atom tensor ``(..., nat, *trailing)`` onto both ends of
        every tile pair without expanding to ``(n_tile_pairs, 8, 8)``.

        Returns ``(val_i, val_j)`` of shapes ``(n_tile_pairs, 1, 8, *trailing)``
        and ``(n_tile_pairs, 8, 1, *trailing)``, matching :meth:`distance_squared`
        under standard broadcasting. Padded cluster slots receive `fill`.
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
        Raise unless this index is compatible with `structure` and `cutoff`.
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
        Whether this index should be rebuilt: any real atom has drifted more
        than ``skin / 2`` since it was built (or become non-finite), or (for
        periodic indices) the cell or periodic axes have changed. Raises
        ``ValueError`` if periodicity disagrees with ``structure.lattice``.
        """
        return snapshot_stale(self, structure, label="TileTriangles")


# ---------------------------------------------------------------------------
# Construction helpers (torch.no_grad)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _rcb_clusters(
    positions: Tensor,
    real_mask: Tensor,
    *,
    n_system: int,
    nat_per_sys: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Partition real atoms of each system independently into spatially compact
    ``TILE_SIZE``-atom clusters via recursive coordinate bisection (RCB).

    Returns ``(cluster_atoms, cluster_valid, tile_system)`` of shapes
    ``(n_tiles, 8)``, ``(n_tiles, 8)``, and ``(n_tiles,)``.
    """
    device = positions.device
    n_point = int(positions.shape[0])
    real_idx = real_mask.nonzero().squeeze(-1)
    n_real = int(real_idx.shape[0])
    if n_real == 0:
        return (
            torch.empty((0, TILE_SIZE), dtype=_IDX_DTYPE, device=device),
            torch.empty((0, TILE_SIZE), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=_IDX_DTYPE, device=device),
        )

    # Initial per-system segments: `(atom_count, tile_count, system_id)`.
    if n_system == 1:
        sys_counts = [n_real]
        sys_ids = [0]
    else:
        atom_sys = torch.div(real_idx, nat_per_sys, rounding_mode="floor")
        raw_counts = torch.bincount(atom_sys, minlength=n_system).tolist()
        sys_counts = [c for c in raw_counts if c > 0]
        sys_ids = [b for b, c in enumerate(raw_counts) if c > 0]

    # Segment state: `(atom_count, tile_count)` per active segment.
    seg_atoms = list(sys_counts)
    seg_tiles = [(c + TILE_SIZE - 1) // TILE_SIZE for c in sys_counts]
    max_tiles = max(seg_tiles)
    n_levels = max(0, (max_tiles - 1).bit_length())

    order = real_idx
    if n_levels > 0:
        # Normalise real coordinates into [0, 1] in float64 so
        # `seg_id * 2 + coord` sorts every segment in one `argsort` per level.
        # Map non-finite coordinates into [0, 1] (for RCB sorting keys only)
        # and halve before subtracting so extreme or NaN/inf coordinates never
        # cross `seg_id * 2.0` segment boundaries between batched systems.
        pos64 = positions.index_select(0, real_idx).to(torch.float64)
        finite = torch.isfinite(pos64)
        any_finite = finite.any(dim=0)
        p_min = torch.where(
            any_finite,
            torch.where(finite, pos64, float("inf")).amin(dim=0),
            0.0,
        )
        p_max = torch.where(
            any_finite,
            torch.where(finite, pos64, float("-inf")).amax(dim=0),
            0.0,
        )
        half_span = (0.5 * p_max - 0.5 * p_min).clamp_min(0.5e-12)
        p_ord = (0.5 * pos64 - 0.5 * p_min) / half_span
        p_ord = torch.nan_to_num(p_ord, nan=0.0, posinf=1.0, neginf=0.0).clamp_(
            0.0, 1.0
        )

        for level in range(n_levels):
            counts_t = torch.tensor(seg_atoms, device=device, dtype=torch.int64)
            n_seg = len(seg_atoms)
            seg_id = torch.repeat_interleave(counts_t, output_size=n_real)

            seg_min = torch.full(
                (n_seg, 3), float("inf"), device=device, dtype=torch.float64
            )
            seg_max = torch.full(
                (n_seg, 3), float("-inf"), device=device, dtype=torch.float64
            )
            idx3 = seg_id.unsqueeze(1).expand(-1, 3)
            seg_min.scatter_reduce_(
                0, idx3, p_ord, reduce="amin", include_self=True
            )
            seg_max.scatter_reduce_(
                0, idx3, p_ord, reduce="amax", include_self=True
            )
            axis = (seg_max - seg_min).argmax(dim=1)

            atom_axis = axis.index_select(0, seg_id)
            coord = p_ord.gather(1, atom_axis.unsqueeze(1)).squeeze(1)
            key = seg_id.to(torch.float64) * 2.0 + coord
            perm = torch.argsort(key)
            order = order.index_select(0, perm)
            if level + 1 < n_levels:
                p_ord = p_ord.index_select(0, perm)

                next_atoms: list[int] = []
                next_tiles: list[int] = []
                for c, t in zip(seg_atoms, seg_tiles):
                    if t <= 1:
                        next_atoms.append(c)
                        next_tiles.append(t)
                    else:
                        left_t = t // 2
                        left_c = left_t * TILE_SIZE
                        next_atoms.append(left_c)
                        next_tiles.append(left_t)
                        next_atoms.append(c - left_c)
                        next_tiles.append(t - left_t)
                seg_atoms, seg_tiles = next_atoms, next_tiles

    # Pack each system's ordered real atoms into `TILE_SIZE`-atom clusters,
    # padding only the trailing cluster of each system with `n_point`.
    sys_tile_counts = [(c + TILE_SIZE - 1) // TILE_SIZE for c in sys_counts]
    total_tiles = sum(sys_tile_counts)
    cluster_atoms = torch.full(
        (total_tiles * TILE_SIZE,), n_point, dtype=_IDX_DTYPE, device=device
    )
    cluster_valid = torch.zeros(
        (total_tiles * TILE_SIZE,), dtype=torch.bool, device=device
    )
    if len(sys_counts) == 1:
        cluster_atoms[:n_real] = order.to(_IDX_DTYPE)
        cluster_valid[:n_real] = True
    else:
        counts_t = torch.tensor(sys_counts, dtype=torch.int64, device=device)
        slot_counts_t = torch.tensor(
            [t * TILE_SIZE for t in sys_tile_counts],
            dtype=torch.int64,
            device=device,
        )
        atom_starts = counts_t.cumsum(0) - counts_t
        slot_starts = slot_counts_t.cumsum(0) - slot_counts_t
        dest = torch.arange(
            n_real, dtype=torch.int64, device=device
        ) + torch.repeat_interleave(
            slot_starts - atom_starts, counts_t, output_size=n_real
        )
        cluster_atoms.scatter_(0, dest, order.to(_IDX_DTYPE))
        cluster_valid.scatter_(0, dest, True)

    cluster_atoms = cluster_atoms.view(total_tiles, TILE_SIZE)
    cluster_valid = cluster_valid.view(total_tiles, TILE_SIZE)
    tile_system = torch.repeat_interleave(
        torch.tensor(sys_ids, dtype=_IDX_DTYPE, device=device),
        torch.tensor(sys_tile_counts, dtype=torch.int64, device=device),
        output_size=total_tiles,
    )
    return cluster_atoms, cluster_valid, tile_system


@torch.no_grad()
def _cluster_boxes(
    positions: Tensor,
    cluster_atoms: Tensor,
    cluster_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(cpos, box_lo, box_hi)`` in ``positions.dtype``."""
    device = positions.device
    padded = torch.cat([positions, positions.new_zeros(1, 3)], dim=0)
    cpos = padded.index_select(0, cluster_atoms.reshape(-1).long()).reshape(
        cluster_atoms.shape[0], TILE_SIZE, 3
    )
    inf = torch.tensor(float("inf"), device=device, dtype=positions.dtype)
    v3 = cluster_valid.unsqueeze(-1)
    box_lo = torch.where(v3, cpos, inf).amin(dim=1)
    box_hi = torch.where(v3, cpos, -inf).amax(dim=1)
    return cpos, box_lo, box_hi


@torch.no_grad()
def _filter_pair_candidates(
    cpos: Tensor,
    cluster_valid: Tensor,
    cand_a: Tensor,
    cand_b: Tensor,
    search_cutoff: float,
    *,
    cand_sh: Tensor | None = None,
    trans_all: Tensor | None = None,
    is_zero: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Exact ``(n_cand, 8, 8)`` distance screen in chunks of ``_FILTER_CHUNK``.

    Returns ``(keep_indices, pair_mask)`` where ``pair_mask`` has shape
    ``(n_keep, 8, 8)`` in ``[p, col(B), row(A)]`` layout.
    """
    device = cpos.device
    n_cand = int(cand_a.shape[0])
    if n_cand == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(
                (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
            ),
        )

    rc2 = squared_threshold(search_cutoff, cpos.dtype)
    slot = torch.arange(TILE_SIZE, device=device)
    strict_ut = slot[None, :] < slot[:, None]  # (s, r): True iff r < s

    keep_parts: list[Tensor] = []
    mask_parts: list[Tensor] = []
    for s0 in range(0, n_cand, _FILTER_CHUNK):
        e0 = min(s0 + _FILTER_CHUNK, n_cand)
        ca = cand_a[s0:e0]
        cb = cand_b[s0:e0]
        pa = cpos.index_select(0, ca)
        pb = cpos.index_select(0, cb)
        diag = ca == cb
        if cand_sh is not None:
            assert trans_all is not None and is_zero is not None
            sh = cand_sh[s0:e0]
            pb = pb + trans_all.index_select(0, sh).unsqueeze(1)
            diag = diag & is_zero.index_select(0, sh)
        diff = pb.unsqueeze(2) - pa.unsqueeze(1)
        u = squared_norm(diff)
        val_sr = cluster_valid.index_select(0, cb).unsqueeze(
            2
        ) & cluster_valid.index_select(0, ca).unsqueeze(1)
        pm = val_sr & (u <= rc2) & (~diag[:, None, None] | strict_ut)
        has = pm.flatten(1).any(dim=1)
        local_keep = has.nonzero().squeeze(-1)
        if local_keep.numel() > 0:
            keep_parts.append(local_keep + s0)
            mask_parts.append(pm.index_select(0, local_keep))

    if not keep_parts:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(
                (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
            ),
        )
    return torch.cat(keep_parts), torch.cat(mask_parts).contiguous()


@torch.no_grad()
def _screen_system_boxes(
    box_lo: Tensor,
    box_hi: Tensor,
    rc2: float,
    *,
    t0: int,
) -> tuple[list[Tensor], list[Tensor]]:
    """Screen upper-triangle cluster boxes within one contiguous system slice
    starting at global tile offset `t0`."""
    device = box_lo.device
    nt = int(box_lo.shape[0])
    cand_a_parts: list[Tensor] = []
    cand_b_parts: list[Tensor] = []
    r0 = 0
    while r0 < nt:
        n_cols = nt - r0
        row_step = max(1, min(n_cols, _BOX_SHIFT_BUDGET // n_cols))
        r1 = r0 + row_step
        n_rows = r1 - r0
        box_d2 = box_distance_squared(
            box_lo[r0:r1, None, :],
            box_hi[r0:r1, None, :],
            box_lo[None, r0:, :],
            box_hi[None, r0:, :],
        )
        rows = torch.arange(n_rows, device=device)[:, None]
        cols = torch.arange(n_cols, device=device)[None, :]
        ok = (rows <= cols) & (box_d2 <= rc2)
        la, lb = ok.nonzero(as_tuple=True)
        if la.numel() > 0:
            base = t0 + r0
            cand_a_parts.append(la + base)
            cand_b_parts.append(lb + base)
        r0 = r1
    return cand_a_parts, cand_b_parts


@torch.no_grad()
def _screen_batched_boxes(
    box_lo: Tensor,
    box_hi: Tensor,
    rc2: float,
    counts: list[int],
    *,
    t0: int,
) -> tuple[Tensor, Tensor] | None:
    """Screen upper-triangle cluster boxes across a contiguous group of
    systems in one padded vectorized pass (one `.nonzero()` sync)."""
    device = box_lo.device
    m = len(counts)
    n_sub = int(box_lo.shape[0])
    max_nt = max(counts)

    lo_pad = box_lo.new_zeros((m, max_nt, 3))
    hi_pad = box_hi.new_zeros((m, max_nt, 3))
    valid_pad = torch.zeros((m, max_nt), dtype=torch.bool, device=device)

    counts_t = torch.tensor(counts, dtype=torch.int64, device=device)
    offsets_t = counts_t.cumsum(0) - counts_t
    sys_idx = torch.repeat_interleave(counts_t, output_size=n_sub)
    local_idx = torch.arange(
        n_sub, dtype=torch.int64, device=device
    ) - offsets_t.index_select(0, sys_idx)
    lo_pad[sys_idx, local_idx] = box_lo
    hi_pad[sys_idx, local_idx] = box_hi
    valid_pad[sys_idx, local_idx] = True

    box_d2 = box_distance_squared(
        lo_pad[:, :, None, :],
        hi_pad[:, :, None, :],
        lo_pad[:, None, :, :],
        hi_pad[:, None, :, :],
    )
    tri = torch.arange(max_nt, device=device)
    ok = (
        valid_pad[:, :, None]
        & valid_pad[:, None, :]
        & (tri[None, :, None] <= tri[None, None, :])
        & (box_d2 <= rc2)
    )
    ls, la, lb = ok.nonzero(as_tuple=True)
    if ls.numel() == 0:
        return None
    base = offsets_t.index_select(0, ls) + t0
    return base + la, base + lb


@torch.no_grad()
def _build_molecular_pairs(
    positions: Tensor,
    cluster_atoms: Tensor,
    cluster_valid: Tensor,
    tile_system: Tensor,
    search_cutoff: float,
    *,
    n_system: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Screen and filter molecular cluster pairs ``A <= B`` (same system)."""
    device = positions.device
    n_tiles = int(cluster_atoms.shape[0])
    if n_tiles == 0:
        return (
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty(
                (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
            ),
        )

    cpos, box_lo, box_hi = _cluster_boxes(
        positions, cluster_atoms, cluster_valid
    )
    rc2 = squared_threshold(search_cutoff, positions.dtype)

    active_counts = (
        [n_tiles]
        if n_system <= 1
        else [
            c
            for c in torch.bincount(tile_system, minlength=n_system).tolist()
            if c > 0
        ]
    )

    # Greedily group consecutive systems into padded vectorized batches that
    # stay within `_BOX_SHIFT_BUDGET`, falling back to per-system row chunking
    # for singletons or large systems. Avoids both O(B^2) cross-system work and
    # per-system `.nonzero()` syncs on large batches of small molecules.
    cand_a_parts: list[Tensor] = []
    cand_b_parts: list[Tensor] = []
    t0 = 0
    idx = 0
    n_active = len(active_counts)
    while idx < n_active:
        g_end = idx + 1
        g_max = active_counts[idx]
        g_tiles = g_max
        while g_end < n_active:
            next_max = max(g_max, active_counts[g_end])
            if (g_end - idx + 1) * next_max * next_max > _BOX_SHIFT_BUDGET:
                break
            g_max = next_max
            g_tiles += active_counts[g_end]
            g_end += 1

        t1 = t0 + g_tiles
        if g_end - idx == 1:
            pa, pb = _screen_system_boxes(
                box_lo[t0:t1], box_hi[t0:t1], rc2, t0=t0
            )
            cand_a_parts.extend(pa)
            cand_b_parts.extend(pb)
        else:
            batched = _screen_batched_boxes(
                box_lo[t0:t1],
                box_hi[t0:t1],
                rc2,
                active_counts[idx:g_end],
                t0=t0,
            )
            if batched is not None:
                cand_a_parts.append(batched[0])
                cand_b_parts.append(batched[1])
        t0 = t1
        idx = g_end

    if not cand_a_parts:
        return (
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty(
                (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
            ),
        )

    cand_a = torch.cat(cand_a_parts)
    cand_b = torch.cat(cand_b_parts)
    keep, pair_mask = _filter_pair_candidates(
        cpos,
        cluster_valid,
        cand_a,
        cand_b,
        search_cutoff=search_cutoff,
    )
    tp_a = cand_a.index_select(0, keep).to(_IDX_DTYPE)
    tp_b = cand_b.index_select(0, keep).to(_IDX_DTYPE)
    return tp_a, tp_b, pair_mask


@torch.no_grad()
def _build_periodic_pairs(
    positions: Tensor,
    cluster_atoms: Tensor,
    cluster_valid: Tensor,
    tile_system: Tensor,
    reduced_cell: ActiveCell,
    search_cutoff: float,
    *,
    n_system: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """
    Screen and filter periodic cluster pairs ``((A, 0), (B, S))`` in
    reduced-basis integer coordinates, sorted by canonical key.
    """
    device = positions.device
    cpos, box_lo, box_hi = _cluster_boxes(
        positions, cluster_atoms, cluster_valid
    )
    n_tiles = int(cluster_atoms.shape[0])
    rc2 = squared_threshold(search_cutoff, positions.dtype)

    # Per-system rings in the reduced basis and contiguous tile slices.
    rings_list: list[list[int]] = reduced_cell.image_rings(
        search_cutoff
    ).tolist()
    sys_counts: list[int] = (
        torch.bincount(tile_system, minlength=n_system).tolist()
        if n_system > 1
        else [n_tiles]
    )

    all_a: list[Tensor] = []
    all_b: list[Tensor] = []
    all_s: list[Tensor] = []
    all_m: list[Tensor] = []

    t_offset = 0
    for sys_id, nt_s in enumerate(sys_counts):
        t0 = t_offset
        t_offset += nt_s
        if nt_s == 0:
            continue

        ring0, ring1, ring2 = rings_list[sys_id]
        rep = (int(ring0), int(ring1), int(ring2))
        _check_shift_count(rep)
        shifts = _integer_box(rep, device=device)  # (n_shift, 3) int64
        a_mat = reduced_cell.a_act[sys_id].to(positions.dtype)  # (3, 3)
        trans_all = shifts.to(positions.dtype) @ a_mat  # (n_shift, 3)

        lo_s = box_lo[t0:t_offset]  # (nt_s, 3)
        hi_s = box_hi[t0:t_offset]  # (nt_s, 3)

        # Pre-screen shifts against the system's overall bounding box.
        sys_lo = lo_s.amin(dim=0)
        sys_hi = hi_s.amax(dim=0)
        sys_d2 = box_distance_squared(
            sys_lo[None, :],
            sys_hi[None, :],
            sys_lo[None, :] + trans_all,
            sys_hi[None, :] + trans_all,
        )
        live_s = (sys_d2 <= rc2).nonzero().squeeze(-1)
        if live_s.numel() == 0:
            continue

        shifts = shifts.index_select(0, live_s)
        trans_all = trans_all.index_select(0, live_s)
        n_shift = int(shifts.shape[0])

        # Forward-shift sign (first non-zero component > 0) for `A == B`.
        is_zero = (shifts == 0).all(dim=-1)
        allow_diag = _is_forward(shifts)

        cand_a_parts: list[Tensor] = []
        cand_b_parts: list[Tensor] = []
        cand_sh_parts: list[Tensor] = []

        # Chunk both tile rows `r0:r1` (against `cols >= r0`, skipping the
        # strict lower triangle) and shifts `k0:k1` so peak box-screen memory
        # stays within `_BOX_SHIFT_BUDGET`.
        r0 = 0
        while r0 < nt_s:
            n_cols = nt_s - r0
            row_step = max(
                1, min(n_cols, _BOX_SHIFT_BUDGET // (n_cols * n_shift))
            )
            r1 = r0 + row_step
            n_rows = r1 - r0
            s_step = max(1, _BOX_SHIFT_BUDGET // (n_rows * n_cols))

            lo_a = lo_s[r0:r1]  # (nr, 3)
            hi_a = hi_s[r0:r1]  # (nr, 3)
            lo_b = lo_s[r0:]  # (nc, 3)
            hi_b = hi_s[r0:]  # (nc, 3)
            rows = torch.arange(n_rows, device=device)[:, None]
            cols = torch.arange(n_cols, device=device)[None, :]
            lt_ab = rows < cols
            eq_ab = rows == cols

            for k0 in range(0, n_shift, s_step):
                k1 = min(k0 + s_step, n_shift)
                tr = trans_all[k0:k1]  # (ks, 3)
                # Shifted B boxes: (ks, nc, 3)
                b_lo = lo_b[None, :, :] + tr[:, None, :]
                b_hi = hi_b[None, :, :] + tr[:, None, :]
                bd2 = box_distance_squared(
                    lo_a[None, :, None, :],
                    hi_a[None, :, None, :],
                    b_lo[:, None, :, :],
                    b_hi[:, None, :, :],
                )  # (ks, nr, nc)
                canon = lt_ab[None, :, :] | (
                    eq_ab[None, :, :] & allow_diag[k0:k1, None, None]
                )
                ok = canon & (bd2 <= rc2)
                sk, la, lb = ok.nonzero(as_tuple=True)
                if sk.numel() > 0:
                    tile_base = t0 + r0
                    cand_a_parts.append(la + tile_base)
                    cand_b_parts.append(lb + tile_base)
                    cand_sh_parts.append(sk + k0)

            r0 = r1

        if not cand_a_parts:
            continue

        ca = torch.cat(cand_a_parts)
        cb = torch.cat(cand_b_parts)
        csh = torch.cat(cand_sh_parts)
        keep, pm = _filter_pair_candidates(
            cpos,
            cluster_valid,
            ca,
            cb,
            search_cutoff=search_cutoff,
            cand_sh=csh,
            trans_all=trans_all,
            is_zero=is_zero,
        )
        if keep.numel() > 0:
            all_a.append(ca.index_select(0, keep))
            all_b.append(cb.index_select(0, keep))
            all_s.append(shifts.index_select(0, csh.index_select(0, keep)))
            all_m.append(pm)

    if not all_a:
        return (
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty(0, dtype=_IDX_DTYPE, device=device),
            torch.empty((0, 3), dtype=_SHIFT_DTYPE, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(
                (0, TILE_SIZE, TILE_SIZE), dtype=torch.bool, device=device
            ),
            1,
        )

    tp_a_l = torch.cat(all_a)
    tp_b_l = torch.cat(all_b)
    tp_shift_l = torch.cat(all_s)
    pair_mask = torch.cat(all_m)

    bounds = _check_shift_range(tp_shift_l, "reduced image shift")
    assert bounds is not None
    max_shift = max(abs(bounds[0]), abs(bounds[1]))

    base = _shift_base(max_shift)
    n_code = base**3
    if n_tiles * n_tiles * n_code >= 2**63:
        raise ValueError(
            f"Periodic tile pairs ({n_tiles} tiles, max shift {max_shift}) "
            "cannot be keyed with 64-bit integers."
        )

    tp_code = _encode_shift(tp_shift_l, base)
    tp_key = _pair_key(tp_a_l, tp_b_l, tp_code, n_tiles, n_code)

    order = torch.argsort(tp_key)
    tp_a = tp_a_l.index_select(0, order).to(_IDX_DTYPE)
    tp_b = tp_b_l.index_select(0, order).to(_IDX_DTYPE)
    tp_shift = tp_shift_l.index_select(0, order).to(_SHIFT_DTYPE).contiguous()
    tp_code = tp_code.index_select(0, order).contiguous()
    tp_key = tp_key.index_select(0, order).contiguous()
    pair_mask = pair_mask.index_select(0, order).contiguous()
    return tp_a, tp_b, tp_shift, tp_code, tp_key, pair_mask, base


@torch.no_grad()
def _enumerate_tile_triples(index: TileTriangles) -> _TileTripleTable:
    """
    Enumerate all active canonical tile triples ``(ab, ac, bc)`` in chunks so
    peak memory stays bounded for large systems.
    """
    device = index.device
    n_tp = index.n_tile_pairs
    n_tiles = index.n_tiles
    if n_tp == 0:
        return _TileTripleTable.empty(device)

    tp_a_l = index.tp_a.long()
    tp_b_l = index.tp_b.long()
    a_end = index.row_ptr.index_select(0, tp_a_l + 1).long()
    p_idx = torch.arange(n_tp, dtype=torch.int64, device=device)
    deg = (a_end - p_idx).clamp_min(0)
    cum = deg.cumsum(0)
    total_cand = int(cum[-1].item())

    use_lut = index.pair_id is not None
    n_code = index._n_code

    ab_parts: list[Tensor] = []
    ac_parts: list[Tensor] = []
    bc_parts: list[Tensor] = []

    # Process candidates in flat slices of `_TRIPLE_CAND_CHUNK`.
    starts = cum - deg
    for c0 in range(0, total_cand, _TRIPLE_CAND_CHUNK):
        c1 = min(c0 + _TRIPLE_CAND_CHUNK, total_cand)
        flat = torch.arange(c0, c1, dtype=torch.int64, device=device)
        ab_c = torch.searchsorted(cum, flat, right=True)
        ac_c = ab_c + (flat - starts.index_select(0, ab_c))
        b_c = tp_b_l.index_select(0, ab_c)
        c_c = tp_b_l.index_select(0, ac_c)

        if use_lut:
            assert index.pair_id is not None
            bc_c = index.pair_id.reshape(-1).index_select(
                0, b_c * n_tiles + c_c
            )
            keep = bc_c >= 0
        else:
            code_diff = (
                index.tp_code.index_select(0, ac_c)
                - index.tp_code.index_select(0, ab_c)
                if index.periodic
                else None
            )
            want = _pair_key(b_c, c_c, code_diff, n_tiles, n_code)
            pos = torch.searchsorted(index.tp_key, want).clamp(0, n_tp - 1)
            keep = index.tp_key.index_select(0, pos) == want
            bc_c = pos

        idx_k = keep.nonzero().squeeze(-1)
        if idx_k.numel() > 0:
            ab_parts.append(ab_c.index_select(0, idx_k).to(_IDX_DTYPE))
            ac_parts.append(ac_c.index_select(0, idx_k).to(_IDX_DTYPE))
            bc_parts.append(bc_c.index_select(0, idx_k).to(_IDX_DTYPE))

    if not ab_parts:
        return _TileTripleTable.empty(device)

    ab = torch.cat(ab_parts)
    ac = torch.cat(ac_parts)
    bc = torch.cat(bc_parts)
    return _TileTripleTable(ab=ab, ac=ac, bc=bc)

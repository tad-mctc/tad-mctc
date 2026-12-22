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
Cluster-tile three-body sums: CUDA Triton evaluation
====================================================

Pure-precision (``float32`` or ``float64``) 8x8x8 cluster-tile Triton kernel
for :func:`tad_mctc.neighbor.atm.atm_energy` on a
:class:`~tad_mctc.neighbor.tile_triangles.TileTriangles` index.

One single-warp program owns one tile pair ``p_ab = ((A, 0), (B, S_ab))`` and
streams ``p_ac = ((A, 0), (C, S_ac))`` for ``p_ac >= p_ab`` in CSR row ``A``.
The closing tile pair ``p_bc = ((B, 0), (C, S_ac - S_ab))`` is resolved once
per 512 triplets (O(1) dense lookup for molecular indices with
``n_tiles <= 2048``, scalar binary search in CSR row ``B`` for periodic or
very large molecular indices).

Because ``(n_tile_pairs, 8, 8)`` blocks are stored in ``[pair, col(B), row(A)]``
layout, slices over atom ``t`` in cluster ``C`` are contiguous 8-element
vectors. Empty ``t`` slices are skipped uniformly across the warp, ``AB``
energies and derivatives accumulate in registers in the input dtype across the
row loop and flush once, and global atomic energy updates widen to ``float64``
so cross-tile accumulation stays free of single-precision drift without paying
``float64`` inner-loop ALU cost on consumer GPUs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...typing import Tensor
from . import triton as _triton
from .atm_backend import ATMSums, cbrt_scale
from .triton import triton_atm_applicable

if TYPE_CHECKING:
    from ..tile_triangles import TileTriangles

__all__ = ["atm_backend"]

_WARPS = 1
"""
Single warp (32 lanes) per tile pair: `(8, 8)` reductions stay in warp
shuffles without shared memory or inter-warp barriers.
"""

if _triton.is_available():  # pragma: no cover - needs CUDA and triton
    import triton
    import triton.language as tl

    @triton.jit
    def _tile8_atm_kernel(  # type: ignore[no-untyped-def]
        tp_a_ptr,
        tp_b_ptr,
        tp_code_ptr,
        tp_key_ptr,
        row_ptr_ptr,
        pair_id_ptr,
        catoms_ptr,
        u_ptr,
        g_ptr,
        z_ptr,
        inv_u_ptr,
        w_ptr,
        energy_ptr,
        du_ptr,
        we_ptr,
        wx_ptr,
        n_tiles,
        n_code,
        half_code,
        MODE: tl.constexpr,  # 0 forward, 1 backward(w), 2 fused(ones)
        DAMPED: tl.constexpr,
        PERIODIC: tl.constexpr,
        USE_LUT: tl.constexpr,
        STEPS: tl.constexpr,
    ):
        p_ab = tl.program_id(0).to(tl.int64)
        A = tl.load(tp_a_ptr + p_ab).to(tl.int64)
        B = tl.load(tp_b_ptr + p_ab).to(tl.int64)

        a_end = tl.load(row_ptr_ptr + A + 1).to(tl.int64)
        if USE_LUT:
            b_begin = tl.full((), 0, tl.int64)
            b_end = tl.full((), 1, tl.int64)
        else:
            b_begin = tl.load(row_ptr_ptr + B).to(tl.int64)
            b_end = tl.load(row_ptr_ptr + B + 1).to(tl.int64)

        if (p_ab < a_end) & (b_begin < b_end):
            offs8 = tl.arange(0, 8)
            offs_sr = offs8[:, None] * 8 + offs8[None, :]
            base_ab = p_ab * 64 + offs_sr

            g1 = tl.load(g_ptr + base_ab)
            ok_ab = g1 != 0.0
            if tl.max(ok_ab.to(tl.int32)) != 0:
                u1 = tl.load(u_ptr + base_ab)
                if DAMPED:
                    z1 = tl.load(z_ptr + base_ab)
                if MODE != 0:
                    inv_u1 = tl.load(inv_u_ptr + base_ab)

                if PERIODIC:
                    code_ab = tl.load(tp_code_ptr + p_ab)

                atoms_a = tl.load(catoms_ptr + A * 8 + offs8).to(tl.int64)
                atoms_b = tl.load(catoms_ptr + B * 8 + offs8).to(tl.int64)
                if MODE == 1:
                    w_a = tl.load(w_ptr + atoms_a)
                    w_b = tl.load(w_ptr + atoms_b)
                    w_ab = w_a[None, :] + w_b[:, None]

                dt: tl.constexpr = g1.dtype
                e_ab_acc = tl.zeros((8, 8), dtype=dt)
                du_ab_acc = tl.zeros((8, 8), dtype=dt)
                if MODE == 1:
                    we_ab_acc = tl.zeros((8, 8), dtype=dt)
                wx_ab_acc = tl.zeros((8, 8), dtype=dt)

                for p_ac in range(p_ab, a_end):
                    C = tl.load(tp_b_ptr + p_ac).to(tl.int64)
                    if USE_LUT:
                        p_bc = tl.load(pair_id_ptr + B * n_tiles + C).to(
                            tl.int64
                        )
                        found = p_bc >= 0
                    else:
                        if PERIODIC:
                            code_ac = tl.load(tp_code_ptr + p_ac)
                            want = (B * n_tiles + C) * n_code + (
                                code_ac - code_ab + half_code
                            )
                        else:
                            want = B * n_tiles + C

                        lo = b_begin
                        hi = b_end
                        for _ in tl.static_range(STEPS):
                            mid = (lo + hi) // 2
                            active = lo < hi
                            km = tl.load(
                                tp_key_ptr + mid, mask=active, other=-1
                            )
                            right = km < want
                            lo = tl.where(active & right, mid + 1, lo)
                            hi = tl.where(active & (~right), mid, hi)
                        inside = lo < b_end
                        found = inside & (
                            tl.load(tp_key_ptr + lo, mask=inside, other=-1)
                            == want
                        )
                        p_bc = lo

                    if found:
                        atoms_c_base = C * 8
                        for t in range(8):
                            off_ac = p_ac * 64 + t * 8 + offs8
                            off_bc = p_bc * 64 + t * 8 + offs8

                            g2_r = tl.load(g_ptr + off_ac)
                            g3_s = tl.load(g_ptr + off_bc)
                            ok_r = g2_r != 0.0
                            ok_s = g3_s != 0.0
                            ok = ok_ab & ok_r[None, :] & ok_s[:, None]

                            if tl.max(ok.to(tl.int32)) != 0:
                                u2 = tl.load(u_ptr + off_ac)[None, :]
                                u3 = tl.load(u_ptr + off_bc)[:, None]
                                big_u = u1 * u2 * u3
                                if MODE != 0:
                                    # Issue `inv_u` loads before the division
                                    # to hide global-load latency in fused/bwd.
                                    inv_u2 = tl.load(inv_u_ptr + off_ac)[
                                        None, :
                                    ]
                                    inv_u3 = tl.load(inv_u_ptr + off_bc)[
                                        :, None
                                    ]

                                if DAMPED:
                                    z2 = tl.load(z_ptr + off_ac)[None, :]
                                    z3 = tl.load(z_ptr + off_bc)[:, None]
                                    zzz = z1 * z2 * z3
                                    inv_du = 1.0 / ((1.0 + zzz) * big_u)
                                else:
                                    inv_du = 1.0 / big_u

                                x = u1 + u2 - u3
                                y = u1 - u2 + u3
                                cc = u2 + u3 - u1
                                ll = x * y * cc
                                g_du = (
                                    g1 * g2_r[None, :] * g3_s[:, None] * inv_du
                                )
                                # Mask `~ok` lanes before every reduction: a
                                # partially-dead lane (1-2 live sides, 1 dead
                                # side) can produce `0.0 * inf = NaN` from
                                # extreme `u`/`g`/`z` on the live side(s).
                                e = tl.where(
                                    ok, g_du * (big_u + 0.375 * ll), 0.0
                                )

                                atom_c_t = tl.load(
                                    catoms_ptr + atoms_c_base + t
                                ).to(tl.int64)
                                if MODE != 1:
                                    e_ab_acc += e
                                    e_c_t = tl.sum(e).to(tl.float64)
                                    tl.atomic_add(
                                        energy_ptr + atom_c_t,
                                        e_c_t,
                                        sem="relaxed",
                                    )

                                if MODE != 0:
                                    if MODE == 2:
                                        ws = 3.0
                                    else:
                                        w_c_t = tl.load(w_ptr + atom_c_t)
                                        ws = tl.where(ok, w_ab + w_c_t, 0.0)

                                    we = ws * e
                                    base = tl.where(ok, 0.375 * ws * g_du, 0.0)
                                    yc = y * cc
                                    xc = x * cc
                                    xy = x * y

                                    du1 = tl.where(
                                        ok,
                                        base * (yc + xc - xy - ll * inv_u1),
                                        0.0,
                                    )
                                    du2 = tl.where(
                                        ok,
                                        base * (yc - xc + xy - ll * inv_u2),
                                        0.0,
                                    )
                                    du3 = tl.where(
                                        ok,
                                        base * (xc + xy - yc - ll * inv_u3),
                                        0.0,
                                    )

                                    du_ab_acc += du1
                                    if MODE == 1:
                                        we_ab_acc += we

                                    tl.atomic_add(
                                        du_ptr + off_ac,
                                        tl.sum(du2, axis=0),
                                        mask=ok_r,
                                        sem="relaxed",
                                    )
                                    tl.atomic_add(
                                        we_ptr + off_ac,
                                        tl.sum(we, axis=0),
                                        mask=ok_r,
                                        sem="relaxed",
                                    )
                                    tl.atomic_add(
                                        du_ptr + off_bc,
                                        tl.sum(du3, axis=1),
                                        mask=ok_s,
                                        sem="relaxed",
                                    )
                                    tl.atomic_add(
                                        we_ptr + off_bc,
                                        tl.sum(we, axis=1),
                                        mask=ok_s,
                                        sem="relaxed",
                                    )

                                    if DAMPED:
                                        wx = tl.where(
                                            ok,
                                            we * zzz * (big_u * inv_du),
                                            0.0,
                                        )
                                        wx_ab_acc += wx
                                        tl.atomic_add(
                                            wx_ptr + off_ac,
                                            tl.sum(wx, axis=0),
                                            mask=ok_r,
                                            sem="relaxed",
                                        )
                                        tl.atomic_add(
                                            wx_ptr + off_bc,
                                            tl.sum(wx, axis=1),
                                            mask=ok_s,
                                            sem="relaxed",
                                        )

                if MODE != 1:
                    e_a = tl.sum(e_ab_acc, axis=0).to(tl.float64)
                    e_b = tl.sum(e_ab_acc, axis=1).to(tl.float64)
                    tl.atomic_add(
                        energy_ptr + atoms_a,
                        e_a,
                        mask=e_a != 0.0,
                        sem="relaxed",
                    )
                    tl.atomic_add(
                        energy_ptr + atoms_b,
                        e_b,
                        mask=e_b != 0.0,
                        sem="relaxed",
                    )

                if MODE != 0:
                    tl.atomic_add(
                        du_ptr + base_ab, du_ab_acc, mask=ok_ab, sem="relaxed"
                    )
                    we_flush = 3.0 * e_ab_acc if MODE == 2 else we_ab_acc
                    tl.atomic_add(
                        we_ptr + base_ab, we_flush, mask=ok_ab, sem="relaxed"
                    )
                    if DAMPED:
                        tl.atomic_add(
                            wx_ptr + base_ab,
                            wx_ab_acc,
                            mask=ok_ab,
                            sem="relaxed",
                        )


def _prepare_factors(
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    pair_mask: Tensor,
    coefficient: float,
    *,
    need_inv_u: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Contiguous ``(u, g, z_scaled, inv_u)`` with safe values on inactive or
    ``g == 0`` slots so dead entries inside a tile slice cannot contribute or
    create ``NaN``s.
    """
    live = pair_mask & (g != 0)
    u_safe = torch.where(live, u, 1.0).contiguous()
    g_c = torch.where(live, g, 0.0).contiguous()
    if z is None:
        z_scaled = u_safe
    else:
        z_scaled = torch.where(
            live, z * cbrt_scale(coefficient), 0.0
        ).contiguous()
    inv_u = (1.0 / u_safe) if need_inv_u else u_safe
    return u_safe, g_c, z_scaled, inv_u


def _run(
    mode: int,
    tiles: TileTriangles,
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    coefficient: float,
    w: Tensor | None,
) -> tuple[
    Tensor | None, tuple[Tensor, Tensor, Tensor | None] | None
]:  # pragma: no cover - needs CUDA
    """Launch ``_tile8_atm_kernel`` for forward (0), backward (1), or fused (2)."""
    damped = z is not None
    dtype = u.dtype
    device = u.device
    n_tp = tiles.n_tile_pairs
    need_sums = mode != 0

    energy = (
        torch.zeros(tiles.n_point + 1, dtype=torch.float64, device=device)
        if mode != 1
        else None
    )
    du = (
        torch.zeros((n_tp, 8, 8), dtype=dtype, device=device)
        if need_sums
        else None
    )
    we = (
        torch.zeros((n_tp, 8, 8), dtype=dtype, device=device)
        if need_sums
        else None
    )
    wx = (
        torch.zeros((n_tp, 8, 8), dtype=dtype, device=device)
        if (need_sums and damped)
        else None
    )

    if n_tp > 0 and tiles.n_point > 0:
        u_c, g_c, z_c, inv_u = _prepare_factors(
            u, g, z, tiles.pair_mask, coefficient, need_inv_u=need_sums
        )
        w_pad = (
            torch.cat(
                [w.to(dtype).reshape(tiles.n_point), u_c.new_zeros(1)]
            ).contiguous()
            if w is not None
            else u_c
        )
        use_lut = tiles.pair_id is not None
        n_code = tiles._n_code
        half_code = (n_code - 1) // 2
        steps = max(1, tiles.max_degree.bit_length())
        _tile8_atm_kernel[(n_tp,)](
            tiles.tp_a.contiguous(),
            tiles.tp_b.contiguous(),
            tiles.tp_code.contiguous() if tiles.periodic else tiles.tp_key,
            tiles.tp_key.contiguous(),
            tiles.row_ptr.contiguous(),
            (
                tiles.pair_id.contiguous()
                if tiles.pair_id is not None
                else tiles.tp_a
            ),
            tiles.cluster_atoms.contiguous(),
            u_c,
            g_c,
            z_c,
            inv_u,
            w_pad,
            energy if energy is not None else u_c,
            du if du is not None else u_c,
            we if we is not None else u_c,
            wx if wx is not None else u_c,
            tiles.n_tiles,
            n_code,
            half_code,
            MODE=mode,
            DAMPED=damped,
            PERIODIC=tiles.periodic,
            USE_LUT=use_lut,
            STEPS=steps,
            num_warps=_WARPS,
        )

    out_energy = (
        energy[: tiles.n_point].to(dtype) if energy is not None else None
    )
    out_sums = (du, we, wx) if (du is not None and we is not None) else None
    return out_energy, out_sums


class _TritonTileATM:
    """CUDA Triton 8x8x8 cluster-tile ATM backend adapter."""

    def forward(
        self,
        tiles: TileTriangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        *,
        fuse: bool,
    ) -> tuple[Tensor, ATMSums | None]:
        energy, sums = _run(2 if fuse else 0, tiles, u, g, z, coefficient, None)
        assert energy is not None
        return energy, sums if fuse else None

    def backward(
        self,
        tiles: TileTriangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        grad: Tensor,
    ) -> ATMSums:
        _, sums = _run(1, tiles, u, g, z, coefficient, grad)
        assert sums is not None
        return sums


_TRITON_TILE_BACKEND = _TritonTileATM()


def atm_backend(
    index: tuple[Tensor, ...], factors: tuple[Tensor, ...]
) -> _TritonTileATM | None:
    """
    Select the CUDA Triton backend of the cluster-tile ATM kernel.

    Parameters
    ----------
    index : tuple[Tensor, ...]
        Index tensors of the tile triangles.
    factors : tuple[Tensor, ...]
        Factors of the tile pairs.

    Returns
    -------
    _TritonTileATM | None
        The backend, or ``None`` if
        :func:`~tad_mctc.neighbor._backends.triton.triton_atm_applicable`
        rejects the tensors.
    """
    return (
        _TRITON_TILE_BACKEND if triton_atm_applicable(index, factors) else None
    )

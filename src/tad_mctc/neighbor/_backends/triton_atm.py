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
Three-body sums: evaluation on the GPU
======================================

The Axilrod-Teller-Muto sum of :mod:`tad_mctc.neighbor.atm` over the
triangles of a :class:`~tad_mctc.neighbor.triangles.Triangles` index on a
CUDA device: a Triton kernel that walks the triangles as the native CPU
kernel does (``atm_pass_entries`` in ``native_pairs.cpp``), with the same
three passes (forward, backward, and fused: forward with the sums of the
backward pass for weights of one), the same packed factors and the same
sums per entry, so that :class:`~tad_mctc.neighbor.atm._ATM` drives either.

One program takes one entry ``a`` (the side from the centre ``c`` to ``j``)
and its candidates, the following entries ``b`` of its centre, in blocks.
The closing side ``(j, k)`` is found by a binary search among the entries
of ``j`` only (``centre_begin``), not among all keys, and the decoding of
:meth:`Triangles.chunk` (a search of the candidate's entry, and a search of
the closing side among all keys) never happens: it was the larger part of
the cost of the PyTorch evaluation on a GPU. Nothing per triangle is
stored. Energies of the points (in float64, also for float32 factors) and
the sums of the entries are accumulated with atomic additions, so their
last bits vary from run to run: :mod:`.atm` takes the PyTorch evaluation
instead where deterministic algorithms are requested.

:attr:`~tad_mctc.neighbor.triangles.Triangles.centre_offsets` provides the
per-centre CSR offsets and binary-search step bound, cached on the index so
the backward pass does not recompute them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...typing import Tensor
from . import triton as _triton
from .atm_backend import ATMSums, pack_csr_factors, unpack_csr_sums
from .triton import triton_atm_applicable

if TYPE_CHECKING:
    from ..triangles import Triangles

__all__ = ["atm_backend"]

_BLOCK = 32
"""
Candidates of an entry per step of a program. An entry has a few dozen
candidates (half the degree of its centre), so wider blocks leave most
lanes idle: on an RTX 3050, 32 lanes in one warp were 1.5x faster than 64
in two and 4x faster than 128 in four, the default launch.
"""

_WARPS = 1
"""Warps per program: one lane per candidate of a block."""

if _triton.is_available():  # pragma: no cover - needs CUDA and triton
    import triton
    import triton.language as tl

    @triton.jit
    def _atm_kernel(  # type: ignore[no-untyped-def]
        first_ptr,
        centre_ptr,
        other_ptr,
        code_ptr,
        key_ptr,
        begin_ptr,
        fac_ptr,
        w_ptr,
        energy_ptr,
        sums_ptr,
        n_point,
        n_code,
        MODE: tl.constexpr,  # 0 forward, 1 backward, 2 fused
        DAMPED: tl.constexpr,
        PERIODIC: tl.constexpr,
        COLS: tl.constexpr,
        STEPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        a = tl.program_id(0).to(tl.int64)
        f0 = tl.load(first_ptr + a)
        n = tl.load(first_ptr + a + 1) - f0
        g1 = tl.load(fac_ptr + a * 4 + 1)
        c = tl.load(centre_ptr + a).to(tl.int64)
        j = tl.load(other_ptr + a).to(tl.int64)
        jb = tl.load(begin_ptr + j)
        je = tl.load(begin_ptr + j + 1)
        if (n > 0) & (g1 != 0) & (je > jb):
            u1 = tl.load(fac_ptr + a * 4 + 0)
            z1 = tl.load(fac_ptr + a * 4 + 2)
            inv_u1 = tl.load(fac_ptr + a * 4 + 3)
            if PERIODIC:
                code_a = tl.load(code_ptr + a)
                half = (n_code - 1) // 2
            if MODE == 1:
                w_a = tl.load(w_ptr + c) + tl.load(w_ptr + j)

            lanes = tl.arange(0, BLOCK)
            e_acc = tl.zeros((BLOCK,), dtype=tl.float64)
            du_acc = tl.zeros((BLOCK,), dtype=g1.dtype)
            we_acc = tl.zeros((BLOCK,), dtype=g1.dtype)
            wx_acc = tl.zeros((BLOCK,), dtype=g1.dtype)
            for off in range(0, n, BLOCK):
                live = (off + lanes) < n
                b = a + 1 + off + lanes
                k = tl.load(other_ptr + b, mask=live, other=0).to(tl.int64)
                want = j * n_point + k
                if PERIODIC:
                    code_b = tl.load(code_ptr + b, mask=live, other=0)
                    want = want * n_code + (code_b - code_a + half)

                # lower bound of `want` among the keys of `j`'s entries
                lo = tl.zeros((BLOCK,), dtype=tl.int64) + jb
                hi = tl.zeros((BLOCK,), dtype=tl.int64) + je
                for _ in tl.static_range(STEPS):
                    active = live & (lo < hi)
                    mid = (lo + hi) // 2
                    km = tl.load(key_ptr + mid, mask=active, other=0)
                    right = km < want
                    lo = tl.where(active & right, mid + 1, lo)
                    hi = tl.where(active & (~right), mid, hi)
                s = lo
                inside = live & (s < je)
                ks = tl.load(key_ptr + s, mask=inside, other=-1)
                found = inside & (ks == want)

                gb = tl.load(fac_ptr + b * 4 + 1, mask=found, other=0.0)
                gs = tl.load(fac_ptr + s * 4 + 1, mask=found, other=0.0)
                ok = found & (gb != 0) & (gs != 0)
                u2 = tl.load(fac_ptr + b * 4 + 0, mask=ok, other=1.0)
                u3 = tl.load(fac_ptr + s * 4 + 0, mask=ok, other=1.0)

                # as `atm_pass_entries`
                big_u = u1 * u2 * u3
                if DAMPED:
                    z2 = tl.load(fac_ptr + b * 4 + 2, mask=ok, other=0.0)
                    z3 = tl.load(fac_ptr + s * 4 + 2, mask=ok, other=0.0)
                    zzz = z1 * z2 * z3
                    inv_du = 1.0 / ((1.0 + zzz) * big_u)
                else:
                    inv_du = 1.0 / big_u
                x = u1 + u2 - u3
                y = u1 - u2 + u3
                cc = u2 + u3 - u1
                ll = x * y * cc
                g_du = g1 * gb * gs * inv_du
                e = tl.where(ok, g_du * (big_u + 0.375 * ll), 0.0)

                if MODE != 1:
                    e64 = e.to(tl.float64)
                    e_acc += e64
                    tl.atomic_add(energy_ptr + k, e64, mask=ok, sem="relaxed")

                if MODE != 0:
                    if MODE == 2:
                        ws = 3.0
                    else:
                        ws = w_a + tl.load(w_ptr + k, mask=ok, other=0.0)
                    we = ws * e
                    base = tl.where(ok, 0.375 * ws * g_du, 0.0)
                    yc = y * cc
                    xc = x * cc
                    xy = x * y
                    inv_u2 = tl.load(fac_ptr + b * 4 + 3, mask=ok, other=1.0)
                    inv_u3 = tl.load(fac_ptr + s * 4 + 3, mask=ok, other=1.0)

                    du_acc += base * (yc + xc - xy - ll * inv_u1)
                    we_acc += we
                    tl.atomic_add(
                        sums_ptr + b * COLS,
                        base * (yc - xc + xy - ll * inv_u2),
                        mask=ok,
                        sem="relaxed",
                    )
                    tl.atomic_add(
                        sums_ptr + b * COLS + 1, we, mask=ok, sem="relaxed"
                    )
                    tl.atomic_add(
                        sums_ptr + s * COLS,
                        base * (xc + xy - yc - ll * inv_u3),
                        mask=ok,
                        sem="relaxed",
                    )
                    tl.atomic_add(
                        sums_ptr + s * COLS + 1, we, mask=ok, sem="relaxed"
                    )
                    if DAMPED:
                        wx = we * zzz * (big_u * inv_du)
                        wx_acc += wx
                        tl.atomic_add(
                            sums_ptr + b * COLS + 2, wx, mask=ok, sem="relaxed"
                        )
                        tl.atomic_add(
                            sums_ptr + s * COLS + 2, wx, mask=ok, sem="relaxed"
                        )

            if MODE != 1:
                e_a = tl.sum(e_acc, axis=0)
                tl.atomic_add(energy_ptr + c, e_a, sem="relaxed")
                tl.atomic_add(energy_ptr + j, e_a, sem="relaxed")
            if MODE != 0:
                tl.atomic_add(
                    sums_ptr + a * COLS, tl.sum(du_acc, axis=0), sem="relaxed"
                )
                tl.atomic_add(
                    sums_ptr + a * COLS + 1,
                    tl.sum(we_acc, axis=0),
                    sem="relaxed",
                )
                if DAMPED:
                    tl.atomic_add(
                        sums_ptr + a * COLS + 2,
                        tl.sum(wx_acc, axis=0),
                        sem="relaxed",
                    )


def _run(
    mode: int,
    triangles: Triangles,
    factors: Tensor,
    w: Tensor | None,
    damped: bool,
) -> tuple[Tensor | None, Tensor | None]:  # pragma: no cover - needs CUDA
    first, centre, other, code, key, n_point, n_code = triangles._kernel_args()
    n_entry = centre.shape[0]
    dtype = factors.dtype
    cols = 3 if damped else 2

    energy = (
        torch.zeros(n_point, dtype=torch.float64, device=factors.device)
        if mode != 1
        else None
    )
    sums = (
        torch.zeros(n_entry, cols, dtype=dtype, device=factors.device)
        if mode != 0
        else None
    )
    if n_entry > 0 and n_point > 0:
        begin, max_degree = triangles.centre_offsets
        steps = max(1, max_degree.bit_length())
        dummy = factors
        _atm_kernel[(n_entry,)](
            first.contiguous(),
            centre.contiguous(),
            other.contiguous(),
            code.contiguous() if code is not None else key,
            key.contiguous(),
            begin,
            factors.contiguous(),
            w.contiguous() if w is not None else dummy,
            energy if energy is not None else dummy,
            sums if sums is not None else dummy,
            n_point,
            n_code,
            MODE=mode,
            DAMPED=damped,
            PERIODIC=code is not None,
            COLS=cols,
            STEPS=steps,
            BLOCK=_BLOCK,
            num_warps=_WARPS,
        )
    return (
        energy.to(dtype) if energy is not None else None,
        sums,
    )


class _TritonATM:
    """CUDA Triton ATM kernel adapter."""

    def forward(
        self,
        triangles: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        *,
        fuse: bool,
    ) -> tuple[Tensor, ATMSums | None]:
        damped = z is not None
        factors = pack_csr_factors(u, g, z, coefficient, need_inv_u=fuse)
        energy, sums = _run(2 if fuse else 0, triangles, factors, None, damped)
        assert energy is not None
        if not fuse:
            return energy, None

        assert sums is not None
        return energy, unpack_csr_sums(sums, damped=damped)

    def backward(
        self,
        triangles: Triangles,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        grad: Tensor,
    ) -> ATMSums:
        damped = z is not None
        factors = pack_csr_factors(u, g, z, coefficient, need_inv_u=True)
        _, sums = _run(1, triangles, factors, grad, damped)
        assert sums is not None
        return unpack_csr_sums(sums, damped=damped)


_TRITON_BACKEND = _TritonATM()


def atm_backend(
    index: tuple[Tensor, ...], factors: tuple[Tensor, ...]
) -> _TritonATM | None:
    """
    Select the CUDA Triton backend of the ATM kernel.

    Parameters
    ----------
    index : tuple[Tensor, ...]
        Index tensors of the triangles.
    factors : tuple[Tensor, ...]
        Factors of the entries.

    Returns
    -------
    _TritonATM | None
        The backend, or ``None`` if
        :func:`~tad_mctc.neighbor._backends.triton.triton_atm_applicable`
        rejects the tensors.
    """
    # The kernel adds atomically, in an order that varies from run to run:
    # deterministically, the general sum (:mod:`.trisum`) runs instead.
    return _TRITON_BACKEND if triton_atm_applicable(index, factors) else None

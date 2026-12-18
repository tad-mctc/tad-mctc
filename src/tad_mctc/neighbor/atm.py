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
Three-body sums: optional native evaluation
===========================================

The Axilrod-Teller-Muto (ATM) three-body term, summed over the triangles of
a :class:`~tad_mctc.neighbor.triangles.Triangles` index by the optional
native extension (see :mod:`tad_mctc.neighbor._native`), forward and
backward. The term is given by factors per entry (pair) of the index, which
the consumer forms in PyTorch, so that autograd differentiates what they
depend on (coefficients, coordination numbers, positions, lattice,
parameters): the squared distance ``u``, ``g`` (``sqrt(|C6|) / r**3``, times
any switch and any damping that is a product over the pairs, zero beyond
the cutoff) and optionally the factor ``z`` of a damping
``1 / (1 + b z z z)``. Per triangle,

.. math::

    e = g_1 g_2 g_3 \\, \\frac{1 + \\tfrac{3}{8} L / (u_1 u_2 u_3)}
        {1 + b z_1 z_2 z_3},
    \\qquad
    L = (u_1 + u_2 - u_3)(u_1 - u_2 + u_3)(u_2 + u_3 - u_1),

the energy of the triangle without its scale (``s9``), and :func:`atm_energy`
gives each point the sum of ``e`` over its triangles. The averaged zero
damping of D3 and D4 is ``b = 6``; the screened rational damping of dftd, a
product over the pairs, is a factor of ``g``, without ``z``.

Why this exists
---------------
In PyTorch, each operation of the term is its own pass over a chunk of
triangles, and their memory traffic bounds it at about 80 ns per triangle
for energy and forces on one CPU thread, about the speed of s-dftd3's
Fortran loop. ``torch.compile`` fuses them, but gained only a third. The
kernel decodes and evaluates each triangle in one place and keeps nothing
per triangle; the backward pass walks the triangles again and returns the
derivatives by the factors only. It is about ten times faster than the
PyTorch evaluation (and than s-dftd3) for energy and forces of a protein of
a few thousand atoms, on one thread, as ABC-flash's CPU path is (Cho,
Kalita, Isayev, 2026).

Forces are the gradient of the sum of the energies, for which every point
has the same weight, and the backward pass then needs no walk of its own:
where the factors need a gradient, the forward pass also forms the sums of
the backward pass for weights of one, in the same walk (with the energies
to the same bits), and the backward pass scales them. The cost is that of
the backward pass also where the gradient is never taken.

On a CUDA device, the same three passes run as a Triton kernel
(:mod:`._triton_atm`), which walks the triangles as the extension does
(on a laptop GPU, an RTX 3050, 9 to 24 times faster than the PyTorch
evaluation for the energies and 7 times for the forces, at a memory of
the factors only).

The fast kernels run eagerly and to first order. Everything else, i.e.
higher derivatives (``create_graph=True``, as for fitting to forces),
``torch.func`` transforms, ``torch.compile``, a CPU without the extension,
a GPU without ``triton`` or with deterministic algorithms, is the general
sum of :mod:`tad_mctc.neighbor.trisum` with the same formula (and of the
second order of a fast kernel's backward pass): differentiable to any
order, at a memory of the factors and one chunk of candidates, never of all
triangles. :func:`atm_energy` therefore always returns the energies;
:func:`runs_natively` tells whether a fast kernel computes them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import torch

from ..autograd.checks import in_transform, is_functorch_tensor
from ..storch.elemental import safe_divide
from ..typing import Tensor
from . import _native, _triton_atm
from .triangles import Triangles
from .trisum import _uniform, triangle_sum, triangle_sum_vjp

__all__ = ["atm_angular", "atm_energy", "runs_natively"]


class ATMBackend(Protocol):
    """Fast first-order ATM kernel adapter (CPU native or CUDA Triton)."""

    def forward(
        self, triangles: Triangles, factors: Tensor, *, damped: bool
    ) -> Tensor:
        """Compute per-point ATM energies."""

    def fused(
        self, triangles: Triangles, factors: Tensor, *, damped: bool
    ) -> tuple[Tensor, Tensor]:
        """Compute per-point ATM energies and unit-weight backward sums."""

    def backward(
        self,
        triangles: Triangles,
        factors: Tensor,
        grad: Tensor,
        *,
        damped: bool,
    ) -> Tensor:
        """Compute per-entry backward sums for point weights ``grad``."""

    def can_fuse(self) -> bool:
        """Return whether the fused forward-and-backward pass may be used."""


def _select_backend(
    triangles: Triangles | None, *tensors: Tensor
) -> ATMBackend | None:
    """The fast first-order ATM backend, where one runs: the native extension
    on CPU, the Triton kernel on CUDA; else ``None``, and :func:`atm_energy`
    takes the general sum of :mod:`.trisum`. Without `triangles`, for an index
    yet to be built."""
    index = () if triangles is None else (triangles.first,)
    # Any active transform, also one that maps over something else than
    # the factors (e.g. `s9`): an `autograd.Function` would need a rule
    # for it (and has no `jvp` for forward-mode AD).
    if in_transform() or any(
        is_functorch_tensor(t) for t in (*index, *tensors)
    ):
        return None

    devices = {t.device for t in (*index, *tensors)}
    if len(devices) != 1:
        return None

    device_type = next(iter(devices)).type
    if device_type == "cpu":
        return _native.atm_backend(index, tensors)
    if device_type == "cuda":
        return _triton_atm.atm_backend(index, tensors)
    return None


def runs_natively(triangles: Triangles | None, *tensors: Tensor) -> bool:
    """
    Whether :func:`atm_energy` sums the triangles of `triangles` by a fast
    first-order kernel (the native extension on a CPU, the Triton kernel on
    a CUDA device), for factors `tensors`, or tensors of their dtype and
    device (e.g. the positions they are formed from); otherwise it takes the
    general sum of :mod:`tad_mctc.neighbor.trisum`, which runs everywhere.
    With ``triangles`` ``None``, before an index is built, e.g. to decide
    to enumerate the triangles of a neighbour list instead of evaluating all
    triples densely.

    Parameters
    ----------
    triangles : Triangles | None
        The index, or ``None`` before an index is built.
    *tensors : Tensor
        The factors, or what they are formed from, of one floating dtype.

    Returns
    -------
    bool
        ``False`` for CPU tensors where the extension is not requested or
        not loaded, for CUDA tensors without ``triton`` or with
        deterministic algorithms, for tensors on another device, of mixed
        devices or of another dtype than float32 or float64, under
        ``torch.compile``, ``vmap``, ``forward_ad``, or another
        ``torch.func`` transform.
    """
    return _select_backend(triangles, *tensors) is not None


def atm_energy(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
    *,
    chunk: int | None = None,
) -> Tensor:
    """
    The ATM energy of every point, the sum of ``e`` over its triangles (see
    the module docstring), differentiable in the factors to any order, in
    reverse and forward mode, under ``vmap`` and ``torch.compile``.

    Eagerly, energies and their first derivatives come from a fast kernel
    where one runs (see :func:`runs_natively`); where the factors need a
    gradient, its forward pass costs about as much as its backward pass,
    which it then mostly spares. Everything else (higher orders, transforms,
    other devices) is the general sum of :func:`.trisum.triangle_sum`, at a
    memory of the factors and one chunk of candidates.

    A triangle with a side of ``g = 0`` is skipped, with a zero derivative
    by that ``g``: the consumer sets ``g`` to zero for the pairs that are not
    live (beyond the cutoff, padding), whose gradient it drops anyway. A
    factor folded into ``g`` (and ``z`` when `damping` is given) must
    therefore not be zero for a live pair. Other damping functions are a
    formula for :func:`.trisum.triangle_sum`, see :func:`atm_angular`.

    Parameters
    ----------
    triangles : Triangles
        The index, of one system or a flat batch, or (under ``vmap``) the
        stacked indices of the systems of a batch.
    u, g : Tensor
        The factors of the entries of the index, ``(n_entry,)``, in the
        order of the entries (see :attr:`Triangles.slot`), of one floating
        dtype.
    damping : tuple[Tensor, float] | None, optional
        The factors ``z`` of the entries, as `u` and `g`, and the
        coefficient ``b`` of the damping ``1 / (1 + b z z z)``. Defaults to
        none.
    chunk : int | None, optional
        Candidates per chunk of the general sum, see
        :func:`.trisum.triangle_sum`.

    Returns
    -------
    Tensor
        ``(n_point,)``.
    """
    z, coefficient = (None, 0.0) if damping is None else damping
    factors = (u, g) if z is None else (u, g, z)
    backend = _select_backend(triangles, *factors)
    if backend is None:
        fn, fill = _atm_formula(coefficient, z is not None)
        return triangle_sum(triangles, fn, factors, fill=fill, chunk=chunk)

    gradient = torch.is_grad_enabled() and any(t.requires_grad for t in factors)
    fuse = gradient and backend.can_fuse()
    energy: Tensor = _ATM.apply(u, g, z, coefficient, triangles, backend, fuse)
    return energy


def atm_angular(u1: Tensor, u2: Tensor, u3: Tensor) -> Tensor:
    """
    The angular factor of the ATM term of a triangle from the squared
    lengths of its sides,
    ``1 + 3 cos(a) cos(b) cos(c) = 1 + 3/8 L / (u1 u2 u3)``, for a formula
    of :func:`.trisum.triangle_sum` with another damping, e.g.::

        def fn(sides, vertices, params):
            (u1, g1, r1), (u2, g2, r2), (u3, g3, r3) = sides
            damp = my_damping(r1, r2, r3, *params)
            return g1 * g2 * g3 * atm_angular(u1, u2, u3) * damp
    """
    big_l = (u1 + u2 - u3) * (u1 - u2 + u3) * (u2 + u3 - u1)
    return 1.0 + 0.375 * big_l / (u1 * u2 * u3)


def _atm_formula(
    coefficient: float, damped: bool
) -> tuple[Callable[..., Tensor], tuple[float, ...]]:
    """The formula of :func:`atm_energy` for :func:`.trisum.triangle_sum`,
    and the values of `u`, `g` (and `z`) the candidates that are no triangle
    read: one for `u`, so that it is finite, zero for the others."""

    def fn(sides: Any, vertices: Any, params: Any) -> Tensor:
        (u1, g1, *z1), (u2, g2, *z2), (u3, g3, *z3) = sides
        e = (g1 * g2 * g3) * atm_angular(u1, u2, u3)
        if damped:
            e = e / (1.0 + coefficient * (z1[0] * z2[0] * z3[0]))
        # skipped with a side of `g = 0`, also in its derivative by that `g`
        live = (g1 != 0) & (g2 != 0) & (g3 != 0)
        return torch.where(live, e, 0.0)

    return fn, (1.0, 0.0, 0.0) if damped else (1.0, 0.0)


class _ATM(torch.autograd.Function):
    """:func:`atm_energy` through an :class:`ATMBackend`, with `z` ``None``
    for no damping. Where the factors need a gradient, the forward pass also
    forms the sums of the backward pass for weights of one (see the module
    docstring); the backward pass walks the triangles again only for other
    weights."""

    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        g: Tensor,
        z: Tensor | None,
        coefficient: float,
        triangles: Triangles,
        backend: ATMBackend,
        fuse: bool,
    ) -> Tensor:
        damped = z is not None
        factors = _packed(u, g, z, coefficient, need_inv_u=fuse)
        ctx.save_for_backward(u, g, z)
        ctx.coefficient = coefficient
        ctx.triangles = triangles
        ctx.backend = backend
        ctx.ones = None
        if fuse:
            energy, ctx.ones = backend.fused(triangles, factors, damped=damped)
        else:
            energy = backend.forward(triangles, factors, damped=damped)
        return energy

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        u, g, z = ctx.saved_tensors
        nones = (None, None, None, None)
        if torch.is_grad_enabled():  # `create_graph`: differentiable
            fn, fill = _atm_formula(ctx.coefficient, z is not None)
            factors = (u, g) if z is None else (u, g, z)
            d, _, _ = triangle_sum_vjp(
                ctx.triangles, fn, factors, (), (), grad, fill=fill
            )
            return d[0], d[1], d[2] if z is not None else None, *nones

        # The sums of `w e` and `w e bZ/D` per entry: `e` is a product of
        # the `g`, so d/dg = sum(w e) / g, and depends on `z` through
        # `D = 1 + bZ`, so d/dz = -sum(w e bZ/D) / z. Both sums are zero
        # where `g` or `z` is (no triangle).
        damped = z is not None
        sums = _scaled_sums(ctx.triangles, ctx.ones, grad)
        if sums is None:
            sums = ctx.backend.backward(
                ctx.triangles,
                _packed(u, g, z, ctx.coefficient),
                grad.contiguous(),
                damped=damped,
            )

        need_u, need_g, need_z = ctx.needs_input_grad[:3]
        return (
            sums[:, 0].clone() if need_u else None,
            safe_divide(sums[:, 1], g, eps=1.0) if need_g else None,
            (
                safe_divide(sums[:, 2], z, eps=1.0).neg_()
                if need_z and z is not None
                else None
            ),
            *nones,
        )


def _scaled_sums(
    triangles: Triangles, ones: Tensor | None, w: Tensor
) -> Tensor | None:
    """
    The sums of the backward pass for the weights `w` of the points, from
    those for weights of one, `ones`, where the two points of every entry
    have the same weight; otherwise (or without `ones`) ``None``. Exact:
    the points of a triangle are then of one weight, and its share of each
    sum is linear in the sum of their weights. Equal weights of all points
    (the forces) are one case, those of the systems of a batch another.
    """
    if ones is None:
        return None

    if w.numel() == 0:
        return ones

    # Fast path for uniform weights (e.g. forces from `energy.sum()`): check
    # `w` of length `n_point` before gathering over `n_entry` pairs.
    scale, is_one = _uniform(w)
    if scale is not None:
        return ones if is_one else ones * scale
    if w.dim() == 1 and w.stride(0) == 0:
        return None

    weight = w.index_select(0, triangles.centre)
    if not torch.equal(weight, w.index_select(0, triangles.other)):
        return None

    return ones * weight.unsqueeze(-1)


def _packed(
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    coefficient: float,
    *,
    need_inv_u: bool = True,
) -> Tensor:
    """The factors of the kernels, ``(u, g, z, 1 / u)``, one row per entry,
    so that a kernel reads a side from one place, with the coefficient
    folded into ``z``: the kernels damp by ``1 / (1 + z z z)``, which spares
    them a multiplication. Formed where a kernel needs them, not kept from
    the forward to the backward pass."""
    z_col = (
        u
        if z is None
        else z * math.copysign(abs(coefficient) ** (1.0 / 3.0), coefficient)
    )
    inv_u = 1.0 / u if need_inv_u else u
    return torch.stack([u, g, z_col, inv_u], dim=1)

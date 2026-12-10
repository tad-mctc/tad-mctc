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

It runs eagerly only, for CPU tensors: :func:`atm_energy` returns
``None`` where it does not, and the consumer evaluates the term itself.
:func:`runs_natively` tells beforehand, for a consumer that forms the
factors differently for the extension (e.g. in chunks, recomputed in the
backward pass, which only an eager evaluation allows).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch._C._functorch import (  # pyright: ignore[reportMissingImports]
    peek_interpreter_stack,
)

from ..autograd.checks import is_functorch_tensor
from ..typing import Tensor
from . import _native
from .triangles import Triangles

__all__ = ["atm_energy", "runs_natively"]


_CHUNK = 65_536
"""Candidates per chunk of the PyTorch sum, :func:`_atm_torch`."""


def runs_natively(triangles: Triangles, *tensors: Tensor) -> bool:
    """
    Whether :func:`atm_energy` sums the triangles of `triangles` by the
    extension, for factors `tensors`, or tensors of their dtype and device
    (e.g. the positions they are formed from): so that a consumer can form
    the factors for the extension before it calls it.

    Parameters
    ----------
    triangles : Triangles
        The index.
    *tensors : Tensor
        The factors, or what they are formed from, of one floating dtype.

    Returns
    -------
    bool
        ``False`` where the extension is not requested or not loaded, for
        tensors not on the CPU or of another dtype, under ``torch.compile``,
        ``vmap`` or another ``torch.func`` transform.
    """
    # Any active transform, also one that maps over something else than
    # the factors (e.g. `s9`): an `autograd.Function` would need a rule
    # for it.
    if (
        torch.compiler.is_compiling()
        or peek_interpreter_stack() is not None
        or any(is_functorch_tensor(t) for t in (triangles.first, *tensors))
    ):
        return False
    if any(t.device.type != "cpu" for t in (triangles.first, *tensors)):
        return False
    dtypes = {t.dtype for t in tensors}
    if len(dtypes) != 1 or not dtypes <= set(_native.SUPPORTED_DTYPES):
        return False
    return _native._load() is not None


def atm_energy(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
) -> Tensor | None:
    """
    The ATM energy of every point, the sum of ``e`` over its triangles (see
    the module docstring), by the native extension, differentiable in the
    factors: to first order by the extension, to higher orders
    (``create_graph=True``) by PyTorch. Where the factors need a gradient,
    the forward pass costs about as much as the backward pass, which it
    then mostly spares (see the module docstring).

    A triangle with a side of ``g = 0`` is skipped, with a zero derivative
    by that ``g``: the consumer sets ``g`` to zero for the pairs that are not
    live (beyond the cutoff, padding), whose gradient it drops anyway. A
    factor folded into ``g`` must therefore not be zero for a live pair.

    Parameters
    ----------
    triangles : Triangles
        The index, of one system or a flat batch (not stacked).
    u, g : Tensor
        The factors of the entries of the index, ``(n_entry,)``, in the
        order of the entries (see :attr:`Triangles.slot`), of one floating
        dtype.
    damping : tuple[Tensor, float] | None, optional
        The factors ``z`` of the entries, as `u` and `g`, and the
        coefficient ``b`` of the damping ``1 / (1 + b z z z)``. Defaults to
        none.

    Returns
    -------
    Tensor | None
        ``(n_point,)``, or ``None`` where the extension does not run: not
        requested or not loaded, not on the CPU, under ``torch.compile``,
        ``vmap`` or another ``torch.func`` transform. The caller then sums
        the triangles itself.
    """
    z, coefficient = (None, 0.0) if damping is None else damping
    factors = (u, g) if z is None else (u, g, z)
    if not runs_natively(triangles, *factors):
        return None
    module = _native._load()
    assert module is not None, "checked by `runs_natively`"
    # Several threads add the sums of the backward pass atomically, in an
    # order that varies from run to run: deterministically, it takes one
    # thread, and the forward pass keeps its own.
    gradient = torch.is_grad_enabled() and any(t.requires_grad for t in factors)
    fuse = gradient and (
        not torch.are_deterministic_algorithms_enabled()
        or torch.get_num_threads() == 1
    )
    energy: Tensor = _ATM.apply(u, g, z, coefficient, triangles, module, fuse)
    return energy


class _ATM(torch.autograd.Function):
    """:func:`atm_energy` by the extension, with `z` ``None`` for no
    damping. Where the factors need a gradient, the forward pass also forms
    the sums of the backward pass for weights of one (see the module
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
        module: Any,
        fuse: bool,
    ) -> Tensor:
        factors = _packed(u, g, z, coefficient)
        ctx.save_for_backward(u, g, z)
        ctx.coefficient = coefficient
        ctx.triangles = triangles
        ctx.module = module
        ctx.ones = None
        energy: Tensor
        if fuse:
            energy, ctx.ones = module.atm_fused_cpu(*_index(triangles), factors)
        else:
            energy = module.atm_cpu(*_index(triangles), factors)
        return energy

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        u, g, z = ctx.saved_tensors
        nones = (None, None, None, None)
        if torch.is_grad_enabled():  # `create_graph`: differentiable
            du, dg, dz = _atm_vjp_torch(
                ctx.triangles, u, g, z, ctx.coefficient, grad
            )
            return du, dg, dz, *nones

        # The sums of `w e` and `w e bZ/D` per entry: `e` is a product of
        # the `g`, so d/dg = sum(w e) / g, and depends on `z` through
        # `D = 1 + bZ`, so d/dz = -sum(w e bZ/D) / z. Both sums are zero
        # where `g` or `z` is (no triangle).
        sums = _scaled_sums(ctx.triangles, ctx.ones, grad)
        if sums is None:
            sums = ctx.module.atm_backward_cpu(
                *_index(ctx.triangles),
                _packed(u, g, z, ctx.coefficient),
                grad.contiguous(),
                torch.are_deterministic_algorithms_enabled(),
            )
        du, we, wx = sums.unbind(1)
        dg = we / torch.where(g != 0, g, 1.0)
        dz = None if z is None else -wx / torch.where(z != 0, z, 1.0)
        return du, dg, dz, *nones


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
    _, centre, other, _, _ = (
        triangles._plain()
    )  # pylint: disable=protected-access
    weight = w.index_select(0, centre)
    if not torch.equal(weight, w.index_select(0, other)):
        return None
    return ones * weight.unsqueeze(-1)


def _packed(
    u: Tensor, g: Tensor, z: Tensor | None, coefficient: float
) -> Tensor:
    """The factors of the kernels, ``(u, g, z, 1 / u)``, one row per entry,
    so that a kernel reads a side from one place, with the coefficient
    folded into ``z``: the kernels damp by ``1 / (1 + z z z)``, which spares
    them a multiplication. Formed where a kernel needs them, not kept from
    the forward to the backward pass."""
    if z is None:
        z = torch.zeros_like(u)
    else:
        z = z * math.copysign(abs(coefficient) ** (1.0 / 3.0), coefficient)
    return torch.stack([u, g, z, 1.0 / u], dim=1)


def _index(triangles: Triangles) -> tuple[Any, ...]:
    """The arguments of the index to a kernel of the extension."""
    return (
        *triangles._plain(),  # pylint: disable=protected-access
        triangles.n_point,
        int(triangles.base.item()) ** 3,
    )


def _damping_denominator(
    sides: tuple[Tensor, ...], z: Tensor | None, coefficient: float
) -> tuple[Tensor | float, tuple[Tensor, Tensor, Tensor] | None]:
    """``D = 1 + b z z z`` of the triangles with `sides`, one without
    damping, and the factors `z` of their sides."""
    if z is None:
        return 1.0, None
    z1, z2, z3 = (z.index_select(0, s) for s in sides)
    return 1.0 + coefficient * (z1 * z2 * z3), (z1, z2, z3)


def _atm_torch(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
) -> Tensor:
    """:func:`atm_energy` in PyTorch, eagerly: the reference of the
    tests."""
    z, coefficient = (None, 0.0) if damping is None else damping
    energy = u.new_zeros(triangles.n_point)
    total = int(triangles.first[-1].item())
    for start in range(0, total, _CHUNK):
        tri = triangles.chunk(start, min(_CHUNK, total - start), compact=True)
        u1, u2, u3 = (u.index_select(0, s) for s in tri[3:6])
        g1, g2, g3 = (g.index_select(0, s) for s in tri[3:6])
        big_d, _ = _damping_denominator(tri[3:6], z, coefficient)
        angular = (u1 + u2 - u3) * (u1 - u2 + u3) * (u2 + u3 - u1)
        e = (g1 * g2 * g3) * (1.0 + 0.375 * angular / (u1 * u2 * u3)) / big_d
        energy = energy.index_add(0, tri.idx_c, e)
        energy = energy.index_add(0, tri.idx_j, e)
        energy = energy.index_add(0, tri.idx_k, e)
    return energy


def _atm_vjp_torch(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    z: Tensor | None,
    coefficient: float,
    w: Tensor,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """
    The partial derivatives of ``sum(w * atm_energy(...))`` by `u`, `g` and
    `z` (``None`` without damping), in PyTorch, eagerly, differentiable to
    any order: the backward pass with ``create_graph=True``. Written out,
    as the kernel's backward pass forms them, rather than by autograd
    through :func:`_atm_torch`: the factors of a consumer depend on each
    other (`g` and `z` on `u`), and autograd would give the total derivative
    by `u`, through them too. Unlike the kernel's, the derivative by a `g`
    of zero is the full one.
    """
    du, dg = torch.zeros_like(u), torch.zeros_like(g)
    dz = None if z is None else torch.zeros_like(z)
    total = int(triangles.first[-1].item())
    for start in range(0, total, _CHUNK):
        tri = triangles.chunk(start, min(_CHUNK, total - start), compact=True)
        sides = tri[3:6]
        u1, u2, u3 = (u.index_select(0, s) for s in sides)
        g1, g2, g3 = (g.index_select(0, s) for s in sides)
        big_d, zs = _damping_denominator(sides, z, coefficient)
        weight = (
            w.index_select(0, tri.idx_c)
            + w.index_select(0, tri.idx_j)
            + w.index_select(0, tri.idx_k)
        )
        x, y, c = u1 + u2 - u3, u1 - u2 + u3, u2 + u3 - u1
        angular = x * y * c
        big_u = u1 * u2 * u3
        # `w e = A G`, with the angular factor and the damping in `A`
        a = weight * (1.0 + 0.375 * angular / big_u) / big_d
        base = 0.375 * weight * (g1 * g2 * g3) / (big_d * big_u)
        by_u = (
            base * (y * c + x * c - x * y - angular / u1),
            base * (y * c - x * c + x * y - angular / u2),
            base * (x * c + x * y - y * c - angular / u3),
        )
        by_g = (a * g2 * g3, a * g1 * g3, a * g1 * g2)
        for side, d_u, d_g in zip(sides, by_u, by_g):
            du = du.index_add(0, side, d_u)
            dg = dg.index_add(0, side, d_g)
        if dz is not None and zs is not None:
            z1, z2, z3 = zs
            we = a * (g1 * g2 * g3)
            for side, others in zip(sides, (z2 * z3, z1 * z3, z1 * z2)):
                dz = dz.index_add(0, side, -coefficient * we * others / big_d)
    return du, dg, dz

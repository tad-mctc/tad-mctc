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

from ..autograd.checks import in_transform, is_functorch_tensor
from ..storch.elemental import safe_divide
from ..typing import Tensor
from . import _native
from .triangles import Triangles

__all__ = ["atm_energy", "runs_natively"]


_CHUNK = 65_536
"""Candidates per chunk of the PyTorch sum, :func:`_atm_torch`."""


def _load_native(triangles: Triangles | None, *tensors: Tensor) -> Any | None:
    """Return the loaded native module when ATM can run natively, else
    ``None``. Without `triangles`, for an index yet to be built."""
    index = () if triangles is None else (triangles.first,)
    # Any active transform, also one that maps over something else than
    # the factors (e.g. `s9`): an `autograd.Function` would need a rule
    # for it (and has no `jvp` for forward-mode AD).
    if in_transform() or any(
        is_functorch_tensor(t) for t in (*index, *tensors)
    ):
        return None

    if any(t.device.type != "cpu" for t in (*index, *tensors)):
        return None

    dtypes = {t.dtype for t in tensors}
    if len(dtypes) != 1 or not dtypes <= set(_native.SUPPORTED_DTYPES):
        return None

    return _native._load()


def runs_natively(triangles: Triangles | None, *tensors: Tensor) -> bool:
    """
    Whether :func:`atm_energy` sums the triangles of `triangles` by the
    extension, for factors `tensors`, or tensors of their dtype and device
    (e.g. the positions they are formed from): so that a consumer can form
    the factors for the extension before it calls it, or (with ``triangles``
    ``None``) decide to enumerate the triangles of a neighbour list instead
    of evaluating all triples densely.

    Parameters
    ----------
    triangles : Triangles | None
        The index, or ``None`` before an index is built.
    *tensors : Tensor
        The factors, or what they are formed from, of one floating dtype.

    Returns
    -------
    bool
        ``False`` where the extension is not requested or not loaded, for
        tensors not on the CPU or of another dtype, under ``torch.compile``,
        ``vmap``, ``forward_ad``, or another ``torch.func`` transform.
    """
    return _load_native(triangles, *tensors) is not None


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
    factor folded into ``g`` (and ``z`` when `damping` is given) must
    therefore not be zero for a live pair.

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
        ``vmap``, ``forward_ad``, or another ``torch.func`` transform. The
        caller then sums the triangles itself.
    """
    z, coefficient = (None, 0.0) if damping is None else damping
    factors = (u, g) if z is None else (u, g, z)
    module = _load_native(triangles, *factors)
    if module is None:
        return None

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
        damped = z is not None
        factors = _packed(u, g, z, coefficient, need_inv_u=fuse)
        ctx.save_for_backward(u, g, z)
        ctx.coefficient = coefficient
        ctx.triangles = triangles
        ctx.module = module
        ctx.ones = None
        energy: Tensor
        if fuse:
            energy, ctx.ones = module.atm_fused_cpu(
                *_index(triangles), factors, damped
            )
        else:
            energy = module.atm_cpu(*_index(triangles), factors, damped)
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
        damped = z is not None
        sums = _scaled_sums(ctx.triangles, ctx.ones, grad)
        if sums is None:
            sums = ctx.module.atm_backward_cpu(
                *_index(ctx.triangles),
                _packed(u, g, z, ctx.coefficient),
                grad.contiguous(),
                torch.are_deterministic_algorithms_enabled(),
                damped,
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
    if w.stride(0) == 0 or bool((w == w[0]).all()):
        scale = float(w[0].item())
        if not math.isnan(scale):
            return ones if scale == 1.0 else ones * scale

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


def _index(triangles: Triangles) -> tuple[Any, ...]:
    """The arguments of the index to a kernel of the extension."""
    return (
        triangles.first,
        triangles.centre,
        triangles.other,
        triangles.code if triangles.periodic else None,
        triangles.key,
        triangles.n_point,
        int(triangles.base.item()) ** 3,
    )


def _atm_torch(
    triangles: Triangles,
    u: Tensor,
    g: Tensor,
    damping: tuple[Tensor, float] | None = None,
) -> Tensor:
    """:func:`atm_energy` in PyTorch, eagerly: used for higher-order
    derivatives (``create_graph=True``) and as the test reference."""
    z, coefficient = (None, 0.0) if damping is None else damping
    energy = u.new_zeros(triangles.n_point)
    total = int(triangles.first[-1].item())
    for start in range(0, total, _CHUNK):
        tri = triangles.chunk(start, min(_CHUNK, total - start), compact=True)
        sides = tri[3:6]
        u1, u2, u3 = (u.index_select(0, s) for s in sides)
        g1, g2, g3 = (g.index_select(0, s) for s in sides)
        if z is None:
            big_d: Tensor | float = 1.0
        else:
            z1, z2, z3 = (z.index_select(0, s) for s in sides)
            big_d = 1.0 + coefficient * (z1 * z2 * z3)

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
    `z` (``None`` without damping), differentiable to any order: the backward
    pass with ``create_graph=True``. Uses ``torch.func.vjp`` over
    :func:`_atm_torch` so `u`, `g` and `z` are differentiated as independent
    primals even when the caller's `g` or `z` depend on `u`.
    """

    def atm_of_factors(u_: Tensor, g_: Tensor, *z_opt: Tensor) -> Tensor:
        damping = (z_opt[0], coefficient) if z_opt else None
        return _atm_torch(triangles, u_, g_, damping)

    args: tuple[Tensor, ...] = (u, g) if z is None else (u, g, z)
    _, vjp_fn = torch.func.vjp(atm_of_factors, *args)
    partials = vjp_fn(w)
    return partials[0], partials[1], None if z is None else partials[2]

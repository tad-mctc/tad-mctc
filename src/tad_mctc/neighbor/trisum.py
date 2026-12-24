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
Triangle sums
=============

A three-body term summed over the triangles of a
:class:`~tad_mctc.neighbor.triangles.Triangles` or
:class:`~tad_mctc.neighbor.tile_triangles.TileTriangles` index, for any
formula of the triangle, differentiable to any order, in reverse and forward
mode, under ``vmap`` and ``torch.compile``, at a memory of the inputs and one
chunk of candidates, never of all triangles.

The term is given by values per entry (pair) of the index, e.g. the squared
distance and the coefficients of a pair, optionally values per point (atom)
and parameters, and a function ``fn`` of one triangle, vectorised over a
chunk of them::

    e = fn(sides, vertices, params)

where ``sides`` holds, for the three sides ``(cj, ck, jk)``, the tuple of the
entry values of that side, ``vertices`` for the three points ``(c, j, k)``
the tuple of their point values, and ``params`` the parameters as given.
:func:`triangle_sum` returns, for every point, the sum of ``e`` over its
triangles.

Why this exists
---------------
Summed with PyTorch over the chunks of :meth:`Triangles.chunk`, the autograd
graph of a three-body term keeps every chunk, about a hundred bytes per
candidate triangle and more at higher orders: it fills a GPU at a few
thousand atoms, and the force-matching fit of a parameter (a derivative of
the forces) long before. Checkpointing each chunk does not help beyond first
order, because the recomputed graphs are again kept for the next order.

Here the sum is a gather of the values of the sides and points of each
triangle, ``fn``, and a scatter to the points, and its derivative is again
one: a gather of the same values and of the cotangents, the derivative of
``fn`` (by :mod:`torch.func`, chunk by chunk) and a scatter to the entries,
points and parameters. So one autograd function, :class:`_TriangleReduce`,
evaluates every order: its backward pass (and its forward-mode ``jvp``) is
the same function with the derivative of its formula, and walks the chunks
again, keeping nothing per triangle. Each order costs a few walks over the
candidates. A fast kernel for one formula and first order only (e.g. the
native or Triton ATM sum of :mod:`tad_mctc.neighbor.atm`) is faster; this is
the general case.

Under ``torch.compile``, a transform inside the compiled function (e.g.
``torch.compile(grad(f))``, to any order) differentiates the plain gathers and
scatters of the walk instead, since Dynamo loses nested derivatives of an
autograd function (see :mod:`tad_mctc.autograd._function`). What is then kept
per triangle is up to the compiler. The backward pass of a compiled function
walks the chunks again as above.

Candidates that are no triangle of the list (in chunks of fixed shape, see
:meth:`Triangles.chunk`, or inactive slots of a :class:`TileTriangles` block)
read `fill` instead of the values of their sides, so that ``fn`` stays finite
there, and their ``e`` is dropped.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree as pytree

from ..autograd._function import CustomFunction, jvp_tangent
from ..autograd.checks import in_transform, is_functorch_tensor
from ..typing import Tensor
from ._trisum_walkers import (
    IndexTensors,
    IndexWalker,
    mask_candidates,
    prepare_index,
)

if TYPE_CHECKING:
    from .tile_triangles import TileTriangles
    from .triangles import Triangles

__all__ = ["triangle_sum", "triangle_sum_vjp"]


TriangleFn = Callable[..., Tensor]
"""``fn(sides, vertices, params) -> e``, see the module docstring."""


@dataclasses.dataclass(frozen=True)
class _Spec:
    """
    The static part of a reduction: the index walker, the per-chunk function
    `fn`, and how its inputs and outputs are grouped.

    ``fn(valid, sides, vertices, globals, eager)`` gets, for the three sides,
    the tuples of the `n_entry` entry inputs, for the three points the tuples
    of the `n_point` point inputs, the `n_global` global inputs, and whether
    the currently executing walk is running eagerly (outside transforms,
    ``torch.compile``, and ``meta``), and returns
    ``(entry_out, point_out, global_out)``: for the three sides tuples of
    `n_entry_out` values per candidate, scattered to the entries; for the
    three points tuples of `n_point_out` values per candidate, scattered to
    the points; and `n_global_out` values already summed over the chunk.
    Invalid candidates must contribute nothing (``fn`` masks them).

    A dataclass, not a named tuple: the inputs of the autograd function are
    flattened as a pytree by ``vmap``, and the spec must stay one leaf.
    """

    walker: IndexWalker
    fn: Callable[..., Any]
    n_entry: int
    n_point: int
    n_global: int
    n_entry_out: int
    n_point_out: int
    n_global_out: int
    fills: tuple[float, ...]
    capacity: int
    points: int
    chunk: int
    eager: bool = False
    fused: bool = False
    active: tuple[bool, ...] | None = None


def _split(
    spec: _Spec, flat: Sequence[Any]
) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """Group a flat sequence of inputs as ``(entry, point, global)``."""
    ne, np_ = spec.n_entry, spec.n_point
    return (
        tuple(flat[:ne]),
        tuple(flat[ne : ne + np_]),
        tuple(flat[ne + np_ :]),
    )


def _active_flags(
    spec: _Spec, active: tuple[bool, ...] | None
) -> tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
    """Active-gradient masks grouped as ``(entry, point, global)``."""
    if active is None:
        return (
            (True,) * spec.n_entry,
            (True,) * spec.n_point,
            (True,) * spec.n_global,
        )
    return _split(spec, active)


def _select_active(
    values: tuple[Any, ...], flags: tuple[bool, ...]
) -> tuple[Any, ...]:
    return tuple(v for v, keep in zip(values, flags) if keep)


def _merge_active(
    active_vals: tuple[Any, ...],
    full_vals: tuple[Any, ...],
    flags: tuple[bool, ...],
) -> tuple[Any, ...]:
    it = iter(active_vals)
    return tuple(
        next(it) if keep else orig for orig, keep in zip(full_vals, flags)
    )


def _unpack_active(
    active_vals: Sequence[Tensor], active: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    it = iter(active_vals)
    return tuple(next(it) if keep else None for keep in active)


def _bind_active(
    fn: Callable[..., Any],
    valid: Any,
    sides: tuple[tuple[Tensor, ...], ...],
    vertices: tuple[tuple[Tensor, ...], ...],
    globals_: tuple[Tensor, ...],
    ae: tuple[bool, ...],
    ap: tuple[bool, ...],
    ag: tuple[bool, ...],
    eager: bool,
) -> tuple[tuple[Any, ...], Callable[..., Any]]:
    """Select active primals and bind inactive inputs of ``fn`` as constants."""
    active_primals = (
        tuple(_select_active(ps, ae) for ps in sides),
        tuple(_select_active(pv, ap) for pv in vertices),
        _select_active(globals_, ag),
    )

    def of_primals(s_: Any, v_: Any, g_: Any) -> Any:
        s_full = tuple(_merge_active(sa, ps, ae) for sa, ps in zip(s_, sides))
        v_full = tuple(
            _merge_active(va, pv, ap) for va, pv in zip(v_, vertices)
        )
        g_full = _merge_active(g_, globals_, ag)
        return fn(valid, s_full, v_full, g_full, eager)

    return active_primals, of_primals


def _vjp_spec(spec: _Spec, active: tuple[bool, ...] | None = None) -> _Spec:
    """
    The reduction of the vector-Jacobian product of `spec`: its inputs are
    those of `spec` and the cotangents of its outputs (entry and point
    cotangents gathered per side and point, global ones as globals), its
    outputs the cotangents of the active inputs of `spec`, by category.
    """
    ne, np_, ng = spec.n_entry, spec.n_point, spec.n_global
    neo, npo, ngo = spec.n_entry_out, spec.n_point_out, spec.n_global_out
    ae, ap, ag = _active_flags(spec, active)
    fn = spec.fn

    def vjp_fn(
        valid: Any, sides: Any, vertices: Any, globals_: Any, eager: bool
    ) -> Any:
        primal_sides = tuple(x[:ne] for x in sides)
        primal_vertices = tuple(x[:np_] for x in vertices)
        primal_globals = tuple(globals_[:ng])
        cot_sides = tuple(x[ne:] for x in sides)
        cot_vertices = tuple(x[np_:] for x in vertices)
        cot_globals = tuple(globals_[ng:])
        if valid is not None:
            # `cot_sides` are already zeroed on `~valid` by the walkers via
            # `fills`; only `cot_vertices` (which have no fills) need masking.
            cot_vertices = tuple(
                tuple(mask_candidates(valid, c) for c in cs)
                for cs in cot_vertices
            )

        active_primals, of_primals = _bind_active(
            fn,
            valid,
            primal_sides,
            primal_vertices,
            primal_globals,
            ae,
            ap,
            ag,
            eager,
        )

        if eager:
            # eagerly (outside transforms, see `_apply`): plain autograd on the
            # chunk, which spares the overhead of the functorch transform
            return _autograd_vjp(
                of_primals,
                active_primals,
                (cot_sides, cot_vertices, cot_globals),
            )

        out, pullback = torch.func.vjp(  # type: ignore[misc]
            of_primals, *active_primals
        )
        e_out, p_out, g_out = out
        cot = (
            tuple(
                tuple(c.expand_as(o) for c, o in zip(cs, os))
                for cs, os in zip(cot_sides, e_out)
            ),
            tuple(
                tuple(c.expand_as(o) for c, o in zip(cs, os))
                for cs, os in zip(cot_vertices, p_out)
            ),
            tuple(c.expand_as(o) for c, o in zip(cot_globals, g_out)),
        )
        d_sides, d_vertices, d_globals = pullback(cot)
        d_globals = tuple(
            torch.zeros_like(g) if d is None else d
            for d, g in zip(d_globals, active_primals[2])
        )
        return d_sides, d_vertices, d_globals

    return dataclasses.replace(
        spec,
        fn=vjp_fn,
        n_entry=ne + neo,
        n_point=np_ + npo,
        n_global=ng + ngo,
        n_entry_out=sum(ae),
        n_point_out=sum(ap),
        n_global_out=sum(ag),
        fills=spec.fills + (0.0,) * neo,
        active=None,
    )


def _autograd_vjp(
    fn: Callable[..., Any],
    primals: tuple[Any, ...],
    cotangents: Any,
    *,
    with_value: bool = False,
) -> Any:
    """
    The vector-Jacobian product of ``fn(*primals)`` (nested tuples of
    tensors) with `cotangents` (entry and point cotangents per value, global
    ones broadcast), by ``torch.autograd.grad`` on a graph of one chunk, as
    :func:`torch.func.vjp` returns it. Nested in the same of a higher order
    (whose chunk graph its inputs then belong to), it differentiates its
    inputs themselves and keeps the graph of the product.
    """
    leaves, spec = pytree.tree_flatten(primals)
    nested = torch.is_grad_enabled()
    leaves = [
        x if x.requires_grad else x.detach().requires_grad_() for x in leaves
    ]
    with torch.enable_grad():
        out = fn(*pytree.tree_unflatten(leaves, spec))
        outs = pytree.tree_leaves(out)
        if callable(cotangents):
            cotangents = cotangents(out)
        cots = [
            c.expand_as(o) for c, o in zip(pytree.tree_leaves(cotangents), outs)
        ]
        pairs = [(o, c) for o, c in zip(outs, cots) if o.requires_grad]
        if pairs and leaves:
            grads = torch.autograd.grad(
                [o for o, _ in pairs],
                leaves,
                [c for _, c in pairs],
                allow_unused=True,
                materialize_grads=True,
                create_graph=nested,
            )
        else:
            grads = tuple(torch.zeros_like(x) for x in leaves)
    if not nested:
        grads = tuple(g.detach() for g in grads)
        out = pytree.tree_map(torch.Tensor.detach, out)
    grads = pytree.tree_unflatten(list(grads), spec)
    return (out, grads) if with_value else grads


def _fused_spec(spec: _Spec) -> _Spec:
    """
    The reduction of `spec` that also returns the sums of its backward pass
    for cotangents of one for its point outputs (and zero for the others),
    from the same evaluation of each chunk: for the gradients of the sum of
    the energies (the forces), the backward pass then only scales them. As
    the native ATM sum does, see :mod:`tad_mctc.neighbor.atm`.
    """
    ae, ap, ag = _active_flags(spec, spec.active)
    fn = spec.fn

    def fused_fn(
        valid: Any, sides: Any, vertices: Any, globals_: Any, eager: bool
    ) -> Any:
        active_primals, of_primals = _bind_active(
            fn, valid, sides, vertices, globals_, ae, ap, ag, eager
        )

        def ones(out: Any) -> Any:
            e_out, p_out, g_out = out
            return (
                tuple(tuple(torch.zeros_like(o) for o in os) for os in e_out),
                tuple(tuple(torch.ones_like(o) for o in os) for os in p_out),
                tuple(torch.zeros_like(o) for o in g_out),
            )

        out, grads = _autograd_vjp(
            of_primals, active_primals, ones, with_value=True
        )
        (e_out, p_out, g_out), (d_s, d_v, d_g) = out, grads
        return (
            tuple(tuple(eo) + tuple(ds) for eo, ds in zip(e_out, d_s)),
            tuple(tuple(po) + tuple(dv) for po, dv in zip(p_out, d_v)),
            tuple(g_out) + tuple(d_g),
        )

    return dataclasses.replace(
        spec,
        fn=fused_fn,
        n_entry_out=spec.n_entry_out + sum(ae),
        n_point_out=spec.n_point_out + sum(ap),
        n_global_out=spec.n_global_out + sum(ag),
        fused=False,
        active=None,
    )


def _uniform(w: Tensor) -> tuple[Tensor | None, bool]:
    """
    Return ``(scale, is_one)`` when all entries of ``w`` share one
    finite value (a 0-D tensor and whether it equals ``1.0``), else
    ``(None, False)``.
    """
    if (
        w.numel() == 0
        or w.device.type == "meta"
        or in_transform()
        or is_functorch_tensor(w)
    ):
        return None, False

    first = w.reshape(-1)[0]
    if w.dim() == 1 and w.stride(0) == 0:
        val = float(first.item())
        return (None, False) if not math.isfinite(val) else (first, val == 1.0)

    same, is_one = torch.stack(
        ((w == first).all() & torch.isfinite(first), first == 1.0)
    ).tolist()
    return (first, bool(is_one)) if same else (None, False)


def _jvp_spec(spec: _Spec, active: tuple[bool, ...] | None = None) -> _Spec:
    """
    The reduction of the Jacobian-vector product of `spec`: its inputs
    are those of `spec` and the tangents of its active inputs, its outputs
    the tangents of the outputs of `spec`.
    """
    ne, np_, ng = spec.n_entry, spec.n_point, spec.n_global
    ae, ap, ag = _active_flags(spec, active)
    fn = spec.fn

    def jvp_fn(
        valid: Any, sides: Any, vertices: Any, globals_: Any, eager: bool
    ) -> Any:
        del eager
        primal_sides = tuple(x[:ne] for x in sides)
        primal_vertices = tuple(x[:np_] for x in vertices)
        primal_globals = tuple(globals_[:ng])
        tangents = (
            tuple(x[ne:] for x in sides),
            tuple(x[np_:] for x in vertices),
            tuple(globals_[ng:]),
        )
        # `jvp_tangent` evaluates `of_primals` inside a forward-AD transform.
        active_primals, of_primals = _bind_active(
            fn,
            valid,
            primal_sides,
            primal_vertices,
            primal_globals,
            ae,
            ap,
            ag,
            False,
        )
        return jvp_tangent(of_primals, active_primals, tangents)

    return dataclasses.replace(
        spec,
        fn=jvp_fn,
        n_entry=ne + sum(ae),
        n_point=np_ + sum(ap),
        n_global=ng + sum(ag),
        fills=spec.fills + (0.0,) * sum(ae),
        active=None,
    )


def _index_device(index: IndexTensors) -> torch.device:
    """Device of a flat index tuple (slot 0 is always a non-``None`` tensor)."""
    first = index[0]
    assert first is not None
    return first.device


def _unpack_index(
    spec: _Spec, flat: Sequence[Any]
) -> tuple[IndexTensors, Sequence[Any]]:
    """Split flat autograd inputs into ``(index, value_inputs)``."""
    n = spec.walker.n_index
    return tuple(flat[:n]), flat[n:]


def _apply(
    spec: _Spec,
    index: IndexTensors,
    inputs: Sequence[Tensor],
    *,
    fuse: bool = False,
) -> tuple[Tensor, ...]:
    """
    Evaluate the reduction `spec`, recorded for differentiation; with
    `fuse`, eagerly and where an input needs a gradient, together with the
    sums of the backward pass for cotangents of one (see `_fused_spec`).
    """
    # Eager mode runs only where nothing traces the walk (each reduction
    # decides for itself: a backward pass under `vmap`, e.g. of `jacrev`,
    # walks fixed-shape chunks although its forward did not).
    eager = (
        _index_device(index).type != "meta"
        and not in_transform()
        and not any(
            is_functorch_tensor(t) for t in (*index, *inputs) if t is not None
        )
    )
    fused = (
        fuse
        and eager
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in inputs)
    )
    active = tuple(t.requires_grad for t in inputs) if fused else None
    if (eager, fused, active) != (spec.eager, spec.fused, spec.active):
        spec = dataclasses.replace(
            spec, eager=eager, fused=fused, active=active
        )
    out = _TriangleReduce.apply(spec, *index, *inputs)
    out = out if isinstance(out, tuple) else (out,)
    if fused:
        n_out = spec.n_entry_out + spec.n_point_out + spec.n_global_out
        out = out[:n_out]
    return out


def _reorder_fused(spec: _Spec, out: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """
    The outputs of :func:`_fused_spec` (by category, each category the
    outputs of `spec` and then the active sums) as the outputs of `spec`
    followed by the sums, ordered as the active inputs of `spec`.
    """
    neo, npo, ngo = spec.n_entry_out, spec.n_point_out, spec.n_global_out
    ae, ap, _ = _active_flags(spec, spec.active)
    ne, np_ = sum(ae), sum(ap)
    e_all = out[: neo + ne]
    p_all = out[neo + ne : neo + ne + npo + np_]
    g_all = out[neo + ne + npo + np_ :]
    return (
        tuple(e_all[:neo])
        + tuple(p_all[:npo])
        + tuple(g_all[:ngo])
        + tuple(e_all[neo:])
        + tuple(p_all[npo:])
        + tuple(g_all[ngo:])
    )


class _TriangleReduce(CustomFunction):
    """
    The reduction of a :class:`_Spec` over the candidates of an index;
    its derivatives, in both modes, are reductions again (see the module
    docstring).
    """

    differentiable_forward = True
    generate_vmap_rule = True

    @staticmethod
    def forward(spec: _Spec, *flat: Any) -> Any:
        index, values = _unpack_index(spec, flat)
        entry, point, globals_ = _split(spec, values)
        if spec.fused:
            # the outputs, then the sums of the backward pass for ones
            out = spec.walker.walk(
                _fused_spec(spec), index, entry, point, globals_
            )
            return _reorder_fused(spec, out)
        out = spec.walker.walk(spec, index, entry, point, globals_)
        return out if len(out) != 1 else out[0]

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        spec, *flat = inputs
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        CustomFunction.save(ctx, *flat)
        ctx.ones = None
        if spec.fused:
            n_out = spec.n_entry_out + spec.n_point_out + spec.n_global_out
            active_ones = output[n_out:]
            assert spec.active is not None
            ctx.mark_non_differentiable(*active_ones)
            ctx.ones = _unpack_active(active_ones, spec.active)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        spec: _Spec = ctx.spec
        n_idx = spec.walker.n_index
        flat = CustomFunction.saved(ctx)
        index, raw_inputs = _unpack_index(spec, flat)
        inputs: list[Tensor] = list(raw_inputs)
        needs = tuple(ctx.needs_input_grad[1 + n_idx :])
        if not any(needs):
            return (None,) * (1 + n_idx + len(inputs))

        entry, point, globals_ = _split(spec, inputs)
        index_device = _index_device(index)

        n_out = spec.n_entry_out + spec.n_point_out + spec.n_global_out
        raw_cot: list[Tensor | None] = list(grads)[:n_out]
        if any(g is None for g in raw_cot):
            # cotangents of absent outputs are zero, of the shape of the output
            ref = _shapes(spec, index, entry, point, globals_)
            cot: list[Tensor] = [
                (
                    torch.zeros(shape, dtype=dt, device=index_device)
                    if g is None
                    else g
                )
                for g, (shape, dt) in zip(raw_cot, ref)
            ]
        else:
            cot = [g for g in raw_cot if g is not None]
        # Forces: the backward pass for cotangents of one, from the forward
        # pass, scaled (not differentiable, so only without `create_graph`).
        if (
            ctx.ones is not None
            and not torch.is_grad_enabled()
            and spec.n_point_out == 1
            and n_out == 1
        ):
            scale, is_one = _uniform(cot[0])
            if scale is not None:
                return (None,) * (1 + n_idx) + tuple(
                    (
                        None
                        if x is None or not need
                        else (x.clone() if is_one else x * scale)
                    )
                    for x, need in zip(ctx.ones, needs)
                )

        g_entry = cot[: spec.n_entry_out]
        g_point = cot[spec.n_entry_out : spec.n_entry_out + spec.n_point_out]
        g_global = cot[spec.n_entry_out + spec.n_point_out :]

        vjp = _vjp_spec(spec, active=needs)
        d = _apply(
            vjp,
            index,
            [*entry, *g_entry, *point, *g_point, *globals_, *g_global],
        )
        return (None,) * (1 + n_idx) + _unpack_active(d, needs)

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> Any:
        spec: _Spec = ctx.spec
        n_idx = spec.walker.n_index
        flat = CustomFunction.saved(ctx)
        index, raw_inputs = _unpack_index(spec, flat)
        inputs: list[Tensor] = list(raw_inputs)
        entry, point, globals_ = _split(spec, inputs)
        input_tangents = tangents[1 + n_idx :]
        active = tuple(v is not None for v in input_tangents)
        index_device = _index_device(index)
        if not any(active):
            ref = _shapes(spec, index, entry, point, globals_)
            out = tuple(
                torch.zeros(shape, dtype=dt, device=index_device)
                for shape, dt in ref
            )
            return out if len(out) != 1 else out[0]

        ae, ap, ag = _active_flags(spec, active)
        t_entry, t_point, t_global = _split(spec, input_tangents)
        out = _apply(
            _jvp_spec(spec, active=active),
            index,
            [
                *entry,
                *_select_active(t_entry, ae),
                *point,
                *_select_active(t_point, ap),
                *globals_,
                *_select_active(t_global, ag),
            ],
        )
        return out if len(out) != 1 else out[0]


def _shapes(
    spec: _Spec,
    index: IndexTensors,
    entry: tuple[Tensor, ...],
    point: tuple[Tensor, ...],
    globals_: tuple[Tensor, ...],
) -> list[tuple[tuple[int, ...], torch.dtype]]:
    """Shapes and dtypes of the outputs of `spec`, from an empty chunk."""
    empty = dataclasses.replace(spec, capacity=0, eager=False)
    out = spec.walker.walk(empty, index, entry, point, globals_)
    return [(tuple(o.shape), o.dtype) for o in out]


def _setup(
    triangles: Triangles | TileTriangles,
    fn: TriangleFn,
    entry: Sequence[Tensor],
    point: Sequence[Tensor],
    params: Sequence[Tensor],
    fill: float | Sequence[float],
    chunk: int | None,
) -> tuple[_Spec, IndexTensors]:
    """The reduction of :func:`triangle_sum` and the flat index tensors."""
    fills = (
        (float(fill),) * len(entry)
        if isinstance(fill, (int, float))
        else tuple(float(f) for f in fill)
    )
    if len(fills) != len(entry):
        raise ValueError(
            f"{len(fills)} fill values given for {len(entry)} entry inputs."
        )

    prepared = prepare_index(triangles, entry, point, params, chunk)

    def reduced(
        valid: Any, sides: Any, vertices: Any, globals_: Any, eager: bool
    ) -> Any:
        del eager
        e = fn(sides, vertices, globals_)
        if valid is not None:
            e = mask_candidates(valid, e)
        return ((), (), ()), ((e,), (e,), (e,)), ()

    spec = _Spec(
        walker=prepared.walker,
        fn=reduced,
        n_entry=len(entry),
        n_point=len(point),
        n_global=len(params),
        n_entry_out=0,
        n_point_out=1,
        n_global_out=0,
        fills=fills,
        capacity=prepared.capacity,
        points=prepared.points,
        chunk=prepared.chunk,
    )
    return spec, prepared.tensors


def triangle_sum_vjp(
    triangles: Triangles | TileTriangles,
    fn: TriangleFn,
    entry: Sequence[Tensor],
    point: Sequence[Tensor],
    params: Sequence[Tensor],
    cotangent: Tensor,
    *,
    fill: float | Sequence[float] = 1.0,
    chunk: int | None = None,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    """
    The vector-Jacobian product of :func:`triangle_sum` with the cotangent
    of its energies, ``(n_point,)``: the derivatives of
    ``sum(cotangent * triangle_sum(...))`` by `entry`, `point` and `params`,
    differentiable again (to any order, at the same memory), without the
    walk of the energies. For a fast first-order kernel whose backward pass
    with ``create_graph=True`` needs a differentiable one.

    Accepts either :class:`~tad_mctc.neighbor.triangles.Triangles` or
    :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`; call
    :meth:`~tad_mctc.neighbor.tile_triangles.TileTriangles.materialize_triples`
    eagerly before tracing under ``torch.compile`` or ``torch.func``.

    Parameters
    ----------
    triangles : Triangles | TileTriangles
        Index of the triangles, see :func:`triangle_sum`.
    fn : TriangleFn
        Three-body term, see :func:`triangle_sum`.
    entry : Sequence[Tensor]
        Values per entry of the index.
    point : Sequence[Tensor]
        Values per point, ``(n_point, ...)``.
    params : Sequence[Tensor]
        Other tensors ``fn`` depends on.
    cotangent : Tensor
        Cotangent of the energies, shape ``(n_point,)``.
    fill : float | Sequence[float], optional
        Value of each entry input for candidates that are no triangle, see
        :func:`triangle_sum`. Defaults to ``1.0``.
    chunk : int | None, optional
        Candidates per chunk, see :func:`triangle_sum`. Defaults to ``None``,
        i.e., the default of the device.

    Returns
    -------
    tuple
        The derivatives by `entry`, by `point` and by `params`.
    """
    spec, index = _setup(triangles, fn, entry, point, params, fill, chunk)
    d = _apply(_vjp_spec(spec), index, [*entry, *point, cotangent, *params])
    return _split(spec, d)


def triangle_sum(
    triangles: Triangles | TileTriangles,
    fn: TriangleFn,
    entry: Sequence[Tensor] = (),
    point: Sequence[Tensor] = (),
    params: Sequence[Tensor] = (),
    *,
    fill: float | Sequence[float] = 1.0,
    chunk: int | None = None,
) -> Tensor:
    """
    The sum of a three-body term over the triangles of `triangles`, per
    point: every point gets the sum of ``e`` over the triangles it is a
    point of (see the module docstring).

    Differentiable to any order by `entry`, `point` and `params`, in reverse
    and forward mode, at a memory of the inputs and one chunk; under
    ``vmap`` (also over the systems of stacked :class:`Triangles`, see
    :func:`~tad_mctc.neighbor.list.split_by_system`) and ``torch.compile``
    (for its memory with transforms, see the module docstring).
    For :class:`~tad_mctc.neighbor.tile_triangles.TileTriangles`, call
    :meth:`~tad_mctc.neighbor.tile_triangles.TileTriangles.materialize_triples`
    eagerly before running under ``torch.compile`` or ``torch.func``
    transforms.

    Parameters
    ----------
    triangles : Triangles | TileTriangles
        The index, of one system or a flat batch (or stacked :class:`Triangles`
        under ``vmap``).
    fn : Callable
        ``fn(sides, vertices, params) -> e``: ``sides`` holds three tuples,
        of the sides ``cj``, ``ck`` and ``jk``, each with the values of
        `entry` for that side, ``(n, ...)``; ``vertices`` three tuples, of
        the points ``c``, ``j`` and ``k``, with the values of `point`; and
        ``params`` the tensors of `params` as given. Returns ``(n,)``. It is
        differentiated by :mod:`torch.func`, so it must be a function of its
        arguments only (no in-place updates of them, no host reads).
    entry : Sequence[Tensor], optional
        Values per entry of the index: ``(n_entry, ...)`` for
        :class:`Triangles` (in the order of :attr:`Triangles.slot`) or
        ``(n_tile_pairs, 8, 8, ...)`` for :class:`TileTriangles`.
    point : Sequence[Tensor], optional
        Values per point, ``(n_point, ...)``.
    params : Sequence[Tensor], optional
        Other tensors ``fn`` depends on, e.g. parameters of a fit.
    fill : float | Sequence[float], optional
        The value of each entry input that the candidates which are no
        triangle (or inactive slots of a :class:`TileTriangles` block) read
        instead of their sides', so that ``fn`` stays finite there (and its
        derivatives). One for all or one per entry input. Defaults to one.
    chunk : int | None, optional
        Candidates per chunk; the memory is about that of a few dozen values
        per candidate of a chunk. Defaults to 65,536 on a CPU, 262,144 on a
        GPU and 2**20 under ``torch.compile``.

    Returns
    -------
    Tensor
        ``(n_point,)``, the sum of ``e`` over the triangles of each point.
    """
    spec, index = _setup(triangles, fn, entry, point, params, fill, chunk)
    (energy,) = _apply(spec, index, [*entry, *point, *params], fuse=True)
    return energy

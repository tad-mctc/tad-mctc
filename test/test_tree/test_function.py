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
Test `NodeFunction`: custom autograd functions with `Node` arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch.func import grad, jacfwd, jacrev, vmap
from torch.utils import _pytree as pytree

from tad_mctc._version import __tversion__
from tad_mctc.tools.testing import requires_compile
from tad_mctc.tree import Node, NodeFunction, child, context

from ..conftest import DEVICE
from ..utils import compile_fullgraph

DTYPE = torch.float64


class Pair(Node):
    x: torch.Tensor = child()
    y: torch.Tensor = child()
    scale: float = context(default=1.0)


class Outer(Node):
    pair: Pair = child()
    extra: dict[str, torch.Tensor] = child(default_factory=dict)


def _pair(x: torch.Tensor, y: torch.Tensor | None = None) -> Pair:
    return Pair(x=x, y=torch.full_like(x, 3.0) if y is None else y, scale=2.0)


class Product(NodeFunction):
    """``scale * x * y * z`` of a Pair and a tensor, with all derivatives"""

    @staticmethod
    def forward(pair: Pair, z: torch.Tensor) -> torch.Tensor:
        return pair.scale * pair.x * pair.y * z

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        NodeFunction.save(ctx, *inputs)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[Any, ...]:
        pair, z = NodeFunction.saved(ctx)
        s = pair.scale
        needs = ctx.needs_input_grad
        grads = {}
        if needs[0].x:
            grads["x"] = g * s * pair.y * z
        if needs[0].y:
            grads["y"] = g * s * pair.x * z
        dz = g * s * pair.x * pair.y if needs[1] else None
        return grads, dz

    @staticmethod
    def jvp(ctx: Any, pair_t: Pair, z_t: torch.Tensor | None) -> torch.Tensor:
        pair, z = NodeFunction.saved(ctx)
        s = pair.scale
        out = torch.zeros_like(z)
        if pair_t.x is not None:
            out = out + s * pair_t.x * pair.y * z
        if pair_t.y is not None:
            out = out + s * pair.x * pair_t.y * z
        if z_t is not None:
            out = out + s * pair.x * pair.y * z_t
        return out


class GeneratedProduct(Product):
    generate_vmap_rule = True
    differentiable_forward = True


class CustomVmapProduct(Product):
    """Batching rule written by hand, with the batch dimensions structured"""

    @staticmethod
    def vmap(info: Any, in_dims: tuple[Any, ...], pair: Pair, z: torch.Tensor):  # type: ignore[no-untyped-def]
        pair_dims, z_dim = in_dims

        def front(t: torch.Tensor, dim: int | None) -> torch.Tensor:
            return t.unsqueeze(0) if dim is None else t.movedim(dim, 0)

        moved = Pair(
            x=front(pair.x, pair_dims.x),
            y=front(pair.y, pair_dims.y),
            scale=pair.scale,
        )
        return CustomVmapProduct.apply(moved, front(z, z_dim)), 0


class NoJvpProduct(NodeFunction):
    @staticmethod
    def forward(pair: Pair) -> torch.Tensor:
        return pair.x * pair.y

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        NodeFunction.save(ctx, inputs[0])

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Any:
        (pair,) = NodeFunction.saved(ctx)
        return {"x": g * pair.y, "y": g * pair.x}


@dataclass(frozen=True)
class Slot:
    """A pytree key of its own kind, as other libraries may register"""

    name: str

    def get(self, parent: Any) -> Any:
        return parent.values[self.name]


class Slots:
    """A container registered with `Slot` keys"""

    def __init__(self, **values: Any) -> None:
        self.values = values


pytree.register_pytree_node(
    Slots,
    lambda s: (list(s.values.values()), list(s.values)),
    lambda children, names: Slots(**dict(zip(names, children))),
    flatten_with_keys_fn=lambda s: (
        [(Slot(name), value) for name, value in s.values.items()],
        list(s.values),
    ),
)


def _values() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return tuple(  # type: ignore[return-value]
        torch.rand(4, dtype=DTYPE, generator=gen, device="cpu").to(DEVICE)
        for _ in range(3)
    )


def _reference(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):  # type: ignore[no-untyped-def]
    return 2.0 * x * y * z


def test_gradients_reach_node_leaves() -> None:
    """Leaves inside a Node get their gradients (plain Function: zeros)."""
    x, y, z = (t.clone().requires_grad_() for t in _values())
    Product.apply(_pair(x, y), z).sum().backward()

    xr, yr, zr = (t.detach().clone().requires_grad_() for t in (x, y, z))
    _reference(xr, yr, zr).sum().backward()
    for got, ref in ((x, xr), (y, yr), (z, zr)):
        assert got.grad is not None and ref.grad is not None
        assert torch.allclose(got.grad, ref.grad)


def test_needs_input_grad_is_structured_and_retain_graph() -> None:
    """Only leaves requiring grad get one, and `ctx.needs_input_grad` survives
    repeated backward calls with `retain_graph=True`."""
    x, y, z = _values()
    x = x.clone().requires_grad_()
    out = Product.apply(_pair(x, y), z)
    expected = 2.0 * y * z
    for _ in range(2):
        (dx,) = torch.autograd.grad(out.sum(), x, retain_graph=True)
        assert torch.allclose(dx, expected)


@pytest.mark.parametrize("transform", [jacrev, jacfwd], ids=["rev", "fwd"])
def test_jacobians(transform: Any) -> None:
    """Jacobians w.r.t. a Node (its leaves) and a tensor match autograd."""
    x, y, z = _values()

    def func(pair: Pair, z: torch.Tensor) -> torch.Tensor:
        return GeneratedProduct.apply(pair, z)

    jac_pair, jac_z = transform(func, argnums=(0, 1))(_pair(x, y), z)
    assert torch.allclose(jac_pair.x, torch.diag(2.0 * y * z))
    assert torch.allclose(jac_pair.y, torch.diag(2.0 * x * z))
    assert torch.allclose(jac_z, torch.diag(2.0 * x * y))


def test_jvp_tangents_are_structured() -> None:
    """A tangent for only one leaf of a Node arrives as such."""
    x, y, z = _values()
    tx = torch.ones_like(x)

    def of_x(x: torch.Tensor) -> torch.Tensor:
        return Product.apply(_pair(x, y), z)

    tangent = torch.func.jvp(of_x, (x,), (tx,))[1]
    assert torch.allclose(tangent, 2.0 * y * z)


@pytest.mark.parametrize("cls", [GeneratedProduct, CustomVmapProduct])
def test_vmap(cls: type[NodeFunction]) -> None:
    """Generated and custom batching rules over a Node and a tensor."""
    x, y, z = _values()
    xs = torch.stack([x, 2 * x])

    def eval_pair(x_i: torch.Tensor) -> torch.Tensor:
        return cls.apply(_pair(x_i, y), z)

    out = vmap(eval_pair)(xs)
    assert torch.allclose(out[0], _reference(x, y, z))
    assert torch.allclose(out[1], _reference(2 * x, y, z))


def test_second_order() -> None:
    """Hessians through the Function's own derivatives, in reverse and forward mode."""
    x, y, z = _values()

    def loss(x: torch.Tensor) -> torch.Tensor:
        return (GeneratedProduct.apply(_pair(x, y), z) ** 2).sum()

    expected = torch.diag(2 * (2.0 * y * z) ** 2)
    assert torch.allclose(jacfwd(grad(loss))(x), expected)
    assert torch.allclose(jacfwd(jacfwd(loss))(x), expected)
    assert torch.allclose(jacrev(jacfwd(loss))(x), expected)


def test_nested_nodes_and_containers() -> None:
    """Gradients of nested Nodes and dicts are nested dicts."""

    class Total(NodeFunction):
        @staticmethod
        def forward(outer: Outer) -> torch.Tensor:
            return (outer.pair.x * outer.extra["w"]).sum()

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: Any
        ) -> None:
            NodeFunction.save(ctx, inputs[0])

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            (outer,) = NodeFunction.saved(ctx)
            return {
                "pair": {"x": g * outer.extra["w"]},
                "extra": {"w": g * outer.pair.x},
            }

    x, y, w = (t.clone().requires_grad_() for t in _values())
    outer = Outer(pair=Pair(x=x, y=y), extra={"w": w})
    Total.apply(outer).backward()
    assert x.grad is not None and w.grad is not None and y.grad is None
    assert torch.allclose(x.grad, w.detach())
    assert torch.allclose(w.grad, x.detach())


def test_containers_with_their_own_keys() -> None:
    """Gradients of a container with its own key type keep its structure."""

    class Weighted(NodeFunction):
        @staticmethod
        def forward(slots: Slots) -> torch.Tensor:
            return (slots.values["a"] * slots.values["b"]).sum()

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: Any
        ) -> None:
            NodeFunction.save(ctx, inputs[0])

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            (slots,) = NodeFunction.saved(ctx)
            return Slots(a=g * slots.values["b"], b=None)

    a, b, _ = _values()
    a = a.clone().requires_grad_()
    Weighted.apply(Slots(a=a, b=b)).backward()
    assert a.grad is not None and torch.allclose(a.grad, b)


def test_forward_skips_a_leading_context() -> None:
    """Dynamo may pass a FunctionCtx first (PyTorch 2.7–2.14, without gradients)."""
    from torch.autograd.function import FunctionCtx

    x, y, z = _values()
    leaves, spec = pytree.tree_flatten((_pair(x, y), z))
    function = Product._function._reverse  # pylint: disable=protected-access
    out = function.forward(FunctionCtx(), spec, *leaves)
    assert torch.allclose(out, _reference(x, y, z))


def test_other_args_and_save_restores_structures() -> None:
    """Non-tensor args pass through unchanged; `save`/`saved` restore Nodes,
    containers, and `None`."""

    class Check(NodeFunction):
        @staticmethod
        def forward(
            pair: Pair, items: list[Any], offset: int, label: str
        ) -> torch.Tensor:
            assert label == "shift"
            return pair.x + offset

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: Any
        ) -> None:
            NodeFunction.save(ctx, inputs[0], inputs[1], None)

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            pair, items, nothing = NodeFunction.saved(ctx)
            assert isinstance(pair, Pair) and pair.scale == 2.0
            assert items[0] == "label" and torch.equal(items[1], pair.y)
            assert nothing is None
            return {"x": g}, None, None, None

    x, y, _ = _values()
    x = x.clone().requires_grad_()
    Check.apply(_pair(x, y), ["label", y], 3, "shift").sum().backward()
    assert x.grad is not None and torch.equal(x.grad, torch.ones_like(x))


def test_wrong_gradient_and_non_tensor_output() -> None:
    """Wrong or missing gradients and non-tensor forward outputs raise
    `TypeError`."""

    class Wrong(NoJvpProduct):
        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            return {"z": g}

    class Missing(NodeFunction):
        @staticmethod
        def forward(pair: Pair, scale: torch.Tensor) -> torch.Tensor:
            return pair.x * scale

        @staticmethod
        def setup_context(ctx: Any, inputs: Any, output: Any) -> None: ...

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            return {"x": g}

    class ReturnsNode(NodeFunction):
        @staticmethod
        def forward(pair: Pair) -> Any:
            return pair

    x, y, _ = _values()
    out = Wrong.apply(_pair(x.clone().requires_grad_(), y))
    with pytest.raises(TypeError, match="no tensor of the arguments"):
        out.sum().backward()

    out = Missing.apply(_pair(x.clone().requires_grad_(), y), y)
    with pytest.raises(TypeError, match=r"1 gradient\(s\) for 2 arguments"):
        out.sum().backward()

    with pytest.raises(TypeError, match="tensor or a tuple of tensors"):
        ReturnsNode.apply(_pair(x, y))


def test_methods_left_out_keep_torch_defaults() -> None:
    """Without `jvp` or `vmap`, forward mode and batching fail as for a
    plain Function."""
    x, y, _ = _values()

    def eval_no_jvp(t: torch.Tensor) -> torch.Tensor:
        return NoJvpProduct.apply(_pair(t, y))

    with pytest.raises(Exception, match="jvp"):
        torch.func.jvp(eval_no_jvp, (x,), (x,))
    with pytest.raises(Exception, match="vmap"):
        vmap(eval_no_jvp)(x[None])


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_primal_backward_and_vmap() -> None:
    """Fullgraph compile of primal, backward, `jacrev`, `jacfwd` (when opted
    in), and generated `vmap` on `NodeFunction`."""
    x, y, z = _values()

    def sum_no_jvp(p: Pair) -> torch.Tensor:
        return NoJvpProduct.apply(p).sum()

    def sum_product(p: Pair, z_arg: torch.Tensor) -> torch.Tensor:
        return Product.apply(p, z_arg).sum()

    def sum_of_x(t: torch.Tensor) -> torch.Tensor:
        return Product.apply(_pair(t, y), z).sum()

    def gen_of_x(t: torch.Tensor) -> torch.Tensor:
        return GeneratedProduct.apply(_pair(t, y), z)

    assert torch.allclose(
        compile_fullgraph(Product.apply, backend="aot_eager")(_pair(x, y), z),
        _reference(x, y, z),
    )

    x1 = x.clone().requires_grad_()
    compile_fullgraph(sum_no_jvp, backend="aot_eager")(_pair(x1, y)).backward()
    assert x1.grad is not None and torch.allclose(x1.grad, y)

    x2 = x.clone().requires_grad_()
    expected = 2.0 * y * z
    compile_fullgraph(sum_product, backend="aot_eager")(
        _pair(x2, y), z
    ).backward()
    assert x2.grad is not None and torch.allclose(x2.grad, expected)
    if __tversion__ >= "2.11.0":
        assert torch.allclose(
            compile_fullgraph(jacrev(sum_of_x), backend="aot_eager")(x),
            expected,
        )

    # Explicit `differentiable_forward = True` enables compiled `jacfwd`
    assert torch.allclose(
        compile_fullgraph(jacfwd(gen_of_x), backend="aot_eager")(x),
        torch.diag(expected),
    )
    batched = compile_fullgraph(vmap(gen_of_x), backend="aot_eager")(
        torch.stack([x, 2 * x])
    )
    assert torch.allclose(batched[1], _reference(2 * x, y, z))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_backward_ctx_forwarding() -> None:
    """Compiled backward exposes structured `needs_input_grad`, `saved_tensors`,
    and user attributes set in `setup_context`."""

    class ScaledPair(NodeFunction):
        @staticmethod
        def forward(pair: Pair) -> torch.Tensor:
            return pair.scale * pair.x * pair.y

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: Any
        ) -> None:
            del output
            (pair,) = inputs
            ctx.save_for_backward(pair.x, pair.y)
            ctx.scale = pair.scale

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> Any:
            x_saved, y_saved = ctx.saved_tensors
            needs = ctx.needs_input_grad[0]
            grads: dict[str, torch.Tensor] = {}
            if needs.x:
                grads["x"] = g * ctx.scale * y_saved
            if needs.y:
                grads["y"] = g * ctx.scale * x_saved
            return grads

    x, y, _ = _values()
    xl = x.clone().requires_grad_()

    def fn(pair: Pair) -> torch.Tensor:
        return ScaledPair.apply(pair).sum()

    compiled = compile_fullgraph(fn, backend="aot_eager")
    (gx,) = torch.autograd.grad(compiled(_pair(xl, y)), xl)
    assert torch.allclose(gx, 2.0 * y)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_fail_closed_forward_mode_default() -> None:
    """`NodeFunction` defaults to `differentiable_forward = False`, rejecting
    compiled `jacfwd` while preserving reverse-mode gradients."""

    class DetachedProduct(Product):
        @staticmethod
        def forward(pair: Pair, z: torch.Tensor) -> torch.Tensor:
            return pair.scale * pair.x.detach() * pair.y.detach() * z.detach()

    assert NodeFunction.differentiable_forward is False
    assert DetachedProduct.differentiable_forward is False

    x, y, z = _values()
    expected = 2.0 * y * z

    def detached_sum(t: torch.Tensor) -> torch.Tensor:
        return DetachedProduct.apply(_pair(t, y), z).sum()

    # Eager jacrev works on all PyTorch versions
    assert torch.allclose(jacrev(detached_sum)(x), expected)

    # Compiled backward works on all PyTorch versions
    xl = x.clone().requires_grad_()
    compiled_sum = compile_fullgraph(detached_sum, backend="aot_eager")
    (gx,) = torch.autograd.grad(compiled_sum(xl), xl)
    assert torch.allclose(gx, expected)

    # Compiled jacrev over an opaque Function requires PyTorch >= 2.11
    # (earlier Dynamo lowers autograd.Function via an ApplyTemplate without
    # `setup_context`).
    if __tversion__ >= "2.11.0":
        assert torch.allclose(
            compile_fullgraph(jacrev(detached_sum), backend="aot_eager")(x),
            expected,
        )

    # Compiled forward mode fails closed
    compiled_fwd = compile_fullgraph(jacfwd(detached_sum), backend="aot_eager")
    pattern = (
        "Forward-mode derivatives.*DetachedProduct"
        if __tversion__ >= "2.10.0"
        else "Forward-mode derivatives|NotImplementedError"
    )
    with pytest.raises(Exception, match=pattern):
        compiled_fwd(x)

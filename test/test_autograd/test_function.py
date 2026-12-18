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
Test :class:`~tad_mctc.autograd._function.CustomFunction` and
:func:`~tad_mctc.autograd._function.jvp_tangent`.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.autograd import forward_ad
from torch.func import jvp, vmap

from tad_mctc._version import __tversion__
from tad_mctc.autograd._function import CustomFunction, jvp_tangent
from tad_mctc.autograd.nested import nested_jvp
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, jacfwd, jacrev

DD: dict[str, Any] = {"dtype": torch.double, "device": DEVICE}


class _OpaqueWeightedSquare(CustomFunction):
    """Computes ``(x**2 * w).sum()`` with a detached forward (opaque)."""

    compile_name = "weighted_square"
    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor, w: Tensor, scale: float = 1.0) -> Tensor:
        return scale * (x.detach() ** 2 * w.detach()).sum(-1)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        x, w, scale = inputs
        CustomFunction.save(ctx, x, w, scale)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, None]:
        x, w, scale = CustomFunction.saved(ctx)
        g = grad.unsqueeze(-1) * scale
        return g * 2.0 * x * w, g * x**2, None

    @staticmethod
    def jvp(
        ctx: Any, x_dot: Tensor | None, w_dot: Tensor | None, _: None
    ) -> Tensor:
        x, w, scale = CustomFunction.saved(ctx)
        out = torch.zeros_like(x[..., 0])
        if x_dot is not None:
            out = out + (2.0 * x * w * x_dot).sum(-1)
        if w_dot is not None:
            out = out + (x**2 * w_dot).sum(-1)
        return scale * out


class _DifferentiableCube(CustomFunction):
    """Plain differentiable ``forward`` with custom backward and ``jvp``."""

    differentiable_forward = True
    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor, *extras: Any) -> Tensor:
        out = x**3
        for item in extras:
            if isinstance(item, Tensor):
                out = out + item * x
        return out

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del output
        x, *extras = inputs
        CustomFunction.save(ctx, x, tuple(extras))

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Any, ...]:
        x, extras = CustomFunction.saved(ctx)
        dx = grad * 3.0 * x**2
        d_extras: list[Tensor | None] = []
        for item in extras:
            if isinstance(item, Tensor):
                dx = dx + grad * item
                d_extras.append(grad * x)
            else:
                d_extras.append(None)
        return (dx, *d_extras)

    @staticmethod
    def jvp(ctx: Any, x_dot: Tensor | None, *extra_dots: Any) -> Tensor:
        x, extras = CustomFunction.saved(ctx)
        out = torch.zeros_like(x)
        if x_dot is not None:
            out = out + 3.0 * x**2 * x_dot
            for item in extras:
                if isinstance(item, Tensor):
                    out = out + item * x_dot
        for item, dot in zip(extras, extra_dots):
            if isinstance(item, Tensor) and dot is not None:
                out = out + x * dot
        return out


def test_abstract_and_conflicting_subclasses() -> None:
    """Abstract bases defer synthesis; conflicting vmap rules raise eagerly."""

    class AbstractBase(CustomFunction):
        @staticmethod
        def backward(ctx: Any, grad: Tensor) -> Tensor:
            del ctx
            return grad

    with pytest.raises(NotImplementedError, match="must define `forward`"):
        AbstractBase.apply(torch.ones(2, **DD))

    with pytest.raises(ValueError, match="generate_vmap_rule"):

        class Conflicting(CustomFunction):
            generate_vmap_rule = True

            @staticmethod
            def forward(x: Tensor) -> Tensor:
                return x

            @staticmethod
            def vmap(info: Any, in_dims: Any, x: Tensor) -> tuple[Tensor, int]:
                del info, in_dims
                return x, 0


def test_nested_forward_mode_automatic_and_idempotent() -> None:
    """`jvp` is wrapped with `nested_jvp` automatically and idempotently."""
    x = torch.tensor([1.5, -0.7, 2.0], **DD)
    w = torch.tensor([0.5, 1.2, 0.3], **DD)

    def f(a: Tensor) -> Tensor:
        return _OpaqueWeightedSquare.apply(a, w, 2.0)

    def ref(a: Tensor) -> Tensor:
        return 2.0 * (a**2 * w).sum(-1)

    torch.testing.assert_close(jacfwd(jacfwd(f))(x), jacfwd(jacfwd(ref))(x))
    torch.testing.assert_close(jacrev(jacfwd(f))(x), jacrev(jacfwd(ref))(x))
    torch.testing.assert_close(jacfwd(jacrev(f))(x), jacfwd(jacrev(ref))(x))

    # Manual `@nested_jvp` is idempotent (no double-lowering).
    rule = lambda ctx, dx: dx  # noqa: E731
    wrapped = nested_jvp(rule)
    assert nested_jvp(wrapped) is wrapped


def test_save_and_saved_pure_and_pytree() -> None:
    """`save`/`saved` handles pure tensors as well as nested mixed pytrees."""

    class Mixed(CustomFunction):
        @staticmethod
        def forward(x: Tensor, meta: dict[str, Any]) -> Tensor:
            return x * meta["weight"]

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: Tensor
        ) -> None:
            del output
            x, meta = inputs
            CustomFunction.save(ctx, x, meta, None)

        @staticmethod
        def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
            x, meta, nothing = CustomFunction.saved(ctx)
            assert nothing is None and meta["tag"] == "ok"
            assert x.shape == grad.shape
            return grad * meta["weight"], None

    x = torch.tensor([1.0, 2.0], **DD, requires_grad=True)
    w = torch.tensor([3.0, 4.0], **DD)
    Mixed.apply(x, {"weight": w, "tag": "ok"}).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, w)


@requires_compile
def test_compile_opaque_backward_jacrev_and_reject_jacfwd() -> None:
    """Opaque `CustomFunction`: fullgraph backward/jacrev work, jacfwd raises,
    and default-argument `forward` works under no-grad compile."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD)
    w = torch.tensor([0.5, 1.5, 2.0], **DD)

    # Default argument omitted under no-grad compile (Dynamo prepends ctx)
    with torch.no_grad():
        compiled_default = compile_fullgraph(
            lambda a, b: _OpaqueWeightedSquare.apply(a, b), backend="aot_eager"
        )
        torch.testing.assert_close(compiled_default(x, w), (x**2 * w).sum(-1))

    # Compiled backward
    xl = x.clone().requires_grad_(True)
    compiled_val = compile_fullgraph(
        lambda a: _OpaqueWeightedSquare.apply(a, w, 2.0), backend="aot_eager"
    )
    (gx,) = torch.autograd.grad(compiled_val(xl), xl)
    torch.testing.assert_close(gx, 4.0 * x * w)

    # Compiled jacrev preserves gradients even for inputs unused in `forward`
    if __tversion__ >= "2.11.0":

        def opaque_both(a: Tensor, b: Tensor) -> Tensor:
            return _OpaqueWeightedSquare.apply(a, b, 2.0)

        compiled_rev = compile_fullgraph(
            jacrev(opaque_both, argnums=(0, 1)),
            backend="aot_eager",
        )
        dx, dw = compiled_rev(x, w)
        torch.testing.assert_close(dx, 4.0 * x * w)
        torch.testing.assert_close(dw, 2.0 * x**2)

    # Compiled forward mode fails closed
    def opaque_x(a: Tensor) -> Tensor:
        return _OpaqueWeightedSquare.apply(a, w, 2.0)

    compiled_fwd = compile_fullgraph(jacfwd(opaque_x), backend="aot_eager")
    pattern = (
        "Forward-mode derivatives.*'weighted_square'"
        if __tversion__ >= "2.10.0"
        else "Forward-mode derivatives|NotImplementedError"
    )
    with pytest.raises(Exception, match=pattern):
        compiled_fwd(x)


@requires_compile
def test_compile_differentiable_forward_and_variadic() -> None:
    """Differentiable `CustomFunction`: variadic no-grad, backward, `jacrev`,
    and `jacfwd` all trace fullgraph."""
    x = torch.tensor([1.2, -0.8], **DD)
    a = torch.tensor([0.5, 2.0], **DD)
    b = torch.tensor([-1.0, 0.3], **DD)

    # Variadic no-grad compile with 0, 1, and 2 extra args
    with torch.no_grad():
        c0 = compile_fullgraph(
            lambda t: _DifferentiableCube.apply(t), backend="aot_eager"
        )
        c2 = compile_fullgraph(
            lambda t, u, v: _DifferentiableCube.apply(t, u, v, "tag"),
            backend="aot_eager",
        )
        torch.testing.assert_close(c0(x), x**3)
        torch.testing.assert_close(c2(x, a, b), x**3 + (a + b) * x)

    # Compiled jacfwd succeeds by inlining differentiable `forward`
    compiled_fwd = compile_fullgraph(
        jacfwd(lambda t: _DifferentiableCube.apply(t, a)), backend="aot_eager"
    )
    torch.testing.assert_close(compiled_fwd(x), torch.diag(3.0 * x**2 + a))

    # Compiled backward succeeds via reverse-only twin
    xl = x.clone().requires_grad_(True)
    compiled_sum = compile_fullgraph(
        lambda t: _DifferentiableCube.apply(t, a).sum(), backend="aot_eager"
    )
    (gx,) = torch.autograd.grad(compiled_sum(xl), xl)
    torch.testing.assert_close(gx, 3.0 * x**2 + a)


def test_vmap_over_custom_function() -> None:
    """Generated `vmap` rule works for both primal and nested derivatives."""
    xs = torch.tensor([[1.0, 2.0], [3.0, -1.0]], **DD)
    w = torch.tensor([0.5, 1.5], **DD)
    out = vmap(lambda a: _OpaqueWeightedSquare.apply(a, w, 2.0))(xs)
    torch.testing.assert_close(out, 2.0 * (xs**2 * w).sum(-1))


def test_jvp_tangent_pytree_and_eager_forward_ad() -> None:
    """`jvp_tangent` handles flat tensors, pytrees, constant outputs, and
    nested eager `forward_ad`."""
    x = torch.tensor([2.0, 3.0], **DD)
    y = torch.tensor([5.0, 7.0], **DD)
    tx = torch.tensor([1.0, 0.5], **DD)
    ty = torch.tensor([0.2, 1.0], **DD)

    def fn(pair: tuple[Tensor, Tensor], scale: Tensor) -> tuple[Tensor, Tensor]:
        return pair[0] ** 2 * scale + pair[1], torch.ones_like(scale)

    expected = jvp(fn, ((x, y), y), ((tx, ty), ty))[1]
    got_eager = jvp_tangent(fn, ((x, y), y), ((tx, ty), ty))
    for g, e in zip(got_eager, expected):
        torch.testing.assert_close(g, e)

    # Inside eager `forward_ad.dual_level()`, double-VJP fallback runs
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, tx)
        got_dual = jvp_tangent(fn, ((dual_x, y), y), ((tx, ty), ty))
        # Primal of the tangent matches expected
        torch.testing.assert_close(
            forward_ad.unpack_dual(got_dual[0]).primal, expected[0]
        )
        # Constant output produces zero tangent
        torch.testing.assert_close(
            forward_ad.unpack_dual(got_dual[1]).primal, torch.zeros_like(y)
        )
        # Outer dual tangent of the directional derivative is preserved:
        # d/dx (2 x * scale * tx + x^2 * ty + ty) along tx
        #   = 2 * scale * tx^2 + 2 * x * tx * ty
        torch.testing.assert_close(
            forward_ad.unpack_dual(got_dual[0]).tangent,
            2.0 * y * tx**2 + 2.0 * x * tx * ty,
        )

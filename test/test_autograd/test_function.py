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

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
import torch
from torch.autograd import forward_ad
from torch.func import grad, jvp, vjp, vmap

from tad_mctc.autograd import _function, reject_forward_mode
from tad_mctc.autograd._function import CustomFunction, jvp_tangent
from tad_mctc.autograd._runtime import compiles_natively, traced_derivatives
from tad_mctc.autograd.nested import nested_jvp
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import Tensor

from ..conftest import DEVICE
from ..utils import compile_fullgraph, jacfwd, jacrev, nest_jac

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

    def define_conflicting() -> type[CustomFunction]:
        class Conflicting(CustomFunction):
            generate_vmap_rule = True

            @staticmethod
            def forward(x: Tensor) -> Tensor:
                return x

            @staticmethod
            def vmap(info: Any, in_dims: Any, x: Tensor) -> tuple[Tensor, int]:
                del info, in_dims
                return x, 0

        return Conflicting

    with pytest.raises(ValueError, match="generate_vmap_rule"):
        define_conflicting()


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
    def identity_rule(ctx: Any, dx: Tensor) -> Tensor:
        del ctx
        return dx

    wrapped = nested_jvp(identity_rule)
    assert nested_jvp(wrapped) is wrapped


def test_reject_forward_mode() -> None:
    """`reject_forward_mode` ignores non-differentiable values and rejects
    eager forward-AD duals and `jacfwd` tangents."""
    x = torch.ones(2, **DD)
    reject_forward_mode(
        "f", x, torch.tensor([1, 2]), torch.tensor([True]), None, 1.0
    )

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, torch.ones_like(x))
        with pytest.raises(NotImplementedError, match="'f' inside"):
            reject_forward_mode("f", x, torch.tensor([1]), dual)

    def guarded(a: Tensor) -> Tensor:
        reject_forward_mode("f", a)
        return a

    with pytest.raises(NotImplementedError, match="'f' inside"):
        jacfwd(guarded)(x)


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

    def apply_scaled(a: Tensor, b: Tensor, scale: float = 1.0) -> Tensor:
        return _OpaqueWeightedSquare.apply(a, b, scale)

    apply_w_fixed = partial(apply_scaled, b=w, scale=2.0)

    with torch.no_grad():
        compiled_default = compile_fullgraph(
            _OpaqueWeightedSquare.apply, backend="aot_eager"
        )
        torch.testing.assert_close(compiled_default(x, w), (x**2 * w).sum(-1))

    xl = x.clone().requires_grad_(True)
    compiled_val = compile_fullgraph(apply_w_fixed, backend="aot_eager")
    (gx,) = torch.autograd.grad(compiled_val(xl), xl)
    torch.testing.assert_close(gx, 4.0 * x * w)

    compiled_rev = compile_fullgraph(
        jacrev(partial(apply_scaled, scale=2.0), argnums=(0, 1)),
        backend="aot_eager",
    )
    dx, dw = compiled_rev(x, w)
    torch.testing.assert_close(dx, 4.0 * x * w)
    torch.testing.assert_close(dw, 2.0 * x**2)

    compiled_fwd = compile_fullgraph(jacfwd(apply_w_fixed), backend="aot_eager")
    pattern = "Forward-mode derivatives.*'weighted_square'"
    with pytest.raises(Exception, match=pattern):
        compiled_fwd(x)


def _weighted_square(x: Tensor, w: Tensor) -> Tensor:
    """The opaque Function of an input that is passed on as it is."""
    return _OpaqueWeightedSquare.apply(x, w, 1.0)


def _backward_through(fn: Callable[..., Tensor], x: Tensor, w: Tensor) -> Any:
    """Plain autograd through the output of the compiled ``fn``."""
    out = compile_fullgraph(fn)(x.requires_grad_(), w)
    (out.sum() + x.square().sum()).backward()


def _gradient_of_scaled(s: Tensor, x: Tensor, w: Tensor) -> Tensor:
    """The outer variable only enters the cotangent of the inner gradient."""
    return jacrev(lambda y: s * _weighted_square(y, w))(x)


def _gradient_of_factor(x: Tensor, w: Tensor) -> Tensor:
    """The Function only depends on the outer variable, not on the inner."""
    return jacrev(lambda s: s**2 * _weighted_square(x, w))(w[0])


def _tangent_of_factor(x: Tensor, w: Tensor) -> Tensor:
    """The forward-mode version of :func:`_gradient_of_factor`."""
    return jvp(
        lambda s: s**2 * _weighted_square(x, w),
        (w[0],),
        (torch.ones_like(w[0]),),
    )[1]


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "evaluate",
    [
        pytest.param(
            lambda x, w: compile_fullgraph(jacrev(jacrev(_weighted_square)))(
                x, w
            ),
            id="hessian",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(
                jacrev(jacrev(_weighted_square), argnums=1)
            )(x, w),
            id="mixed",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(jacrev(_gradient_of_scaled))(
                w[0], x, w
            ),
            id="cotangent",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(jacrev(_gradient_of_factor))(x, w),
            id="outer-only",
        ),
        pytest.param(
            lambda x, w: _backward_through(jacrev(_weighted_square), x, w),
            id="backward",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(
                jacrev(lambda y: vmap(_weighted_square)(y, w[None]).sum())
            )(x[None]),
            id="gradient-of-vmap",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(jacrev(_tangent_of_factor))(x, w),
            id="gradient-of-jvp",
        ),
        pytest.param(
            lambda x, w: compile_fullgraph(
                lambda y: jvp(lambda z: _gradient_of_factor(z, w), (y,), (w,))
            )(x),
            id="jvp-of-gradient",
        ),
        pytest.param(
            lambda x, w: _backward_through(
                vmap(_weighted_square), x[None], w[None]
            ),
            id="backward-of-vmap",
        ),
    ],
)
def test_compile_opaque_rejects_nested_derivatives(
    evaluate: Callable[[Tensor, Tensor], Any],
) -> None:
    """Nested derivatives, also by autograd outside of the compiled gradient,
    and derivatives of a `vmap` raise instead of missing terms."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD)
    w = torch.tensor([0.5, 1.5, 0.2], **DD)
    pattern = "Nested derivatives.*'weighted_square'"
    with pytest.raises(Exception, match=pattern):
        evaluate(x, w)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_opaque_with_graph_breaks() -> None:
    """Without `fullgraph=True`, a rejected derivative is evaluated in eager
    mode and does not lose the gradient."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD, requires_grad=True)
    w = torch.tensor([0.5, 1.5, 0.2], **DD)
    gradient = torch.compile(jacrev(_weighted_square), backend="aot_eager")

    torch.testing.assert_close(gradient(x, w), 2.0 * x * w)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("backend", ["aot_eager", "eager"])
def test_compile_opaque_forward_mode_with_graph_breaks(backend: str) -> None:
    """Without `fullgraph=True`, forward mode is evaluated in eager mode, or
    raises for the backend that would lose the tangent."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD)
    w = torch.tensor([0.5, 1.5, 0.2], **DD)
    tangent = torch.compile(jacfwd(_weighted_square), backend=backend)

    if backend == "eager":
        with pytest.raises(Exception, match="Forward-mode derivatives"):
            tangent(x, w)
    else:
        torch.testing.assert_close(tangent(x, w), 2.0 * x * w)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("fullgraph", [False, True])
def test_compile_opaque_rejects_outer_forward_ad(fullgraph: bool) -> None:
    """A tangent from `forward_ad` outside of the compiled function raises
    instead of getting lost, also if the function was compiled before."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD)
    w = torch.tensor([0.5, 1.5, 0.2], **DD)
    compiled = torch.compile(
        _weighted_square, backend="aot_eager", fullgraph=fullgraph
    )
    ref = _weighted_square(x, w)
    torch.testing.assert_close(compiled(x, w), ref)

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, torch.ones_like(x))
        pattern = "Forward-mode derivatives|forward-mode AD tangent"
        with pytest.raises(Exception, match=pattern):
            compiled(dual, w)

    torch.testing.assert_close(compiled(x, w), ref)


def _double_weighted_square(x: Tensor, w: Tensor) -> Tensor:
    """The opaque Function of weights that are computed in the same function."""
    return _weighted_square(x, 2.0 * w)


def _pullback(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Gradient of ``fn``, whose backward pass runs after the ``vjp``."""
    out, pull = vjp(fn, x)
    return pull(torch.ones_like(out))[0]


def _first_derivative(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Gradient of ``fn``, whose backward pass runs inside of ``jacrev``."""
    return jacrev(fn)(x)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("backend", ["aot_eager", "eager"])
@pytest.mark.parametrize("gradient", [_pullback, _first_derivative])
def test_compile_opaque_keeps_outer_gradient(
    gradient: Callable[[Callable[[Tensor], Tensor], Tensor], Tensor],
    backend: str,
) -> None:
    """The gradient of a variable outside of the compiled function is either
    complete or raises (a loss that depends on forces)."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD)
    w = torch.tensor([0.5, 1.5, 0.2], **DD, requires_grad=True)

    def force(x: Tensor, w: Tensor) -> Tensor:
        return gradient(partial(_double_weighted_square, w=w), x)

    compiled = torch.compile(force, backend=backend)
    if backend == "eager":
        with pytest.raises(Exception, match="Nested derivatives"):
            compiled(x, w)
    else:
        (grad_w,) = torch.autograd.grad(compiled(x, w).square().sum(), w)
        torch.testing.assert_close(grad_w, 32.0 * x**2 * w)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_opaque_accepts_a_single_derivative() -> None:
    """Values under `vmap`, first derivatives of an input that autograd does
    not track because of `no_grad`, and constants are not rejected."""
    x = torch.tensor([1.0, 2.0, -0.5], **DD, requires_grad=True)
    w = torch.tensor([0.5, 1.5, 0.2], **DD)

    def constant(y: Tensor) -> Tensor:
        return y.square().sum() * _weighted_square(w, w)

    factor = compile_fullgraph(jacfwd(lambda s: s**2 * _weighted_square(w, w)))
    ref = 2.0 * w[0] * _weighted_square(w, w)
    torch.testing.assert_close(factor(w[0]), ref)

    hessian = compile_fullgraph(jacrev(jacrev(constant)))(x.detach())
    ref = 2.0 * _weighted_square(w, w) * torch.eye(3, **DD)
    torch.testing.assert_close(hessian, ref)

    with torch.no_grad():
        values = compile_fullgraph(vmap(_weighted_square))(x[None], w[None])
        torch.testing.assert_close(values, _weighted_square(x, w)[None])

        gradient = compile_fullgraph(jacrev(_weighted_square))(x, w)
        torch.testing.assert_close(gradient, 2.0 * x * w)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(jacrev, id="gradient"),
        pytest.param(lambda f: jacrev(jacrev(f)), id="hessian"),
        pytest.param(lambda f: jacrev(jacrev(jacrev(f))), id="third"),
        pytest.param(lambda f: jacfwd(jacrev(f)), id="forward-reverse"),
        pytest.param(lambda f: jacrev(jacfwd(f)), id="reverse-forward"),
        pytest.param(
            lambda f: lambda x: vmap(jacrev(f))(torch.stack((x, 2 * x))),
            id="vmap",
        ),
    ],
)
def test_compile_differentiable_forward_to_any_order(
    transform: Callable[..., Callable[[Tensor], Tensor]],
) -> None:
    """Every nesting inside compiled code matches eager mode."""

    def energy(x: Tensor) -> Tensor:
        return _DifferentiableCube.apply(x[[0, 1, 0]] - x[[1, 2, 2]]).sum()

    x = torch.tensor([1.2, -0.8, 0.3], **DD)
    fn = transform(energy)
    torch.testing.assert_close(compile_fullgraph(fn)(x), fn(x))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_differentiable_forward_backward_through_gradient() -> None:
    """Plain autograd through a compiled gradient matches eager mode."""

    def energy(x: Tensor) -> Tensor:
        return _DifferentiableCube.apply(x[[0, 1, 0]] - x[[1, 2, 2]]).sum()

    v = torch.tensor([0.5, 1.0, -2.0], **DD)

    def product(gradient: Callable[[Tensor], Tensor]) -> Tensor:
        x = torch.tensor([1.2, -0.8, 0.3], **DD, requires_grad=True)
        return torch.autograd.grad((gradient(x) * v).sum(), x)[0]

    gradient = jacrev(energy)
    torch.testing.assert_close(
        product(compile_fullgraph(gradient)), product(gradient)
    )


@requires_compile
def test_compile_differentiable_forward_and_variadic() -> None:
    """Differentiable `CustomFunction`: variadic no-grad, backward, `jacrev`,
    and `jacfwd` all trace fullgraph."""
    x = torch.tensor([1.2, -0.8], **DD)
    a = torch.tensor([0.5, 2.0], **DD)
    b = torch.tensor([-1.0, 0.3], **DD)

    def cube_a(t: Tensor) -> Tensor:
        return _DifferentiableCube.apply(t, a)

    def cube_a_sum(t: Tensor) -> Tensor:
        return _DifferentiableCube.apply(t, a).sum()

    with torch.no_grad():
        c0 = compile_fullgraph(_DifferentiableCube.apply, backend="aot_eager")
        torch.testing.assert_close(c0(x), x**3)
        torch.testing.assert_close(c0(x, a, b, "tag"), x**3 + (a + b) * x)

    compiled_fwd = compile_fullgraph(jacfwd(cube_a), backend="aot_eager")
    torch.testing.assert_close(compiled_fwd(x), torch.diag(3.0 * x**2 + a))

    xl = x.clone().requires_grad_(True)
    (gx,) = torch.autograd.grad(
        compile_fullgraph(cube_a_sum, backend="aot_eager")(xl), xl
    )
    torch.testing.assert_close(gx, 3.0 * x**2 + a)


class _Reciprocal(CustomFunction):
    """``1 / x`` with a detached forward and a series for compiled code."""

    compile_name = "reciprocal"
    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return 1.0 / x.detach()

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        del inputs
        CustomFunction.save(ctx, output)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tensor:
        (y,) = CustomFunction.saved(ctx)
        return -grad * y**2

    @staticmethod
    def jvp(ctx: Any, x_dot: Tensor) -> Tensor:
        (y,) = CustomFunction.saved(ctx)
        return -x_dot * y**2

    @staticmethod
    def series(order: int, x: Tensor) -> Tensor:
        """Neumann series around the current value."""
        y = 1.0 / x.detach()
        out = y
        for _ in range(order):
            out = y - y * (x - x.detach()) * out
        return out


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("modes", ["", "r", "f", "rr", "rf", "rrr", "rrrr"])
def test_compile_series_to_any_order(modes: str) -> None:
    """The series replaces the rules of the Function in compiled transforms."""

    def energy(x: Tensor) -> Tensor:
        return (_Reciprocal.apply(x[[0, 1, 0]]) * x[[1, 2, 2]]).sum()

    def reference(x: Tensor) -> Tensor:
        return (x[[1, 2, 2]] / x[[0, 1, 0]]).sum()

    x = torch.tensor([1.2, -0.8, 0.3], **DD)
    ref = nest_jac(reference, modes)(x)
    torch.testing.assert_close(nest_jac(energy, modes)(x), ref)
    torch.testing.assert_close(
        compile_fullgraph(nest_jac(energy, modes))(x), ref
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_series_backward() -> None:
    """Plain autograd through a compiled value and a compiled gradient, by the
    input and by a variable that only enters the cotangent."""

    def gradient(s: Tensor, x: Tensor) -> Tensor:
        return jacrev(lambda y: s * _Reciprocal.apply(y))(x)

    x = torch.tensor(1.2, **DD, requires_grad=True)
    s = torch.tensor(0.7, **DD, requires_grad=True)

    value = compile_fullgraph(_Reciprocal.apply)(x)
    torch.testing.assert_close(torch.autograd.grad(value, x)[0], -(x**-2))

    out = compile_fullgraph(gradient)(s, x)
    ds, dx = torch.autograd.grad(out, (s, x))
    torch.testing.assert_close(ds, -(x**-2))
    torch.testing.assert_close(dx, 2.0 * s * x**-3)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("nested", [False, True])
def test_compile_series_with_dual_numbers(nested: bool) -> None:
    """A level of ``torch.autograd.forward_ad`` counts as a derivative."""

    def slope(x: Tensor) -> Tensor:
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(x, torch.ones_like(x))
            return forward_ad.unpack_dual(_Reciprocal.apply(dual)).tangent

    x = torch.tensor(1.2, **DD)
    ref = 2.0 * x**-3 if nested else -(x**-2)
    fn = grad(slope) if nested else slope
    torch.testing.assert_close(fn(x), ref)
    torch.testing.assert_close(compile_fullgraph(fn)(x), ref)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compiled_gradient_with_dual_numbers() -> None:
    """The level can also be opened around compiled code, which was already
    traced without it."""
    x = torch.tensor(1.2, **DD)
    gradient = compile_fullgraph(grad(_Reciprocal.apply))
    torch.testing.assert_close(gradient(x), -(x**-2))

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, torch.ones_like(x))
        out = forward_ad.unpack_dual(gradient(dual))
    torch.testing.assert_close(out.primal, -(x**-2))
    torch.testing.assert_close(out.tangent, 2.0 * x**-3)

    torch.testing.assert_close(gradient(x), -(x**-2))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_series_with_traced_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls of ``torch.autograd.grad`` inside of compiled code are not visible
    while tracing, but exact through third order."""
    config = torch._dynamo.config  # pylint: disable=protected-access
    monkeypatch.setattr(config, "trace_autograd_ops", True)

    def third(x: Tensor) -> Tensor:
        y = _Reciprocal.apply(x)
        (y,) = torch.autograd.grad(y, x, create_graph=True)
        (y,) = torch.autograd.grad(y, x, create_graph=True)
        return torch.autograd.grad(y, x)[0]

    x = torch.tensor(1.2, **DD, requires_grad=True)
    ref = -6.0 * x.detach() ** -4
    torch.testing.assert_close(third(x), ref)
    torch.testing.assert_close(compile_fullgraph(third)(x), ref)


class _MappedReciprocal(_Reciprocal):
    """:class:`_Reciprocal` with its own ``vmap`` rule."""

    generate_vmap_rule = False

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], x: Tensor
    ) -> tuple[Tensor, int]:
        del info
        assert in_dims[0] is not None
        return _MappedReciprocal.apply(x.movedim(in_dims[0], 0)), 0


def _repeated_backward(
    fn: Callable[[Tensor], Tensor], x: Tensor, order: int
) -> Tensor:
    """Derivative of the sum of ``fn`` from ``order`` backward passes."""
    x = x.clone().requires_grad_(True)
    out = fn(x)
    for _ in range(order):
        (out,) = torch.autograd.grad(out.sum(), x, create_graph=True)
    return out.detach()


def _run_graph(
    graph: torch.fx.GraphModule, inputs: list[Tensor]
) -> Callable[..., Any]:
    """Backend that runs the traced graph as it is, like ``"eager"``."""
    del inputs
    return graph.forward


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "backend, open_ended",
    [
        ("inductor", False),
        ("aot_eager", False),
        ("eager", True),
        (_run_graph, True),
    ],
)
def test_open_ended_backends(backend: Any, open_ended: bool) -> None:
    """Only AOTAutograd limits the derivatives outside of compiled code."""

    def fn(x: Tensor) -> bool:
        return traced_derivatives(x).open_ended

    x = torch.tensor(1.2, **DD)
    assert compile_fullgraph(fn, backend=backend)(x) is open_ended


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "backend, native",
    [("inductor", True), ("aot_eager", False), (_run_graph, False)],
)
def test_compiles_natively(backend: Any, native: bool) -> None:
    """Only the default backend generates native code."""

    def fn(x: Tensor) -> bool:
        del x
        return compiles_natively()

    x = torch.tensor(1.2, **DD)
    assert compile_fullgraph(fn, backend=backend)(x) is native
    assert not fn(x)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("function", [_Reciprocal, _DifferentiableCube])
@pytest.mark.parametrize(
    "modes, order", [("", 2), ("", 3), ("r", 1), ("r", 2), ("rr", 1)]
)
def test_derivatives_of_compiled_code(
    function: type[CustomFunction], modes: str, order: int
) -> None:
    """The backend ``"eager"`` allows repeated backward passes and transforms
    outside of compiled code."""

    def reference(x: Tensor) -> Tensor:
        return 1.0 / x if function is _Reciprocal else x**3

    x = torch.tensor(1.2, **DD)
    compiled = compile_fullgraph(function.apply, backend="eager")
    torch.testing.assert_close(
        _repeated_backward(nest_jac(compiled, modes), x, order),
        _repeated_backward(nest_jac(reference, modes), x, order),
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_traces_of_backends_are_separate() -> None:
    """The trace for AOTAutograd, which only has first derivatives, is not
    reused for the backend ``"eager"``."""
    x = torch.tensor(1.2, **DD)
    compiled = compile_fullgraph(_Reciprocal.apply, backend="aot_eager")
    torch.testing.assert_close(_repeated_backward(compiled, x, 1), -(x**-2))

    compiled = compile_fullgraph(_Reciprocal.apply, backend="eager")
    torch.testing.assert_close(_repeated_backward(compiled, x, 2), 2.0 * x**-3)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_rules_are_not_compiled() -> None:
    """Under transforms outside of compiled code, Dynamo would compile only the
    ``vmap`` rule, and a second backward pass through it fails."""
    x = torch.tensor([1.2, -0.8], **DD)
    compiled = torch.compile(_MappedReciprocal.apply, backend="aot_eager")
    torch.testing.assert_close(
        _repeated_backward(vmap(compiled), x, 2), 2.0 * x**-3
    )


def test_vmap_over_custom_function() -> None:
    """Generated `vmap` rule works for both primal and nested derivatives."""
    xs = torch.tensor([[1.0, 2.0], [3.0, -1.0]], **DD)
    w = torch.tensor([0.5, 1.5], **DD)

    def eval_weighted(a: Tensor) -> Tensor:
        return _OpaqueWeightedSquare.apply(a, w, 2.0)

    out = vmap(eval_weighted)(xs)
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

    # A reverse-mode transform inside of the level differentiates it, too
    def slope(a: Tensor) -> Tensor:
        return jvp_tangent(lambda v: (v**3).sum(), (a,), (tx,))

    with forward_ad.dual_level():
        out = grad(slope)(forward_ad.make_dual(x, tx))
        primal, tangent = forward_ad.unpack_dual(out)
        torch.testing.assert_close(primal, 6.0 * x * tx)
        torch.testing.assert_close(tangent, 6.0 * tx**2)


def test_differentiable_forward_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A differentiable ``forward`` needs no forward-mode rejection while
    compiling and keeps its reverse-mode derivative."""
    monkeypatch.setattr(_function, "is_compiling", lambda: True)

    x = torch.tensor([1.0, 2.0], **DD, requires_grad=True)
    out = _DifferentiableCube.apply(x)
    torch.testing.assert_close(out, x.detach() ** 3)

    (grad,) = torch.autograd.grad(out.sum(), x)
    torch.testing.assert_close(grad, 3.0 * x.detach() ** 2)

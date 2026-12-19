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
Test the checks for function-transformed tensors.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch

from tad_mctc.autograd import checks
from tad_mctc.tools.testing import requires_compile

from ..utils import compile_fullgraph


def test_plain_tensor_behavior() -> None:
    """Plain tensors report False for every functorch check."""
    t = torch.tensor([1.0, 2.0, 3.0])
    assert checks.in_transform() is False
    assert checks.is_vmapped(t) is False
    assert checks.is_functorch_tensor(t) is False


def test_in_transform_under_transforms_and_forward_ad() -> None:
    """`in_transform` detects functorch transforms and eager forward AD."""
    assert checks.in_transform() is False

    seen: list[bool] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        seen.append(checks.in_transform())
        return x * x

    t = torch.tensor([1.0, 2.0], dtype=torch.double)
    _ = torch.func.jacrev(f)(t)
    _ = torch.func.vmap(f)(t)
    assert seen == [True, True]

    with torch.autograd.forward_ad.dual_level():
        assert checks.in_transform() is True

    assert checks.in_transform() is False


@pytest.mark.parametrize(
    "transform, functorch, vmapped",
    [
        ("eager", False, False),
        ("jacrev", True, False),
        ("jacrev(jacrev)", True, False),
        ("vmap", True, True),
        ("vmap(jacrev)", True, True),
        ("vmap(jacrev(jacrev))", True, True),
    ],
)
def test_vmapped_vs_functorch_under_transforms(
    transform: str, functorch: bool, vmapped: bool
) -> None:
    """
    `is_functorch_tensor` is true under any transform, `is_vmapped` only if a
    `vmap` is active, even below grad-tracking layers. Checks both
    differentiated (`p`) and non-differentiated (`n`) arguments.
    """
    seen: list[tuple[bool, bool]] = []

    def f(n: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        seen.append((checks.is_functorch_tensor(n), checks.is_vmapped(n)))
        seen.append((checks.is_functorch_tensor(p), checks.is_vmapped(p)))
        return p.sum()

    numbers = torch.tensor([[1, 1], [6, 1]])
    positions = torch.rand(2, 2, 3, dtype=torch.double)
    jac = torch.func.jacrev
    vmap = torch.func.vmap

    if transform == "eager":
        f(numbers[0], positions[0])
    elif transform == "jacrev":
        jac(f, argnums=1)(numbers[0], positions[0])
    elif transform == "jacrev(jacrev)":
        jac(jac(f, argnums=1), argnums=1)(numbers[0], positions[0])
    elif transform == "vmap":
        vmap(f)(numbers, positions)
    elif transform == "vmap(jacrev)":
        vmap(jac(f, argnums=1))(numbers, positions)
    else:
        vmap(jac(jac(f, argnums=1), argnums=1))(numbers, positions)

    assert seen == [(functorch, vmapped)] * 2


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_true_under_compile() -> None:
    """
    All four transform checks trace under `torch.compile(fullgraph=True)` and
    report the safe answer, `True`.

    Calls the compiled function directly instead of `run_compiled_or_skip`,
    so that a graph break fails the test instead of skipping it. Distinct bit
    weights identify which check fails and keep the FX graph non-empty.
    """

    def f(x: torch.Tensor) -> torch.Tensor:
        mask = (
            (1.0 if checks.in_transform() else 0.0)
            + (2.0 if checks.is_vmapped(x) else 0.0)
            + (4.0 if checks.is_functorch_tensor(x) else 0.0)
            + (8.0 if checks.is_active_transform(x) else 0.0)
        )
        return x + mask

    x = torch.zeros(3)
    assert torch.equal(compile_fullgraph(f)(x), torch.full((3,), 15.0))
    assert torch.equal(f(x), torch.zeros(3))


def test_checks_true_while_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While tracing, every check is `True` without touching functorch."""
    monkeypatch.setattr(checks, "is_compiling", lambda: True)
    x = torch.zeros(3)
    assert checks.in_transform() is True
    assert checks.is_vmapped(x) is True
    assert checks.is_functorch_tensor(x) is True
    assert checks.is_active_transform(x) is True


def test_is_active_transform_plain_and_forward_ad() -> None:
    """Plain tensors return False; eager forward-AD duals return True."""
    plain = torch.tensor([1.0, 2.0], dtype=torch.double)
    assert checks.is_active_transform(plain) is False
    assert (
        checks.is_active_transform(plain.clone().requires_grad_(True)) is False
    )

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(
            plain, torch.ones_like(plain)
        )
        assert checks.is_active_transform(dual) is True
        assert checks.is_active_transform(plain) is False


@pytest.mark.parametrize(
    "transform",
    [torch.func.jacrev, torch.func.jacfwd],
    ids=["jacrev", "jacfwd"],
)
def test_is_active_transform_jac(transform: Callable[..., Any]) -> None:
    """Differentiated inputs are active; non-differentiated ones are not."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    table = torch.tensor([10.0, 20.0], dtype=torch.double)
    idx = torch.tensor([0, 1])
    seen: dict[str, bool] = {}

    def fn(a: torch.Tensor, b: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        seen["active"] = checks.is_active_transform(a)
        seen["inactive"] = checks.is_active_transform(b)
        seen["table"] = checks.is_active_transform(table[i])
        seen["const"] = checks.is_active_transform(torch.ones_like(a))
        return (a * b).sum()

    transform(fn, argnums=0)(x, y, idx)
    assert seen == {
        "active": True,
        "inactive": False,
        "table": False,
        "const": False,
    }


def test_is_active_transform_vmap() -> None:
    """Mapped `vmap` arguments are active; unmapped ones are not."""
    x = torch.tensor([[1.0, 2.0]], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    seen: dict[str, bool] = {}

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen["mapped"] = checks.is_active_transform(a)
        seen["unmapped"] = checks.is_active_transform(b)
        return (a * b).sum()

    torch.func.vmap(fn, in_dims=(0, None))(x, y)
    assert seen == {"mapped": True, "unmapped": False}


def test_is_active_transform_jacfwd_of_vmap() -> None:
    """Under `jacfwd(vmap(...))`, unmapped untouched inputs stay False."""
    x = torch.tensor([[1.0, 2.0]], dtype=torch.double)
    y = torch.tensor([[3.0, 4.0]], dtype=torch.double)
    z = torch.tensor([5.0, 6.0], dtype=torch.double)
    seen: dict[str, bool] = {}

    def inner(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen["diff"] = checks.is_active_transform(a)
        seen["mapped"] = checks.is_active_transform(b)
        seen["unmapped"] = checks.is_active_transform(c)
        return (a * b * c).sum()

    def outer(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return torch.func.vmap(inner, in_dims=(0, 0, None))(a, b, c)

    torch.func.jacfwd(outer, argnums=0)(x, y, z)
    assert seen == {"diff": True, "mapped": True, "unmapped": False}


@pytest.mark.parametrize(
    "inner",
    [torch.func.jacrev, torch.func.jacfwd],
    ids=["jacrev", "jacfwd"],
)
def test_is_active_transform_nested_jac(inner: Callable[..., Any]) -> None:
    """Nested Jacobians mark outer and inner differentiated args as active."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    z = torch.tensor([5.0, 6.0], dtype=torch.double)
    seen: dict[str, bool] = {}

    def fn_inner(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen["outer"] = checks.is_active_transform(a)
        seen["inner"] = checks.is_active_transform(b)
        seen["inactive"] = checks.is_active_transform(c)
        return (a * b * c).sum()

    def fn_outer(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return inner(fn_inner, argnums=1)(a, b, c)

    torch.func.jacfwd(fn_outer, argnums=0)(x, y, z)
    assert seen == {"outer": True, "inner": True, "inactive": False}


def test_is_active_transform_vmap_with_forward_ad() -> None:
    """Inside `vmap`, unmapped eager forward-AD duals still report True."""
    x = torch.tensor([[1.0, 2.0]], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    z = torch.tensor([5.0, 6.0], dtype=torch.double)
    seen: dict[str, bool] = {}

    with torch.autograd.forward_ad.dual_level():
        dual_y = torch.autograd.forward_ad.make_dual(y, torch.ones_like(y))

        def fn(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            seen["dual"] = checks.is_active_transform(b)
            seen["plain"] = checks.is_active_transform(c)
            return (a * b * c).sum()

        torch.func.vmap(fn, in_dims=(0, None, None))(x, dual_y, z)

    assert seen == {"dual": True, "plain": False}


def test_is_active_transform_functionalize() -> None:
    """Non-batched, non-grad-tracking functorch wrappers return True."""
    seen: list[bool] = []

    def fn(a: torch.Tensor) -> torch.Tensor:
        seen.append(checks.is_active_transform(a))
        return a + 1.0

    torch.func.functionalize(fn)(torch.tensor([1.0, 2.0], dtype=torch.double))
    assert seen == [True]


def test_is_active_transform_dead_wrappers_from_vjp() -> None:
    """
    Dead grad-tracking wrappers (``level == -2``) left on saved tensors when a
    ``torch.func.vjp`` pullback executes must not hide enclosing transforms
    (``jacfwd``, ``jacrev``, ``vmap``, eager ``forward_ad``), whether the dead
    wrapper is outermost or nested beneath a live wrapper.
    """
    p = torch.tensor([2.0], dtype=torch.double)
    a = torch.tensor([3.0], dtype=torch.double)
    c = torch.tensor([5.0], dtype=torch.double)
    seen: dict[str, tuple[bool, bool]] = {}
    saved_dead: list[torch.Tensor] = []

    def make_probe(
        tag: str, capture: bool = False
    ) -> type[torch.autograd.Function]:
        class Probe(torch.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return (x * x * y).sum()

            @staticmethod
            def setup_context(
                ctx: Any, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
            ) -> None:
                del output
                ctx.save_for_backward(*inputs)
                ctx.save_for_forward(*inputs)

            @staticmethod
            def jvp(
                ctx: Any, dx: torch.Tensor | None, dy: torch.Tensor | None
            ) -> torch.Tensor:
                x, y = ctx.saved_tensors
                out = torch.zeros((), dtype=x.dtype)
                if dx is not None:
                    out = out + (2.0 * x * y * dx).sum()
                if dy is not None:
                    out = out + (x * x * dy).sum()
                return out

            @staticmethod
            def backward(
                ctx: Any, grad_out: torch.Tensor
            ) -> tuple[torch.Tensor, None]:
                x, y = ctx.saved_tensors
                if capture:
                    saved_dead.append(y)
                seen[tag] = (
                    checks.is_active_transform(y),
                    checks.is_vmapped(y),
                )
                return grad_out * 2.0 * x * y, None

        return Probe

    one = torch.ones((), dtype=torch.double)

    # Plain eager vjp: dead wrapper over plain tensor -> False
    P = make_probe("eager_plain")
    _, pb = torch.func.vjp(lambda x: P.apply(x, a), p)
    pb(one)

    # Eager forward_ad dual outside vjp -> True
    P = make_probe("eager_dual")
    with torch.autograd.forward_ad.dual_level():
        dual_a = torch.autograd.forward_ad.make_dual(a, torch.ones_like(a))
        _, pb = torch.func.vjp(lambda x: P.apply(x, dual_a), p)
        pb(one)

    # jacfwd(vjp) on differentiated vs constant argument
    P_diff = make_probe("jacfwd_diff", capture=True)
    P_const = make_probe("jacfwd_const")

    def fn_jacfwd(a_: torch.Tensor, c_: torch.Tensor) -> torch.Tensor:
        _, pb_d = torch.func.vjp(lambda x: P_diff.apply(x, a_), p)
        _, pb_c = torch.func.vjp(lambda x: P_const.apply(x, c_), p)
        out_d = pb_d(one)[0]
        out_c = pb_c(one)[0]
        # Nest the captured dead wrapper beneath a live non-diff jacrev layer.
        y_dead = saved_dead[-1]

        def inner_rev(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            seen["nested_live_over_dead"] = (
                checks.is_active_transform(y),
                checks.is_vmapped(y),
            )
            return (q * y).sum()

        torch.func.jacrev(inner_rev, argnums=0)(p, y_dead)
        return out_d + out_c

    torch.func.jacfwd(fn_jacfwd, argnums=0)(a, c)

    # jacrev(vjp) on differentiated vs constant argument
    P_rd = make_probe("jacrev_diff")
    P_rc = make_probe("jacrev_const")

    def fn_jacrev(a_: torch.Tensor, c_: torch.Tensor) -> torch.Tensor:
        _, pb_d = torch.func.vjp(lambda x: P_rd.apply(x, a_), p)
        _, pb_c = torch.func.vjp(lambda x: P_rc.apply(x, c_), p)
        return pb_d(one)[0] + pb_c(one)[0]

    torch.func.jacrev(fn_jacrev, argnums=0)(a, c)

    # vmap(vjp) on mapped vs unmapped argument
    P_vm = make_probe("vmap_mapped")
    P_vu = make_probe("vmap_unmapped")

    def fn_vmap(a_: torch.Tensor, c_: torch.Tensor) -> torch.Tensor:
        _, pb_m = torch.func.vjp(lambda x: P_vm.apply(x, a_), p)
        _, pb_u = torch.func.vjp(lambda x: P_vu.apply(x, c_), p)
        return pb_m(one)[0] + pb_u(one)[0]

    torch.func.vmap(fn_vmap, in_dims=(0, None))(a.expand(2, 1), c)

    assert seen == {
        "eager_plain": (False, False),
        "eager_dual": (True, False),
        "jacfwd_diff": (True, False),
        "jacfwd_const": (False, False),
        "nested_live_over_dead": (True, False),
        "jacrev_diff": (True, False),
        "jacrev_const": (False, False),
        "vmap_mapped": (True, True),
        "vmap_unmapped": (False, False),
    }


def test_tracks_derivatives_and_inputs() -> None:
    """`tracks_derivatives` and `inputs_track_derivatives` across AD modes."""
    plain = torch.tensor([1.0, 2.0], dtype=torch.double)
    req = plain.clone().requires_grad_(True)
    ints = torch.tensor([1, 2])

    assert checks.tracks_derivatives(plain) is False
    assert checks.tracks_derivatives(ints) is False
    assert checks.tracks_derivatives(req) is True
    assert checks.inputs_track_derivatives(plain, ints) is False
    assert checks.inputs_track_derivatives((plain, {"a": req})) is True
    assert checks.inputs_track_derivatives(plain, req) is True

    with torch.no_grad():
        assert checks.tracks_derivatives(req) is False
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(
                plain, torch.ones_like(plain)
            )
            assert checks.tracks_derivatives(dual) is True
            assert checks.tracks_derivatives(plain) is False

    # Pure no-grad vmap must return False (unlike is_active_transform).
    seen_vmap: list[bool] = []
    torch.func.vmap(
        lambda x: (seen_vmap.append(checks.tracks_derivatives(x)), x)[1]
    )(torch.ones(2, 3, dtype=torch.double))
    assert seen_vmap == [False]

    # Eager requires_grad=True masked inside torch.func.grad -> True.
    seen_masked: list[bool] = []

    def fn_masked(p: torch.Tensor) -> torch.Tensor:
        seen_masked.append(checks.tracks_derivatives(req))
        return (p * req).sum()

    torch.func.grad(fn_masked)(plain)
    assert seen_masked == [True]

    # Nested jacfwd(grad): differentiated outer arg -> True, const -> False.
    seen_nested: dict[str, bool] = {}

    def fn_inner(
        p: torch.Tensor, a: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen_nested["p"] = checks.tracks_derivatives(p)
        seen_nested["a"] = checks.tracks_derivatives(a)
        seen_nested["c"] = checks.tracks_derivatives(c)
        return (p * a * c).sum()

    torch.func.jacfwd(
        lambda a, c: torch.func.grad(fn_inner, argnums=0)(plain, a, c),
        argnums=0,
    )(plain, plain)
    assert seen_nested == {"p": True, "a": True, "c": False}

    # Dead wrapper from exited vjp under enclosing jacfwd -> True.
    seen_dead: list[bool] = []

    class Probe(torch.autograd.Function):
        generate_vmap_rule = True

        @staticmethod
        def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return (x * y).sum()

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
        ) -> None:
            del output
            ctx.save_for_backward(*inputs)
            ctx.save_for_forward(*inputs)

        @staticmethod
        def jvp(
            ctx: Any, dx: torch.Tensor | None, dy: torch.Tensor | None
        ) -> torch.Tensor:
            x, y = ctx.saved_tensors
            out = torch.zeros((), dtype=x.dtype)
            if dx is not None:
                out = out + (dx * y).sum()
            if dy is not None:
                out = out + (x * dy).sum()
            return out

        @staticmethod
        def backward(
            ctx: Any, grad_out: torch.Tensor
        ) -> tuple[torch.Tensor, None]:
            _, y = ctx.saved_tensors
            seen_dead.append(checks.tracks_derivatives(y))
            return grad_out * y, None

    one = torch.ones((), dtype=torch.double)
    torch.func.jacfwd(
        lambda a: torch.func.vjp(lambda x: Probe.apply(x, a), plain)[1](one)[0]
    )(plain)
    assert seen_dead == [True]


def test_is_zerotensor_and_public_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_zerotensor` detects symbolic ZeroTensors and is compile-safe."""
    from tad_mctc import autograd

    for name in (
        "CustomFunction",
        "inputs_track_derivatives",
        "is_zerotensor",
        "tracks_derivatives",
        "vmap_to_front",
    ):
        assert hasattr(autograd, name)

    plain = torch.zeros((2, 3), dtype=torch.double)
    zero = (
        torch.ops.aten._efficientzerotensor(  # pylint: disable=protected-access
            (2, 3), dtype=torch.double
        )
    )
    assert checks.is_zerotensor(plain) is False
    assert checks.is_zerotensor(zero) is True

    monkeypatch.setattr(checks, "is_compiling", lambda: True)
    assert checks.is_zerotensor(zero) is False
    assert checks.tracks_derivatives(plain) is True


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_tracks_derivatives_and_zerotensor_under_compile() -> None:
    """`tracks_derivatives` and `is_zerotensor` trace cleanly under compile."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        bonus = (1.0 if checks.tracks_derivatives(x) else 0.0) + (
            2.0 if checks.is_zerotensor(x) else 0.0
        )
        return x + bonus

    x = torch.zeros(3)
    assert torch.equal(compile_fullgraph(fn)(x), torch.ones(3))
    assert torch.equal(fn(x), torch.zeros(3))

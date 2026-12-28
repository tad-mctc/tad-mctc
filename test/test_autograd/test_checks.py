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

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from tad_mctc.autograd import checks
from tad_mctc.tools.testing import requires_compile

from ..utils import compile_fullgraph


def test_plain_in_transform_and_compiling_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain tensors report False; `in_transform` tracks functorch & eager
    forward AD; while compiling, every predicate returns True."""
    t = torch.tensor([1.0, 2.0], dtype=torch.double)
    assert not checks.in_transform()
    assert not checks.is_vmapped(t)
    assert not checks.is_functorch_tensor(t)

    seen: list[bool] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        seen.append(checks.in_transform())
        return x * x

    torch.func.jacrev(f)(t)
    torch.func.vmap(f)(t)
    assert seen == [True, True]

    with torch.autograd.forward_ad.dual_level():
        assert checks.in_transform() is True
    assert checks.in_transform() is False

    monkeypatch.setattr(checks, "is_compiling", lambda: True)
    assert (
        checks.in_transform()
        and checks.is_vmapped(t)
        and checks.is_functorch_tensor(t)
        and checks.is_active_transform(t)
    )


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
    """`is_functorch_tensor` is true under any transform, `is_vmapped` only if
    a `vmap` is active (even below grad-tracking levels)."""
    seen: list[tuple[bool, bool]] = []

    def f(n: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        seen.append((checks.is_functorch_tensor(n), checks.is_vmapped(n)))
        seen.append((checks.is_functorch_tensor(p), checks.is_vmapped(p)))
        return p.sum()

    nums = torch.tensor([[1, 1], [6, 1]])
    pos = torch.rand(2, 2, 3, dtype=torch.double)
    jac, vm = torch.func.jacrev, torch.func.vmap
    if transform == "eager":
        f(nums[0], pos[0])
    elif transform == "jacrev":
        jac(f, argnums=1)(nums[0], pos[0])
    elif transform == "jacrev(jacrev)":
        jac(jac(f, argnums=1), argnums=1)(nums[0], pos[0])
    elif transform == "vmap":
        vm(f)(nums, pos)
    elif transform == "vmap(jacrev)":
        vm(jac(f, argnums=1))(nums, pos)
    else:
        vm(jac(jac(f, argnums=1), argnums=1))(nums, pos)

    assert seen == [(functorch, vmapped)] * 2


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_true_under_compile() -> None:
    """All four transform checks trace fullgraph and return `True`."""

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


def test_legacy_batched_detected_by_vmapped_and_active() -> None:
    """Legacy `Batched` tensors in `autograd.functional.jacobian(...,
    vectorize=True)` backward hooks trigger `in_transform`, `is_vmapped`, and
    `is_active_transform`, while `is_functorch_tensor` stays False."""
    seen: list[tuple[bool, bool, bool, bool]] = []

    def record(grad: torch.Tensor) -> None:
        seen.append(
            (
                checks.in_transform(),
                checks.is_vmapped(grad),
                checks.is_active_transform(grad),
                checks.is_functorch_tensor(grad),
            )
        )

    def fn(x: torch.Tensor) -> torch.Tensor:
        y = x * x
        if y.requires_grad:
            y.register_hook(record)
        return y

    torch.autograd.functional.jacobian(
        fn, torch.tensor([1.0, 2.0], dtype=torch.double), vectorize=True
    )
    assert seen == [(True, True, True, False)]


def test_is_active_transform_eager_forward_ad_and_functionalize() -> None:
    """Plain tensors return False; eager forward-AD duals and `functionalize`
    return True (including unmapped duals inside `vmap`)."""
    plain = torch.tensor([1.0, 2.0], dtype=torch.double)
    assert not checks.is_active_transform(plain)
    assert not checks.is_active_transform(plain.clone().requires_grad_(True))

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(
            plain, torch.ones_like(plain)
        )
        assert checks.is_active_transform(dual)
        assert not checks.is_active_transform(plain)

        seen_vmap: list[tuple[bool, bool]] = []

        def fn_vmap(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            seen_vmap.append(
                (checks.is_active_transform(b), checks.is_active_transform(c))
            )
            return (a * b * c).sum()

        torch.func.vmap(fn_vmap, in_dims=(0, None, None))(
            plain.unsqueeze(0), dual, plain
        )
        assert seen_vmap == [(True, False)]

    seen_func: list[bool] = []

    def fn_func(a: torch.Tensor) -> torch.Tensor:
        seen_func.append(checks.is_active_transform(a))
        return a + 1.0

    torch.func.functionalize(fn_func)(plain)
    assert seen_func == [True]


@pytest.mark.parametrize(
    "transform",
    [torch.func.jacrev, torch.func.jacfwd],
    ids=["jacrev", "jacfwd"],
)
def test_is_active_transform_jac_vmap_and_nested(
    transform: Callable[..., Any],
) -> None:
    """Differentiated/mapped args are active; inactive args, indexed tables,
    and unmapped `vmap` args remain False across single and nested transforms.
    """
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    z = torch.tensor([5.0, 6.0], dtype=torch.double)
    table = torch.tensor([10.0, 20.0], dtype=torch.double)
    idx = torch.tensor([0, 1])
    seen: list[tuple[bool, ...]] = []

    def fn_single(
        a: torch.Tensor, b: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        seen.append(
            (
                checks.is_active_transform(a),
                checks.is_active_transform(b),
                checks.is_active_transform(table[i]),
                checks.is_active_transform(torch.ones_like(a)),
            )
        )
        return (a * b).sum()

    def fn_triple(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen.append(
            (
                checks.is_active_transform(a),
                checks.is_active_transform(b),
                checks.is_active_transform(c),
            )
        )
        return (a * b * c).sum()

    def fn_nested(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return transform(fn_triple, argnums=1)(a, b, c)

    def fn_vmap(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return torch.func.vmap(fn_triple, in_dims=(0, 0, None))(a, b, c)

    transform(fn_single, argnums=0)(x, y, idx)
    torch.func.jacfwd(fn_nested, argnums=0)(x, y, z)
    transform(fn_vmap, argnums=0)(x.unsqueeze(0), y.unsqueeze(0), z)
    assert seen == [
        (True, False, False, False),
        (True, True, False),
        (True, True, False),
    ]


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


def test_leaked_and_functionalized_wrappers() -> None:
    """A wrapper that outlives its transforms tracks nothing, one of an
    active ``functionalize`` counts as an active transform."""
    leaked: list[torch.Tensor] = []

    def square_sum(x: torch.Tensor) -> torch.Tensor:
        leaked.append(x)
        return (x**2).sum()

    def grad_sum(x: torch.Tensor) -> torch.Tensor:
        return torch.func.grad(square_sum)(x).sum()

    x = torch.ones(2, dtype=torch.double)
    torch.func.grad(square_sum)(x)
    torch.func.grad(grad_sum)(x)
    assert len(leaked) == 2
    for wrapper in leaked:
        assert checks.is_functorch_tensor(wrapper)
        assert not checks.is_active_transform(wrapper)
        assert not checks.tracks_derivatives(wrapper)

    seen: list[tuple[bool, bool]] = []

    def probe(x: torch.Tensor) -> torch.Tensor:
        seen.append(
            (checks.is_active_transform(x), checks.tracks_derivatives(x))
        )
        return 2.0 * x

    torch.func.functionalize(probe)(x)
    assert seen == [(True, True)]

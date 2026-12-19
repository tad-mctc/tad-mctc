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
Test unwrapping of function-transformed tensors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.func import jacfwd, jacrev, vmap

import tad_mctc.autograd._runtime as runtime
import tad_mctc.autograd.unwrap as unwrap
from tad_mctc.autograd import (
    host_all,
    host_any,
    outside_transforms,
    unwrap_all,
    unwrap_primal,
    without_transforms,
)
from tad_mctc.io.structure import Structure
from tad_mctc.tools.testing import requires_compile

from ..utils import compile_fullgraph

ft = getattr(torch._C, "_functorch")  # pylint: disable=protected-access


def test_plain_tensor_unchanged() -> None:
    """Plain tensors without gradients pass through `unwrap_primal` as-is."""
    x = torch.arange(3.0)
    assert unwrap_primal(x) is x
    assert unwrap_all(x) is x


def test_constant_inside_jacrev() -> None:
    """
    A constant built inside `jacrev(jacrev(...))` is wrapped twice; both
    grad-tracking layers are removed by `unwrap_primal`.
    """
    seen: list[torch.Tensor] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        const = torch.full_like(x, 2.0)
        assert ft.is_gradtrackingtensor(const)
        seen.append(unwrap_primal(const))
        return (const * x**3).sum()

    jacrev(jacrev(f))(torch.arange(3.0))

    assert not ft.is_functorch_wrapped_tensor(seen[0])
    assert torch.equal(seen[0], torch.full((3,), 2.0))


def test_unchanged_while_compiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """While tracing, `unwrap_all` returns `x` and `unwrap_primal` detaches."""
    monkeypatch.setattr(unwrap, "is_compiling", lambda: True)

    x = torch.ones(3, requires_grad=True)
    assert unwrap_all(x) is x

    u = unwrap_primal(x)
    assert not u.requires_grad
    assert torch.equal(u, x.detach())


def test_unwrap_all_strips_vmap_and_grad() -> None:
    """`unwrap_all` removes both `vmap` and grad-tracking wrappers."""
    seen: list[bool] = []

    def inner(x: torch.Tensor) -> torch.Tensor:
        with without_transforms():
            raw = unwrap_all(x)
            assert not ft.is_functorch_wrapped_tensor(raw)
            seen.append(bool((raw > 0).all()))

        return x.sin()

    def mapped(x: torch.Tensor) -> torch.Tensor:
        return vmap(inner)(x).sum()

    jacrev(mapped)(torch.ones(2, 3, dtype=torch.double))
    assert seen == [True]


def test_unwrap_primal_plain_and_dual() -> None:
    """Detach plain tensors and strip eager forward-AD dual wrappers."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double, requires_grad=True)
    plain = unwrap_primal(x)
    assert not plain.requires_grad
    assert torch.equal(plain, x.detach())

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        primal = unwrap_primal(dual)
        assert not primal.requires_grad
        assert torch.autograd.forward_ad.unpack_dual(primal).tangent is None
        assert torch.equal(primal, x.detach())


@pytest.mark.parametrize(
    "transform",
    [pytest.param(jacrev, id="jacrev"), pytest.param(jacfwd, id="jacfwd")],
)
def test_unwrap_primal_inside_jac(transform: Callable[..., Any]) -> None:
    """Strip AD wrappers across float, bool, and int tensors in jacrev/fwd."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    c = torch.tensor([3.0, 4.0], dtype=torch.double)
    mask = torch.tensor([True, False])
    idx = torch.tensor([1, 2])
    expected = (x, c, mask, idx)
    collected: list[torch.Tensor] = []

    def fn(
        a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        for t, orig in zip((a, b, m, i), expected):
            u = unwrap_primal(t)
            assert not ft.is_functorch_wrapped_tensor(u)
            assert not u.requires_grad
            assert u[0].item() == orig[0].item()
            collected.append(u)

        return (a * b).sum()

    transform(fn, argnums=0)(x, c, mask, idx)
    assert len(collected) == 4


@pytest.mark.parametrize(
    "transform",
    [pytest.param(jacrev, id="jacrev"), pytest.param(jacfwd, id="jacfwd")],
)
@pytest.mark.parametrize("nesting", ["vmap_outer", "vmap_inner"])
def test_unwrap_primal_stops_at_vmap(
    transform: Callable[..., Any], nesting: str
) -> None:
    """
    `unwrap_primal` strips outer AD wrappers and detaches without stripping a
    `vmap` `BatchedTensor`, whether `vmap` is outside or inside AD transforms.
    """
    seen: list[torch.Tensor] = []

    def inner(x: torch.Tensor) -> torch.Tensor:
        if nesting == "vmap_outer":
            assert ft.is_gradtrackingtensor(x)
        else:
            assert ft.is_batchedtensor(x)

        u = unwrap_primal(x)
        seen.append(u)
        return (u * 2.0 + x * 3.0).sum()

    def mapped(batch: torch.Tensor) -> torch.Tensor:
        return vmap(inner)(batch).sum()

    x = torch.ones(2, 3, dtype=torch.double)
    if nesting == "vmap_outer":
        grad = vmap(transform(inner))(x)
    else:
        grad = transform(mapped)(x)

    assert len(seen) == 1
    assert not ft.is_gradtrackingtensor(seen[0])
    assert ft.is_batchedtensor(seen[0])
    torch.testing.assert_close(grad, torch.full_like(x, 3.0))


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_unwrap_primal_under_compile() -> None:
    """Trace cleanly under torch.compile(fullgraph=True) returning detached."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return unwrap_primal(x) + 1.0

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    out = compile_fullgraph(fn)(x)
    assert not out.requires_grad
    assert torch.equal(out, torch.tensor([2.0, 3.0]))


def test_outside_transforms_tensor_tuple_and_structure() -> None:
    """`outside_transforms` unwraps tensors, tuples (preserving `None`), and
    `Structure` pytrees, keeps identity on eager plain inputs, and rejects
    `vmap` when `vmap_error` is given."""
    plain = torch.tensor([1.0, 2.0], dtype=torch.double)
    s = Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.double
        ),
    )
    with outside_transforms(plain) as out_t:
        assert out_t is plain
    with outside_transforms(s) as out_s:
        assert out_s is s

    seen: list[tuple[bool, bool, bool]] = []

    def fn(pos: torch.Tensor) -> torch.Tensor:
        cur = s.replace(positions=pos)
        with outside_transforms((cur, None)) as (unwrapped_s, absent):
            assert absent is None
            assert isinstance(unwrapped_s, Structure)
            seen.append(
                (
                    ft.is_functorch_wrapped_tensor(unwrapped_s.positions),
                    unwrapped_s.positions.requires_grad,
                    ft.peek_interpreter_stack() is not None,
                )
            )
        return (pos * pos).sum()

    jacrev(jacrev(fn))(s.positions)
    jacfwd(fn)(s.positions)
    assert seen == [(False, False, False), (False, False, False)]

    with pytest.raises(RuntimeError, match="no vmap here"):

        def bad(x: torch.Tensor) -> torch.Tensor:
            with outside_transforms(x, vmap_error="no vmap here"):
                return x
            return x

        vmap(bad)(torch.ones(2, 3))


def test_host_any_and_host_all_under_vmap_and_jacrev() -> None:
    """`host_any` and `host_all` read across all lanes under nested transforms."""
    seen: list[tuple[bool, bool, bool, bool]] = []

    def inner(x: torch.Tensor) -> torch.Tensor:
        seen.append(
            (
                host_any(x > 0),
                host_all(x > 0),
                host_any(x > 10),
                host_all(x >= 0),
            )
        )
        return (x * x).sum()

    batch = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.double)
    jacrev(lambda b: vmap(inner)(b).sum())(batch)
    assert seen == [(True, False, False, True)]


def test_in_eager_forward_ad() -> None:
    """`in_eager_forward_ad` is True only inside eager `forward_ad` outside
    `torch.func` transforms."""
    assert runtime.in_eager_forward_ad() is False

    with torch.autograd.forward_ad.dual_level():
        assert runtime.in_eager_forward_ad() is True

    assert runtime.in_eager_forward_ad() is False

    seen_in_jacfwd: list[tuple[bool, bool]] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        seen_in_jacfwd.append(
            (runtime.has_eager_forward_ad(), runtime.in_eager_forward_ad())
        )
        return x * x

    jacfwd(f)(torch.tensor([1.0, 2.0]))
    assert seen_in_jacfwd == [(True, False)]


def test_private_functorch_confined_to_runtime_adapter() -> None:
    """Only `tad_mctc.autograd._runtime` may access private PyTorch transform
    internals (`_functorch`, `forward_ad._*`)."""
    import ast
    from pathlib import Path

    pkg_root = Path(runtime.__file__).resolve().parents[1]
    runtime_path = Path(runtime.__file__).resolve()
    forbidden_attrs = {
        "_functorch",
        "_current_level",
        "_set_fwd_grad_enabled",
    }

    offenders: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        if path.resolve() == runtime_path:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if "_functorch" in node.module or (
                    node.module == "torch.autograd.forward_ad"
                    and any(a.name.startswith("_") for a in node.names)
                ):
                    offenders.append(
                        f"{path.relative_to(pkg_root)}:{node.lineno}"
                    )
            elif (
                isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
            ):
                offenders.append(f"{path.relative_to(pkg_root)}:{node.lineno}")

    assert offenders == [], f"Private transform internals leaked: {offenders}"


def test_dead_wrappers_unwrap_and_stack_guard() -> None:
    """
    `unwrap_primal`, `unwrap_all`, `outside_transforms`, and
    `TransformStackGuard.pop_above` handle dead grad-tracking wrappers
    (``level == -2``) cleanly without popping active outer layers.
    """
    p = torch.tensor([2.0], dtype=torch.double)
    a = torch.tensor([[3.0], [4.0]], dtype=torch.double)
    one = torch.ones((), dtype=torch.double)
    seen: list[tuple[bool, bool, bool, bool]] = []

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
            x, y = ctx.saved_tensors
            assert ft.maybe_get_level(y) == -2
            # Negative level must not pop live outer layers.
            with runtime.TransformStackGuard(pop_on_enter=False) as stack:
                top_before = ft.peek_interpreter_stack()
                top_after = stack.pop_above(-2)
                assert top_before is not None and top_after is not None
                assert top_before.level() == top_after.level()

            up = unwrap_primal(y)
            ua = unwrap_all(y)
            with outside_transforms(y, all_layers=True) as uo:
                seen.append(
                    (
                        ft.is_batchedtensor(up),
                        ft.is_gradtrackingtensor(up),
                        ft.is_functorch_wrapped_tensor(ua),
                        ft.is_functorch_wrapped_tensor(uo),
                    )
                )
            return grad_out * y, None

    def fn(batch: torch.Tensor) -> torch.Tensor:
        return vmap(
            lambda y: torch.func.vjp(lambda x: Probe.apply(x, y), p)[1](one)[0]
        )(batch)

    jacfwd(fn)(a)
    assert seen == [(True, False, False, False)]

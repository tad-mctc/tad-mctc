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


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_in_transform_true_under_compile() -> None:
    """`in_transform` traces cleanly under `torch.compile(fullgraph=True)`."""

    def f(x: torch.Tensor) -> torch.Tensor:
        return x + (1.0 if checks.in_transform() else 0.0)

    x = torch.zeros(3)
    assert torch.equal(compile_fullgraph(f)(x), torch.ones(3))
    assert torch.equal(f(x), torch.zeros(3))


def test_gradtracking_tensor_via_grad() -> None:
    """`jacrev` produces a functorch tensor that is not `vmap`-batched."""

    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_vmapped(x) is False
        assert checks.is_functorch_tensor(x) is True

        return x * x

    t = torch.tensor(4.0, requires_grad=True)
    _ = torch.func.jacrev(f)(t)


def test_batched_tensor_via_vmap() -> None:
    """`vmap` produces a batched functorch tensor."""

    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_vmapped(x) is True
        assert checks.is_functorch_tensor(x) is True

        return x * x

    t = torch.randn((2, 4), requires_grad=True)
    _ = torch.func.vmap(f)(t)


def test_grad_and_batched_tensor() -> None:
    """Nested `vmap(grad(...))` is reported as both batched and functorch."""

    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_vmapped(x) is True
        assert checks.is_functorch_tensor(x) is True

        return x**3

    t = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    grad_fn = torch.func.grad(f)
    _ = torch.func.vmap(grad_fn)(t)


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
    `vmap` is active, even below grad-tracking layers. `jacrev` also wraps
    the arguments it does not differentiate (here: `n`).
    """
    seen: list[tuple[bool, bool]] = []

    def f(n: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        seen.append((checks.is_functorch_tensor(n), checks.is_vmapped(n)))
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

    assert seen == [(functorch, vmapped)]


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize(
    "check",
    [
        checks.is_vmapped,
        checks.is_functorch_tensor,
        checks.is_active_transform,
    ],
)
def test_true_under_compile(check: Callable[[torch.Tensor], bool]) -> None:
    """
    The checks trace under `torch.compile(fullgraph=True)` (the functorch
    bindings they call cannot) and report the safe answer, `True`.

    Calls the compiled function directly instead of `run_compiled_or_skip`,
    so that a graph break fails the test instead of skipping it. Both
    branches compute something: a frame whose graph would be empty (e.g.
    just returning `x`) is run eagerly by older PyTorch even under
    `fullgraph=True`, which would hide the traced result.
    """

    def f(x: torch.Tensor) -> torch.Tensor:
        return x + (1.0 if check(x) else 0.0)

    x = torch.zeros(3)
    assert torch.equal(compile_fullgraph(f)(x), torch.ones(3))
    assert torch.equal(f(x), torch.zeros(3))


@pytest.mark.parametrize(
    "check",
    [
        checks.is_vmapped,
        checks.is_functorch_tensor,
        checks.is_active_transform,
    ],
)
def test_checks_true_while_compiling(
    monkeypatch: pytest.MonkeyPatch, check: Callable[[torch.Tensor], bool]
) -> None:
    """While tracing, every check is `True` without touching functorch."""
    monkeypatch.setattr(checks, "is_compiling", lambda: True)
    assert check(torch.zeros(3)) is True
    assert checks.in_transform() is True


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

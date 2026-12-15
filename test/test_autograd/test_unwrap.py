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

import tad_mctc.autograd.unwrap as unwrap
from tad_mctc.autograd import unwrap_all, unwrap_primal, without_transforms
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


def test_unwrap_primal_inside_jacrev() -> None:
    """Strip grad-tracking wrappers across float, bool, and int tensors."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    c = torch.tensor([3.0, 4.0], dtype=torch.double)
    mask = torch.tensor([True, False])
    idx = torch.tensor([1, 2])
    collected: list[torch.Tensor] = []

    def fn_rev(
        a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        for t in (a, b, m, i):
            u = unwrap_primal(t)
            assert not ft.is_functorch_wrapped_tensor(u)
            assert not u.requires_grad
            _ = u.to(device="cpu").reshape(-1)[0].item()
            collected.append(u)

        return (a * b).sum()

    jacrev(fn_rev, argnums=0)(x, c, mask, idx)
    assert len(collected) == 4


def test_unwrap_primal_inside_jacfwd() -> None:
    """Strip forward-AD dual wrappers inside `jacfwd`."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    c = torch.tensor([3.0, 4.0], dtype=torch.double)

    def fn_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ua = unwrap_primal(a)
        ub = unwrap_primal(b)
        assert not ft.is_functorch_wrapped_tensor(ua)
        assert not ft.is_functorch_wrapped_tensor(ub)
        assert float(ua[0].item()) == 1.0
        assert float(ub[0].item()) == 3.0
        return (a * b).sum()

    jacfwd(fn_fwd, argnums=0)(x, c)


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

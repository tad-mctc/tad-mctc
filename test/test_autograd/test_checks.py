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

import pytest
import torch

from tad_mctc.autograd import checks
from tad_mctc.tools.testing import requires_compile

from ..utils import compile_fullgraph


def test_is_gradtracking_true(monkeypatch: pytest.MonkeyPatch) -> None:
    """Should return True when torch._C._functorch.is_gradtrackingtensor is True."""
    dummy = object()
    monkeypatch.setattr(
        getattr(torch._C, "_functorch"),
        "is_gradtrackingtensor",
        lambda x: True,
    )
    assert checks.is_gradtracking(dummy) is True  # type: ignore[arg-type]


def test_is_gradtracking_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """Should return False when torch._C._functorch.is_gradtrackingtensor is False."""
    dummy = object()
    monkeypatch.setattr(
        getattr(torch._C, "_functorch"),
        "is_gradtrackingtensor",
        lambda x: False,
    )
    assert checks.is_gradtracking(dummy) is False  # type: ignore[arg-type]


###############################################################################


def test_plain_tensor_behavior() -> None:
    # A plain torch.Tensor should not be seen as grad-tracking or batched
    t = torch.tensor([1.0, 2.0, 3.0])
    assert checks.is_gradtracking(t) is False
    assert checks.is_vmapped(t) is False
    assert checks.is_functorch_tensor(t) is False


def test_gradtracking_tensor_via_grad() -> None:
    # grad(f) returns a grad-tracking tensor when applied
    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_gradtracking(x) is True
        assert checks.is_vmapped(x) is False
        assert checks.is_functorch_tensor(x) is True

        return x * x

    t = torch.tensor(4.0, requires_grad=True)
    _ = torch.func.jacrev(f)(t)


def test_batched_tensor_via_vmap() -> None:
    # vmap wraps a tensor into a batched tensor
    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_gradtracking(x) is False
        assert checks.is_vmapped(x) is True
        assert checks.is_functorch_tensor(x) is True

        return x * x

    t = torch.randn((2, 4), requires_grad=True)
    _ = torch.func.vmap(f)(t)


def test_grad_and_batched_tensor() -> None:
    # Combine grad + vmap to get a tensor that is both
    def f(x: torch.Tensor) -> torch.Tensor:
        assert checks.is_gradtracking(x) is True
        # found below the grad-tracking layer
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
        checks.is_gradtracking,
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
        checks.is_gradtracking,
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


def test_is_active_transform_active_vs_inactive_transforms() -> None:
    """Distinguish active transforms from inactive grad-tracking wrappers."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    y = torch.tensor([3.0, 4.0], dtype=torch.double)
    z = torch.tensor([5.0, 6.0], dtype=torch.double)
    table = torch.tensor([10.0, 20.0], dtype=torch.double)
    idx = torch.tensor([0, 1])

    seen: dict[str, bool] = {}

    def fn_rev(
        a: torch.Tensor, b: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        seen["rev_active"] = checks.is_active_transform(a)
        seen["rev_inactive"] = checks.is_active_transform(b)
        seen["rev_table"] = checks.is_active_transform(table[i])
        seen["rev_const"] = checks.is_active_transform(torch.ones_like(a))
        return (a * b).sum()

    torch.func.jacrev(fn_rev, argnums=0)(x, y, idx)
    assert seen["rev_active"] is True
    assert seen["rev_inactive"] is False
    assert seen["rev_table"] is False
    assert seen["rev_const"] is False

    def fn_fwd(
        a: torch.Tensor, b: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        seen["fwd_active"] = checks.is_active_transform(a)
        seen["fwd_inactive"] = checks.is_active_transform(b)
        seen["fwd_table"] = checks.is_active_transform(table[i])
        return (a * b).sum()

    torch.func.jacfwd(fn_fwd, argnums=0)(x, y, idx)
    assert seen["fwd_active"] is True
    assert seen["fwd_inactive"] is False
    assert seen["fwd_table"] is False

    def fn_vmap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen["vmap_mapped"] = checks.is_active_transform(a)
        seen["vmap_unmapped"] = checks.is_active_transform(b)
        return (a * b).sum()

    torch.func.vmap(fn_vmap, in_dims=(0, None))(x.unsqueeze(0), y)
    assert seen["vmap_mapped"] is True
    assert seen["vmap_unmapped"] is False

    def fn_fwd_vmap_inner(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen["fwd_vmap_diff"] = checks.is_active_transform(a)
        seen["fwd_vmap_mapped"] = checks.is_active_transform(b)
        seen["fwd_vmap_unmapped"] = checks.is_active_transform(c)
        return (a * b * c).sum()

    def fn_fwd_vmap(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return torch.func.vmap(fn_fwd_vmap_inner, in_dims=(0, 0, None))(a, b, c)

    torch.func.jacfwd(fn_fwd_vmap, argnums=0)(x.unsqueeze(0), y.unsqueeze(0), z)
    assert seen["fwd_vmap_diff"] is True
    assert seen["fwd_vmap_mapped"] is True
    assert seen["fwd_vmap_unmapped"] is False

    def fn_nested_inner(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        seen["nested_outer"] = checks.is_active_transform(a)
        seen["nested_inner"] = checks.is_active_transform(b)
        seen["nested_inactive"] = checks.is_active_transform(c)
        return (a * b * c).sum()

    def fn_fwd_rev(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return torch.func.jacrev(fn_nested_inner, argnums=1)(a, b, c)

    torch.func.jacfwd(fn_fwd_rev, argnums=0)(x, y, z)
    assert seen["nested_outer"] is True
    assert seen["nested_inner"] is True
    assert seen["nested_inactive"] is False

    def fn_fwd_fwd(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        return torch.func.jacfwd(fn_nested_inner, argnums=1)(a, b, c)

    torch.func.jacfwd(fn_fwd_fwd, argnums=0)(x, y, z)
    assert seen["nested_outer"] is True
    assert seen["nested_inner"] is True
    assert seen["nested_inactive"] is False

    with torch.autograd.forward_ad.dual_level():
        dual_y = torch.autograd.forward_ad.make_dual(y, torch.ones_like(y))

        def fn_dual_vmap(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            seen["dual_vmap_dual"] = checks.is_active_transform(b)
            seen["dual_vmap_plain"] = checks.is_active_transform(c)
            return (a * b * c).sum()

        torch.func.vmap(fn_dual_vmap, in_dims=(0, None, None))(
            x.unsqueeze(0), dual_y, z
        )
        assert seen["dual_vmap_dual"] is True
        assert seen["dual_vmap_plain"] is False


def test_is_active_transform_functionalize() -> None:
    """Non-batched, non-grad-tracking functorch wrappers return True."""
    seen: list[bool] = []

    def fn(a: torch.Tensor) -> torch.Tensor:
        seen.append(checks.is_active_transform(a))
        return a + 1.0

    torch.func.functionalize(fn)(torch.tensor([1.0, 2.0], dtype=torch.double))
    assert seen == [True]

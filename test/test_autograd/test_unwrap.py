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
from torch._C._dynamo.eval_frame import get_eval_frame_callback, set_eval_frame
from torch.func import grad, jacfwd, jacrev, vjp, vmap

import tad_mctc.autograd._runtime as runtime
import tad_mctc.autograd.unwrap as unwrap
from tad_mctc._version import __tversion__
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


def test_plain_dual_and_compiling_unwrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain detached tensors keep identity; `requires_grad` and eager duals
    are detached; while compiling, `unwrap_all` keeps identity."""
    x = torch.arange(3.0, dtype=torch.double)
    assert unwrap_primal(x) is x and unwrap_all(x) is x

    xg = x.clone().requires_grad_(True)
    plain = unwrap_primal(xg)
    assert not plain.requires_grad and torch.equal(plain, x)

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(xg, torch.ones_like(xg))
        primal = unwrap_primal(dual)
        assert not primal.requires_grad and torch.equal(primal, x)
        assert torch.autograd.forward_ad.unpack_dual(primal).tangent is None

    monkeypatch.setattr(unwrap, "is_compiling", lambda: True)
    assert unwrap_all(xg) is xg
    assert not unwrap_primal(xg).requires_grad


def test_constant_and_unwrap_all_under_nested_transforms() -> None:
    """`unwrap_primal` strips nested grad-tracking levels; `unwrap_all` strips
    both `vmap` and grad-tracking levels."""
    seen_const: list[torch.Tensor] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        const = torch.full_like(x, 2.0)
        assert ft.is_gradtrackingtensor(const)
        seen_const.append(unwrap_primal(const))
        return (const * x**3).sum()

    jacrev(jacrev(f))(torch.arange(3.0))
    assert not ft.is_functorch_wrapped_tensor(seen_const[0])
    assert torch.equal(seen_const[0], torch.full((3,), 2.0))

    seen_all: list[bool] = []

    def inner(x: torch.Tensor) -> torch.Tensor:
        with without_transforms():
            raw = unwrap_all(x)
            assert not ft.is_functorch_wrapped_tensor(raw)
            seen_all.append(bool((raw > 0).all()))
        return x.sin()

    def mapped(x: torch.Tensor) -> torch.Tensor:
        return vmap(inner)(x).sum()

    jacrev(mapped)(torch.ones(2, 3, dtype=torch.double))
    assert seen_all == [True]


def test_unwrap_all_of_vectorized_autograd() -> None:
    """`unwrap_all` strips the nested levels of the legacy `vmap`, too."""
    seen: list[tuple[bool, torch.Size]] = []

    def record(grad: torch.Tensor) -> None:
        raw = unwrap_all(grad)
        seen.append((runtime.is_legacy_batched(raw), raw.shape))

    def fn(x: torch.Tensor) -> torch.Tensor:
        y = x**3
        y.register_hook(record)
        return y

    def jacobian(x: torch.Tensor) -> torch.Tensor:
        return torch.autograd.functional.jacobian(
            fn, x, vectorize=True, create_graph=True
        )

    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    torch.autograd.functional.jacobian(
        jacobian, x, vectorize=True, strategy="forward-mode"
    )
    assert seen == [(False, torch.Size([2, 2]))]


@pytest.mark.parametrize(
    "transform", [jacrev, jacfwd], ids=["jacrev", "jacfwd"]
)
def test_unwrap_primal_inside_jac(transform: Callable[..., Any]) -> None:
    """Strip AD wrappers across float, bool, and int tensors in jacrev/fwd."""
    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    c = torch.tensor([3.0, 4.0], dtype=torch.double)
    mask, idx = torch.tensor([True, False]), torch.tensor([1, 2])
    collected: list[torch.Tensor] = []

    def fn(
        a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, i: torch.Tensor
    ) -> torch.Tensor:
        for t, orig in zip((a, b, m, i), (x, c, mask, idx)):
            u = unwrap_primal(t)
            assert not ft.is_functorch_wrapped_tensor(u) and not u.requires_grad
            assert u[0].item() == orig[0].item()
            collected.append(u)
        return (a * b).sum()

    transform(fn, argnums=0)(x, c, mask, idx)
    assert len(collected) == 4


@pytest.mark.parametrize(
    "transform", [jacrev, jacfwd], ids=["jacrev", "jacfwd"]
)
@pytest.mark.parametrize("nesting", ["vmap_outer", "vmap_inner"])
def test_unwrap_primal_stops_at_vmap(
    transform: Callable[..., Any], nesting: str
) -> None:
    """`unwrap_primal` strips outer AD levels without stripping `vmap`."""
    seen: list[torch.Tensor] = []

    def inner(x: torch.Tensor) -> torch.Tensor:
        check = (
            ft.is_gradtrackingtensor
            if nesting == "vmap_outer"
            else ft.is_batchedtensor
        )
        assert check(x)
        u = unwrap_primal(x)
        seen.append(u)
        return (u * 2.0 + x * 3.0).sum()

    def mapped(batch: torch.Tensor) -> torch.Tensor:
        return vmap(inner)(batch).sum()

    x = torch.ones(2, 3, dtype=torch.double)
    grad = (
        vmap(transform(inner))(x)
        if nesting == "vmap_outer"
        else transform(mapped)(x)
    )
    assert len(seen) == 1
    assert not ft.is_gradtrackingtensor(seen[0]) and ft.is_batchedtensor(
        seen[0]
    )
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
    `vmap` by default unless `all_layers=True`."""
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

    # Fail closed on `vmap`-batched tensor, tuple, and Structure by default,
    # while allowing unbatched leaves and explicit `all_layers=True`.
    batch = torch.ones(2, 3, dtype=torch.double)
    pos_batch = s.positions.unsqueeze(0).expand(2, 2, 3).clone()

    for arg, mode, match in (
        (batch, "tensor", "vmap"),
        (batch, "tuple", "vmap"),
        (pos_batch, "struct", "vmap"),
        (batch, "custom", "no vmap here"),
    ):

        def reject(x: torch.Tensor) -> torch.Tensor:
            val: Any = (
                (plain, x)
                if mode == "tuple"
                else s.replace(positions=x) if mode == "struct" else x
            )
            err = "no vmap here" if mode == "custom" else None
            with outside_transforms(val, vmap_error=err):
                return x

        with pytest.raises(RuntimeError, match=match):
            vmap(reject)(arg)

    with pytest.raises(ValueError, match="mutually exclusive"):
        with outside_transforms(plain, all_layers=True, vmap_error="x"):
            pass

    def allow_unbatched(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        with outside_transforms(c) as out_c:
            assert torch.equal(out_c, plain)
        return x

    def allow_all_layers(x: torch.Tensor) -> torch.Tensor:
        with outside_transforms(x, all_layers=True) as raw:
            assert not ft.is_functorch_wrapped_tensor(raw)
            assert raw.shape == batch.shape
        return x

    vmap(allow_unbatched, in_dims=(0, None))(batch, plain)
    vmap(allow_all_layers)(batch)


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

    def mapped_sum(b: torch.Tensor) -> torch.Tensor:
        return vmap(inner)(b).sum()

    batch = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.double)
    jacrev(mapped_sum)(batch)
    assert seen == [(True, False, False, True)]


def test_in_eager_forward_ad() -> None:
    """`in_eager_forward_ad` is True only inside eager `forward_ad` outside
    of forward-mode `torch.func` transforms."""
    assert runtime.in_eager_forward_ad() is False

    seen: list[tuple[bool, bool]] = []

    def f(x: torch.Tensor) -> torch.Tensor:
        seen.append(
            (runtime.has_eager_forward_ad(), runtime.in_eager_forward_ad())
        )
        return x * x

    x = torch.tensor(2.0)
    with torch.autograd.forward_ad.dual_level():
        f(x)
        grad(f)(x)

    jacfwd(f)(x)
    assert seen == [(True, True), (True, True), (True, False)]


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("transform", [vmap, jacrev, jacfwd])
def test_host_read_in_transform_of_compiled(
    transform: Callable[..., Any],
) -> None:
    """
    Dynamo compiles nothing while the transforms are set aside, where it would
    fail.
    """

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x.sin() if host_all(x > 0) else x.cos()

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.double)
    compiled = torch.compile(fn, backend="aot_eager")
    torch.testing.assert_close(transform(compiled)(x), transform(fn)(x))


def _pullback(
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Gradient of the sum of ``fn`` with ``torch.func.vjp``."""

    def gradient(x: torch.Tensor) -> torch.Tensor:
        out, pull = vjp(fn, x)
        (grad_x,) = pull(torch.ones_like(out))
        return grad_x

    return gradient


@torch.compiler.disable
def _disabled_read(flags: torch.Tensor) -> bool:
    """Read values in a function that Dynamo does not compile."""
    return host_all(flags)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("read", [host_all, _disabled_read])
@pytest.mark.parametrize("transform", [jacrev, _pullback])
def test_host_read_in_compiled_vjp(
    transform: Callable[..., Any], read: Callable[[torch.Tensor], Any]
) -> None:
    """
    A compiled ``vjp`` that reads a value runs in parts. PyTorch before 2.12
    returns zeros, so the read raises an error.
    """

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x.sin() if read(x > 0) else x.cos()

    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    expected = transform(fn)(x)
    compiled = torch.compile(transform(fn), backend="aot_eager")
    if __tversion__ < (2, 12, 0):
        with pytest.raises(RuntimeError, match="PyTorch before 2.12"):
            compiled(x)
    else:
        torch.testing.assert_close(compiled(x), expected)

    torch.testing.assert_close(transform(fn)(x), expected)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("transform", [jacrev, _pullback])
def test_host_read_in_compiled_vjp_of_compiled(
    transform: Callable[..., Any],
) -> None:
    """As above, for a function that calls an already compiled one."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x.sin() if host_all(x > 0) else x.cos()

    inner = torch.compile(fn, backend="aot_eager")

    def outer(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * inner(x)

    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    expected = 2.0 * transform(fn)(x)
    torch.testing.assert_close(transform(outer)(x), expected)

    compiled = torch.compile(transform(outer), backend="aot_eager")
    if __tversion__ < (2, 12, 0):
        with pytest.raises(RuntimeError, match="PyTorch before 2.12"):
            compiled(x)
    else:
        torch.testing.assert_close(compiled(x), expected)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("transform", [jacrev, _pullback])
def test_host_read_in_disabled_vjp(transform: Callable[..., Any]) -> None:
    """A ``vjp`` reads values if Dynamo does not compile any part of it."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x.sin() if host_all(x > 0) else x.cos()

    x = torch.tensor([1.0, 2.0], dtype=torch.double)
    gradient = torch.compiler.disable(transform(fn))

    def shifted(x: torch.Tensor) -> torch.Tensor:
        return gradient(x + 1.0).square()

    compiled = torch.compile(shifted, backend="aot_eager")
    torch.testing.assert_close(compiled(x), shifted(x))

    compiled = torch.compile(transform(fn), backend="aot_eager")
    with torch.compiler.set_stance("force_eager"):
        torch.testing.assert_close(compiled(x), transform(fn)(x))


def test_dynamo_disabled() -> None:
    """The previous setting returns after the context, also with an error."""
    # With `False`, Dynamo only runs what is already compiled.
    previous = set_eval_frame(False)
    try:
        with pytest.raises(ValueError), runtime.dynamo_disabled():
            inside = get_eval_frame_callback()
            raise ValueError
        after = get_eval_frame_callback()
    finally:
        set_eval_frame(previous)

    assert inside is None
    assert after is False


def test_private_functorch_confined_to_runtime_adapter() -> None:
    """Only `tad_mctc.autograd._runtime` may access private PyTorch transform
    internals (`_functorch`, `_dispatch_keys`, `forward_ad._*`)."""
    import ast
    from pathlib import Path

    pkg_root = Path(runtime.__file__).resolve().parents[1]
    runtime_path = Path(runtime.__file__).resolve()
    forbidden_attrs = {
        "_functorch",
        "_dispatch_keys",
        "_parse_dispatch_key",
        "_dispatch_tls_is_dispatch_key_included",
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


def test_unwrap_primal_of_batched_tensor_outside_the_stack() -> None:
    """With the transform stack suspended, a ``BatchedTensor`` cannot run any
    operation, so ``unwrap_primal`` returns it as it is."""
    seen: list[bool] = []

    def probe(x: torch.Tensor) -> torch.Tensor:
        with without_transforms():
            seen.append(unwrap_primal(x) is x)
        return x

    vmap(probe)(torch.ones((2, 3), dtype=torch.double))
    assert seen == [True]

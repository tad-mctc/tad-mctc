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
Utility functions for testing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import torch

from tad_mctc._version import __tversion__
from tad_mctc.batch import pack
from tad_mctc.convert import numpy_to_tensor, symmetrizef
from tad_mctc.data.structures import get_structure
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.neighbor import pairs as neighbor_pairs
from tad_mctc.tools.compile import compile_fullgraph as _compile_fullgraph
from tad_mctc.tools.compile import (
    get_compile_backend,
    has_cxx_compiler,
    has_python_headers,
    is_compile_supported,
)
from tad_mctc.tools.testing import COMPILE_UNSUPPORTED_REASON
from tad_mctc.typing import DD, Tensor

__all__ = [
    "_rng",
    "_symrng",
    "COMPILE_BACKEND",
    "NATIVE_BACKEND",
    "RELIABLE_BACKEND",
    "TRACE_BACKEND",
    "assert_compiled_matches_eager",
    "compile_fullgraph",
    "hydrogens",
    "jacfwd",
    "jacrev",
    "load_batch",
    "load_pair",
    "load_sample",
    "load_structure",
    "nest_jac",
    "run_compiled_or_skip",
    "set_chunk_size",
]


def jacrev(
    f: Callable[..., Any], *args: Any, **kwargs: Any
) -> Callable[..., Any]:
    """`torch.func.jacrev` typed to return `Any` instead of a `PyTree` union."""
    return torch.func.jacrev(f, *args, **kwargs)


def jacfwd(
    f: Callable[..., Any], *args: Any, **kwargs: Any
) -> Callable[..., Any]:
    """`torch.func.jacfwd` typed to return `Any` instead of a `PyTree` union."""
    return torch.func.jacfwd(f, *args, **kwargs)


def nest_jac(
    fn: Callable[..., Any],
    modes: str,
    argnums: int | tuple[int, ...] = 0,
) -> Callable[..., Any]:
    """Apply a sequence of ``'r'`` (``jacrev``) / ``'f'`` (``jacfwd``) wraps."""
    for mode in modes:
        fn = (jacrev if mode == "r" else jacfwd)(fn, argnums=argnums)
    return fn


def _rng(size: tuple[int, ...] | int, dd: DD) -> Tensor:
    s = (size,) if isinstance(size, int) else size
    n = np.random.rand(*s)
    return numpy_to_tensor(n, **dd)


def _symrng(size: tuple[int, ...] | int, dd: DD) -> Tensor:
    return symmetrizef(_rng(size, dd))


def hydrogens(
    positions: Tensor,
    lattice: Tensor | None = None,
    periodic: Tensor | None = None,
) -> Structure:
    """`positions` as a `Structure` of hydrogen atoms, for neighbour-search
    tests where only the geometry matters. Without `periodic`, a
    `Structure` with a lattice is periodic along all three axes."""
    numbers = torch.ones(
        positions.shape[:-1], dtype=torch.long, device=positions.device
    )
    return Structure(
        numbers=numbers, positions=positions, lattice=lattice, periodic=periodic
    )


def load_structure(collection: str, record: str, dd: DD) -> Structure:
    """Look up `(collection, record)` via `get_structure`, moved to `dd`.
    `load_sample`/`load_pair` keep only `numbers`/`positions`; a caller
    that also needs `lattice`/`periodic` uses this directly."""
    return get_structure(
        collection, record, device=dd["device"], dtype=dd["dtype"]
    )


def load_sample(collection: str, record: str, dd: DD) -> tuple[Tensor, Tensor]:
    """`load_structure`, keeping only `numbers`/`positions`."""
    structure = load_structure(collection, record, dd)
    return structure.numbers, structure.positions


def load_pair(
    collection1: str,
    record1: str,
    collection2: str,
    record2: str,
    dd: DD,
) -> tuple[Tensor, Tensor]:
    """Load and pack two `(collection, record)`-named structures'
    `numbers`/`positions`, moved to `dd`."""
    numbers1, positions1 = load_sample(collection1, record1, dd)
    numbers2, positions2 = load_sample(collection2, record2, dd)
    numbers = pack((numbers1, numbers2))
    positions = pack((positions1, positions2))
    return numbers, positions


def load_batch(sources: Sequence[tuple[str, str]], dd: DD) -> Structure:
    """Load `(collection, record)`-named structures, moved to `dd`, and pack
    them into one batched `Structure`, keeping `lattice`/`periodic` (unlike
    `load_pair`)."""
    return pack_structures([load_structure(*source, dd) for source in sources])


COMPILE_BACKEND = "aot_eager"
"""The default ``torch.compile`` backend for tests. It traces ``fn`` and its
derivatives like every backend, which is what can fail in this library, but
generates no C++ code. A native compile takes 3 to 30 s per graph and a C++
compiler process with several hundred MiB of memory."""

TRACE_BACKEND = "eager"
"""Traces the function with Dynamo and runs the graph as it is, in half the
time. Used where another test already takes a similar graph further, and for a
compiled `jacrev`, whose derivatives Dynamo itself traces."""

NATIVE_BACKEND = (
    "inductor"
    if has_cxx_compiler() and has_python_headers()
    else COMPILE_BACKEND
)
"""The backend that generates native code, if possible here. One small test per
kind of kernel uses it or :data:`RELIABLE_BACKEND`: the dense and the sparse pair
sum, lookups and sums of rows, a mapped LU solve, and the exact ladder of the
Ewald parameter."""

RELIABLE_BACKEND = get_compile_backend()
""":data:`NATIVE_BACKEND` from PyTorch 2.14 on. Before, functions with sums over
pairs of atoms refuse it (see :mod:`tad_mctc.autograd.native`)."""


def compile_fullgraph(
    fn: Callable[..., Any], *, backend: str | None = None
) -> Callable[..., Any]:
    """
    :func:`tad_mctc.tools.compile.compile_fullgraph` on ``backend`` (or
    :data:`COMPILE_BACKEND`). Skips the test if ``torch.compile`` itself
    refuses to construct.
    """
    try:
        return _compile_fullgraph(
            fn, backend=COMPILE_BACKEND if backend is None else backend
        )
    except Exception as exc:  # pylint: disable=broad-except
        return pytest.skip(f"torch.compile unsupported here: {exc}")


def assert_compiled_matches_eager(
    fn: Callable[..., Tensor],
    *args: Tensor,
    backend: str | None = None,
    tol: float = 1e-8,
    check_jacrev: bool = True,
) -> None:
    """
    Assert compiled forward, `.backward()`, and `jacrev` match eager. Value
    and backward share one compiled graph; `jacrev` is only traced
    (:data:`TRACE_BACKEND`).
    """
    rg_cmp = tuple(t.clone().requires_grad_(True) for t in args)
    out_cmp = compile_fullgraph(fn, backend=backend)(*rg_cmp)
    rg_ref = tuple(t.clone().requires_grad_(True) for t in args)
    out_ref = fn(*rg_ref)
    torch.testing.assert_close(out_cmp, out_ref, atol=tol, rtol=tol)

    out_cmp.backward()
    out_ref.backward()
    for t_cmp, t_ref in zip(rg_cmp, rg_ref):
        assert t_cmp.grad is not None and t_ref.grad is not None
        torch.testing.assert_close(t_cmp.grad, t_ref.grad, atol=tol, rtol=tol)

    if check_jacrev and __tversion__ >= (2, 11, 0):
        grad_fn = jacrev(fn, argnums=tuple(range(len(args))))
        got = compile_fullgraph(grad_fn, backend=TRACE_BACKEND)(*args)
        ref = grad_fn(*args)
        for g_cmp, g_ref in zip(got, ref):
            torch.testing.assert_close(g_cmp, g_ref, atol=tol, rtol=tol)


def run_compiled_or_skip(
    fn: Callable[..., Any],
    *args: Any,
    fullgraph: bool = True,
    dynamic: bool = False,
    backend: str = COMPILE_BACKEND,
) -> Any:
    """
    Compile ``fn`` with ``torch.compile`` on ``backend`` and call
    it, skipping the test when this Python/PyTorch combination does not
    support Dynamo (:func:`~tad_mctc.tools.compile.is_compile_supported`).
    """
    if not is_compile_supported():
        pytest.skip(COMPILE_UNSUPPORTED_REASON)

    compiled = torch.compile(
        fn, fullgraph=fullgraph, dynamic=dynamic, backend=backend
    )
    return compiled(*args)


def set_chunk_size(monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    """Patch all sparse neighbour-list chunk-size thresholds to ``size``."""
    monkeypatch.setattr(neighbor_pairs, "_CHUNK_SIZE_CPU_PER_THREAD", size)
    monkeypatch.setattr(neighbor_pairs, "_CHUNK_SIZE_CPU_MAX", size)
    monkeypatch.setattr(neighbor_pairs, "_CHUNK_SIZE_GPU", size)

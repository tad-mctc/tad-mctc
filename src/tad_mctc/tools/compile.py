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
Tools: Compile
--------------

Introspection of the current ``torch.compile`` tracing state, and a
``torch.compile`` wrapper that checks a function traces as one graph.
"""

from __future__ import annotations

import functools
import shutil
import sys
import sysconfig
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from .._version import __tversion__

__all__ = [
    "compile_fullgraph",
    "get_compile_backend",
    "has_cxx_compiler",
    "has_python_headers",
    "is_compile_supported",
    "is_compiling",
]


@functools.lru_cache(maxsize=1)
def is_compile_supported() -> bool:
    """
    Whether ``torch.compile``/Dynamo tracing is usable in this environment.

    Probed lazily on first call so importing ``tad_mctc`` does not pay the
    ``torch._dynamo`` import cost. Unlike :func:`is_compiling`, this is not
    safe to call from code that is itself traced under
    ``torch.compile(fullgraph=True)`` -- it is meant for deciding, ahead of
    time, whether to attempt compiling at all.

    Returns
    -------
    bool
        ``True`` if ``torch.compile`` can be used.
    """
    import torch._dynamo as dynamo  # pylint: disable=protected-access

    try:
        return bool(dynamo.is_dynamo_supported())
    except Exception:  # pragma: no cover  # pylint: disable=broad-except
        return False


def is_compiling() -> bool:
    """
    Whether we are currently being traced by ``torch.compile``.

    Returns
    -------
    bool
        ``True`` while tracing.
    """
    return torch.compiler.is_compiling()


def has_cxx_compiler() -> bool:
    """
    Whether the C++ compiler that TorchInductor calls is on ``PATH``.

    On Windows, that is MSVC's ``cl``, which a plain CI runner does not
    expose (``InvalidCxxCompiler: Compiler: cl is not found``).

    Returns
    -------
    bool
        ``True`` if a compiler was found.
    """
    names = ["cl"] if sys.platform == "win32" else ["c++", "g++", "clang++"]
    return any(shutil.which(name) is not None for name in names)


def has_python_headers() -> bool:
    """
    Whether Python's C development headers (``Python.h``) are installed.

    TorchInductor and Triton compile generated C/C++ wrappers against
    ``Python.h``; a host with a compiler on ``PATH`` but without Python
    development headers (e.g. ``python3-dev``) fails during compilation.

    Returns
    -------
    bool
        ``True`` if the headers were found.
    """
    candidates: list[Path] = []
    schemes: list[str | None] = [None]
    if sysconfig.get_default_scheme() == "posix_local":
        schemes.append("posix_prefix")

    for scheme in schemes:
        for name in ("include", "platinclude"):
            path = (
                sysconfig.get_path(name)
                if scheme is None
                else sysconfig.get_path(name, scheme=scheme)
            )
            if path is not None:
                candidates.append(Path(path))

    if sys.platform == "darwin":
        stdlib = sysconfig.get_path("stdlib")
        if stdlib is not None:
            candidates.append(Path(stdlib).parent.parent / "Headers")

    return any((directory / "Python.h").is_file() for directory in candidates)


def get_compile_backend() -> str:
    """
    The ``torch.compile`` backend usable in this environment.

    Returns
    -------
    str
        ``"inductor"`` from PyTorch 2.14 on (earlier versions can generate wrong
        code, see :mod:`tad_mctc.autograd.native`), if both a C++ compiler
        (:func:`has_cxx_compiler`) and Python C headers
        (:func:`has_python_headers`) are available. Otherwise ``"aot_eager"``,
        which still traces with Dynamo and runs AOTAutograd without generating
        C++ code.
    """
    reliable = __tversion__ >= "2.14.0"
    if reliable and has_cxx_compiler() and has_python_headers():
        return "inductor"

    return "aot_eager"


def compile_fullgraph(
    fn: Callable[..., Any],
    *,
    dynamic: bool = False,
    backend: str | None = None,
) -> Callable[..., Any]:
    """
    ``torch.compile(fn)`` as one graph (``fullgraph=True``).

    Dynamo decides whether ``fn`` traces as one graph before any backend
    runs, so the check is the same on every backend.

    Parameters
    ----------
    fn : Callable[..., Any]
        Function to compile.
    dynamic : bool, optional
        Whether to compile with dynamic shapes. Defaults to ``False``.
    backend : str | None, optional
        The ``torch.compile`` backend. ``None`` (default) means
        :func:`get_compile_backend`.

    Returns
    -------
    Callable[..., Any]
        The compiled function.
    """
    if backend is None:
        backend = get_compile_backend()
    return torch.compile(fn, fullgraph=True, dynamic=dynamic, backend=backend)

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
Test the shared ``is_compiling`` tracing-state helper, the
``is_compile_supported`` capability probe (through the ``requires_compile``
marker built on it) and the ``compile_fullgraph`` wrapper directly. Their callers
(``math/einsum.py``, ``storch/elemental.py``) exercise them only
indirectly, through their own compile tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.torch_version import TorchVersion

from tad_mctc import tools as tools_pkg
from tad_mctc.tools import compile as compile_module
from tad_mctc.tools import (
    compile_fullgraph,
    get_compile_backend,
    has_cxx_compiler,
    is_compile_supported,
    is_compiling,
)
from tad_mctc.tools.compile import has_python_headers
from tad_mctc.tools.testing import COMPILE_UNSUPPORTED_REASON, requires_compile

from ..utils import run_compiled_or_skip


def test_compile_helpers_outside_compile() -> None:
    """Eager state, lazy cached support probe, and `requires_compile` marker."""
    assert is_compiling() is False
    supported = is_compile_supported()
    assert isinstance(supported, bool)
    assert is_compile_supported() is supported
    assert requires_compile.args == (not supported,)
    assert requires_compile.kwargs["reason"] == COMPILE_UNSUPPORTED_REASON
    assert not hasattr(tools_pkg, "reject_forward_mode")


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_is_compiling_inside_torch_compile_fullgraph() -> None:
    def f(x: torch.Tensor) -> torch.Tensor:
        return x + torch.tensor(1.0 if is_compiling() else 0.0)

    x = torch.zeros(3)
    assert torch.equal(f(x), torch.zeros(3))
    assert torch.equal(run_compiled_or_skip(f, x), torch.ones(3))


@pytest.mark.parametrize(
    "platform,found,expected",
    [
        ("linux", {"g++"}, True),
        ("linux", {"cl"}, False),
        ("win32", {"cl"}, True),
        ("win32", {"g++"}, False),
    ],
)
def test_has_cxx_compiler(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    found: set[str],
    expected: bool,
) -> None:
    monkeypatch.setattr(compile_module.sys, "platform", platform)
    monkeypatch.setattr(
        compile_module.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in found else None,
    )
    assert has_cxx_compiler() is expected


@pytest.mark.parametrize(
    "version,compiler,headers,expected",
    [
        ("2.14.0", True, True, "inductor"),
        ("2.14.0", True, False, "aot_eager"),
        ("2.14.0", False, True, "aot_eager"),
        ("2.13.0", True, True, "aot_eager"),
    ],
)
def test_get_compile_backend(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    compiler: bool,
    headers: bool,
    expected: str,
) -> None:
    """Select `inductor` only from PyTorch 2.14 on and when both C++ compiler
    and `Python.h` exist."""
    monkeypatch.setattr(compile_module, "__tversion__", TorchVersion(version))
    monkeypatch.setattr(compile_module, "has_cxx_compiler", lambda: compiler)
    monkeypatch.setattr(compile_module, "has_python_headers", lambda: headers)
    assert get_compile_backend() == expected


def test_has_python_headers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Detect `Python.h` across default, `posix_local`, macOS, and Windows."""
    assert "has_python_headers" in compile_module.__all__

    inc_dir = tmp_path / "inc"
    inc_dir.mkdir()
    monkeypatch.setattr(compile_module, "__tversion__", TorchVersion("2.14.0"))
    monkeypatch.setattr(compile_module.sys, "platform", "linux")
    monkeypatch.setattr(compile_module, "has_cxx_compiler", lambda: True)
    monkeypatch.setattr(
        compile_module.sysconfig, "get_default_scheme", lambda: "posix_prefix"
    )
    monkeypatch.setattr(
        compile_module.sysconfig,
        "get_path",
        lambda name, scheme=None: str(inc_dir) if name == "include" else None,
    )

    assert has_python_headers() is False
    assert get_compile_backend() == "aot_eager"

    (inc_dir / "Python.h").write_text("", encoding="utf-8")
    assert has_python_headers() is True
    assert get_compile_backend() == "inductor"

    # Debian/Ubuntu `posix_local` falls back to `posix_prefix`.
    local_dir = tmp_path / "local_inc"
    prefix_dir = tmp_path / "prefix_inc"
    local_dir.mkdir()
    prefix_dir.mkdir()
    (prefix_dir / "Python.h").write_text("", encoding="utf-8")
    monkeypatch.setattr(
        compile_module.sysconfig, "get_default_scheme", lambda: "posix_local"
    )

    def get_path_debian(name: str, scheme: str | None = None) -> str | None:
        if name != "include":
            return None
        return str(prefix_dir) if scheme == "posix_prefix" else str(local_dir)

    monkeypatch.setattr(compile_module.sysconfig, "get_path", get_path_debian)
    assert has_python_headers() is True

    # macOS framework `Headers` fallback via `stdlib`.
    fw_root = tmp_path / "Python.framework" / "Versions" / "3.10"
    stdlib_dir = fw_root / "lib" / "python3.10"
    headers_dir = fw_root / "Headers"
    stdlib_dir.mkdir(parents=True)
    headers_dir.mkdir(parents=True)
    monkeypatch.setattr(compile_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        compile_module.sysconfig, "get_default_scheme", lambda: "posix_prefix"
    )

    def get_path_darwin(name: str, scheme: str | None = None) -> str | None:
        del scheme
        if name == "stdlib":
            return str(stdlib_dir)
        return str(local_dir) if name == "include" else None

    monkeypatch.setattr(compile_module.sysconfig, "get_path", get_path_darwin)
    assert has_python_headers() is False
    (headers_dir / "Python.h").write_text("", encoding="utf-8")
    assert has_python_headers() is True

    # Windows `include` / `platinclude`.
    win_plat = tmp_path / "win_plat"
    win_plat.mkdir()
    monkeypatch.setattr(compile_module.sys, "platform", "win32")
    monkeypatch.setattr(
        compile_module.sysconfig, "get_default_scheme", lambda: "nt"
    )

    def get_path_win(name: str, scheme: str | None = None) -> str | None:
        del scheme
        if name == "platinclude":
            return str(win_plat)
        return str(local_dir) if name == "include" else None

    monkeypatch.setattr(compile_module.sysconfig, "get_path", get_path_win)
    assert has_python_headers() is False
    (win_plat / "Python.h").write_text("", encoding="utf-8")
    assert has_python_headers() is True

    # A macOS build without any known path.
    monkeypatch.setattr(compile_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        compile_module.sysconfig, "get_path", lambda name, scheme=None: None
    )
    assert has_python_headers() is False


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compile_fullgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit backend, default backend dispatch, and graph-break rejection."""

    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2.0

    x = torch.linspace(0.0, 1.0, 5)
    assert torch.equal(compile_fullgraph(f, backend="aot_eager")(x), f(x))

    monkeypatch.setattr(
        compile_module, "get_compile_backend", lambda: "aot_eager"
    )
    assert torch.equal(compile_fullgraph(f)(x), f(x))

    def broken(t: torch.Tensor) -> torch.Tensor:
        torch._dynamo.graph_break()
        return t + 1.0

    with pytest.raises(Exception):
        compile_fullgraph(broken, backend="aot_eager")(torch.zeros(3))

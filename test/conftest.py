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
Setup for pytest.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
import torch

from tad_mctc.tools.testing import (  # noqa: F401
    add_common_options,
    configure_common_pytest,
    fixture_reset_dynamo,
    requires_compile,
    seed_rng,
    skip_missing_cuda,
)

__all__ = ["DEVICE", "FAST_MODE"]

seed_rng(0)

FAST_MODE: bool = True
"""Flag for fast gradient tests."""

DEVICE: torch.device | None = None
"""Name of Device."""


def pytest_addoption(parser: pytest.Parser) -> None:
    """Set up additional command line options."""
    add_common_options(parser)


def pytest_configure(config: pytest.Config) -> None:
    """Pytest configuration hook."""
    global DEVICE, FAST_MODE
    DEVICE, FAST_MODE = configure_common_pytest(config, fast_mode=FAST_MODE)

    # register additional markers
    config.addinivalue_line(
        "markers",
        "triton: mark test that require a CUDA device and the optional "
        "`triton` dependency.",
    )
    config.addinivalue_line(
        "markers",
        "native: mark test that opt in to the optional, JIT-compiled "
        "native CPU neighbour-list extension (a C++ compiler and "
        "OpenMP).",
    )
    config.addinivalue_line(
        "markers",
        "compile: mark test that calls `torch.compile` (added to every test "
        "with `requires_compile`); skip them with `-m 'not compile'`.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test with ``requires_compile`` as ``compile``. Runs first,
    so that the selection with ``-m`` sees the marker."""
    for item in items:
        if requires_compile.mark in item.iter_markers("skipif"):
            item.add_marker(pytest.mark.compile)


def pytest_runtest_setup(item: pytest.Function) -> None:
    """Custom markers for tests requiring CUDA and/or Triton."""
    skip_missing_cuda(item)

    for _ in item.iter_markers(name="triton"):
        if not torch.cuda.is_available():
            pytest.skip(
                "Torch not compiled with CUDA or no CUDA device available."
            )
        try:
            import triton  # noqa: F401
        except ImportError:
            pytest.skip(
                "Optional `triton` dependency not installed "
                "(`pip install tad_mctc[triton]`)."
            )


@pytest.fixture(name="restore_torch_state")
def fixture_restore_torch_state() -> Generator[None, None, None]:
    """Restore thread count and deterministic-algorithm flag after a test."""
    threads = torch.get_num_threads()
    det = torch.are_deterministic_algorithms_enabled()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(det)


@pytest.fixture(autouse=True)
def opt_in_to_native(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Tests marked ``native`` opt in to the native CPU neighbour-list
    extension (``TAD_MCTC_NATIVE``) and are skipped if it does not compile.
    All other tests run as by default, without it.
    """
    if request.node.get_closest_marker("native") is None:
        return

    from tad_mctc.neighbor._backends import native as _native

    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    if not _native.is_available():
        pytest.skip(
            "Native CPU neighbour-list extension did not compile "
            "(no C++ compiler, no OpenMP, or TAD_MCTC_DISABLE_NATIVE "
            "is set)."
        )

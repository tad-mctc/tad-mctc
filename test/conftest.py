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

import numpy as np
import pytest
import torch

from tad_mctc.tools.testing import fixture_reset_dynamo  # noqa: F401

__all__ = ["DEVICE", "FAST_MODE"]

# avoid randomness and non-deterministic algorithms
np.random.seed(0)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)

torch.set_printoptions(precision=10)

FAST_MODE: bool = True
"""Flag for fast gradient tests."""

DEVICE: torch.device | None = None
"""Name of Device."""


def pytest_addoption(parser: pytest.Parser) -> None:
    """Set up additional command line options."""

    parser.addoption(
        "--cuda",
        action="store_true",
        help="Use GPU as default device.",
    )

    parser.addoption(
        "--detect-anomaly",
        "--da",
        action="store_true",
        help="Enable PyTorch's debug mode for gradient tests.",
    )

    parser.addoption(
        "--fast",
        action="store_true",
        help="Use `fast_mode` for gradient checks (default = True).",
    )

    parser.addoption(
        "--slow",
        action="store_true",
        help="Do *not* use `fast_mode` for gradient checks (default = False).",
    )

    parser.addoption(
        "--tpo-linewidth",
        action="store",
        default=400,
        type=int,
        help=(
            "The number of characters per line for the purpose of inserting "
            "line breaks (default = 80). Thresholded matrices will ignore "
            "this parameter."
        ),
    )

    parser.addoption(
        "--tpo-precision",
        action="store",
        default=6,
        type=int,
        help=(
            "Number of digits of precision for floating point output "
            "(default = 4)."
        ),
    )

    parser.addoption(
        "--tpo-threshold",
        action="store",
        default=1000,
        type=int,
        help=(
            "Total number of array elements which trigger summarization "
            "rather than full `repr` (default = 1000)."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Pytest configuration hook."""
    global DEVICE, FAST_MODE

    if config.getoption("--detect-anomaly"):
        torch.autograd.anomaly_mode.set_detect_anomaly(True)

    if config.getoption("--fast"):
        FAST_MODE = True
    if config.getoption("--slow"):
        FAST_MODE = False

    if config.getoption("--cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("No cuda devices available.")

        if FAST_MODE is True:
            FAST_MODE = False

            from warnings import warn

            warn(
                "Fast mode for gradient checks not compatible with GPU "
                "execution. Switching to slow mode. Use the '--slow' flag "
                "for GPU tests ('--cuda') to avoid this warning.\n"
                "(Issue: https://github.com/pytorch/pytorch/issues/114536)"
            )

        DEVICE = torch.device("cuda:0")
        torch.use_deterministic_algorithms(False)

        torch.set_default_device(DEVICE)
    else:
        torch.use_deterministic_algorithms(True)
        DEVICE = None

    if config.getoption("--tpo-linewidth"):
        torch.set_printoptions(linewidth=config.getoption("--tpo-linewidth"))

    if config.getoption("--tpo-precision"):
        torch.set_printoptions(precision=config.getoption("--tpo-precision"))

    if config.getoption("--tpo-threshold"):
        torch.set_printoptions(threshold=config.getoption("--tpo-threshold"))

    # register additional markers
    config.addinivalue_line("markers", "cuda: mark test that require CUDA.")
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


def pytest_runtest_setup(item: pytest.Function) -> None:
    """Custom markers for tests requiring CUDA and/or Triton."""

    for _ in item.iter_markers(name="cuda"):
        if not torch.cuda.is_available():
            pytest.skip(
                "Torch not compiled with CUDA or no CUDA device available."
            )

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

    from tad_mctc.neighbor import _native

    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    if not _native.is_available():
        pytest.skip(
            "Native CPU neighbour-list extension did not compile "
            "(no C++ compiler, no OpenMP, or TAD_MCTC_DISABLE_NATIVE "
            "is set)."
        )

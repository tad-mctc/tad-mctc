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
Tools: Testing
--------------

`pytest` helpers shared by the test suites of the "tad-*" packages.

This module imports `pytest`, which is an optional dependency, so
:mod:`tad_mctc.tools` does not import it; import it explicitly. Register the
fixtures by importing them into a test suite's root ``conftest.py``::

    from tad_mctc.tools.testing import fixture_reset_dynamo  # noqa: F401
"""

from __future__ import annotations

from collections.abc import Generator
from warnings import warn

import numpy as np
import pytest
import torch

from .compile import is_compile_supported

__all__ = [
    "COMPILE_UNSUPPORTED_REASON",
    "add_common_options",
    "configure_common_pytest",
    "fixture_reset_dynamo",
    "requires_compile",
    "seed_rng",
    "skip_missing_cuda",
]


COMPILE_UNSUPPORTED_REASON = (
    "torch.compile/Dynamo is not supported on this Python/PyTorch combination"
)
"""Skip reason of :data:`requires_compile`."""

requires_compile = pytest.mark.skipif(
    not is_compile_supported(), reason=COMPILE_UNSUPPORTED_REASON
)
"""Skip marker for tests that call ``torch.compile``."""


@pytest.fixture(name="reset_dynamo")
def fixture_reset_dynamo() -> Generator[None, None, None]:
    """
    Reset ``torch.compile`` state before and after a test.

    Yields
    ------
    None
        Nothing.
    """
    torch._dynamo.reset()  # pylint: disable=protected-access
    yield
    torch._dynamo.reset()  # pylint: disable=protected-access


def seed_rng(seed: int = 0) -> None:
    """
    Seed NumPy and PyTorch RNGs and enable deterministic CPU algorithms.

    Parameters
    ----------
    seed : int, optional
        Seed of both generators. Defaults to ``0``.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_printoptions(precision=10)


def add_common_options(parser: pytest.Parser) -> None:
    """
    Register the shared ``tad-*`` pytest command line options.

    Parameters
    ----------
    parser : pytest.Parser
        Parser the options are added to.
    """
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
            "line breaks (default = 400). Thresholded matrices will ignore "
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
            "(default = 6)."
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


def configure_common_pytest(
    config: pytest.Config, *, fast_mode: bool = True
) -> tuple[torch.device | None, bool]:
    """
    Apply the shared ``tad-*`` pytest options and register the ``cuda`` marker.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration.
    fast_mode : bool, optional
        Initial gradient-check ``fast_mode`` flag before CLI overrides.
        Defaults to ``True``.

    Returns
    -------
    tuple[torch.device | None, bool]
        Resolved ``(device, fast_mode)`` pair for the test suite's ``DEVICE``
        and ``FAST_MODE`` globals.

    Raises
    ------
    RuntimeError
        ``--cuda`` is given, but no CUDA device is available.
    """
    if config.getoption("--detect-anomaly"):
        torch.autograd.anomaly_mode.set_detect_anomaly(True)

    if config.getoption("--fast"):
        fast_mode = True
    if config.getoption("--slow"):
        fast_mode = False

    device: torch.device | None
    if config.getoption("--cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("No cuda devices available.")

        if fast_mode is True:
            fast_mode = False
            warn(
                "Fast mode for gradient checks not compatible with GPU "
                "execution. Switching to slow mode. Use the '--slow' flag "
                "for GPU tests ('--cuda') to avoid this warning.\n"
                "(Issue: https://github.com/pytorch/pytorch/issues/114536)"
            )

        device = torch.device("cuda:0")
        torch.use_deterministic_algorithms(False)
        torch.set_default_device(device)
    else:
        torch.use_deterministic_algorithms(True)
        device = None

    if config.getoption("--tpo-linewidth"):
        torch.set_printoptions(linewidth=config.getoption("--tpo-linewidth"))

    if config.getoption("--tpo-precision"):
        torch.set_printoptions(precision=config.getoption("--tpo-precision"))

    if config.getoption("--tpo-threshold"):
        torch.set_printoptions(threshold=config.getoption("--tpo-threshold"))

    config.addinivalue_line("markers", "cuda: mark test that require CUDA.")
    return device, fast_mode


def skip_missing_cuda(item: pytest.Function) -> None:
    """
    Skip tests marked ``cuda`` when no CUDA device is available.

    Parameters
    ----------
    item : pytest.Function
        Test that is about to run.
    """
    for _ in item.iter_markers(name="cuda"):
        if not torch.cuda.is_available():
            pytest.skip(
                "Torch not compiled with CUDA or no CUDA device available."
            )

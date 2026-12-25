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
Test the `pytest` helpers in ``tad_mctc.tools.testing``, and that they keep
`pytest` an optional dependency.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from tad_mctc.tools import testing


def test_package_does_not_import_pytest_or_dynamo() -> None:
    # Check in a fresh interpreter that neither `pytest` nor `torch._dynamo`
    # is eagerly imported by `tad_mctc`, `tools`, or `autograd`.
    code = (
        "import sys\n"
        "import tad_mctc, tad_mctc.tools, tad_mctc.tools.compile, tad_mctc.autograd\n"
        "assert 'pytest' not in sys.modules\n"
        "assert 'tad_mctc.tools.testing' not in sys.modules\n"
        "assert 'torch._dynamo' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_public_testing_and_cli_exports() -> None:
    """Public testing and CLI helpers are exported from their packages."""
    from tad_mctc import cli

    for name in (
        "COMPILE_UNSUPPORTED_REASON",
        "add_common_options",
        "configure_common_pytest",
        "fixture_reset_dynamo",
        "requires_compile",
        "seed_rng",
        "skip_missing_cuda",
    ):
        assert hasattr(testing, name)

    for name in (
        "DTYPES",
        "Timings",
        "describe_atom",
        "positive_int",
        "print_native_build",
        "print_system_info",
        "print_timings",
        "torch_threads",
    ):
        assert hasattr(cli, name)


class _Config:
    """The part of ``pytest.Config`` that the shared options need."""

    def __init__(self, *args: str) -> None:
        parser = pytest.Parser(_ispytest=True)
        testing.add_common_options(parser)
        self.options = parser.parse_known_args(list(args))
        self.markers: list[str] = []

    def getoption(self, name: str) -> Any:
        """Value of the option `name`, given as on the command line."""
        return getattr(self.options, name.removeprefix("--").replace("-", "_"))

    def addinivalue_line(self, name: str, line: str) -> None:
        """Record a registered marker."""
        assert name == "markers"
        self.markers.append(line)


@pytest.fixture(name="torch_state")
def fixture_torch_state() -> Generator[None, None, None]:
    """Restore the global PyTorch settings that the shared options change."""
    deterministic = torch.are_deterministic_algorithms_enabled()
    anomaly = torch.is_anomaly_enabled()
    options = dict(vars(torch._tensor_str.PRINT_OPTS))
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.autograd.anomaly_mode.set_detect_anomaly(anomaly)
    options.pop("edgeitems")
    torch.set_printoptions(**options)


def _configure(config: _Config, **kwargs: bool) -> tuple[Any, bool]:
    return testing.configure_common_pytest(
        cast(pytest.Config, config), **kwargs
    )


@pytest.mark.usefixtures("torch_state")
def test_configure_common_pytest_on_cpu() -> None:
    """The shared options select ``fast_mode``, anomaly detection and the
    print options, and register the ``cuda`` marker."""
    config = _Config()
    assert _configure(config) == (None, True)
    assert torch.are_deterministic_algorithms_enabled()
    assert len(config.markers) == 1 and config.markers[0].startswith("cuda:")

    assert _configure(_Config("--slow")) == (None, False)
    assert _configure(_Config("--fast"), fast_mode=False) == (None, True)

    _configure(_Config("--detect-anomaly", "--tpo-precision", "3"))
    assert torch.is_anomaly_enabled()
    assert torch._tensor_str.PRINT_OPTS.precision == 3

    # Zero keeps the current print options.
    zero = [
        f"--tpo-{name}=0" for name in ("linewidth", "precision", "threshold")
    ]
    _configure(_Config(*zero))
    assert torch._tensor_str.PRINT_OPTS.precision == 3


@pytest.mark.usefixtures("torch_state")
def test_configure_common_pytest_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--cuda`` needs a device, selects it, and turns ``fast_mode`` off."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No cuda devices"):
        _configure(_Config("--cuda"))

    selected: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "set_default_device", selected.append)
    with pytest.warns(UserWarning, match="Switching to slow mode"):
        device, fast_mode = _configure(_Config("--cuda"))
    assert device == torch.device("cuda:0") and not fast_mode
    assert selected == [device]
    assert not torch.are_deterministic_algorithms_enabled()

    assert _configure(_Config("--cuda", "--slow")) == (device, False)


def test_skip_missing_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only tests marked ``cuda`` are skipped, and only without a device."""
    marked = cast(
        pytest.Function, SimpleNamespace(iter_markers=lambda name: [name])
    )
    unmarked = cast(
        pytest.Function, SimpleNamespace(iter_markers=lambda name: [])
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    testing.skip_missing_cuda(unmarked)
    with pytest.raises(pytest.skip.Exception, match="no CUDA device"):
        testing.skip_missing_cuda(marked)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    testing.skip_missing_cuda(marked)

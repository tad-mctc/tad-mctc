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
Test that the `pytest` helpers in ``tad_mctc.tools.testing`` keep `pytest`
an optional dependency.
"""

from __future__ import annotations

import subprocess
import sys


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
    from tad_mctc.tools import testing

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

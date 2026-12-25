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
Test the QM9-style XYZ file reader.
"""

import io
from pathlib import Path

import pytest
import torch

from tad_mctc.exceptions import EmptyFileError, FormatErrorXYZ
from tad_mctc.io import read
from tad_mctc.typing import DD
from tad_mctc.units import length

from ..conftest import DEVICE


def test_read_fail() -> None:
    with pytest.raises(FileNotFoundError):
        read.read_xyz_qm9("not found")


def test_read_fail_empty_and_malformed() -> None:
    """Empty QM9 files raise ``EmptyFileError``; malformed ones raise ``FormatErrorXYZ``."""
    with pytest.raises(EmptyFileError):
        read.xyz.read_xyz_qm9_fileobj(io.StringIO(""))

    for bad in (
        "notanint\n\n",
        "0\n\n",
        "1\n",
        "2\n\nH 0.0 0.0 0.0\n",
        "1\n\nH 0.0\n",
        "1\n\nH 0.0 bad 0.0\n",
    ):
        with pytest.raises(FormatErrorXYZ):
            read.xyz.read_xyz_qm9_fileobj(io.StringIO(bad))


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_read(dtype: torch.dtype) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [
            [+0.00000000000000, +0.00000000000000, -0.74288549752983],
            [-1.43472674945442, +0.00000000000000, +0.37144274876492],
            [+1.43472674945442, +0.00000000000000, +0.37144274876492],
        ],
        **dd
    )

    # Create a temporary directory to save the file
    filepath = Path(__file__).parent / "files" / "qm9.xyz"
    with open(filepath, encoding="utf-8") as fp:
        structure = read.xyz.read_xyz_qm9_fileobj(fp, **dd)
        read_numbers, read_positions = structure.numbers, structure.positions

    # Check if the read data matches the written data
    assert read_numbers.dtype == numbers.dtype
    assert read_numbers.shape == numbers.shape
    assert (numbers == read_numbers).all()
    torch.testing.assert_close(read_positions, positions, atol=1e-12, rtol=1e-6)


def test_read_fortran_exponent() -> None:
    """QM9 coordinates may use Fortran-style ``*^`` exponents (e.g.
    ``1.234*^-05``) instead of ``e``; this is the entire reason
    ``read_xyz_qm9`` exists separately from the plain XYZ reader (its
    ``*^`` -> ``e`` substitution), yet no existing fixture exercised it."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [
            [0.0, 0.0, -0.3931181],
            [-0.7592247, 0.0, 1.965590e-01],
            [0.7592247, 0.0, 0.1965590],
        ],
        device=DEVICE,
        dtype=torch.double,
    )

    text = (
        "3\n"
        "gdb 3\t1.0\t2.0\n"
        "O     0.00000000*^00    0.0000000   -0.3931181   -0.589706\n"
        "H    -0.7592247    0.0000000    1.965590*^-01   0.294853\n"
        "H     0.7592247    0.0000000    0.1965590   0.294853\n"
    )

    structure = read.xyz.read_xyz_qm9_fileobj(
        io.StringIO(text), device=DEVICE, dtype=torch.double
    )
    read_numbers, read_positions = structure.numbers, structure.positions

    assert (numbers == read_numbers).all()
    ref = positions * length.AA2AU
    torch.testing.assert_close(read_positions, ref, atol=1e-12, rtol=1e-6)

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
I/O Write: XYZ
==============

Writer for standard XYZ files.
See https://en.wikipedia.org/wiki/XYZ_file_format.
"""

from __future__ import annotations

from typing import IO, Any

from ...data import pse
from ...typing import Tensor
from ...units import length
from ..checks import content_checks
from ..structure import structure_check
from .topath import DEFAULT_COORD_FMT, create_path_writer

__all__ = ["write_xyz"]


def write_xyz_fileobj(
    fileobj: IO[Any],
    numbers: Tensor,
    positions: Tensor,
    *,
    fmt: str = DEFAULT_COORD_FMT,
    comment: str = "",
) -> None:
    """
    Write atomic coordinates in XYZ format to a file object. The input
    positions are expected to be in atomic units (bohrs).

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to which the XYZ data will be written.
    numbers : Tensor
        A 1D/2D tensor containing atomic numbers.
    positions : Tensor
        A 2D/3D tensor of shape ``(..., nat, 3)`` containing atomic positions
        in atomic units (bohrs).
    fmt : str, optional
        Format string for the position coordinates. Defaults to
        :data:`~tad_mctc.io.write.topath.DEFAULT_COORD_FMT`.
    comment : str, optional
        A comment string for the XYZ file header.

    Raises
    ------
    ValueError
        If the comment contains line breaks or tensor shapes are invalid.
    """
    pos_aa = positions * length.AU2AA
    clean_comment = comment.rstrip()

    if "\n" in clean_comment:
        raise ValueError("Comment line should not have line breaks.")

    def _write(num: Tensor, pos: Tensor) -> None:
        structure_check(num, pos, allow_batched=False)
        content_checks(num, allow_batched=False)

        fileobj.write(f"{len(num)}\n{clean_comment}\n")
        for n, p in zip(num, pos):
            sym = pse.Z2S[int(n.item())].title()
            fileobj.write(f"{sym:<2} {fmt % p[0]} {fmt % p[1]} {fmt % p[2]}\n")

    # single frame
    if len(numbers.shape) == 1 and len(pos_aa.shape) == 2:
        _write(numbers, pos_aa)
        return

    # check shapes
    if len(numbers.shape) != 1 and len(pos_aa.shape) == 2:
        raise ValueError(
            "Invalid shapes: Atomic positions is 2D (not batched), but atomic "
            "numbers are not 1D (batched?)."
        )
    if len(numbers.shape) == 1 and len(pos_aa.shape) != 2:
        raise ValueError(
            "Invalid shapes: Atomic numbers are 1D (not batched), but atomic "
            "positions are not 2D (batched?)."
        )

    # actual batched write
    if len(numbers.shape) == 2 and len(pos_aa.shape) == 3:
        # pylint: disable=import-outside-toplevel
        from ...batch import real_atoms

        for num, pos in zip(numbers, pos_aa):
            real = real_atoms(num)
            _write(num[real], pos[real])

        return

    raise ValueError(
        f"Invalid shapes of atomic numbers ({numbers.shape}) and positions "
        f"({pos_aa.shape})."
    )


write_xyz = create_path_writer(write_xyz_fileobj)

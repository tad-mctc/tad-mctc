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
I/O Write: Turbomole
====================

Writer for Turbomole coordinate (``coord``) files.
"""

from __future__ import annotations

from typing import IO, Any

from ...data import pse
from ..checks import content_checks
from ..structure import Structure, structure_check
from .topath import DEFAULT_COORD_FMT, create_path_writer, require_molecular

__all__ = ["write_turbomole"]


def write_turbomole_fileobj(
    fileobj: IO[Any],
    structure: Structure,
    *,
    fmt: str = DEFAULT_COORD_FMT,
) -> None:
    """
    Write an unbatched molecular :class:`~tad_mctc.io.structure.Structure` in
    Turbomole format to a file object. Positions are expected in atomic units
    (bohrs).

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to which the Turbomole data will be written.
    structure : Structure
        Unbatched molecular structure (positions in bohrs).
    fmt : str, optional
        Format string for the position coordinates. Defaults to
        :data:`~tad_mctc.io.write.topath.DEFAULT_COORD_FMT`.

    Raises
    ------
    NotImplementedError
        If ``structure`` carries a periodic ``lattice``.
    RuntimeError
        If ``structure`` is batched.
    StructureError
        If atomic numbers are out of range or contain padding.
    """
    require_molecular(structure)

    numbers, positions = structure.numbers, structure.positions
    structure_check(numbers, positions, allow_batched=False)
    content_checks(numbers, allow_batched=False)

    fileobj.write("$coord\n")

    for num, pos in zip(numbers.tolist(), positions.tolist()):
        symbol = pse.Z2S[num]

        # Convert 'X' to 'Q' for Turbomole ghost atoms
        symbol = symbol if symbol != "X" else "Q"

        fileobj.write(
            f"{fmt % pos[0]}  {fmt % pos[1]}  {fmt % pos[2]}      {symbol.lower()} \n"
        )

    fileobj.write("$end\n")


write_turbomole = create_path_writer(write_turbomole_fileobj)

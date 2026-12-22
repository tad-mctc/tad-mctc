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

from ...batch import real_atoms
from ...data import pse
from ...exceptions import StructureError
from ...typing import Tensor
from ...units import length
from ..checks import content_checks
from ..structure import Structure
from .topath import DEFAULT_COORD_FMT, create_path_writer, require_molecular

__all__ = ["write_xyz"]


def write_xyz_fileobj(
    fileobj: IO[Any],
    structure: Structure,
    *,
    fmt: str = DEFAULT_COORD_FMT,
    comment: str = "",
) -> None:
    """
    Write a molecular :class:`~tad_mctc.io.structure.Structure` in XYZ format
    to a file object. Positions are expected in atomic units (bohrs) and are
    written in Angstrom.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to which the XYZ data will be written.
    structure : Structure
        Single or batched molecular structure (positions in bohrs).
    fmt : str, optional
        Format string for the position coordinates. Defaults to
        :data:`~tad_mctc.io.write.topath.DEFAULT_COORD_FMT`.
    comment : str, optional
        A comment string for the XYZ file header.

    Raises
    ------
    NotImplementedError
        If ``structure`` carries a periodic ``lattice``.
    ValueError
        If the comment contains line breaks.
    StructureError
        If atomic numbers are out of range, contain unbatched padding, or a
        frame has no real atoms.
    """
    require_molecular(structure)

    clean_comment = comment.rstrip()
    if "\n" in clean_comment:
        raise ValueError("Comment line should not have line breaks.")

    numbers = structure.numbers
    pos_aa = structure.positions * length.AU2AA

    # Collect and validate every frame before writing byte 0 so a malformed
    # frame never leaves a half-written file on disk.
    frames: list[tuple[Tensor, Tensor]]

    # single frame
    if numbers.ndim == 1:
        if numbers.numel() == 0:
            raise StructureError("Cannot write an empty structure to XYZ.")
        content_checks(numbers, allow_batched=False)
        frames = [(numbers, pos_aa)]
    else:
        # batch: one frame per system, without its padding atoms
        frames = []
        for num, pos in zip(numbers, pos_aa):
            real = real_atoms(num)
            frame_num = num[real]
            if frame_num.numel() == 0:
                raise StructureError(
                    "Cannot write an all-padded frame with no real atoms to "
                    "XYZ."
                )
            content_checks(frame_num, allow_batched=False)
            frames.append((frame_num, pos[real]))

    for num, pos in frames:
        fileobj.write(f"{len(num)}\n{clean_comment}\n")
        for n, p in zip(num.tolist(), pos.tolist()):
            sym = pse.Z2S[n].title()
            fileobj.write(f"{sym:<2} {fmt % p[0]} {fmt % p[1]} {fmt % p[2]}\n")


write_xyz = create_path_writer(write_xyz_fileobj)

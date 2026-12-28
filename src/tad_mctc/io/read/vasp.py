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
I/O Read: VASP
==============

Reader for VASP ``POSCAR``/``CONTCAR`` geometry files.
See https://www.vasp.at/wiki/index.php/POSCAR. Mirrors mctc-lib's
``mctc_io_read_vasp`` (``src/mctc/io/read/vasp.f90``).

A POSCAR always carries a unit cell, so the returned structure is always
periodic along all three axes, as in mctc-lib's ``new_structure``.

Two parts of the format go beyond mctc-lib, which knows a single scaling factor
and plain element symbols: a negative factor is the volume of the cell, three
factors scale the x, y and z components, and VASP writes the name or hash of the
pseudopotential after the element (``K_sv``, ``C/1f3a22``).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import IO, Any

import torch

from ...exceptions import EmptyFileError, FormatErrorVASP
from ...units import length
from ..structure import Structure
from ._finalize import finalize_structure, resolve_dd
from ._parse import next_line, parse_symbol
from .frompath import create_path_reader

__all__ = ["read_poscar"]


def _next_line(lines: Iterator[str], fileobj: IO[Any], context: str) -> str:
    """Pop the next raw line, translating exhaustion into `FormatErrorVASP`."""
    return next_line(lines, fileobj, context, FormatErrorVASP)


def _parse_floats(
    line: str, n: int, fileobj: IO[Any], context: str
) -> list[float]:
    """Parse the first `n` whitespace-separated tokens of `line` as floats."""
    parts = line.split()
    try:
        if len(parts) < n:
            raise ValueError("not enough values")
        return [float(x) for x in parts[:n]]
    except ValueError as e:
        raise FormatErrorVASP(
            f"Cannot read {context} from '{fileobj}': expected {n} real "
            f"value(s) in line {line!r}."
        ) from e


def _parse_scaling_factors(line: str, fileobj: IO[Any]) -> list[float]:
    """
    Parse the scaling line: one factor (negative for a cell volume), or three
    positive ones for the x, y and z components. A comment may follow.
    """
    factors: list[float] = []
    for token in line.split():
        try:
            factors.append(float(token))
        except ValueError:
            break

    if len(factors) == 1 or (len(factors) == 3 and min(factors) > 0.0):
        return factors

    raise FormatErrorVASP(
        f"Cannot read scaling factor from '{fileobj}': expected one real value "
        f"or three positive ones in line {line!r}."
    )


def read_poscar_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Reads a VASP POSCAR/CONTCAR file into a periodic structure. Both VASP5+
    (element symbols on their own line) and pre-VASP5 (element symbols on
    the comment line) formats are supported, as are ``Selective dynamics``,
    ``Direct``/fractional coordinates and all kinds of scaling factors.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to `None`.
    dtype_int : torch.dtype, optional
        Integer data type of the tensor. Defaults to `torch.long`.
    **kwargs : Any
        Further reader options, forwarded to the validation of the parsed
        structure (see :func:`~tad_mctc.io.checks.deflatable_check`).

    Returns
    -------
    Structure
        Atomic numbers, positions, lattice vectors (as rows) and an
        all-``True`` periodicity mask. Positions and lattice are in bohr.

    Raises
    ------
    EmptyFileError
        The file contains no lines at all.
    FormatErrorVASP
        The file does not conform with the expected POSCAR format.
    """
    dd, ddi = resolve_dd(device, dtype, dtype_int)

    raw_lines = fileobj.readlines()
    if not raw_lines:
        raise EmptyFileError(f"File '{fileobj}' is empty.")

    lines = iter(raw_lines)

    comment = _next_line(lines, fileobj, "comment line").strip()
    scale_line = _next_line(lines, fileobj, "scaling factor")
    scale = torch.tensor(_parse_scaling_factors(scale_line, fileobj), **dd)

    lattice_rows = [
        _parse_floats(
            _next_line(lines, fileobj, "lattice vectors"),
            3,
            fileobj,
            "lattice vectors",
        )
        for _ in range(3)
    ]
    lattice = torch.tensor(lattice_rows, **dd)

    # A negative factor is the volume that the cell should have.
    if scale[0] < 0.0:
        volume = torch.linalg.det(lattice).abs()
        if volume == 0.0:
            raise FormatErrorVASP(
                f"The lattice vectors in '{fileobj}' are linearly dependent, "
                "so they cannot be scaled to a volume."
            )
        scale = (-scale / volume) ** (1.0 / 3.0)

    # One factor for all components, or one for each column (x, y, z).
    lattice = lattice * scale * length.AA2AU

    line = _next_line(lines, fileobj, "element symbols or atom counts")
    tokens = line.split()
    is_counts_line = bool(tokens) and all(t.isdigit() for t in tokens)

    if is_counts_line:
        # pre-VASP5: element symbols were given on the comment line
        symbols = comment.split()
        counts_tokens = tokens
    else:
        symbols = tokens
        counts_line = _next_line(lines, fileobj, "atom counts")
        counts_tokens = counts_line.split()

    if not symbols or len(counts_tokens) != len(symbols):
        raise FormatErrorVASP(
            f"Number of element symbols ({len(symbols)}) does not match "
            f"the number of atom counts ({len(counts_tokens)}) in "
            f"'{fileobj}'."
        )

    try:
        counts = [int(c) for c in counts_tokens]
    except ValueError as e:
        raise FormatErrorVASP(
            f"Cannot read atom counts from '{fileobj}': {counts_tokens}."
        ) from e

    # Without the suffix, whose letters would be read as part of the symbol
    # (`C/1f3a22` as Cf, `O_s` as Os).
    numbers_per_symbol = [
        parse_symbol(s.split("/")[0].split("_")[0], fileobj, FormatErrorVASP)
        for s in symbols
    ]

    line = _next_line(lines, fileobj, "selective dynamics or coordinate type")
    if line.strip()[:1] in ("s", "S"):
        line = _next_line(lines, fileobj, "coordinate type")
    cartesian = line.strip()[:1] in ("c", "C", "k", "K")

    natoms = sum(counts)
    coords_rows = [
        _parse_floats(
            _next_line(lines, fileobj, "atomic coordinates"),
            3,
            fileobj,
            "atomic coordinates",
        )
        for _ in range(natoms)
    ]
    coords = torch.tensor(coords_rows, **dd)

    if cartesian:
        positions = coords * scale * length.AA2AU
    else:
        positions = coords @ lattice

    numbers = torch.tensor(
        list(
            itertools.chain.from_iterable(
                itertools.repeat(z, c)
                for z, c in zip(numbers_per_symbol, counts)
            )
        ),
        **ddi,
    )

    return finalize_structure(
        numbers, positions, fileobj, kwargs, lattice=lattice
    )


read_poscar = create_path_reader(read_poscar_fileobj)

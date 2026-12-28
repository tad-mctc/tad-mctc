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
I/O Read: Turbomole
===================

Reader for Turbomole coordinate (*coord*), energy, and gradient files.

Periodicity (``$periodic``/``$lattice``/``$cell``) mirrors mctc-lib's
``mctc_io_read_turbomole`` (``src/mctc/io/read/turbomole.f90``): a system
can be periodic along 0 to 3 axes (molecule, wire, slab, or bulk), with the
lattice given either as explicit vectors (``$lattice``) or as length/angle
cell parameters (``$cell``, converted to vectors the same way mctc-lib's
``cell_to_dlat`` does). Unlike a VASP POSCAR, most coord files are plain
molecules, so the returned structure carries a lattice and periodicity
mask only when the file declares one or more periodic axes.

For a wire or slab, each non-periodic axis gets a 1 bohr placeholder
lattice vector, so the cell always has a non-zero volume. For ``$cell``
this is what mctc-lib does too; for ``$lattice`` mctc-lib leaves those
rows zero.

As in mctc-lib, the charge and number of unpaired electrons come from an
``$eht charge=<int> unpaired=<int>`` line, if there is one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import IO, Any

import torch

from ...exceptions import EmptyFileError, FormatErrorTM
from ...typing import DD, Tensor
from ...units import length
from ..structure import Structure
from ._cell import cell_to_lattice, periodic_mask
from ._finalize import finalize_structure, resolve_dd
from ._parse import parse_symbol
from .frompath import create_path_reader

__all__ = ["read_coord", "read_turbomole", "read_turbomole_energy"]

# number of real values needed for $cell / $lattice at each periodicity
_CELLPAR_COUNT = {1: 1, 2: 3, 3: 6}


@dataclass
class _DataGroups:
    """Raw content of the data groups of a coord file."""

    symbols: list[str] = field(default_factory=list)
    coords: list[list[float]] = field(default_factory=list)
    cartesian: bool = True
    coord_in_bohr: bool = True

    periodic_dims: int = 0
    """Number of periodic axes; zero without a ``$periodic`` group."""

    lattice_in_bohr: bool = True
    """Unit of the ``$lattice`` or ``$cell`` group."""

    lattice_lines: list[list[str]] | None = None
    """Tokens per line of the ``$lattice`` group, if there is one."""

    cell_tokens: list[str] | None = None
    """Tokens of the ``$cell`` group, if there is one."""

    charge: int | None = None
    """Total charge, if there is an ``$eht`` group with one."""

    unpaired: int | None = None
    """Unpaired electrons, if there is an ``$eht`` group with them."""


def _read_data_groups(fileobj: IO[Any]) -> _DataGroups:
    """Collect the known data groups of a coord file, skipping all others."""
    groups = _DataGroups()
    seen: set[str] = set()
    lines: list[str] = fileobj.readlines()

    i = 0
    while i < len(lines):
        if not lines[i].startswith("$"):
            i += 1
            continue

        tag, *options = lines[i].split()
        if tag == "$end":
            break

        # The lines of a group reach up to the next tag.
        start = i = i + 1
        while i < len(lines) and not lines[i].startswith("$"):
            i += 1
        body = lines[start:i]

        # unknown tag (e.g. $redundant, $user-defined, ...): skip its group
        if tag not in ("$coord", "$eht", "$periodic", "$lattice", "$cell"):
            continue
        if tag in seen:
            raise FormatErrorTM(f"Duplicated {tag} data group in '{fileobj}'.")
        seen.add(tag)

        if tag == "$coord":
            groups.cartesian = "frac" not in options
            groups.coord_in_bohr = "angs" not in options
            groups.symbols, groups.coords = _parse_coordinates(body, fileobj)
        elif tag == "$eht":
            line = lines[start - 1]
            groups.charge = _parse_eht_entry(line, "charge", fileobj)
            groups.unpaired = _parse_eht_entry(line, "unpaired", fileobj)
        elif tag == "$periodic":
            groups.periodic_dims = _parse_periodicity(options, fileobj)
        elif tag == "$lattice":
            groups.lattice_in_bohr = "angs" not in options
            groups.lattice_lines = [line.split() for line in body]
        else:
            groups.lattice_in_bohr = "angs" not in options
            groups.cell_tokens = body[0].split() if body else []

    if "$coord" not in seen:
        raise FormatErrorTM(f"No $coord section found in file '{fileobj}'.")
    if not groups.coords:
        raise EmptyFileError(f"No valid data found in the file '{fileobj}'.")

    return groups


def _parse_coordinates(
    lines: list[str], fileobj: IO[Any]
) -> tuple[list[str], list[list[float]]]:
    """Element symbols and coordinates from the lines of ``$coord``."""
    symbols: list[str] = []
    coords: list[list[float]] = []
    for line in lines:
        try:
            x, y, z, symbol = line.split()[:4]
            coords.append([float(x), float(y), float(z)])
        except Exception as e:
            raise FormatErrorTM(
                f"Cannot read coordinates from '{fileobj}'."
            ) from e
        symbols.append(symbol.title().replace("Q", "X"))

    return symbols, coords


def _parse_eht_entry(line: str, key: str, fileobj: IO[Any]) -> int | None:
    """Value of ``key=<int>`` in the ``$eht`` line, if it has this key."""
    # a comma may separate the entries
    entry = re.search(rf"\b{key}=\s*([^\s,]*)", line)
    if entry is None:
        return None

    try:
        value = int(entry.group(1))
        if key == "unpaired" and value < 0:
            raise ValueError("negative number of electrons")
    except ValueError as e:
        raise FormatErrorTM(
            f"Cannot read '{key}' of the $eht data group from '{fileobj}': "
            f"{line.strip()!r}."
        ) from e

    return value


def _parse_periodicity(options: list[str], fileobj: IO[Any]) -> int:
    """Number of periodic axes from the options of ``$periodic``."""
    try:
        periodic_dims = int(options[0])
        if periodic_dims not in (0, 1, 2, 3):
            raise ValueError("periodicity out of range")
    except (IndexError, ValueError) as e:
        raise FormatErrorTM(
            f"Cannot read periodicity of system from '{fileobj}': "
            "expected an integer (0 to 3)."
        ) from e

    return periodic_dims


def _check_data_groups(groups: _DataGroups, fileobj: IO[Any]) -> None:
    """Reject data groups that contradict each other."""
    has_cell = groups.cell_tokens is not None
    has_lattice = groups.lattice_lines is not None

    if has_cell and has_lattice:
        raise FormatErrorTM(
            f"Conflicting $cell and $lattice data groups in '{fileobj}'."
        )

    if groups.periodic_dims == 0:
        if has_cell or has_lattice:
            raise FormatErrorTM(
                "$cell/$lattice parameters given without a periodic "
                f"($periodic > 0) system in '{fileobj}'."
            )

        if not groups.cartesian:
            raise FormatErrorTM(
                f"Molecular (non-periodic) systems in '{fileobj}' cannot have "
                "fractional coordinates."
            )
    elif not (has_cell or has_lattice):
        raise FormatErrorTM(
            f"Periodic system without $cell/$lattice data in '{fileobj}'."
        )


def _parse_reals(
    tokens: list[str], count: int, what: str, fileobj: IO[Any]
) -> list[float]:
    """The first `count` tokens as floats. A comment may follow them."""
    try:
        values = [float(token) for token in tokens[:count]]
        if len(values) < count:
            raise ValueError("not enough values")
    except ValueError as e:
        raise FormatErrorTM(
            f"Cannot read {what} from '{fileobj}': expected {count} real "
            "value(s)."
        ) from e

    return values


def _is_nonzero(token: str) -> bool:
    """Whether a token is a number other than zero."""
    try:
        return float(token) != 0.0
    except ValueError:
        return False


def _resolve_lattice(groups: _DataGroups, fileobj: IO[Any], dd: DD) -> Tensor:
    """
    Lattice vectors in bohr as rows, from ``$cell`` or ``$lattice``.

    A non-periodic axis keeps a 1 bohr unit vector as a placeholder, as the
    ``$cell`` path gets from mctc-lib's ``cell_to_dlat``. ``$lattice`` only
    gives the periodic block, and mctc-lib leaves the rest zero; that
    singular cell cannot be inverted to fold atoms into the central cell.
    """
    dims = groups.periodic_dims
    conv = 1.0 if groups.lattice_in_bohr else length.AA2AU

    if groups.cell_tokens is not None:
        values = _parse_reals(
            groups.cell_tokens, _CELLPAR_COUNT[dims], "cell parameters", fileobj
        )
        lengths = [1.0, 1.0, 1.0]
        lengths[:dims] = [value * conv for value in values[:dims]]
        angles = [90.0, 90.0, 90.0]
        if dims == 2:
            angles[2] = values[2]
        elif dims == 3:
            angles = values[3:6]

        a, b, c = lengths
        alpha, beta, gamma = angles
        return cell_to_lattice((a, b, c, alpha, beta, gamma), dd)

    # Unit vectors stay in place for the non-periodic axes.
    lattice = torch.eye(3, **dd)
    if groups.lattice_lines is not None:
        n_vectors = len(groups.lattice_lines)
        if n_vectors != dims:
            raise FormatErrorTM(
                f"Number of $lattice vectors ({n_vectors}) does "
                f"not match periodicity ({dims}) in '{fileobj}'."
            )

        for i, tokens in enumerate(groups.lattice_lines):
            values = _parse_reals(tokens, dims, "$lattice vectors", fileobj)

            # Components along the non-periodic axes may be given as zeros.
            if any(_is_nonzero(token) for token in tokens[dims:3]):
                raise FormatErrorTM(
                    f"The $lattice vectors in '{fileobj}' must have {dims} "
                    f"component(s) for periodicity {dims}: {tokens[:3]}."
                )
            lattice[i, :dims] = torch.tensor(values, **dd) * conv

    return lattice


def _resolve_number(symbol: str, fileobj: IO[Any]) -> int:
    """
    Atomic number of an element symbol.

    "X" is this package's own dummy/padding-atom convention (not from
    mctc-lib, see the docstring of ``convert.pse._resolve_symbol``). It is
    resolved here rather than through the lookup, which treats a 0 result as
    unresolved.
    """
    return 0 if symbol == "X" else parse_symbol(symbol, fileobj, FormatErrorTM)


def read_turbomole_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Reads a Turbomole coord file into a structure, with lattice vectors and
    a periodicity mask if the file declares one or more periodic axes via
    ``$periodic``, and charge and unpaired electrons if it has an ``$eht``
    group.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to `None`, which
        resolves to ``torch.double``.
    dtype_int : torch.dtype, optional
        Integer data type of the tensor. Defaults to `torch.long`.
    **kwargs : Any
        Further reader options, forwarded to the validation of the parsed
        structure (see :func:`~tad_mctc.io.checks.deflatable_check`).

    Returns
    -------
    Structure
        Atomic numbers and positions (shape ``(nat, 3)``, bohr). If the
        file declares a periodic axis, also the lattice (rows are lattice
        vectors, bohr) and the periodicity mask. If it has an ``$eht`` group,
        also the charge and the number of unpaired electrons.

    Raises
    ------
    EmptyFileError
        No ``$coord`` section (or no atoms in it) was found.
    FormatErrorTM
        The file does not conform with the expected Turbomole format, or
        mixes ``$periodic``/``$lattice``/``$cell`` inconsistently.
    """
    dd, ddi = resolve_dd(device, dtype, dtype_int)

    groups = _read_data_groups(fileobj)
    _check_data_groups(groups, fileobj)

    numbers = torch.tensor(
        [_resolve_number(symbol, fileobj) for symbol in groups.symbols], **ddi
    )
    positions = torch.tensor(groups.coords, **dd)
    periodic_dims = groups.periodic_dims
    lattice = _resolve_lattice(groups, fileobj, dd)

    if groups.cartesian:
        positions = positions * (1.0 if groups.coord_in_bohr else length.AA2AU)
    else:
        # Fractional along the periodic axes only.
        positions[:, :periodic_dims] = (
            positions[:, :periodic_dims]
            @ lattice[:periodic_dims, :periodic_dims]
        )

    # a molecule has no lattice
    is_periodic = periodic_dims > 0

    return finalize_structure(
        numbers,
        positions,
        fileobj,
        kwargs,
        charge=groups.charge,
        uhf=groups.unpaired,
        lattice=lattice if is_periodic else None,
        periodic=periodic_mask(periodic_dims, device) if is_periodic else None,
    )


read_turbomole = create_path_reader(read_turbomole_fileobj)


read_coord = read_turbomole


################################################################################


def read_turbomole_energy_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Read energy file in TM format (energy is three times on second line).

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to `None`, which
        resolves to ``torch.double``.

    Returns
    -------
    Tensor
        Tensor of energy

    Raises
    ------
    ValueError
        File does not conform with the expected format.
    """
    first_line: str = fileobj.readline().strip()
    if not first_line or first_line.split()[0] != "$energy":
        raise FormatErrorTM(f"File '{fileobj}' is not in Turbomole format.")

    second_line: str = fileobj.readline().strip()
    if not second_line:
        raise FormatErrorTM(f"File '{fileobj}' is not in Turbomole format.")

    energy_line = second_line.split()
    if len(energy_line) != 4:
        raise FormatErrorTM(f"File '{fileobj}' is not in Turbomole format.")

    dd, _ = resolve_dd(device, dtype, torch.long)
    return torch.tensor(float(energy_line[1]), **dd)


read_turbomole_energy = create_path_reader(read_turbomole_energy_fileobj)

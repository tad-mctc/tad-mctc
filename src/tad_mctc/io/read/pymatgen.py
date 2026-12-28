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
I/O Read: Pymatgen
==================

Reader for pymatgen's monty-serialized JSON ``Molecule``/``Structure``
objects. Mirrors mctc-lib's ``mctc_io_read_pymatgen``
(``src/mctc/io/read/pymatgen.F90``).

Every site's absolute Cartesian ``xyz`` field is read directly, for a
``Molecule`` and a periodic ``Structure`` alike -- mctc-lib never reads a
site's fractional ``abc`` field, so neither does this.

Unlike mctc-lib, the element comes from the ``species`` of a site (its label is
free text, ``CA1`` may be a carbon atom), and ``lattice.pbc`` and the charge of
a periodic ``Structure`` are not ignored.
"""

from __future__ import annotations

from typing import IO, Any

import torch

from ...exceptions import FormatErrorPymatgen
from ...units import length
from ..structure import Structure
from ._finalize import finalize_structure, resolve_dd
from ._parse import (
    is_json_number,
    json_charge_and_uhf,
    load_json,
    parse_symbol,
)
from .frompath import create_path_reader

__all__ = ["read_pymatgen"]


def _read_vec3(value: Any) -> list[float] | None:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or not all(is_json_number(v) for v in value)
    ):
        return None
    return [float(v) for v in value]


def _read_site_number(site: dict[str, Any], fileobj: IO[Any]) -> int:
    """
    Atomic number of a site, from its species or, in a file without them, from
    its label.
    """
    species = site.get("species")
    if species is None:
        symbol = site.get("label")
    elif (
        isinstance(species, list)
        and len(species) == 1
        and isinstance(species[0], dict)
        and species[0].get("occu", 1) == 1
    ):
        symbol = species[0].get("element")
    else:
        raise FormatErrorPymatgen(
            f"Could not read site species in '{fileobj}': expected one fully "
            "occupied species per site."
        )

    if not isinstance(symbol, str):
        raise FormatErrorPymatgen(
            f"Could not read the element of a site in '{fileobj}'."
        )

    return parse_symbol(symbol, fileobj, FormatErrorPymatgen)


def _read_lattice(
    lattice: Any, fileobj: IO[Any]
) -> tuple[list[list[float]], list[bool]]:
    """Lattice vectors in angstrom and which of them are periodic."""
    if not isinstance(lattice, dict):
        raise FormatErrorPymatgen(
            f"Could not read lattice from '{fileobj}': expected an object."
        )

    matrix = lattice.get("matrix")
    if not isinstance(matrix, list) or len(matrix) != 3:
        raise FormatErrorPymatgen(
            f"Invalid lattice matrix size in '{fileobj}': expected 3 "
            "lattice vectors."
        )

    vectors = []
    for row in matrix:
        vec = _read_vec3(row)
        if vec is None:
            raise FormatErrorPymatgen(
                f"Could not read lattice vector in '{fileobj}': expected "
                "an array of 3 real values."
            )
        vectors.append(vec)

    # older files have no periodicity mask
    pbc = lattice.get("pbc", [True, True, True])
    if (
        not isinstance(pbc, list)
        or len(pbc) != 3
        or not all(isinstance(v, bool) for v in pbc)
    ):
        raise FormatErrorPymatgen(
            f"Could not read periodicity in '{fileobj}': expected an array of "
            "3 booleans."
        )

    return vectors, pbc


def read_pymatgen_from_dict(
    data: Any,
    fileobj: IO[Any],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Build a structure from an already-parsed pymatgen JSON object.

    The structure carries a lattice and periodicity for a periodic pymatgen
    ``Structure``. Factored out of :func:`read_pymatgen_fileobj` so a
    sniff-and-dispatch caller (:func:`tad_mctc.io.read.json.read_json_fileobj`)
    can reuse it without parsing the same JSON text a second time.

    Parameters
    ----------
    data : Any
        The parsed JSON object.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    device : torch.device | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Floating point data type of the tensors. Defaults to ``None``, which
        resolves to ``torch.double``.
    dtype_int : torch.dtype, optional
        Integer data type of the tensor. Defaults to ``torch.long``.
    **kwargs : Any
        Further reader options, forwarded to the validation of the parsed
        structure (see :func:`~tad_mctc.io.checks.deflatable_check`).

    Returns
    -------
    Structure
        The structure, with positions and lattice in bohr.

    Raises
    ------
    FormatErrorPymatgen
        The parsed JSON does not conform with the expected pymatgen
        schema.
    """
    dd, ddi = resolve_dd(device, dtype, dtype_int)

    if not isinstance(data, dict):
        raise FormatErrorPymatgen(
            f"Invalid JSON object in '{fileobj}': expected a JSON object."
        )

    module_name = data.get("@module")
    if not isinstance(module_name, str):
        raise FormatErrorPymatgen(
            f"Could not read module name from '{fileobj}'."
        )
    if module_name != "pymatgen.core.structure":
        raise FormatErrorPymatgen(
            f"Invalid pymatgen object in '{fileobj}': expected "
            f"'pymatgen.core.structure', got {module_name!r}."
        )

    class_name = data.get("@class")
    if not isinstance(class_name, str):
        raise FormatErrorPymatgen(
            f"Could not read class name from '{fileobj}'."
        )
    if class_name not in ("Structure", "Molecule"):
        raise FormatErrorPymatgen(
            f"Invalid pymatgen object in '{fileobj}': expected 'Structure' "
            f"or 'Molecule', got {class_name!r}."
        )
    periodic_flag = class_name == "Structure"

    # only a `Molecule` has a multiplicity
    charge, uhf = json_charge_and_uhf(
        data.get("charge"),
        None if periodic_flag else data.get("spin_multiplicity"),
        fileobj,
        FormatErrorPymatgen,
    )

    sites = data.get("sites")
    if not isinstance(sites, list):
        raise FormatErrorPymatgen(
            f"Could not read sites from '{fileobj}': expected an array."
        )

    numbers_list: list[int] = []
    coords: list[list[float]] = []
    for site in sites:
        if not isinstance(site, dict):
            raise FormatErrorPymatgen(f"Could not read site in '{fileobj}'.")

        number = _read_site_number(site, fileobj)

        xyz = _read_vec3(site.get("xyz"))
        if xyz is None:
            raise FormatErrorPymatgen(
                f"Could not read site coordinates in '{fileobj}': expected "
                "an array of 3 real values."
            )

        numbers_list.append(number)
        coords.append(xyz)

    numbers = torch.tensor(numbers_list, **ddi)
    positions = torch.tensor(coords, **dd) * length.AA2AU

    if not periodic_flag:
        return finalize_structure(
            numbers, positions, fileobj, kwargs, charge=charge, uhf=uhf
        )

    lattice = periodic = None
    vectors, pbc = _read_lattice(data.get("lattice"), fileobj)

    # A cell without a periodic axis is only a box around a molecule.
    if any(pbc):
        lattice = torch.tensor(vectors, **dd) * length.AA2AU
        periodic = torch.tensor(pbc, dtype=torch.bool, device=device)

    return finalize_structure(
        numbers,
        positions,
        fileobj,
        kwargs,
        charge=charge,
        lattice=lattice,
        periodic=periodic,
    )


def read_pymatgen_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Reads a pymatgen JSON ``Molecule``/``Structure`` into a structure, with
    lattice vectors and a periodicity mask for a periodic ``Structure``.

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
        Atomic numbers and positions (shape ``(nat, 3)``, bohr), and the
        charge and number of unpaired electrons if the file has them. A
        pymatgen ``Structure`` also carries the lattice (rows are lattice
        vectors, bohr) and the periodicity mask.

    Raises
    ------
    FormatErrorPymatgen
        The file is not valid JSON, or is valid JSON that does not
        conform with the expected pymatgen schema.
    """
    data = load_json(fileobj, FormatErrorPymatgen)
    return read_pymatgen_from_dict(
        data, fileobj, device=device, dtype=dtype, dtype_int=dtype_int, **kwargs
    )


read_pymatgen = create_path_reader(read_pymatgen_fileobj)

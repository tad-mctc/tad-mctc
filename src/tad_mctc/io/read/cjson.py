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
I/O Read: Chemical JSON (cjson)
================================

Reader for the Chemical JSON (Avogadro) format. Mirrors mctc-lib's
``mctc_io_read_cjson`` (``src/mctc/io/read/cjson.F90``).

A periodic lattice, bond connectivity, charge and multiplicity are
independently optional here: a cjson file can have none, some, or all of them,
and the returned structure leaves whichever it lacks unset. As in mctc-lib,
the charge is the sum of the formal charges if the file has no total charge.

mctc-lib (as of writing) applies its Angstrom->bohr conversion to the raw
coordinate array unconditionally, before the fractional->cartesian lattice
transform -- so a fractional coordinate gets scaled by that factor a
second time via the lattice, which is already in bohr. Confirmed against
real periodic cjson data (rutile TiO2) to be a genuine bug, not a
deliberate convention: it stretches every periodic bond by a factor of
``AA2AU`` (~1.8897). Fixed here rather than ported as-is -- diverging
from mctc-lib's current output for the fractional-coordinate case; see the reader's
tests for the worked-out regression case.
"""

from __future__ import annotations

from typing import IO, Any

import torch

from ...data import pse
from ...exceptions import FormatErrorCJSON
from ...typing import DD, Tensor
from ...units import length
from ..structure import Structure
from ._cell import cell_to_lattice
from ._finalize import finalize_structure, resolve_dd
from ._parse import (
    is_json_int,
    is_json_number,
    json_charge_and_uhf,
    load_json,
)
from .frompath import create_path_reader

__all__ = ["read_cjson"]


def _get_alias(data: dict[str, Any], key1: str, key2: str) -> Any:
    """
    mctc-lib's own ``cjson_get_*`` fallback: try ``key1``, then
    ``key2`` (cjson's schema allows both a camelCase and a spaced key for
    several fields).
    """
    if key1 in data:
        return data[key1]
    return data.get(key2)


def _read_lattice(
    data: dict[str, Any], fileobj: IO[Any], dd: DD
) -> Tensor | None:
    """Lattice vectors in bohr, if the file has a unit cell."""
    unit_cell = _get_alias(data, "unitCell", "unit cell")
    if unit_cell is None:
        return None

    if not isinstance(unit_cell, dict):
        raise FormatErrorCJSON(
            f"Could not read unit cell from '{fileobj}': expected an object."
        )
    try:
        a, b, c, alpha, beta, gamma = (
            float(unit_cell[key])
            for key in ("a", "b", "c", "alpha", "beta", "gamma")
        )
    except (KeyError, TypeError, ValueError) as e:
        raise FormatErrorCJSON(
            f"Could not read unit cell parameters from '{fileobj}': "
            "expected float values."
        ) from e

    return cell_to_lattice(
        (
            a * length.AA2AU,
            b * length.AA2AU,
            c * length.AA2AU,
            alpha,
            beta,
            gamma,
        ),
        dd,
    )


def _read_charge_and_uhf(
    data: dict[str, Any], fileobj: IO[Any]
) -> tuple[float | None, int | None]:
    """Total charge and unpaired electrons, each if the file has it."""
    properties = data.get("properties")
    if not isinstance(properties, dict):
        properties = {}

    charge = properties.get("totalCharge")
    formal_charges = data["atoms"].get("formalCharges")
    if charge is None and formal_charges is not None:
        if not isinstance(formal_charges, list) or not all(
            is_json_number(v) for v in formal_charges
        ):
            raise FormatErrorCJSON(
                f"Could not read formal charges from '{fileobj}': expected "
                "real values."
            )
        charge = sum(formal_charges)

    return json_charge_and_uhf(
        charge,
        properties.get("totalSpinMultiplicity"),
        fileobj,
        FormatErrorCJSON,
    )


def _read_bonds(
    data: dict[str, Any], nat: int, fileobj: IO[Any]
) -> tuple[list[int], list[float]] | None:
    """
    Flat list of the zero-based atom indices of all bonds and the bond orders,
    if the file has bonds.
    """
    bonds = data.get("bonds")
    if bonds is None:
        return None
    if not isinstance(bonds, dict):
        raise FormatErrorCJSON(
            f"Could not read bonds from '{fileobj}': expected an object."
        )

    connections = bonds.get("connections")
    index = connections.get("index") if isinstance(connections, dict) else None
    if index is None:
        return None
    if (
        not isinstance(index, list)
        or len(index) % 2 != 0
        or not all(is_json_int(v) and 0 <= v < nat for v in index)
    ):
        raise FormatErrorCJSON(
            f"Could not read bond connectivity from '{fileobj}'."
        )
    nbond = len(index) // 2

    order = bonds.get("order")
    if order is None:
        order = [1] * nbond
    if (
        not isinstance(order, list)
        or len(order) != nbond
        or not all(is_json_number(v) for v in order)
    ):
        raise FormatErrorCJSON(
            "Number of bond orders and connectivity indices must "
            f"match in '{fileobj}'."
        )

    return index, [float(v) for v in order]


def read_cjson_from_dict(
    data: Any,
    fileobj: IO[Any],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Build a structure from an already-parsed cjson JSON object.

    The structure carries a charge, unpaired electrons, a lattice,
    periodicity, bonds and bond orders if present. Factored out of
    :func:`read_cjson_fileobj` so a sniff-and-dispatch caller
    (:func:`tad_mctc.io.read.json.read_json_fileobj`) can reuse it without
    parsing the same JSON text a second time.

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
    FormatErrorCJSON
        The parsed JSON does not conform with the expected cjson schema.
    """
    dd, ddi = resolve_dd(device, dtype, dtype_int)

    if not isinstance(data, dict):
        raise FormatErrorCJSON(
            f"Invalid JSON object in '{fileobj}': expected a JSON object."
        )

    schema_version = _get_alias(data, "chemicalJson", "chemical json")
    if not is_json_int(schema_version):
        raise FormatErrorCJSON(
            f"Could not read schema version from '{fileobj}': expected an "
            "integer value."
        )
    if schema_version not in (0, 1):
        raise FormatErrorCJSON(
            f"Invalid schema version {schema_version!r} in '{fileobj}': "
            "expected 0 or 1."
        )

    lattice = _read_lattice(data, fileobj, dd)

    atoms = data.get("atoms")
    if not isinstance(atoms, dict):
        raise FormatErrorCJSON(f"Could not read atoms from '{fileobj}'.")

    elements = atoms.get("elements")
    numbers_raw = elements.get("number") if isinstance(elements, dict) else None
    if not isinstance(numbers_raw, list) or not all(
        is_json_int(v) for v in numbers_raw
    ):
        raise FormatErrorCJSON(
            f"Could not read atomic numbers from '{fileobj}'."
        )
    if not all(1 <= v <= pse.MAX_ELEMENT for v in numbers_raw):
        raise FormatErrorCJSON(
            f"Invalid atomic number in '{fileobj}': expected a value "
            f"between 1 and {pse.MAX_ELEMENT}."
        )

    coords_obj = atoms.get("coords")
    if not isinstance(coords_obj, dict):
        raise FormatErrorCJSON(
            f"Could not read coordinates from '{fileobj}': expected an "
            "object."
        )

    geo = coords_obj.get("3d")
    cartesian = geo is not None
    if not cartesian and lattice is not None:
        geo = _get_alias(coords_obj, "3dFractional", "3d fractional")
    if not isinstance(geo, list) or not all(is_json_number(v) for v in geo):
        raise FormatErrorCJSON(
            f"Could not read coordinates from '{fileobj}': expected an "
            "array of real values."
        )

    if 3 * len(numbers_raw) != len(geo):
        raise FormatErrorCJSON(
            f"Number of coordinates ({len(geo)}) and atomic numbers "
            f"({len(numbers_raw)}) do not match in '{fileobj}'."
        )

    numbers = torch.tensor(numbers_raw, **ddi)
    geo_t = torch.tensor([float(v) for v in geo], **dd).reshape(-1, 3)
    # fractional coordinates are dimensionless -- only the (already bohr)
    # lattice carries a unit, so Angstrom->bohr applies to cartesian
    # coordinates only (see the module docstring)
    if cartesian:
        positions = geo_t * length.AA2AU
    else:
        # fractional coordinates are only read above when a lattice is set
        assert lattice is not None
        positions = geo_t @ lattice

    charge, uhf = _read_charge_and_uhf(data, fileobj)

    bonds = None
    bond_orders = None
    connectivity = _read_bonds(data, len(numbers_raw), fileobj)
    if connectivity is not None:
        index, order = connectivity
        bonds = torch.tensor(index, **ddi).reshape(-1, 2)
        bond_orders = torch.tensor(order, **dd)

    return finalize_structure(
        numbers,
        positions,
        fileobj,
        kwargs,
        charge=charge,
        uhf=uhf,
        lattice=lattice,
        bonds=bonds,
        bond_orders=bond_orders,
    )


def read_cjson_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Reads a Chemical JSON file into a structure, with lattice vectors, a
    periodicity mask, bond indices and bond orders where the file has
    them.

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
        Atomic numbers and positions (bohr), plus charge, unpaired
        electrons, lattice and periodicity mask, and bonds and bond orders,
        each only if the file has them.

    Raises
    ------
    FormatErrorCJSON
        The file is not valid JSON, or is valid JSON that does not
        conform with the expected cjson schema.
    """
    data = load_json(fileobj, FormatErrorCJSON)
    return read_cjson_from_dict(
        data, fileobj, device=device, dtype=dtype, dtype_int=dtype_int, **kwargs
    )


read_cjson = create_path_reader(read_cjson_fileobj)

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
I/O Read: JSON
==============

Reader for JSON/QCSchema files. Mirrors mctc-lib's ``mctc_io_read_qcschema``
(``src/mctc/io/read/qcschema.F90``):

- ``schema_name`` defaults to ``"qcschema_molecule"`` and must be either
  that or ``"qcschema_input"``.
- ``"qcschema_input"`` (only ``schema_version: 1`` supported at that level)
  wraps a ``"molecule"`` object, which must itself be a
  ``"qcschema_molecule"`` -- its own ``schema_version``/``schema_name`` are
  read the same way, one level down.
- For a ``"qcschema_molecule"``, ``schema_version`` defaults to 2 and
  selects the layout: version 1 nests ``symbols``/``geometry`` (and
  everything else) under a ``"molecule"`` key; version 2 places them
  directly at that level (the flat layout e.g. QCElemental emits).
- ``extras.periodic.lattice`` (a flat 9-element array), if present, makes
  the structure periodic in all 3 dimensions, since QCSchema has no
  partial-periodicity concept. Without it, the structure has no lattice.
- ``molecular_charge`` and ``molecular_multiplicity`` give the charge and the
  number of unpaired electrons.
- Ghost atoms (``"real": false``) are rejected, since a structure cannot
  represent them; mctc-lib reads them as real atoms.
"""

from __future__ import annotations

from typing import IO, Any

import torch

from ...exceptions import FormatError
from ..structure import Structure
from ._finalize import finalize_structure, resolve_dd
from ._parse import (
    is_json_number,
    json_charge_and_uhf,
    load_json,
    parse_symbol,
)
from .frompath import create_path_reader

__all__ = ["read_qcschema"]


def _resolve_qcschema_molecule(data: Any, fileobj: IO[Any]) -> dict[str, Any]:
    """
    Unwrap ``data`` down to the ``qcschema_molecule``-shaped dict holding
    ``symbols``/``geometry`` (and optionally ``extras``), following
    mctc-lib's ``schema_name``/``schema_version`` dispatch exactly.
    """
    if not isinstance(data, dict):
        raise FormatError(
            f"Invalid schema: expected a JSON object at the root of "
            f"'{fileobj}'."
        )

    schema_version = data.get("schema_version", 2)
    schema_name = data.get("schema_name", "qcschema_molecule")

    if schema_name not in ("qcschema_molecule", "qcschema_input"):
        raise FormatError(
            f"Invalid schema name {schema_name!r} in '{fileobj}': expected "
            "'qcschema_molecule' or 'qcschema_input'."
        )

    if schema_name == "qcschema_input":
        if schema_version != 1:
            raise FormatError(
                f"Unsupported schema version {schema_version!r} for "
                f"'qcschema_input' in '{fileobj}': expected 1."
            )
        if "molecule" not in data or not isinstance(data["molecule"], dict):
            raise FormatError(
                f"Invalid schema: Key 'molecule' not found in '{fileobj}'."
            )
        child = data["molecule"]
        child_schema_name = child.get("schema_name", "qcschema_molecule")
        if child_schema_name != "qcschema_molecule":
            raise FormatError(
                f"Invalid schema name {child_schema_name!r} in "
                f"'{fileobj}': expected 'qcschema_molecule'."
            )
        root = child
        schema_version = child.get("schema_version", 2)
    else:
        root = data

    if schema_version == 1:
        if "molecule" not in root or not isinstance(root["molecule"], dict):
            raise FormatError(
                f"Invalid schema: Key 'molecule' not found in '{fileobj}'."
            )
        mol: dict[str, Any] = root["molecule"]
    elif schema_version == 2:
        mol = root
    else:
        raise FormatError(
            f"Unsupported schema version {schema_version!r} for "
            f"'qcschema_molecule' in '{fileobj}': expected 1 or 2."
        )

    return mol


def read_qcschema_from_dict(
    data: Any,
    fileobj: IO[Any],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Build a structure from an already-parsed QCSchema JSON object.

    Factored out of :func:`read_qcschema_fileobj` so a sniff-and-dispatch caller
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
    FormatError
        The parsed JSON does not conform with the expected schema.
    """
    dd, ddi = resolve_dd(device, dtype, dtype_int)

    mol = _resolve_qcschema_molecule(data, fileobj)

    if "symbols" not in mol:
        raise FormatError(
            f"Invalid schema: Key 'symbols' not found in '{fileobj}'."
        )
    if "geometry" not in mol:
        raise FormatError(
            f"Invalid schema: Key 'geometry' not found in '{fileobj}'."
        )

    raw_symbols = mol["symbols"]
    if not isinstance(raw_symbols, list):
        raise FormatError(f"Invalid 'symbols' in '{fileobj}': expected a list.")

    geo = mol["geometry"]
    if (
        not isinstance(geo, list)
        or len(geo) % 3 != 0
        or not all(is_json_number(v) for v in geo)
    ):
        raise FormatError(
            f"Invalid 'geometry' in '{fileobj}': expected a flat list of "
            "3 * nat numbers."
        )

    coords = [
        [float(geo[i]), float(geo[i + 1]), float(geo[i + 2])]
        for i in range(0, len(geo), 3)
    ]

    numbers_list = []
    for s in raw_symbols:
        if not isinstance(s, str):
            raise FormatError(f"Unknown element symbol {s!r} in '{fileobj}'.")
        numbers_list.append(parse_symbol(s, fileobj, FormatError))

    if len(coords) != len(numbers_list):
        raise FormatError(
            f"Geometry in '{fileobj}' has {len(coords)} coordinate triple(s), "
            f"which does not match the {len(numbers_list)} symbol(s)."
        )
    if not numbers_list:
        raise FormatError(
            f"QCSchema molecule in '{fileobj}' must contain at least one atom."
        )

    real = mol.get("real")
    if real is not None and real != [True] * len(numbers_list):
        raise FormatError(
            f"Invalid 'real' in '{fileobj}': expected 'true' for every atom, "
            "ghost atoms are not supported."
        )

    charge, uhf = json_charge_and_uhf(
        mol.get("molecular_charge"),
        mol.get("molecular_multiplicity"),
        fileobj,
        FormatError,
    )

    numbers = torch.tensor(numbers_list, **ddi)
    positions = torch.tensor(coords, **dd)

    lattice = None
    extras = mol.get("extras")
    if isinstance(extras, dict):
        per = extras.get("periodic")
        if isinstance(per, dict) and "lattice" in per:
            lat = per["lattice"]
            if (
                not isinstance(lat, list)
                or len(lat) != 9
                or not all(is_json_number(v) for v in lat)
            ):
                raise FormatError(
                    f"Lattice from 'extras.periodic.lattice' in '{fileobj}' "
                    "must be a list of 9 numbers."
                )
            lattice = torch.tensor([float(v) for v in lat], **dd).reshape(3, 3)

    return finalize_structure(
        numbers,
        positions,
        fileobj,
        kwargs,
        charge=charge,
        uhf=uhf,
        lattice=lattice,
    )


def read_qcschema_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Reads a JSON/QCSchema file with a single structure, with a lattice and
    an all-True periodicity mask if the file declares one via
    ``extras.periodic.lattice``.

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
        charge and number of unpaired electrons if the file has them. If it
        declares ``extras.periodic.lattice``, also the lattice (bohr) and an
        all-True periodicity mask.

    Raises
    ------
    FormatError
        The file is not valid JSON or does not conform with QCSchema.
    """
    data = load_json(fileobj, FormatError)
    return read_qcschema_from_dict(
        data, fileobj, device=device, dtype=dtype, dtype_int=dtype_int, **kwargs
    )


read_qcschema = create_path_reader(read_qcschema_fileobj)

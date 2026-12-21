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
I/O Read: tblite
================

Reader for tblite output files.
"""

from __future__ import annotations

from typing import IO, Any

import torch

from ...exceptions import FormatError
from ...typing import DD, Tensor
from ._parse import is_json_number, load_json
from .frompath import create_path_reader

__all__ = ["read_tblite_engrad"]


def _read_tblite_gfn(fileobj: IO[Any]) -> dict[str, Any]:
    """
    Read energy file from tblite JSON output.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.

    Returns
    -------
    dict[str, Any]
        Full tblite JSON output: scalar entries (``version``, ``energy``)
        alongside the list-valued ones (``energies``, ``gradient``,
        ``virial``).

    Raises
    ------
    FormatError
        If the file is not valid JSON or does not contain a JSON object.
    """
    data = load_json(fileobj, FormatError)
    if not isinstance(data, dict):
        raise FormatError(
            f"Expected a JSON object in tblite output '{fileobj}'."
        )
    return data


def read_tblite_engrad_fileobj(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Read tblite energy and gradient from tblite's JSON output.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to `None`
        (``torch.double``).

    Returns
    -------
    (Tensor, Tensor)
        Tensors of atomic energies and nuclear gradients.

    Raises
    ------
    FormatError
        If the file is not valid JSON or lacks valid ``energies``/``gradient``
        arrays.
    """
    dd: DD = {
        "device": device,
        "dtype": dtype if dtype is not None else torch.double,
    }

    data = _read_tblite_gfn(fileobj)

    raw_energies = data.get("energies")
    if not isinstance(raw_energies, list) or not all(
        is_json_number(v) for v in raw_energies
    ):
        raise FormatError(
            f"Missing or invalid 'energies' list in tblite output '{fileobj}'."
        )

    raw_gradient = data.get("gradient")
    if (
        not isinstance(raw_gradient, list)
        or len(raw_gradient) % 3 != 0
        or not all(is_json_number(v) for v in raw_gradient)
    ):
        raise FormatError(
            f"Missing or invalid 'gradient' list in tblite output '{fileobj}'."
        )

    if len(raw_gradient) != 3 * len(raw_energies):
        raise FormatError(
            f"Gradient length ({len(raw_gradient)}) does not match "
            f"3 * len(energies) ({3 * len(raw_energies)}) in tblite output "
            f"'{fileobj}'."
        )

    energies = torch.tensor(raw_energies, **dd)
    gradient = torch.tensor(raw_gradient, **dd).reshape(-1, 3)
    return energies, gradient


read_tblite_engrad = create_path_reader(read_tblite_engrad_fileobj)

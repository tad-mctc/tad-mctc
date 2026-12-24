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
I/O Read: General
=================

General reader for file from a path.
"""

from __future__ import annotations

from typing import IO, Any

import torch

from ...typing import PathLike
from .._formats import resolve_reader
from ..structure import Structure
from .dotfiles import locate_sidecar, read_chrg, read_uhf
from .frompath import open_for_read

__all__ = ["read", "read_from_fileobj", "read_structure"]


def read_from_fileobj(
    fileobj: IO[Any],
    ftype: str | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    **kwargs: Any,
) -> Structure:
    """
    Helper to read a structure from an open file-like object.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from. May be an in-memory stream such as
        :class:`io.StringIO` when ``ftype`` is passed explicitly.
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from ``fileobj.name``.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to ``None``
        (``torch.double``).
    dtype_int : torch.dtype, optional
        Integer data type of the tensor. Defaults to ``torch.long``.
    **kwargs : Any
        Additional reader options forwarded to the format parser.

    Returns
    -------
    Structure
        The (possibly batched) structure, in atomic units, with a lattice
        and periodicity mask for a periodic file, and with bonds, charge and
        unpaired electrons for a file that declares them. Sidecar files are
        not read here; see :func:`read_structure`.

    Raises
    ------
    NotImplementedError
        Reader for specific file type not implemented.
    ValueError
        Unknown file type, or ``ftype`` was omitted on a nameless stream.
    """
    reader = resolve_reader(ftype, fileobj=fileobj)
    return reader(
        fileobj, device=device, dtype=dtype, dtype_int=dtype_int, **kwargs
    )


def read(
    filepath: PathLike,
    ftype: str | None = None,
    mode: str = "r",
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    *,
    check_coldfusion: bool = False,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> Structure:
    """
    Helper to read the structure from the given file path.

    Parameters
    ----------
    filepath : PathLike
        Path of file containing the structure.
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from the filename or
        extension.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"r"``.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to ``None``
        (``torch.double``).
    dtype_int : torch.dtype, optional
        Integer data type of the tensor. Defaults to ``torch.long``.
    check_coldfusion : bool, optional
        Check the structure that was read for atoms closer than
        0.5 Bohr, periodic images included (see
        :func:`tad_mctc.io.checks.coldfusion_check`). Defaults to
        ``False``: the check builds a neighbour list, which can dominate
        read time for a large structure; pass ``True`` to opt in for an
        untrusted geometry.
    encoding : str, optional
        Encoding used to open the file. Defaults to ``"utf-8"``.
    **kwargs : Any
        Additional reader options forwarded to the format parser.

    Returns
    -------
    Structure
        The (possibly batched) structure, in atomic units, with a lattice
        and periodicity mask for a periodic file, and with bonds, charge and
        unpaired electrons for a file that declares them. Sidecar files are
        not read here; see :func:`read_structure`.

    Raises
    ------
    FileNotFoundError
        Given file does not exist.
    StructureError
        ``check_coldfusion`` is set and two atoms are too close.
    """
    with open_for_read(filepath, mode=mode, encoding=encoding) as fileobj:
        structure = read_from_fileobj(
            fileobj,
            ftype,
            device=device,
            dtype=dtype,
            dtype_int=dtype_int,
            **kwargs,
        )

    if check_coldfusion:
        from ..checks.structure import coldfusion_check

        coldfusion_check(structure)
    return structure


def read_structure(
    filepath: PathLike,
    ftype: str | None = None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    dtype_int: torch.dtype = torch.long,
    check_coldfusion: bool = False,
    **kwargs: Any,
) -> Structure:
    """
    Read a structure from a file, picking up its ``.CHRG``/``.UHF``
    sidecar files from the same directory if present. Mirrors mctc-lib's
    ``read_structure``.

    Parameters
    ----------
    filepath : PathLike
        Path of the file containing the structure.
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from the filename or
        extension.
    device : :class:`torch.device` | None, optional
        Device to store the tensors on. Defaults to ``None``.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensors. Defaults to ``None``
        (``torch.double``).
    dtype_int : :class:`torch.dtype`, optional
        Integer data type of the tensors. Defaults to ``torch.long``.
    check_coldfusion : bool, optional
        See :func:`read`. Defaults to ``False``.
    **kwargs : Any
        Additional reader options forwarded to :func:`read`.

    Returns
    -------
    Structure
        The structure from :func:`read`, with the charge and number of
        unpaired electrons from the sidecar files. Without a sidecar file,
        the value in the structure file is kept, or zero if it has none.

    Raises
    ------
    FileNotFoundError
        Given file does not exist.
    StructureError
        ``check_coldfusion`` is set and two atoms are too close.
    """
    structure = read(
        filepath,
        ftype=ftype,
        device=device,
        dtype=dtype,
        dtype_int=dtype_int,
        check_coldfusion=check_coldfusion,
        **kwargs,
    )

    # `charge` is always floating-point matching `positions.dtype`, while
    # `uhf` counts unpaired electrons and stays an integer tensor.
    charge = structure.charge
    if charge is None or locate_sidecar(filepath, ".CHRG") is not None:
        charge = read_chrg(
            filepath,
            device=structure.positions.device,
            dtype=structure.positions.dtype,
        )

    uhf = structure.uhf
    if uhf is None or locate_sidecar(filepath, ".UHF") is not None:
        uhf = read_uhf(
            filepath,
            device=structure.positions.device,
            dtype=dtype_int,
        )

    batch = structure.numbers.shape[:-1]
    if batch:
        charge = charge.expand(batch).clone()
        uhf = uhf.expand(batch).clone()

    return structure.replace(charge=charge, uhf=uhf)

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
I/O Write: General
==================

General writer for files to a path.
"""

from __future__ import annotations

from typing import IO, Any, overload

from ...typing import PathLike, Tensor
from .._formats import resolve_writer
from ..structure import Structure
from .topath import open_for_write, unpack_geometry

__all__ = ["write", "write_to_fileobj"]


@overload
def write_to_fileobj(
    fileobj: IO[Any],
    numbers: Structure,
    positions: None = None,
    *,
    ftype: str | None = None,
    **kwargs: Any,
) -> None: ...


@overload
def write_to_fileobj(
    fileobj: IO[Any],
    numbers: Tensor,
    positions: Tensor,
    ftype: str | None = None,
    **kwargs: Any,
) -> None: ...


def write_to_fileobj(
    fileobj: IO[Any],
    numbers: Structure | Tensor,
    positions: Tensor | None = None,
    ftype: str | None = None,
    **kwargs: Any,
) -> None:
    """
    Write a structure (or ``numbers``/``positions``) to an open file-like
    object.

    Parameters
    ----------
    fileobj : IO[Any]
        Destination file-like object. May be an in-memory stream such as
        :class:`io.StringIO` when ``ftype`` is passed explicitly.
    numbers : Structure | Tensor
        Either a :class:`~tad_mctc.io.structure.Structure` or a tensor of
        atomic numbers.
    positions : Tensor | None, optional
        Tensor of atomic positions (in atomic units) when ``numbers`` is a
        tensor. Omit when passing a ``Structure``.
    ftype : str | None, optional
        File type. If ``None``, inferred from ``fileobj.name``.
    **kwargs : Any
        Additional arguments for the specific writer (e.g. ``fmt``,
        ``comment``).

    Raises
    ------
    ValueError
        If the file type is unknown or cannot be inferred from a nameless
        stream.
    NotImplementedError
        If the file type is recognized but no writer is available, or if a
        periodic ``Structure`` is passed.
    """
    writer = resolve_writer(ftype, fileobj=fileobj)
    num, pos = unpack_geometry(numbers, positions)
    writer(fileobj, num, pos, **kwargs)


@overload
def write(
    filepath: PathLike,
    numbers: Structure,
    positions: None = None,
    *,
    ftype: str | None = None,
    mode: str = "w",
    overwrite: bool = False,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> None: ...


@overload
def write(
    filepath: PathLike,
    numbers: Tensor,
    positions: Tensor,
    ftype: str | None = None,
    mode: str = "w",
    overwrite: bool = False,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> None: ...


def write(
    filepath: PathLike,
    numbers: Structure | Tensor,
    positions: Tensor | None = None,
    ftype: str | None = None,
    mode: str = "w",
    overwrite: bool = False,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> None:
    """
    Write a structure (or ``numbers``/``positions``) to the given file path.

    Parameters
    ----------
    filepath : PathLike
        File path to write the structure to.
    numbers : Structure | Tensor
        Either a :class:`~tad_mctc.io.structure.Structure` or a tensor of
        atomic numbers.
    positions : Tensor | None, optional
        Tensor of atomic positions (shape: ``(..., nat, 3)`` in atomic units)
        when ``numbers`` is a tensor. Omit when passing a ``Structure``.
    ftype : str | None, optional
        File type. If ``None``, the filename or extension is used to infer the
        type.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"w"``. Append modes
        such as ``"a"`` append to existing files without requiring
        ``overwrite=True``.
    overwrite : bool, optional
        If ``False`` and the file exists in write mode, raises
        :exc:`FileExistsError`. Defaults to ``False``.
    encoding : str, optional
        Encoding used to open the output file. Defaults to ``"utf-8"``.
    **kwargs : Any
        Additional arguments for the specific writer (e.g. ``fmt``,
        ``comment``).

    Raises
    ------
    FileExistsError
        If the file exists in write mode and ``overwrite`` is ``False``.
    ValueError
        If the file type is unknown.
    NotImplementedError
        If the file type is recognized but no writer is available, or if a
        periodic ``Structure`` is passed.
    """
    writer = resolve_writer(ftype, filepath=filepath)
    num, pos = unpack_geometry(numbers, positions)
    with open_for_write(
        filepath, mode=mode, overwrite=overwrite, encoding=encoding
    ) as fileobj:
        writer(fileobj, num, pos, **kwargs)

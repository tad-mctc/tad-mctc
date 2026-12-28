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
I/O Read: CHRG/UHF
==================

Reader for the `.CHRG` and `.UHF` files.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any, Literal

import torch

from ...exceptions import EmptyFileError, FormatError
from ...typing import PathLike, Tensor
from .frompath import open_for_read

__all__ = ["read_chrg", "read_uhf", "read_spin"]

_DOTFILE_NAMES = (".CHRG", ".UHF")


def read_dotfile(
    fileobj: IO[Any],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Read a dotfile (`.CHRG` or `.UHF`) file.

    Parameters
    ----------
    fileobj : IO[Any]
        The file-like object to read from.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to `None`.
    dtype : :class:`torch.dtype` | None, optional
        Floating point data type of the tensor. Defaults to `None`.

    Returns
    -------
    Tensor
        Tensor of the value in the file.

    Raises
    ------
    EmptyFileError
        File is empty (at least the first line).
    FormatError
        File does not conform with the expected format.
    """
    line: str = fileobj.readline().strip()

    if len(line) == 0:
        raise EmptyFileError(f"File '{fileobj}' is empty.")

    try:
        num = int(line)
    except ValueError as e:
        raise FormatError(
            f"Content '{line}' of '{fileobj}' does not represent an integer."
        ) from e

    return torch.tensor(num, device=device, dtype=dtype)


def locate_sidecar(
    filepath: PathLike, name: Literal[".CHRG", ".UHF"]
) -> Path | None:
    """
    Path of the ``.CHRG``/``.UHF`` sidecar next to ``filepath`` (or inside it
    if a directory), or ``None`` when absent.
    """
    path = Path(filepath)

    # possibly coordinate file given -> search dotfile in same directory
    if path.is_file() and path.name not in _DOTFILE_NAMES:
        path = path.parent / name
    elif path.is_dir():
        path = path / name

    return path if path.exists() else None


def _read_sidecar(
    filepath: PathLike,
    name: Literal[".CHRG", ".UHF"],
    mode: str = "r",
    encoding: str = "utf-8",
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Read a ``.CHRG``/``.UHF`` sidecar, returning zero when absent."""
    path = locate_sidecar(filepath, name)
    if path is None:
        # must be an integer so that integer dtypes work (0.0 fails for long)
        return torch.tensor(0, device=device, dtype=dtype)

    with open_for_read(path, mode=mode, encoding=encoding) as fileobj:
        return read_dotfile(fileobj, device, dtype)


def read_chrg(
    filepath: PathLike,
    mode: str = "r",
    encoding: str = "utf-8",
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Read a ``.CHRG`` file.

    Parameters
    ----------
    filepath : PathLike
        Path of the ``.CHRG`` file, of a structure file next to it, or of
        their directory.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"r"``.
    encoding : str, optional
        Encoding for file. Defaults to ``"utf-8"``.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : :class:`torch.dtype` | None, optional
        Data type of the tensor. Defaults to ``None``.

    Returns
    -------
    Tensor
        Value stored in the file as tensor, or zero if absent.

    Raises
    ------
    EmptyFileError
        File is empty (at least the first line).
    FormatError
        File does not conform with the expected format.
    """
    return _read_sidecar(
        filepath,
        ".CHRG",
        mode=mode,
        encoding=encoding,
        device=device,
        dtype=dtype,
    )


def read_uhf(
    filepath: PathLike,
    mode: str = "r",
    encoding: str = "utf-8",
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Read a ``.UHF`` file.

    Parameters
    ----------
    filepath : PathLike
        Path of the ``.UHF`` file, of a structure file next to it, or of
        their directory.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"r"``.
    encoding : str, optional
        Encoding for file. Defaults to ``"utf-8"``.
    device : :class:`torch.device` | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : :class:`torch.dtype` | None, optional
        Data type of the tensor. Defaults to ``None``.

    Returns
    -------
    Tensor
        Value stored in the file as tensor, or zero if absent.

    Raises
    ------
    EmptyFileError
        File is empty (at least the first line).
    FormatError
        File does not conform with the expected format.
    """
    return _read_sidecar(
        filepath,
        ".UHF",
        mode=mode,
        encoding=encoding,
        device=device,
        dtype=dtype,
    )


def read_spin(
    filepath: PathLike,
    mode: str = "r",
    encoding: str = "utf-8",
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """
    Read a ``.UHF`` file (alias for :func:`read_uhf`).

    Parameters
    ----------
    filepath : PathLike
        Path of the file or of the directory that contains it, see
        :func:`read_uhf`.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"r"``.
    encoding : str, optional
        Encoding of the file. Defaults to ``"utf-8"``.
    device : torch.device | None, optional
        Device to store the tensor on. Defaults to ``None``.
    dtype : torch.dtype | None, optional
        Data type of the tensor, see :func:`read_uhf`. Defaults to ``None``.

    Returns
    -------
    Tensor
        Number of unpaired electrons.
    """
    return read_uhf(
        filepath,
        mode=mode,
        encoding=encoding,
        device=device,
        dtype=dtype,
    )

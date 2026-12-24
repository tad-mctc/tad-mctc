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
I/O Read: From Path
===================

Turn a reader that takes an open file into one that takes a path.

Example
-------
>>> from tad_mctc.io.read.frompath import create_path_reader
>>> from tad_mctc.io.read.xyz import read_xyz_fileobj
>>> read_xyz = create_path_reader(read_xyz_fileobj)
>>> structure = read_xyz("mol.xyz")  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Protocol, TypeVar

import torch

from ...typing import PathLike
from .._wrap import describe_path_function

__all__ = ["create_path_reader", "open_for_read"]


_PATH_ENTRIES = """\
filepath : PathLike
    Path of the file to read.
mode : str, optional
    Mode in which the file is opened: ``"r"`` (the default) or ``"rt"``.
encoding : str, optional
    Encoding of the file. Defaults to ``"utf-8"``."""
"""What the reader of a path takes instead of ``fileobj``."""

T_co = TypeVar("T_co", covariant=True)
"""What the wrapped reader returns (a `Structure`, a `Tensor`, ...)."""


class ReaderFunction(Protocol[T_co]):
    """A reader that takes an open file."""

    def __call__(
        self,
        fileobj: IO[Any],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> T_co:
        """Read the structure or data in `fileobj`."""


class FileReaderFunction(Protocol[T_co]):
    """A reader that takes a path (see :func:`create_path_reader`)."""

    def __call__(
        self,
        filepath: PathLike,
        mode: str = "r",
        encoding: str = "utf-8",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> T_co:
        """Open `filepath` and read the structure or data in it."""


@contextmanager
def open_for_read(
    filepath: PathLike,
    mode: str = "r",
    encoding: str = "utf-8",
) -> Iterator[IO[Any]]:
    """
    Open an existing file for reading, raising :exc:`FileNotFoundError` with
    a consistent message when the path does not exist.

    Parameters
    ----------
    filepath : PathLike
        Path of the file to open.
    mode : str, optional
        Mode in which the file is opened: ``"r"`` (the default) or ``"rt"``.
    encoding : str, optional
        Encoding of the file. Defaults to ``"utf-8"``.

    Yields
    ------
    IO[Any]
        The open file object.

    Raises
    ------
    FileNotFoundError
        The file specified in ``filepath`` does not exist.
    ValueError
        ``mode`` is not for reading text.
    """
    if mode not in ("r", "rt"):
        raise ValueError(f"Files are read in mode 'r', not in '{mode}'.")

    path = Path(filepath)

    # Check if the file exists
    if not path.exists():
        raise FileNotFoundError(f"The file '{path}' does not exist.")

    with open(path, mode=mode, encoding=encoding) as fileobj:
        yield fileobj


def create_path_reader(
    reader_function: ReaderFunction[T_co],
) -> FileReaderFunction[T_co]:
    """
    Create a reader that opens the file at a path and passes it to
    ``reader_function``, returning whatever that returns.

    Parameters
    ----------
    reader_function : ReaderFunction[T_co]
        The reader that parses the open file.

    Returns
    -------
    FileReaderFunction[T_co]
        A function taking a path, the open ``mode``/``encoding``, ``device``
        and ``dtype``, plus any keyword arguments ``reader_function``
        accepts.
    """

    def read_from_path(
        filepath: PathLike,
        mode: str = "r",
        encoding: str = "utf-8",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> T_co:
        with open_for_read(filepath, mode=mode, encoding=encoding) as fileobj:
            return reader_function(fileobj, device, dtype, **kwargs)

    describe_path_function(
        read_from_path, reader_function, {"fileobj": _PATH_ENTRIES}
    )
    return read_from_path

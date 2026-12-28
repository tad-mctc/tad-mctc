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
I/O Write: To Path
==================

Shared path-opening, overwrite-guard, ``Structure`` normalization, and
path-writer factory helpers used by :mod:`tad_mctc.io.write.writer` and the
format writers.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Protocol, overload

from ...typing import PathLike, Tensor
from .._formats import StructureStreamWriter
from .._wrap import describe_path_function
from ..structure import Structure

__all__ = ["DEFAULT_COORD_FMT", "create_path_writer", "open_for_write"]

DEFAULT_COORD_FMT = "%22.15f"
"""Default printf-style format string for written Cartesian coordinates."""

_PATH_ENTRIES = {
    "fileobj": """\
filepath : PathLike
    Path of the file to write.""",
    "structure": """\
numbers : Structure | Tensor
    Either a :class:`~tad_mctc.io.structure.Structure` or a tensor of
    atomic numbers.
positions : Tensor | None, optional
    Cartesian coordinates (in atomic units) when ``numbers`` is a
    tensor. Omit when passing a ``Structure``.
mode : str, optional
    Mode in which the file is opened. Defaults to ``"w"``.""",
    "fmt": """\
fmt : str, optional
    Format string for the position coordinates. Defaults to
    :data:`~tad_mctc.io.write.topath.DEFAULT_COORD_FMT`.
overwrite : bool, optional
    Allow overwriting an existing file in write mode. Defaults to
    ``False``.
encoding : str, optional
    Encoding of the output file. Defaults to ``"utf-8"``.""",
}
"""What the writer to a path takes instead of ``fileobj`` and ``structure``."""


def to_structure(
    numbers: Structure | Tensor,
    positions: Tensor | None,
) -> Structure:
    """
    Resolve the arguments of a writer into a validated ``Structure``.

    Periodic structures pass through intact so each format writer decides
    whether it supports a unit cell (see :func:`require_molecular`).

    Parameters
    ----------
    numbers : Structure | Tensor
        Either a :class:`~tad_mctc.io.structure.Structure` or a tensor of atomic
        numbers.
    positions : Tensor | None
        Atomic positions in bohr if ``numbers`` is a tensor, else ``None``.

    Returns
    -------
    Structure
        The structure to write.

    Raises
    ------
    TypeError
        If both a ``Structure`` and ``positions`` are passed, or if
        ``numbers`` is a tensor without ``positions``.
    """
    if isinstance(numbers, Structure):
        if positions is not None:
            raise TypeError(
                "Pass either a `Structure` or `(numbers, positions)`, not both."
            )
        return numbers

    if positions is None:
        raise TypeError(
            "`positions` is required when passing an atomic-numbers tensor."
        )

    return Structure(numbers=numbers, positions=positions)


def require_molecular(structure: Structure) -> None:
    """
    Reject periodic structures in writers of molecular formats.

    Parameters
    ----------
    structure : Structure
        Structure to write.

    Raises
    ------
    NotImplementedError
        The structure has a lattice.
    """
    if structure.lattice is not None:
        raise NotImplementedError(
            "Writing periodic structures (with a lattice) is not "
            "implemented yet. Pass `(structure.numbers, "
            "structure.positions)` to write Cartesian coordinates only."
        )


def _check_overwrite(filepath: PathLike, mode: str, overwrite: bool) -> Path:
    """Reject truncating writes to an existing file unless ``overwrite=True``."""
    # "r+" overwrites the beginning of a file and keeps the rest
    if "r" in mode:
        raise ValueError(f"Files are not written in mode '{mode}'.")

    path = Path(filepath)

    # Check if the file already exists
    if "w" in mode and path.exists() and not overwrite:
        raise FileExistsError(
            f"The file '{filepath}' already exists. If you want to "
            "overwrite it, set `overwrite=True`."
        )
    return path


@contextmanager
def open_for_write(
    filepath: PathLike,
    mode: str = "w",
    overwrite: bool = False,
    encoding: str = "utf-8",
) -> Iterator[IO[Any]]:
    """
    Open a file path for writing with a single, consistent overwrite policy.

    Truncating write modes (containing ``"w"``) raise :exc:`FileExistsError`
    when the target already exists unless ``overwrite=True``. Append modes
    (such as ``"a"``) open existing files without requiring ``overwrite=True``.

    Parameters
    ----------
    filepath : PathLike
        Target file path.
    mode : str, optional
        Mode passed to :func:`open`. Defaults to ``"w"``.
    overwrite : bool, optional
        Allow overwriting an existing file in write mode. Defaults to
        ``False``.
    encoding : str, optional
        File encoding (ignored for binary modes). Defaults to ``"utf-8"``.

    Yields
    ------
    IO[Any]
        Writable file handle.

    Raises
    ------
    FileExistsError
        If ``mode`` would overwrite an existing file and ``overwrite`` is
        ``False``.
    ValueError
        If ``mode`` is for reading, which includes ``"r+"``.
    """
    path = _check_overwrite(filepath, mode, overwrite)
    open_kwargs: dict[str, Any] = {} if "b" in mode else {"encoding": encoding}
    with open(path, mode=mode, **open_kwargs) as fileobj:
        yield fileobj


def write_via_buffer(
    filepath: PathLike,
    writer_function: StructureStreamWriter,
    structure: Structure,
    *,
    mode: str = "w",
    overwrite: bool = False,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> None:
    """
    Render a structure in memory before opening the file.

    Checking the overwrite policy up front and buffering the rendered output
    ensures that validation or formatting errors never create empty files or
    leave truncated files on disk, while valid empty writes still create or
    truncate the target file cleanly.

    Parameters
    ----------
    filepath : PathLike
        Path of the file to write.
    writer_function : StructureStreamWriter
        Writer of the format, called with the buffer.
    structure : Structure
        Structure to write.
    mode : str, optional
        Mode in which the file is opened. Defaults to ``"w"``.
    overwrite : bool, optional
        Whether an existing file may be truncated. Defaults to ``False``.
    encoding : str, optional
        Encoding of the file. Defaults to ``"utf-8"``.
    **kwargs : Any
        Additional arguments of ``writer_function``.

    Raises
    ------
    FileExistsError
        The file exists, ``mode`` would truncate it and ``overwrite`` is
        ``False``.
    ValueError
        ``mode`` is for reading or for binary files.
    """
    if "b" in mode:
        raise ValueError(f"Structures are text, but the mode is '{mode}'.")
    _check_overwrite(filepath, mode, overwrite)

    buf = io.StringIO()
    writer_function(buf, structure, **kwargs)

    with open_for_write(
        filepath, mode=mode, overwrite=overwrite, encoding=encoding
    ) as fileobj:
        fileobj.write(buf.getvalue())


class FileWriterFunction(Protocol):
    """Type annotation for a path-level writer function."""

    @overload
    def __call__(
        self,
        filepath: PathLike,
        numbers: Structure,
        positions: None = None,
        *,
        mode: str = "w",
        fmt: str = DEFAULT_COORD_FMT,
        overwrite: bool = False,
        encoding: str = "utf-8",
        **kwargs: Any,
    ) -> None:
        """Write a :class:`Structure` to ``filepath``."""

    @overload
    def __call__(
        self,
        filepath: PathLike,
        numbers: Tensor,
        positions: Tensor,
        mode: str = "w",
        fmt: str = DEFAULT_COORD_FMT,
        overwrite: bool = False,
        encoding: str = "utf-8",
        **kwargs: Any,
    ) -> None:
        """Write ``(numbers, positions)`` tensors to ``filepath``."""


def create_path_writer(
    writer_function: StructureStreamWriter,
) -> FileWriterFunction:
    """
    Create a function that writes a structure (or ``numbers``/``positions``)
    to a file path using a stream-level writer function.

    Parameters
    ----------
    writer_function : StructureStreamWriter
        The function used to write the file contents.

    Returns
    -------
    FileWriterFunction
        A function that validates/resolves the input to a :class:`Structure`,
        opens ``filepath`` via :func:`open_for_write`, and delegates to
        ``writer_function``.
    """

    def write_to_path(
        filepath: PathLike,
        numbers: Structure | Tensor,
        positions: Tensor | None = None,
        mode: str = "w",
        fmt: str = DEFAULT_COORD_FMT,
        overwrite: bool = False,
        encoding: str = "utf-8",
        **kwargs: Any,
    ) -> None:
        structure = to_structure(numbers, positions)
        write_via_buffer(
            filepath,
            writer_function,
            structure,
            mode=mode,
            overwrite=overwrite,
            encoding=encoding,
            fmt=fmt,
            **kwargs,
        )

    describe_path_function(write_to_path, writer_function, _PATH_ENTRIES)
    return write_to_path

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

Shared path-opening, overwrite-guard, geometry-unpacking, and path-writer
factory helpers used by :mod:`tad_mctc.io.write.writer` and the format
writers.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Protocol, overload

from ...typing import PathLike, Tensor
from .._formats import StructureStreamWriter
from ..structure import Structure

__all__ = ["DEFAULT_COORD_FMT", "create_path_writer", "open_for_write"]

DEFAULT_COORD_FMT = "%22.15f"
"""Default printf-style format string for written Cartesian coordinates."""


def unpack_geometry(
    numbers: Structure | Tensor,
    positions: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """
    Resolve either a :class:`~tad_mctc.io.structure.Structure` or a raw
    ``(numbers, positions)`` tensor pair into ``(numbers, positions)``.

    Raises
    ------
    TypeError
        If both a ``Structure`` and ``positions`` are passed, or if
        ``numbers`` is a tensor without ``positions``.
    NotImplementedError
        If a periodic ``Structure`` (carrying a ``lattice``) is passed to a
        writer that only emits molecular Cartesian coordinates.
    """
    if isinstance(numbers, Structure):
        if positions is not None:
            raise TypeError(
                "Pass either a `Structure` or `(numbers, positions)`, not both."
            )
        if numbers.lattice is not None:
            raise NotImplementedError(
                "Writing periodic structures (with a lattice) is not "
                "implemented yet. Pass `(structure.numbers, "
                "structure.positions)` to write Cartesian coordinates only."
            )
        return numbers.numbers, numbers.positions

    if positions is None:
        raise TypeError(
            "`positions` is required when passing an atomic-numbers tensor."
        )
    return numbers, positions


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
        File encoding. Defaults to ``"utf-8"``.

    Yields
    ------
    IO[Any]
        The open file object.

    Raises
    ------
    FileExistsError
        If ``mode`` would overwrite an existing file and ``overwrite`` is
        ``False``.
    """
    path = Path(filepath)
    if "w" in mode and path.exists() and not overwrite:
        raise FileExistsError(
            f"The file '{filepath}' already exists. If you want to "
            "overwrite it, set `overwrite=True`."
        )

    with open(path, mode=mode, encoding=encoding) as fileobj:
        yield fileobj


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
    ) -> None: ...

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
    ) -> None: ...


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
        A function that opens ``filepath`` via :func:`open_for_write` and
        delegates to ``writer_function``.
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
        """
        Write a structure or ``(numbers, positions)`` pair to ``filepath``.

        Parameters
        ----------
        filepath : PathLike
            Destination file path.
        numbers : Structure | Tensor
            Either a :class:`~tad_mctc.io.structure.Structure` or a tensor of
            atomic numbers.
        positions : Tensor | None, optional
            Cartesian coordinates (in atomic units) when ``numbers`` is a
            tensor. Omit when passing a ``Structure``.
        mode : str, optional
            Mode in which the file is opened. Defaults to ``"w"``.
        fmt : str, optional
            Format string for coordinates. Defaults to
            :data:`DEFAULT_COORD_FMT` (``"%22.15f"``).
        overwrite : bool, optional
            Allow overwriting an existing file in write mode. Defaults to
            ``False``.
        encoding : str, optional
            Encoding of the output file. Defaults to ``"utf-8"``.
        **kwargs : Any
            Additional keyword arguments forwarded to the stream writer.
        """
        num, pos = unpack_geometry(numbers, positions)
        with open_for_write(
            filepath, mode=mode, overwrite=overwrite, encoding=encoding
        ) as fileobj:
            writer_function(fileobj, num, pos, fmt=fmt, **kwargs)

    return write_to_path

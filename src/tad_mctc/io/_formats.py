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
I/O Formats (internal)
======================

Single source of truth for structure file formats shared by the general
reader (:mod:`tad_mctc.io.read.reader`) and writer
(:mod:`tad_mctc.io.write.writer`).
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Protocol, cast

import torch

from ..typing import PathLike
from .structure import Structure

__all__: list[str] = []


class StructureStreamReader(Protocol):
    """Protocol for a stream-level structure reader."""

    def __call__(
        self,
        fileobj: IO[Any],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        dtype_int: torch.dtype = torch.long,
        **kwargs: Any,
    ) -> Structure:
        """Read a :class:`Structure` from ``fileobj``."""


class StructureStreamWriter(Protocol):
    """Protocol for a stream-level structure writer."""

    def __call__(
        self,
        fileobj: IO[Any],
        structure: Structure,
        *,
        fmt: str = ...,
    ) -> None:
        """Write ``structure`` to ``fileobj``."""


@dataclass(frozen=True)
class FormatSpec:
    """
    Canonical definition of one structure file format.

    Parameters
    ----------
    name : str
        Canonical short format identifier (e.g. ``"xyz"``, ``"turbomole"``).
    label : str
        Human-readable format label for diagnostic messages.
    extensions : tuple[str, ...]
        Lowercase extensions and explicit ``ftype`` aliases accepted for this
        format.
    filenames : tuple[str, ...]
        Exact lowercase bare filenames (no extension or special full name such
        as ``"coord"``, ``"poscar"``, ``"geometry.in"``) that identify this
        format when ``ftype`` is not given explicitly.
    reader : tuple[str, str] | None
        Lazy ``(relative_module, attr)`` reference to the stream-level reader,
        or ``None`` if reading is not implemented.
    writer : tuple[str, str] | None
        Lazy ``(relative_module, attr)`` reference to the stream-level writer,
        or ``None`` if writing is not implemented.
    """

    name: str
    label: str
    extensions: tuple[str, ...]
    filenames: tuple[str, ...] = ()
    reader: tuple[str, str] | None = None
    writer: tuple[str, str] | None = None


_FORMAT_SPECS: tuple[FormatSpec, ...] = (
    FormatSpec(
        name="xyz",
        label="XYZ",
        extensions=("xyz", "log"),
        reader=(".read.xyz", "read_xyz_fileobj"),
        writer=(".write.xyz", "write_xyz_fileobj"),
    ),
    FormatSpec(
        name="extxyz",
        label="Extended XYZ",
        extensions=("extxyz",),
        reader=(".read.xyz", "read_xyz_fileobj"),
    ),
    FormatSpec(
        name="qm9",
        label="QM9 XYZ",
        extensions=("qm9",),
        reader=(".read.xyz", "read_xyz_qm9_fileobj"),
    ),
    # mctc-lib's `get_filetype` maps both the *extension* ".coord" and the
    # bare *filename* "coord" (no extension) to its `tmol` filetype.
    FormatSpec(
        name="turbomole",
        label="Turbomole",
        extensions=("tmol", "tm", "turbomole", "coord"),
        filenames=("coord",),
        reader=(".read.turbomole", "read_turbomole_fileobj"),
        writer=(".write.turbomole", "write_turbomole_fileobj"),
    ),
    FormatSpec(
        name="aims",
        label="FHI-aims",
        extensions=("aims",),
        filenames=("geometry.in",),
        reader=(".read.aims", "read_aims_fileobj"),
    ),
    FormatSpec(
        name="mol",
        label="MDL Molfile",
        extensions=("mol",),
        reader=(".read.ctfile", "read_molfile_fileobj"),
    ),
    FormatSpec(
        name="sdf",
        label="MDL SDF",
        extensions=("sdf",),
        reader=(".read.ctfile", "read_sdf_fileobj"),
    ),
    FormatSpec(
        name="gen",
        label="DFTB+ genFormat",
        extensions=("gen",),
        reader=(".read.genformat", "read_genformat_fileobj"),
    ),
    FormatSpec(
        name="pdb",
        label="PDB",
        extensions=("pdb",),
        reader=(".read.pdbfile", "read_pdb_fileobj"),
    ),
    FormatSpec(
        name="qchem",
        label="Q-Chem",
        extensions=("qchem",),
        reader=(".read.qchem", "read_qchem_fileobj"),
    ),
    FormatSpec(
        name="vasp",
        label="VASP",
        extensions=("poscar", "contcar", "vasp"),
        filenames=("poscar", "contcar"),
        reader=(".read.vasp", "read_poscar_fileobj"),
    ),
    FormatSpec(
        name="crystal",
        label="CRYSTAL",
        extensions=("crystal",),
    ),
    FormatSpec(
        name="gaussian",
        label="Gaussian",
        extensions=("ein", "gaussian"),
        reader=(".read.gaussian", "read_gaussian_fileobj"),
    ),
    FormatSpec(
        name="qcschema",
        label="QCSchema",
        extensions=("qcschema", "qcjson"),
        reader=(".read.qcschema", "read_qcschema_fileobj"),
    ),
    FormatSpec(
        name="json",
        label="JSON",
        extensions=("json",),
        reader=(".read.json", "read_json_fileobj"),
    ),
    FormatSpec(
        name="pymatgen",
        label="Pymatgen JSON",
        extensions=("pmgjson", "pymatgen"),
        reader=(".read.pymatgen", "read_pymatgen_fileobj"),
    ),
    FormatSpec(
        name="cjson",
        label="Chemical JSON",
        extensions=("cjson",),
        reader=(".read.cjson", "read_cjson_fileobj"),
    ),
)


@lru_cache(maxsize=1)
def _registry() -> tuple[dict[str, FormatSpec], dict[str, FormatSpec]]:
    """Build and cache the extension and filename lookup tables."""
    by_ext: dict[str, FormatSpec] = {}
    by_name: dict[str, FormatSpec] = {}
    for spec in _FORMAT_SPECS:
        for ext in spec.extensions:
            if ext in by_ext:
                raise RuntimeError(f"Duplicate format extension {ext!r}.")
            by_ext[ext] = spec
        for fname in spec.filenames:
            if fname in by_name:
                raise RuntimeError(f"Duplicate format filename {fname!r}.")
            by_name[fname] = spec

    return by_ext, by_name


@lru_cache(maxsize=None)
def _load_entry(module: str, attr: str) -> Any:
    """Lazily import a single format reader or writer callable."""
    return getattr(importlib.import_module(module, __package__), attr)


def _source_name(
    filepath: PathLike | None = None, fileobj: IO[Any] | None = None
) -> str | None:
    """
    Extract a filename string from ``filepath`` or ``fileobj.name``,
    returning ``None`` for nameless streams (e.g. ``io.StringIO``) or
    integer file descriptors.
    """
    if filepath is not None:
        return os.fspath(filepath)
    if fileobj is not None:
        raw = getattr(fileobj, "name", None)
        if isinstance(raw, (str, os.PathLike)):
            return os.fspath(raw)
    return None


def resolve_format(
    ftype: str | None = None,
    *,
    filepath: PathLike | None = None,
    fileobj: IO[Any] | None = None,
) -> FormatSpec:
    """
    Resolve the :class:`FormatSpec` of a file.

    An explicit ``ftype`` always takes precedence over the filename; bare
    filenames (``coord``, ``geometry.in``, ``POSCAR``, ``CONTCAR``) are only
    consulted when inferring the format.

    Parameters
    ----------
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from the filename, like
        an empty string.
    filepath : PathLike | None, optional
        Path of the file. Defaults to ``None``.
    fileobj : IO[Any] | None, optional
        Open file, whose ``name`` is used if ``filepath`` is not given. Defaults
        to ``None``.

    Returns
    -------
    FormatSpec
        Description of the format.

    Raises
    ------
    ValueError
        If ``ftype`` is unknown, the filename does not match any registered
        format, or no filename is available on the stream.
    """
    by_ext, by_name = _registry()
    source = _source_name(filepath, fileobj)

    if ftype is not None and ftype != "":
        key = ftype.casefold()
        spec = by_ext.get(key) or by_name.get(key)
        if spec is not None:
            return spec
        target = source if source is not None else repr(fileobj)
        raise ValueError(f"Unknown filetype '{ftype}' in '{target}'.")

    if source is not None:
        path = Path(source)
        fname = path.name.casefold()
        if fname in by_name:
            return by_name[fname]
        suffix = path.suffix.casefold().lstrip(".")
        if suffix and suffix in by_ext:
            return by_ext[suffix]
        raise ValueError(f"Unknown filetype '{suffix}' in '{fname}'.")

    raise ValueError(
        "Cannot infer filetype from a stream without a filename; "
        "pass `ftype` explicitly."
    )


def resolve_reader(
    ftype: str | None = None,
    *,
    filepath: PathLike | None = None,
    fileobj: IO[Any] | None = None,
) -> StructureStreamReader:
    """
    Resolve the stream reader of a format.

    Parameters
    ----------
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from the filename.
    filepath : PathLike | None, optional
        Path of the file. Defaults to ``None``.
    fileobj : IO[Any] | None, optional
        Open file, whose ``name`` is used if ``filepath`` is not given. Defaults
        to ``None``.

    Returns
    -------
    StructureStreamReader
        The reader function.

    Raises
    ------
    ValueError
        The file type is unknown or cannot be inferred.
    NotImplementedError
        The file type is recognized, but no reader is available.
    """
    spec = resolve_format(ftype, filepath=filepath, fileobj=fileobj)
    if spec.reader is None:
        shown = ftype if ftype else spec.name
        raise NotImplementedError(
            f"Filetype '{shown}' ({spec.label}) recognized but no reader "
            "available."
        )
    return cast(StructureStreamReader, _load_entry(*spec.reader))


def resolve_writer(
    ftype: str | None = None,
    *,
    filepath: PathLike | None = None,
    fileobj: IO[Any] | None = None,
) -> StructureStreamWriter:
    """
    Resolve the stream writer of a format.

    Parameters
    ----------
    ftype : str | None, optional
        File type. Defaults to ``None``, i.e., inferred from the filename.
    filepath : PathLike | None, optional
        Path of the file. Defaults to ``None``.
    fileobj : IO[Any] | None, optional
        Open file, whose ``name`` is used if ``filepath`` is not given. Defaults
        to ``None``.

    Returns
    -------
    StructureStreamWriter
        The writer function.

    Raises
    ------
    ValueError
        The file type is unknown or cannot be inferred.
    NotImplementedError
        The file type is recognized, but no writer is available.
    """
    spec = resolve_format(ftype, filepath=filepath, fileobj=fileobj)
    if spec.writer is None:
        shown = ftype if ftype else spec.name
        raise NotImplementedError(
            f"Filetype '{shown}' ({spec.label}) recognized but no writer "
            "available."
        )
    return cast(StructureStreamWriter, _load_entry(*spec.writer))

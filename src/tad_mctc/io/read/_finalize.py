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
I/O Read: Finalize (internal)
=============================

The steps every structure reader shares around its format-specific parsing:
resolving the float/integer tensor options before parsing, validating the
parsed geometry, and assembling a single :class:`~tad_mctc.io.structure.Structure`.
Not part of the public API; each reader imports these directly.
"""

from __future__ import annotations

import inspect
from typing import IO, Any

import torch

from ...typing import DD, Tensor
from ..checks.structure import content_checks, deflatable_check
from ..structure import Structure, structure_check

__all__: list[str] = []

# Derived directly from `deflatable_check`'s keyword-only parameters so this
# module never duplicates or drifts from `io.checks.structure`.
_READER_OPTIONS: frozenset[str] = frozenset(
    name
    for name, param in inspect.signature(deflatable_check).parameters.items()
    if param.kind is inspect.Parameter.KEYWORD_ONLY
)


def resolve_dd(
    device: torch.device | None,
    dtype: torch.dtype | None,
    dtype_int: torch.dtype,
) -> tuple[DD, DD]:
    """
    Tensor options for a reader's float and integer tensors.

    Parameters
    ----------
    device : :class:`torch.device` | None
        Device to store the tensors on.
    dtype : :class:`torch.dtype` | None
        Floating point data type. ``None`` resolves to ``torch.double``.
    dtype_int : :class:`torch.dtype`
        Integer data type.

    Returns
    -------
    tuple[DD, DD]
        Options for float tensors and for integer tensors.
    """
    dd: DD = {
        "device": device,
        "dtype": dtype if dtype is not None else torch.double,
    }
    ddi: DD = {"device": device, "dtype": dtype_int}
    return dd, ddi


def _check_content(
    numbers: Tensor,
    positions: Tensor,
    fileobj: IO[Any],
    options: dict[str, Any],
) -> Tensor:
    """
    Check the atomic numbers of one structure and its positions for a clash
    with the padding value.

    ``options`` are the keyword arguments of
    :func:`~tad_mctc.io.checks.deflatable_check`. Returns the positions, or a
    copy of them if the check may shift them.
    """
    unknown = sorted(set(options) - _READER_OPTIONS)
    if unknown:
        raise TypeError(
            f"Unknown reader option(s): {unknown}. The reader options are "
            f"{sorted(_READER_OPTIONS)}. The interatomic distance check "
            "needs the whole structure: pass `check_coldfusion=True` to "
            "`read`/`read_structure`, or call "
            "`tad_mctc.io.checks.coldfusion_check` on the structure."
        )

    content_checks(numbers, allow_batched=False)

    # The check shifts in place, but the tensor belongs to the caller.
    if options.get("shift_for_last", False):
        positions = positions.clone()
    deflatable_check(positions, fileobj, **options)

    return positions


def finalize_geometry(
    numbers: Tensor,
    positions: Tensor,
    fileobj: IO[Any],
    options: dict[str, Any],
) -> Tensor:
    """
    Validate a single parsed geometry frame.

    Used by the multi-frame XYZ reader before packing; single-structure readers
    use :func:`finalize_structure` so that ``structure_check`` runs only once.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers of shape ``(nat,)``.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    options : dict[str, Any]
        Reader options, the keyword arguments of
        :func:`~tad_mctc.io.checks.deflatable_check`.

    Returns
    -------
    Tensor
        The positions; a shifted copy if ``shift_for_last`` resolves a clash.

    Raises
    ------
    TypeError
        A key of ``options`` is not a reader option.
    RuntimeError
        A tensor has the wrong shape.
    StructureError
        An atomic number is invalid, or the positions clash with the padding
        value and ``raise_padding_exception`` is set.
    """
    structure_check(numbers, positions, allow_batched=False)

    return _check_content(numbers, positions, fileobj, options)


def finalize_structure(
    numbers: Tensor,
    positions: Tensor,
    fileobj: IO[Any],
    options: dict[str, Any],
    *,
    charge: float | None = None,
    uhf: int | None = None,
    lattice: Tensor | None = None,
    periodic: Tensor | None = None,
    bonds: Tensor | None = None,
    bond_orders: Tensor | None = None,
) -> Structure:
    """
    Validate a single parsed structure and assemble :class:`Structure` once.

    Runs :func:`~tad_mctc.io.structure.structure_check` once (inside
    :class:`Structure`), fills an all-``True`` ``periodic`` mask whenever
    ``lattice`` is given without ``periodic`` (via ``Structure._normalize``),
    and validates element numbers and padding clashes.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers of shape ``(nat,)``.
    positions : Tensor
        Cartesian coordinates of shape ``(nat, 3)``.
    fileobj : IO[Any]
        The file-like object that is read (only for error messages).
    options : dict[str, Any]
        Reader options, the keyword arguments of
        :func:`~tad_mctc.io.checks.deflatable_check`. They come from the user
        and thus stay separate from what the reader found in the file.
    charge : float | None, optional
        Total charge. Defaults to ``None``, for a file that states none.
    uhf : int | None, optional
        Number of unpaired electrons. Defaults to ``None``, for a file that
        states none.
    lattice : Tensor | None, optional
        Lattice vectors as rows, shape ``(3, 3)``. Defaults to ``None``.
    periodic : Tensor | None, optional
        Boolean periodicity mask of shape ``(3,)``. Defaults to ``None``.
    bonds : Tensor | None, optional
        Bonded atom pairs, see :class:`~tad_mctc.io.structure.Structure`.
        Defaults to ``None``.
    bond_orders : Tensor | None, optional
        Order of each bond, see :class:`~tad_mctc.io.structure.Structure`.
        Defaults to ``None``.

    Returns
    -------
    Structure
        The validated structure.

    Raises
    ------
    TypeError
        A key of ``options`` is not a reader option.
    RuntimeError
        A tensor has the wrong shape, or ``numbers`` is batched.
    StructureError
        An atomic number is invalid, or the positions clash with the padding
        value and ``raise_padding_exception`` is set.
    """
    # The charge is a real number like the positions, the number of unpaired
    # electrons an integer like the atomic numbers.
    structure = Structure(
        numbers=numbers,
        positions=positions,
        charge=None if charge is None else positions.new_tensor(charge),
        uhf=None if uhf is None else numbers.new_tensor(uhf),
        lattice=lattice,
        periodic=periodic,
        bonds=bonds,
        bond_orders=bond_orders,
    )
    if structure.numbers.ndim != 1:
        raise RuntimeError(
            "Expected unbatched 1D `numbers` from a single-structure reader, "
            f"got shape {tuple(structure.numbers.shape)}."
        )

    checked_positions = _check_content(
        structure.numbers, structure.positions, fileobj, options
    )
    if checked_positions is structure.positions:
        return structure

    return structure.replace(positions=checked_positions)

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


def _reject_unknown_options(extra: dict[str, Any]) -> None:
    if not extra:
        return
    unknown = sorted(extra)
    raise TypeError(
        f"Unknown reader option(s): {unknown}. The reader options are "
        f"{sorted(_READER_OPTIONS)}. The interatomic distance check "
        "needs the whole structure: pass `check_coldfusion=True` to "
        "`read`/`read_structure`, or call "
        "`tad_mctc.io.checks.coldfusion_check` on the structure."
    )


def finalize_geometry(
    numbers: Tensor,
    positions: Tensor,
    fileobj: IO[Any],
    *,
    padding_value: float | int = 0,
    raise_padding_exception: bool = False,
    raise_padding_warning: bool = True,
    shift_for_last: bool = False,
    shift_value: float | int = 1.0,
    **extra: Any,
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
    padding_value : float | int, optional
        Padding value the positions are checked against. Defaults to ``0``.
    raise_padding_exception : bool, optional
        Raise if the positions clash with the padding value. Defaults to
        ``False``.
    raise_padding_warning : bool, optional
        Warn if the positions clash with the padding value. Defaults to
        ``True``.
    shift_for_last : bool, optional
        Shift the positions by ``shift_value`` if they clash with the padding
        value. Defaults to ``False``.
    shift_value : float | int, optional
        Constant added to the positions. Defaults to ``1.0``.
    **extra : Any
        Unknown reader options, which are rejected.

    Returns
    -------
    Tensor
        The positions; a shifted copy if ``shift_for_last`` resolves a clash.

    Raises
    ------
    TypeError
        A keyword argument is not a reader option.
    RuntimeError
        A tensor has the wrong shape.
    StructureError
        An atomic number is invalid, or the positions clash with the padding
        value and ``raise_padding_exception`` is set.
    """
    _reject_unknown_options(extra)
    structure_check(numbers, positions, allow_batched=False)
    content_checks(numbers, allow_batched=False)

    checked_positions = positions.clone() if shift_for_last else positions
    deflatable_check(
        checked_positions,
        fileobj,
        padding_value=padding_value,
        raise_padding_exception=raise_padding_exception,
        raise_padding_warning=raise_padding_warning,
        shift_for_last=shift_for_last,
        shift_value=shift_value,
    )
    return checked_positions


def finalize_structure(
    numbers: Tensor,
    positions: Tensor,
    fileobj: IO[Any],
    *,
    lattice: Tensor | None = None,
    periodic: Tensor | None = None,
    bonds: Tensor | None = None,
    bond_orders: Tensor | None = None,
    padding_value: float | int = 0,
    raise_padding_exception: bool = False,
    raise_padding_warning: bool = True,
    shift_for_last: bool = False,
    shift_value: float | int = 1.0,
    **extra: Any,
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
    padding_value : float | int, optional
        Padding value the positions are checked against. Defaults to ``0``.
    raise_padding_exception : bool, optional
        Raise if the positions clash with the padding value. Defaults to
        ``False``.
    raise_padding_warning : bool, optional
        Warn if the positions clash with the padding value. Defaults to
        ``True``.
    shift_for_last : bool, optional
        Shift the positions by ``shift_value`` if they clash with the padding
        value. Defaults to ``False``.
    shift_value : float | int, optional
        Constant added to the positions. Defaults to ``1.0``.
    **extra : Any
        Unknown reader options, which are rejected.

    Returns
    -------
    Structure
        The validated structure.

    Raises
    ------
    TypeError
        A keyword argument is not a reader option.
    RuntimeError
        A tensor has the wrong shape, or ``numbers`` is batched.
    StructureError
        An atomic number is invalid, or the positions clash with the padding
        value and ``raise_padding_exception`` is set.
    """
    _reject_unknown_options(extra)

    structure = Structure(
        numbers=numbers,
        positions=positions,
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

    content_checks(structure.numbers, allow_batched=False)

    checked_positions = (
        structure.positions.clone() if shift_for_last else structure.positions
    )
    deflatable_check(
        checked_positions,
        fileobj,
        padding_value=padding_value,
        raise_padding_exception=raise_padding_exception,
        raise_padding_warning=raise_padding_warning,
        shift_for_last=shift_for_last,
        shift_value=shift_value,
    )

    if shift_for_last:
        return structure.replace(positions=checked_positions)

    return structure

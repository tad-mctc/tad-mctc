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
I/O Checks: Structure
=====================

This module contains various checkers for the structure that is read/written.

In particular,the following checks can be done:
- coldfusion_check (interatomic distances)
- content_checks (atomic numbers)
- deflatable_check (clash between padding and coordinates)

Note
----
The check `deflatable_check` attempts to catch cases, in which the padding
value (default: 0) is the same as a triple of atomic positions, which would
obscure the distinction between padding and actual atomic positions in batched
calculations. This primarily occurs for single atoms, which are usually placed
at the origin.
The behavior of this check is best controlled through keyword arguments of the
respective readers. The available keyword arguments are:
- padding_value (`float | int`, default: 0): Value for padding used in check
- raise_padding_exception (`bool`, default: False): Raise an exception (or just
a warning)
- raise_padding_warning (`bool`, default: True): Raise a warning
- shift_for_last (`bool`, default: False): Automatically shift all positions by
a constant if a clash is detected
- shift_value (`float | int`, default: 1.0): Constant for shift.

For more details and examples, check `test/test_io/test_deflatable.py`.

`coldfusion_check` takes a whole `Structure`, so that it can include
periodic images. `read_structure` runs it once on the structure it read when
called with `check_coldfusion=True`.
"""

from __future__ import annotations

from typing import IO, Any, NoReturn

import torch

from ...autograd.checks import is_functorch_tensor
from ...batch import deflate, real_pairs
from ...data import pse
from ...exceptions import StructureError, StructureWarning
from ...typing import DD, Tensor
from ..structure import Structure, dimension_check, structure_check

__all__ = [
    "coldfusion_check",
    "coldfusion_uses_neighborlist",
    "content_checks",
    "deflatable_check",
    "dimension_check",
    "structure_check",
]

# Below this interatomic distance (Bohr), atoms are considered fused. Real
# bonds never go this short (H-H, the shortest, is ~1.4 Bohr). It also has to
# clear the noise floor of the default (mm-based) `cdist` mode used below,
# which grows with distance from the origin -- in float32, that floor is
# still a few times below 0.5 for positions within ~300 Bohr of the origin,
# but keep this in mind for very large or far-shifted structures.
_COLDFUSION_THRESHOLD = 0.5

# Molecules are checked by comparing all pairs as long as the distance
# matrix, ``(..., nat, nat)`` over the whole batch, holds no more entries
# than that of one molecule of this many atoms: within 8 MiB (float64). A
# single molecule of up to this size, or a batch of small ones, qualifies;
# a long trajectory of them does not. The dense check takes a few
# milliseconds at most, while the neighbour list's first use on CPU loads
# (about 0.2 s) or even compiles (several seconds) the native extension,
# which a small molecule read with `check_coldfusion=True` should not pay.
# Beyond this size the neighbour list wins: 30x faster at 4000 atoms, and
# it needs memory only for the pairs within the cutoff.
_COLDFUSION_DENSE_MAX_ATOMS = 1024

# Pairs checked at once by the neighbour-list form of the check: bounds the
# `int64` widening of the stored indices and the pair-sized temporaries.
_COLDFUSION_PAIR_BLOCK = 4_000_000


def coldfusion_check(
    structure: Structure,
    *,
    threshold: Tensor | float | int | None = None,
    cutoff: float = 2.0,
) -> bool | NoReturn:
    """
    Check that no two atoms are closer than ``threshold`` (no fusion of
    atoms), periodic images included.

    A cell, a batch of cells, or a large molecule is checked through a
    neighbour list (:func:`.build_neighborlist`): only pairs within
    ``cutoff`` can be closer than ``threshold``, so this is O(nat) instead
    of O(nat^2), and a cell's list holds each atom's periodic images, so a
    contact across the cell boundary is caught too. The same holds for a
    molecule, or a batch of molecules, whose all-pairs distance matrix
    would exceed that of :data:`_COLDFUSION_DENSE_MAX_ATOMS` atoms. Anything
    smaller compares all pairs directly instead.

    Skipped inside ``torch.func.vmap``/``jacrev``, which do not allow
    data-dependent control flow.

    Parameters
    ----------
    structure : Structure
        The system(s) to check. ``numbers == 0`` marks padding, which is
        never compared.
    threshold : Tensor | float | int | None, optional
        Smallest acceptable interatomic distance (Bohr). Defaults to
        `None`, which resolves to `_COLDFUSION_THRESHOLD` (`0.5`).
    cutoff : float, optional
        Real-space cutoff (Bohr) of the neighbour search that narrows down
        the candidate pairs. Raised internally to ``threshold`` if
        smaller, so no violation is ever missed. Defaults to ``2.0``, well
        past the default ``threshold`` and below real bonding distances,
        keeping the search sparse. Unused where all pairs are compared
        directly.

    Returns
    -------
    bool
        ``True`` if no two atoms are too close.

    Raises
    ------
    StructureError
        Interatomic distances are too close.
    """
    numbers, positions = structure.numbers, structure.positions

    # vmap does not allow data-dependent control flow
    if is_functorch_tensor(numbers) or is_functorch_tensor(positions):
        return True

    dd: DD = {"device": positions.device, "dtype": positions.dtype}

    if threshold is None:
        threshold = torch.tensor(_COLDFUSION_THRESHOLD, **dd)
    elif not isinstance(threshold, Tensor):
        threshold = torch.tensor(threshold, **dd)

    if coldfusion_uses_neighborlist(structure):
        _coldfusion_check_sparse(structure, threshold, cutoff)
        return True

    # Default (mm-based) `cdist` mode: faster, but loses precision on
    # nearby points whose coordinates are far from the origin (see the
    # comment above `_COLDFUSION_THRESHOLD` for why that is fine here).
    mask = real_pairs(numbers, mask_diagonal=True)
    pairwise = torch.cdist(positions, positions)
    distances = torch.where(mask, pairwise, torch.tensor(1e100, **dd))

    # Check if any distance below the threshold is found
    if torch.any((distances < threshold) & mask):
        raise StructureError("Too close interatomic distances found")

    return True


def coldfusion_uses_neighborlist(structure: Structure) -> bool:
    """
    Whether :func:`coldfusion_check` searches ``structure`` with a
    neighbour list: a cell or batch of cells, or molecules whose all-pairs
    distance matrix has more than :data:`_COLDFUSION_DENSE_MAX_ATOMS` ``**
    2`` entries. Lets a caller (such as the command line) know whether the
    check will trigger a neighbour-list search.
    """
    if structure.lattice is not None:
        return True
    numbers = structure.numbers
    dense_entries = numbers.numel() * numbers.shape[-1]
    return dense_entries > _COLDFUSION_DENSE_MAX_ATOMS**2


def _coldfusion_check_sparse(
    structure: Structure, threshold: Tensor, cutoff: float
) -> None | NoReturn:
    """
    The neighbour-list form of :func:`coldfusion_check`, for a single
    structure or a batch, of cells or molecules.
    """
    from ...neighbor import PairGeometry, build_neighborlist

    effective_cutoff = max(cutoff, float(threshold))
    nbl = build_neighborlist(structure, effective_cutoff)

    idx_i, idx_j, shift = nbl.real_entries()
    geometry = PairGeometry.from_structure(structure)
    # In blocks, so that the pair-sized temporaries of the distances (and,
    # before PyTorch 2.8, the widening to `int64`) stay bounded for a large
    # list.
    for start in range(0, idx_i.shape[0], _COLDFUSION_PAIR_BLOCK):
        stop = start + _COLDFUSION_PAIR_BLOCK
        distance_squared = geometry.distance_squared(
            idx_i[start:stop],
            idx_j[start:stop],
            shift[start:stop],
        )

        if torch.any(distance_squared < threshold * threshold):
            raise StructureError("Too close interatomic distances found")

    return None


def content_checks(
    numbers: Tensor,
    max_element: int = pse.MAX_ELEMENT,
    allow_batched: bool = True,
) -> bool | NoReturn:
    """
    Check the atomic numbers tensor for valid element range.

    Raises on failure, so call it as a plain statement: wrapping it in
    ``assert`` would skip the check under ``python -O``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``(..., nat)``.
    max_element : int, optional
        Maximum atomic number allowed. Defaults to
        :data:`tad_mctc.data.pse.MAX_ELEMENT`.
    allow_batched : bool, optional
        Allow batched tensors (atomic number 0 as padding). Defaults to
        ``True``.

    Returns
    -------
    bool
        ``True`` if content is correct.

    Raises
    ------
    StructureError
        Atomic number too large or too small.
    """
    if not is_functorch_tensor(numbers):
        if numbers.max() > max_element:
            raise StructureError(
                f"Atomic number larger than {max_element} found."
            )

        if allow_batched is False and numbers.min() < 1:
            raise StructureError(
                "Atomic number smaller than 1 found. This may indicate "
                "residual padding. Remove before writing to file."
            )

    return True


def deflatable_check(
    positions: Tensor,
    fileobj: IO[Any] | None = None,
    *,
    padding_value: float | int = 0,
    raise_padding_exception: bool = False,
    raise_padding_warning: bool = True,
    shift_for_last: bool = False,
    shift_value: float | int = 1.0,
) -> bool | NoReturn:
    """
    Check for the last coordinate being at the origin as this might clash with
    padding.

    Raises on failure (with ``raise_padding_exception=True``), so call it as
    a plain statement: wrapping it in ``assert`` would skip the check under
    ``python -O``. With ``shift_for_last=True``, a clash shifts
    ``positions`` in place.

    Parameters
    ----------
    positions : Tensor
        A 2D tensor of shape ``(nat, 3)`` containing atomic positions.
    fileobj : IO[Any] | None, optional
        The file-like object from which is read (only for printing).
    padding_value : float | int, optional
        Value for padding used in check. Defaults to ``0``.
    raise_padding_exception : bool, optional
        Raise :exc:`StructureError` on clash. Defaults to ``False``.
    raise_padding_warning : bool, optional
        Issue :exc:`StructureWarning` on clash. Defaults to ``True``.
    shift_for_last : bool, optional
        Shift all positions in place by ``shift_value`` on clash. Defaults to
        ``False``.
    shift_value : float | int, optional
        Constant added to ``positions`` when ``shift_for_last=True``.
        Defaults to ``1.0``.

    Returns
    -------
    bool
        ``True`` if content is correct.

    Raises
    ------
    StructureError
        Padding clashes with coordinates and ``raise_padding_exception=True``.
    """
    # do not deflate the coordinate axis (all z-coordinates could be zero)
    dpos = deflate(positions, value=padding_value, axis=1)
    if dpos.shape != positions.shape:
        msg = (
            f"The position tensor from '{fileobj}' cannot handle the padding "
            f"value '{padding_value}'. This commonly occurs for zero-padding "
            "if the last atom is in the origin."
        )

        if raise_padding_exception:
            raise StructureError(msg)

        if shift_for_last:
            positions += shift_value
            return True

        if raise_padding_warning:
            # pylint: disable=import-outside-toplevel
            from warnings import warn

            warn(msg, StructureWarning)

    return True

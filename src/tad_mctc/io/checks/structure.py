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

from typing import IO, TYPE_CHECKING, Any, NoReturn

import torch

from ...autograd.checks import is_functorch_tensor
from ...batch import deflate
from ...data import pse
from ...exceptions import StructureError, StructureWarning
from ...typing import DD, Tensor
from ..structure import Structure, dimension_check, structure_check

if TYPE_CHECKING:
    from ...neighbor import SearchKernelName

__all__ = [
    "coldfusion_check",
    "coldfusion_uses_native",
    "content_checks",
    "deflatable_check",
    "dimension_check",
    "structure_check",
]

# Below this interatomic distance (Bohr), atoms are considered fused. Real
# bonds never go this short (H-H, the shortest, is ~1.4 Bohr).
_COLDFUSION_THRESHOLD = 0.5

# Tiny non-periodic molecules (at most this many atoms across the batch) use
# `distance_kernel="broadcast"` so checking them never loads (about 0.2 s) or
# JIT-compiles (several seconds) the native CPU extension or CUDA Triton pair
# filter. Up to this size the broadcast filter takes ~1-2 ms; beyond it, or
# for periodic cells, automatic kernel selection wins.
_COLDFUSION_BROADCAST_MAX_ATOMS = 256

# Pairs checked at once when evaluating squared distances: bounds the
# `int64` widening of the stored indices and the pair-sized temporaries.
_COLDFUSION_PAIR_BLOCK = 4_000_000


def _coldfusion_distance_kernel(
    structure: Structure,
) -> SearchKernelName | None:
    """Return ``"broadcast"`` for tiny non-periodic molecules, else ``None``."""
    if (
        structure.lattice is None
        and structure.numbers.numel() <= _COLDFUSION_BROADCAST_MAX_ATOMS
    ):
        return "broadcast"

    return None


def coldfusion_uses_native(structure: Structure) -> bool:
    """
    Whether :func:`coldfusion_check` may dispatch to the native CPU
    neighbour-list extension for ``structure``.

    Tiny non-periodic molecules (at most
    :data:`_COLDFUSION_BROADCAST_MAX_ATOMS` atoms across the batch) use
    ``distance_kernel="broadcast"`` so checking them never loads or compiles
    the native extension. Larger molecules and periodic cells use automatic
    kernel selection.

    Parameters
    ----------
    structure : Structure
        Structure to be checked.

    Returns
    -------
    bool
        ``True`` if the check may load the extension.
    """
    return (
        structure.positions.device.type == "cpu"
        and _coldfusion_distance_kernel(structure) is None
    )


def coldfusion_check(
    structure: Structure,
    *,
    threshold: Tensor | float | int | None = None,
    cutoff: float = 2.0,
) -> bool | NoReturn:
    """
    Check that no two atoms are closer than ``threshold`` (no fusion of
    atoms), periodic images included.

    Always searches through a neighbour list (:func:`.build_neighborlist`),
    so cost is O(nat) and periodic contacts across cell boundaries are caught
    uniformly. Tiny non-periodic molecules (at most
    :data:`_COLDFUSION_BROADCAST_MAX_ATOMS` atoms) use
    ``distance_kernel="broadcast"`` to avoid native/Triton startup overhead;
    larger systems and periodic cells use automatic kernel selection.

    Skipped inside ``torch.func.vmap``/``jacrev``, which do not allow
    data-dependent control flow.

    Parameters
    ----------
    structure : Structure
        The system(s) to check. ``numbers == 0`` marks padding, which is
        never compared.
    threshold : Tensor | float | int | None, optional
        Smallest acceptable interatomic distance (Bohr). Defaults to
        ``None``, which resolves to ``_COLDFUSION_THRESHOLD`` (``0.5``).
    cutoff : float, optional
        Real-space cutoff (Bohr) of the neighbour search that narrows down
        the candidate pairs. Raised internally to ``threshold`` if
        smaller, so no violation is ever missed. Defaults to ``2.0``, well
        past the default ``threshold`` and below real bonding distances,
        keeping the search sparse.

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

    threshold_value = float(threshold)
    if threshold_value <= 0.0:
        return True

    from ...neighbor import PairGeometry, build_neighborlist

    effective_cutoff = max(cutoff, threshold_value)
    nbl = build_neighborlist(
        structure,
        effective_cutoff,
        distance_kernel=_coldfusion_distance_kernel(structure),
    )

    idx_i, idx_j, shift = nbl.real_entries()
    geometry = PairGeometry.from_structure(structure)
    threshold_sq = threshold * threshold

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

        # Check if any distance below the threshold is found
        if torch.any(distance_squared < threshold_sq):
            raise StructureError("Too close interatomic distances found")

    return True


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
    if not is_functorch_tensor(numbers) and numbers.numel() > 0:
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

        # raise exception
        if raise_padding_exception:
            raise StructureError(msg)

        # shift all atoms
        if shift_for_last:
            positions += shift_value
            return True

        # issue warning
        if raise_padding_warning:
            # pylint: disable=import-outside-toplevel
            from warnings import warn

            warn(msg, StructureWarning)

    return True

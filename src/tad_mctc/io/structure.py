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
I/O: Structure
==============

`Structure` is the one representation of an atomic structure this library
passes around -- species, positions, and optionally charge, unpaired
electron count, a periodic unit cell, and bond connectivity. It lives
here, under `io`,
mirroring mctc-lib's own layout: `structure_type` is defined in
`mctc-lib/src/mctc/io/structure.f90`, a plain data holder with fields
only, while behaviour (distances, coordination number, ...) lives as free
procedures in sibling modules outside `io` (`properties.general`,
`ncoord.common`) that take a `Structure`'s tensors as arguments rather
than as bound methods.

`Structure` is a validating, immutable container, matching s-dftd3's own
Python binding (`dftd3.interface.Structure`): construction runs
:func:`structure_check` and raises on a malformed field, and
the instance cannot be mutated afterwards -- `.to()`/`.type()` return a
new instance instead (conversion runs no checks).

Pytree behaviour and the vmap constraint
----------------------------------------
`Structure` is a :class:`~tad_mctc.tree.Node`, so it is registered as a
pytree and can be passed directly through `torch.func.vmap`,
`torch.func.jacrev` and `torch.compile`. The fields holding a tensor are
the leaves; an absent optional field (``None``) is part of the tree
structure, not a leaf -- exactly mirroring how a plain dict's key set, not
a `None` value, is what makes a key "absent".

One consequence carries over from the dict analogy: every element of a
batch passed through `vmap` must agree on which optional fields are
set, the same way stacking a batch of dicts requires the same key set
in each one. Mixing, say, one structure with `lattice` and one without in
the same batched call is not supported.

Batches
-------
A batch of structures has one leading dimension: ``numbers`` of shape
``(batch, nat)``, zero-padded to the largest structure (see
:func:`pack_structures`). There is never more than one batch dimension; the
constructor rejects more, and so does every function that handles a batch
itself. Several batch dimensions would only move bookkeeping into each of
these functions; flatten them into one instead. :func:`tad_mctc.tree.stack`
and unflattening run no checks, so stacking batched structures assembles one
with two batch dimensions anyway, but no function accepts it.

Example
-------
>>> import torch
>>> from tad_mctc.io.structure import Structure
>>> numbers = torch.tensor([8, 1, 1])
>>> positions = torch.zeros((3, 3), dtype=torch.double)
>>> structure = Structure(numbers=numbers, positions=positions)
>>> structure.charge is None
True
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NoReturn

import torch
from torch import Tensor

from ..batch import pack
from ..exceptions import DeviceError, DtypeError
from ..tree import Node, child

__all__ = ["Structure", "pack_structures"]

_ALLOWED_INDEX_DTYPES = (torch.int16, torch.int32, torch.int64)


def dimension_check(
    x: Any,
    min_ndim: int = -1,
    max_ndim: int = 9999,
) -> bool | NoReturn:
    """
    Check if the number of dimensions of a tensor is within a certain range.

    Parameters
    ----------
    x : Any
        The tensor to check.
    min_ndim : int, optional
        Minimum number of dimensions for the tensor. Defaults to ``-1``.
    max_ndim : int, optional
        Maximum number of dimensions for the tensor. Defaults to ``9999``.

    Returns
    -------
    bool
        Returns ``True`` if the tensor has the correct number of dimensions.

    Raises
    ------
    TypeError
        If the input is not a tensor.
    RuntimeError
        If the number of dimensions is not within the specified range.

    Examples
    --------
    >>> import torch
    >>> from tad_mctc.io.checks.structure import dimension_check
    >>> x = torch.tensor([1, 2, 3])
    >>> dimension_check(x, min_ndim=1, max_ndim=1)
    True
    >>> dimension_check(x, min_ndim=2, max_ndim=2)
    Traceback (most recent call last):
    ...
    RuntimeError: The tensor should not fall below 2 dimensions.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"Variable is not a tensor but '{type(x)}'.")

    if x.ndim < min_ndim:
        raise RuntimeError(
            f"The tensor should not fall below {min_ndim} dimensions."
        )

    if x.ndim > max_ndim:
        raise RuntimeError(
            f"The tensor should not exceed {max_ndim} dimensions."
        )

    return True


def _check_per_system(
    name: str, value: Tensor, batch: torch.Size, batch_dim: int
) -> None:
    """Check that the charge or the unpaired electrons fit the batch."""
    dimension_check(value, min_ndim=0, max_ndim=batch_dim)
    if value.shape != batch:
        raise RuntimeError(
            f"Shape of '{name}' ({tuple(value.shape)}) does not match "
            f"the batch shape ({tuple(batch)})."
        )


def _check_lattice(lattice: Tensor, batch: torch.Size, batch_dim: int) -> None:
    """Check the shape of the lattice vectors."""
    dimension_check(lattice, min_ndim=2, max_ndim=2 + batch_dim)
    if tuple(lattice.shape[-2:]) != (3, 3):
        raise RuntimeError(
            "Lattice vectors must be given as a '(..., 3, 3)' tensor, "
            f"but shape is '{tuple(lattice.shape)}'."
        )

    if lattice.shape[:-2] != batch and not (
        bool(batch) and lattice.shape[:-2] in ((), (1,))
    ):
        raise RuntimeError(
            f"Batch shape of 'lattice' ({tuple(lattice.shape[:-2])}) "
            f"does not match the batch shape ({tuple(batch)})."
        )


def _check_periodic(
    periodic: Tensor, lattice: Tensor | None, batch_dim: int
) -> None:
    """Check shape and dtype of the periodicity mask against the lattice."""
    dimension_check(periodic, min_ndim=1, max_ndim=1 + batch_dim)
    if periodic.shape[-1] != 3:
        raise RuntimeError(
            "Periodicity mask must be given as a '(..., 3)' tensor, "
            f"but shape is '{tuple(periodic.shape)}'."
        )

    if periodic.dtype != torch.bool:
        raise DtypeError(
            "Dtype of periodicity mask must be 'torch.bool', but is "
            f"'{periodic.dtype}'."
        )

    if lattice is None:
        raise RuntimeError(
            "'periodic' was given without 'lattice': a periodicity mask "
            "without the lattice vectors it refers to is meaningless."
        )

    if periodic.shape != (3,) and periodic.shape != lattice.shape[:-1]:
        raise RuntimeError(
            "Periodicity mask must be a '(3,)' tensor or match the "
            f"lattice's batch shape '{tuple(lattice.shape[:-1])}', but "
            f"shape is '{tuple(periodic.shape)}'."
        )


def _check_bonds(
    bonds: Tensor, bond_orders: Tensor | None, batch: torch.Size, batch_dim: int
) -> None:
    """Check shape and dtype of the bonds and the shape of their orders."""
    dimension_check(bonds, min_ndim=2, max_ndim=2 + batch_dim)
    if bonds.shape[-1] != 2:
        raise RuntimeError(
            "Bonds must be given as a '(..., nbond, 2)' tensor of "
            f"atom-index pairs, but shape is '{tuple(bonds.shape)}'."
        )

    if bonds.shape[:-2] != batch:
        raise RuntimeError(
            f"Batch shape of 'bonds' ({tuple(bonds.shape[:-2])}) does "
            f"not match the batch shape ({tuple(batch)})."
        )

    if bonds.dtype not in _ALLOWED_INDEX_DTYPES:
        raise DtypeError(
            "Dtype of bond indices must be one of the following to "
            f"allow indexing: "
            f"'{', '.join(str(x) for x in _ALLOWED_INDEX_DTYPES)}', but "
            f"is '{bonds.dtype}'."
        )

    if bond_orders is not None:
        dimension_check(bond_orders, min_ndim=1, max_ndim=1 + batch_dim)
        if bond_orders.shape != bonds.shape[:-1]:
            raise RuntimeError(
                f"Shape of 'bond_orders' ({tuple(bond_orders.shape)}) "
                f"does not match bonds ({tuple(bonds.shape[:-1])})."
            )


def structure_check(
    numbers: Tensor,
    positions: Tensor,
    charge: Tensor | None = None,
    uhf: Tensor | None = None,
    lattice: Tensor | None = None,
    periodic: Tensor | None = None,
    bonds: Tensor | None = None,
    bond_orders: Tensor | None = None,
    *,
    allow_batched: bool = True,
) -> bool | NoReturn:
    """
    Check a :class:`~tad_mctc.io.structure.Structure`'s tensors for consistent
    shape, dtype and device. A plain function over the tensor fields, so
    any caller can validate them without building a ``Structure``.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system of shape ``([batch,] nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms (shape: ``([batch,] nat, 3)``).
    charge : Tensor | None, optional
        Total charge, shape ``(batch,)`` or scalar. Not checked if ``None``.
    uhf : Tensor | None, optional
        Number of unpaired electrons, shape ``(batch,)`` or scalar. Not
        checked if ``None``.
    lattice : Tensor | None, optional
        Lattice vectors as rows, shape ``([batch,] 3, 3)``. Not checked (the
        structure is not periodic) if ``None``.
    periodic : Tensor | None, optional
        Boolean mask marking periodic lattice axes, shape ``(3,)`` or the
        lattice's ``(batch, 3)``. Requires ``lattice``. Not checked if
        ``None``.
    bonds : Tensor | None, optional
        Atom-index pairs describing bond connectivity, shape
        ``([batch,] nbond, 2)``. Not checked if ``None``.
    bond_orders : Tensor | None, optional
        Bond order per entry in ``bonds``, shape ``([batch,] nbond)``. Only
        meaningful alongside ``bonds`` -- giving one without the other is
        an error, since a bond order without the atom pair it belongs to
        is meaningless.
    allow_batched : bool, optional
        Whether a leading batch dimension is permitted. Set to ``False`` to
        enforce strictly unbatched tensor ranks. Defaults to ``True``.

    Returns
    -------
    bool
        ``True`` if all checks pass.

    Raises
    ------
    RuntimeError
        A tensor has the wrong number of dimensions or an inconsistent
        shape, ``positions`` does not have size 3 along its last axis,
        ``bond_orders`` is given without ``bonds``, or ``periodic`` without
        ``lattice``.
    DtypeError
        ``numbers``, ``periodic`` or ``bonds`` has the wrong dtype.
    DeviceError
        The tensors do not all live on the same device.
    """
    batch_dim = 1 if allow_batched else 0

    dimension_check(numbers, min_ndim=1, max_ndim=1 + batch_dim)
    dimension_check(positions, min_ndim=2, max_ndim=2 + batch_dim)

    if positions.shape[-1] != 3:
        raise RuntimeError(
            "The last dimension of the position tensor must represent the "
            "Cartesian directions (size 3), but shape is "
            f"'{tuple(positions.shape)}'."
        )

    batch = numbers.shape[:-1]

    if charge is not None:
        _check_per_system("charge", charge, batch, batch_dim)

    if uhf is not None:
        _check_per_system("uhf", uhf, batch, batch_dim)

    if lattice is not None:
        _check_lattice(lattice, batch, batch_dim)

    if periodic is not None:
        _check_periodic(periodic, lattice, batch_dim)

    if bond_orders is not None and bonds is None:
        raise RuntimeError(
            "'bond_orders' was given without 'bonds': a bond order without "
            "the atom-index pair it belongs to is meaningless."
        )

    if bonds is not None:
        _check_bonds(bonds, bond_orders, batch, batch_dim)

    if numbers.dtype not in _ALLOWED_INDEX_DTYPES:
        raise DtypeError(
            "Dtype of atomic numbers must be one of the following to allow "
            f"indexing: '{', '.join(str(x) for x in _ALLOWED_INDEX_DTYPES)}', "
            f"but is '{numbers.dtype}'"
        )

    optional_tensors = (
        charge,
        uhf,
        lattice,
        periodic,
        bonds,
        bond_orders,
    )
    all_tensors = (numbers, positions) + optional_tensors
    devices = {t.device for t in all_tensors if isinstance(t, Tensor)}
    if len(devices) > 1:
        raise DeviceError("All tensors must be on the same device!")

    if numbers.shape != positions.shape[:-1]:
        raise RuntimeError(
            f"Shape of positions ({positions.shape[:-1]}) is not "
            f"consistent with atomic numbers ({numbers.shape})."
        )

    return True


class Structure(Node):
    """
    One atomic structure: species, positions, and the optional fields that
    extend them (total charge, unpaired electron count, periodic unit
    cell, bond connectivity).

    Frozen because a structure is a value, not a place to mutate in place.
    Equality and hashing are by identity (see :class:`~tad_mctc.tree.Node`),
    because comparing the tensor fields directly raises (a tensor's `==`
    returns another tensor, not a `bool`).

    On construction, floating-point ``lattice`` and ``bond_orders`` tensors
    —and floating-point or integer ``charge`` tensors—with a dtype different
    from ``positions`` are cast to the dtype of ``positions``, and a missing
    ``periodic`` mask is filled in for a periodic structure (see below).
    ``numbers``, ``uhf``, ``periodic`` and ``bonds`` are integer/boolean data
    and are never cast to a floating dtype by `.to()`/`.type()`. Every *set*
    field moves with ``device`` in `.to()`, so that the device-consistency
    check of `structure_check` keeps passing.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers for all atoms in the system, shape ``([batch,] nat)``.
    positions : Tensor
        Cartesian coordinates of all atoms, shape ``([batch,] nat, 3)``.
    charge : Tensor | None, optional
        Total charge. Absent (``None``, the default) means neutral,
        mctc-lib's own default.
    uhf : Tensor | None, optional
        Number of unpaired electrons. Absent means closed-shell.
    lattice : Tensor | None, optional
        Lattice vectors as rows, shape ``([batch,] 3, 3)``, in Bohr. Absent
        means a non-periodic structure.
    periodic : Tensor | None, optional
        Boolean mask, shape ``(3,)`` or the lattice's ``(batch, 3)``, marking
        which lattice axes are periodic. Requires ``lattice``. Absent
        alongside a lattice means periodic along every axis, and is filled
        in on construction, as in mctc-lib's ``new_structure``; so a
        structure with a lattice always has a mask.
    bonds : Tensor | None, optional
        Atom-index pairs describing bond connectivity, shape
        ``([batch,] nbond, 2)``. Absent means no connectivity information.
    bond_orders : Tensor | None, optional
        Bond order per entry in ``bonds``, shape ``([batch,] nbond)``. Only
        meaningful alongside ``bonds``.

    Raises
    ------
    RuntimeError
        A tensor has the wrong number of dimensions or an inconsistent
        shape (raised by `structure_check`).
    DtypeError
        ``numbers``, ``periodic`` or ``bonds`` has the wrong dtype.
    DeviceError
        The given tensors do not all live on the same device.
    """

    numbers: Tensor = child()
    positions: Tensor = child()
    charge: Tensor | None = child(default=None)
    uhf: Tensor | None = child(default=None, keep_dtype=True)
    lattice: Tensor | None = child(default=None)
    periodic: Tensor | None = child(default=None)
    bonds: Tensor | None = child(default=None)
    bond_orders: Tensor | None = child(default=None)

    def _normalize(self) -> dict[str, Tensor]:
        updates: dict[str, Tensor] = {}

        if isinstance(self.lattice, Tensor) and self.periodic is None:
            updates["periodic"] = torch.ones(
                self.lattice.shape[:-1],
                dtype=torch.bool,
                device=self.lattice.device,
            )

        if (
            isinstance(self.positions, Tensor)
            and self.positions.is_floating_point()
        ):
            dtype = self.positions.dtype
            if (
                isinstance(self.charge, Tensor)
                and not self.charge.is_complex()
                and self.charge.dtype != torch.bool
                and self.charge.dtype != dtype
            ):
                updates["charge"] = self.charge.to(dtype=dtype)

            for name in ("lattice", "bond_orders"):
                value = getattr(self, name)
                if (
                    isinstance(value, Tensor)
                    and value.is_floating_point()
                    and value.dtype != dtype
                ):
                    updates[name] = value.to(dtype=dtype)

        return updates

    def _validate(self) -> None:
        structure_check(
            self.numbers,
            self.positions,
            charge=self.charge,
            uhf=self.uhf,
            lattice=self.lattice,
            periodic=self.periodic,
            bonds=self.bonds,
            bond_orders=self.bond_orders,
        )


# Unset means neutral / closed-shell, so a structure that leaves one of
# these unset packs as zero next to one that sets it.
_ZERO_DEFAULT_FIELDS = ("charge", "uhf")

# Unset means "not periodic", which has no stackable stand-in value.
_CELL_FIELDS = ("lattice", "periodic")


def _stack_with_zero_default(values: list[Tensor | None]) -> Tensor:
    """
    Stack `values`, replacing each unset entry with a zero shaped like
    the set ones. At least one entry must be set.
    """
    template = next(value for value in values if value is not None)
    zero = torch.zeros_like(template)
    return torch.stack([zero if value is None else value for value in values])


def pack_structures(structures: Sequence[Structure]) -> Structure:
    """
    Pack several unbatched structures into one batched `Structure`.

    `numbers` and `positions` are zero-padded to the largest structure
    (see :func:`tad_mctc.batch.pack`). The per-structure fields are
    stacked: ``lattice`` and ``periodic`` as they are, ``charge`` and
    ``uhf`` with an unset value read as zero (neutral, closed-shell).
    Several molecules or several periodic cells batch fine; a molecule
    next to a periodic cell does not (see Raises).

    mctc-lib has no batched structure type, so this is a PyTorch-side
    addition. Padding is data-dependent: call this while building the
    input, outside any `vmap`/`jacrev`/`torch.compile` region.

    Parameters
    ----------
    structures : Sequence[Structure]
        Unbatched structures, all on the same device and dtype.

    Returns
    -------
    Structure
        One structure with a leading batch dimension.

    Raises
    ------
    ValueError
        `structures` is empty, one of them is already batched, or some
        set ``lattice``/``periodic`` and others do not -- a molecule next
        to a periodic cell. To batch a molecule with periodic cells, give
        it any non-singular ``lattice`` (e.g. the identity) together with
        ``periodic=[False, False, False]``.
    NotImplementedError
        A structure sets ``bonds``, for which there is no padding
        convention yet (zero-padding would invent bonds to atom 0).
    """
    if len(structures) == 0:
        raise ValueError("Cannot pack an empty sequence of structures.")
    if any(structure.numbers.ndim != 1 for structure in structures):
        raise ValueError("Only unbatched structures can be packed.")
    if any(structure.bonds is not None for structure in structures):
        raise NotImplementedError("Packing structures with bonds.")

    optional: dict[str, Tensor] = {}

    # A structure with a lattice always has a mask (see `Structure`), so
    # checking the lattice covers both cell fields.
    has_lattice = [structure.lattice is not None for structure in structures]
    if any(has_lattice) and not all(has_lattice):
        raise ValueError(
            "Cannot pack molecules with periodic structures: `lattice` is "
            "set on some structures but not on others. To batch a molecule "
            "with periodic cells, give it a non-singular lattice (e.g. the "
            "identity) and periodic=[False, False, False]."
        )
    if all(has_lattice):
        for name in _CELL_FIELDS:
            values = [getattr(structure, name) for structure in structures]
            optional[name] = torch.stack(values)

    for name in _ZERO_DEFAULT_FIELDS:
        values = [getattr(structure, name) for structure in structures]
        if any(value is not None for value in values):
            optional[name] = _stack_with_zero_default(values)

    return Structure(
        numbers=pack([structure.numbers for structure in structures]),
        positions=pack([structure.positions for structure in structures]),
        **optional,
    )

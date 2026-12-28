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
k-points: Container
===================

A set of k-points with their weights (:class:`KPoints`), and the conversion
between Cartesian and fractional coordinates.

A batch of structures has one set per structure. Sets of different size are
padded (:func:`pack_kpoints`): the padding k-points are masked out
(``mask`` is ``False``) and have zero weight. Neither a sentinel value
(:math:`\\mathbf{k} = 0` is the Γ point) nor a zero weight (band-structure
paths carry zero-weight k-points) can mark padding, hence the mask.

k-points belong to a calculation, not to the structure: one structure may
need several sets, e.g. a grid for the SCF and a path for the band structure.

Example
-------
>>> import torch
>>> from tad_mctc.kpoints import KPoints, pack_kpoints
>>> gamma = KPoints(points=torch.zeros((1, 3), dtype=torch.double))
>>> gamma.weights
tensor([1.], dtype=torch.float64)
>>> two = KPoints(points=torch.tensor([[0.0, 0, 0], [0.5, 0, 0]]))
>>> batch = pack_kpoints([gamma.type(torch.float), two])
>>> batch.mask
tensor([[ True, False],
        [ True,  True]])
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch

from ..batch import pack
from ..neighbor.cell import active_lattice, reciprocal_lattice
from ..tree import Node, child
from ..typing import DD, Tensor

__all__ = [
    "KPoints",
    "pack_kpoints",
    "reciprocal_lattice",
    "to_cartesian",
    "to_fractional",
]


class KPoints(Node):
    """
    A set of k-points of one structure, or one set per structure of a batch.

    On construction, absent ``weights`` are filled in as uniform weights
    ``1/nk``, as in PySCF, and an absent ``mask`` as all ``True``, so both
    are always tensors afterwards. A ``weights`` tensor with another
    floating-point dtype than ``points`` is cast to the dtype of ``points``.

    Parameters
    ----------
    points : Tensor
        Cartesian k-points, shape ``([batch,] nk, 3)``, in 1/Bohr.
    weights : Tensor | None, optional
        Weight of each k-point, shape ``([batch,] nk)``. Defaults to
        ``1/nk``.
    mask : Tensor | None, optional
        ``True`` for a real k-point, ``False`` for padding, shape
        ``([batch,] nk)``, ``torch.bool``. Defaults to all ``True``.

    Raises
    ------
    RuntimeError
        ``points`` is not of shape ``([batch,] nk, 3)``, ``weights`` or
        ``mask`` does not match it, or ``mask`` is not boolean.
    """

    points: Tensor = child()
    # `None` (absent) only until `_normalize` fills them in
    weights: Tensor = child(default=None)
    mask: Tensor = child(default=None)

    def _normalize(self) -> dict[str, Tensor]:
        updates: dict[str, Tensor] = {}
        shape = self.points.shape[:-1]
        dd: DD = {"device": self.points.device, "dtype": self.points.dtype}

        weights = cast("Tensor | None", self.weights)
        if weights is None:
            nk = max(shape[-1], 1) if len(shape) > 0 else 1
            updates["weights"] = torch.full(shape, 1.0 / nk, **dd)
        elif weights.is_floating_point() and weights.dtype != self.points.dtype:
            updates["weights"] = weights.to(dtype=self.points.dtype)

        if cast("Tensor | None", self.mask) is None:
            updates["mask"] = torch.ones(
                shape, dtype=torch.bool, device=self.points.device
            )
        return updates

    def _validate(self) -> None:
        if self.points.ndim not in (2, 3) or self.points.shape[-1] != 3:
            raise RuntimeError(
                "`points` must be of shape `([batch,] nk, 3)`, but shape is "
                f"{tuple(self.points.shape)}."
            )
        if not self.points.is_floating_point():
            raise RuntimeError(
                "`points` must be a floating-point tensor, but dtype is "
                f"'{self.points.dtype}'."
            )
        shape = self.points.shape[:-1]
        for name in ("weights", "mask"):
            value = getattr(self, name)
            if value.shape != shape:
                raise RuntimeError(
                    f"`{name}` must be of shape {tuple(shape)} (one entry "
                    f"per k-point), but shape is {tuple(value.shape)}."
                )
        if self.mask.dtype != torch.bool:
            raise RuntimeError(
                "`mask` must be a `torch.bool` tensor, but dtype is "
                f"'{self.mask.dtype}'."
            )

    @property
    def nkpts(self) -> int:
        """Number of k-points (per structure, including padding)."""
        return self.points.shape[-2]


def pack_kpoints(kpoints: Sequence[KPoints]) -> KPoints:
    """
    Pack the k-point sets of several structures into one batched set.

    The points are zero-padded to the largest set, with zero weight and
    ``mask`` set to ``False`` for the padding. Padding is data-dependent:
    call this while building the input, outside any
    ``vmap``/``jacrev``/``torch.compile`` region, as
    :func:`~tad_mctc.io.structure.pack_structures`.

    Parameters
    ----------
    kpoints : Sequence[KPoints]
        Unbatched k-point sets, all on the same device and dtype.

    Returns
    -------
    KPoints
        One set with a leading batch dimension.

    Raises
    ------
    ValueError
        ``kpoints`` is empty, or one of the sets is already batched.
    """
    if len(kpoints) == 0:
        raise ValueError("Cannot pack an empty sequence of k-point sets.")
    if any(k.points.ndim != 2 for k in kpoints):
        raise ValueError("Only unbatched k-point sets can be packed.")

    return KPoints(
        points=pack([k.points for k in kpoints]),
        weights=pack([k.weights for k in kpoints]),
        mask=pack([k.mask for k in kpoints], value=False),
    )


def to_fractional(
    points: Tensor, lattice: Tensor, periodic: Tensor | None = None
) -> Tensor:
    """
    Fractional coordinates of Cartesian k-points,
    :math:`\\boldsymbol{\\kappa} = \\mathbf{k} \\mathbf{A}_{\\mathrm{act}}^T / 2\\pi`.

    When ``periodic`` is given, inactive lattice rows are zeroed via
    :func:`~tad_mctc.neighbor.cell.active_lattice` so open axes have zero
    fractional coordinate and receive zero gradient.

    Parameters
    ----------
    points : Tensor
        Cartesian k-points, shape ``([batch,] nk, 3)``, in 1/Bohr.
    lattice : Tensor
        Lattice vectors as rows, shape ``([batch,] 3, 3)``, in Bohr.
    periodic : Tensor | None, optional
        Boolean periodicity mask, shape ``(3,)`` or ``([batch,] 3)``. Defaults
        to ``None`` (all three axes periodic).

    Returns
    -------
    Tensor
        Fractional coordinates, shape ``([batch,] nk, 3)``.
    """
    a = lattice if periodic is None else active_lattice(lattice, periodic)
    return points @ a.mT / (2.0 * math.pi)


def to_cartesian(
    fractional: Tensor, lattice: Tensor, periodic: Tensor | None = None
) -> Tensor:
    """
    Cartesian k-points of fractional coordinates,
    :math:`\\mathbf{k} = \\boldsymbol{\\kappa} \\mathbf{B}`.

    When ``periodic`` is given, uses the active-subspace reciprocal lattice so
    1D/2D cells with zero or placeholder inactive lattice rows work cleanly and
    inactive rows receive zero gradient.

    Parameters
    ----------
    fractional : Tensor
        Fractional coordinates, shape ``([batch,] nk, 3)``.
    lattice : Tensor
        Lattice vectors as rows, shape ``([batch,] 3, 3)``, in Bohr.
    periodic : Tensor | None, optional
        Boolean periodicity mask, shape ``(3,)`` or ``([batch,] 3)``. Defaults
        to ``None`` (all three axes periodic).

    Returns
    -------
    Tensor
        Cartesian k-points, shape ``([batch,] nk, 3)``, in 1/Bohr.
    """
    return fractional @ reciprocal_lattice(lattice, periodic=periodic)

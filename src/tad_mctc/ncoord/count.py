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
Coordination number: Counting functions
=======================================

This module contains all the counting functions used throughout the projects of
the Grimme group. This includes the following counting functions:

- exponential (DFT-D3)
- error function (DFT-D4, EEQ, EEQBC)
- double exponential (GFN2-xTB)
"""

from __future__ import annotations

from typing import ClassVar, NamedTuple

import torch

from .. import storch
from ..tree import Node, child
from ..typing import Callable, Tensor
from . import defaults

__all__ = [
    "CountingFunction",
    "ErfCount",
    "ExpCount",
    "GFN2Count",
]

CountingFunction = Callable[[Tensor, Tensor], Tensor]
"""
Signature every counting callable (``ExpCount``, ``ErfCount``, ``GFN2Count``,
or a custom function) satisfies: ``(r, r0) -> Tensor``.
"""


class _CountLUT(NamedTuple):
    """
    Precomputed species-pair lookup table returned by a counting function's
    optional ``_build_lut(r0)`` hook for sparse neighbour-list evaluation.

    ``evaluate(distance, r0, entry)`` must be a static/top-level callable
    (never a closure) so TorchDynamo traces it cleanly.
    """

    table: Tensor
    evaluate: Callable[[Tensor, Tensor, Tensor], Tensor]
    post_scale: float = 1.0


class ExpCount(Node):
    """
    Exponential counting function for coordination number contributions.

    Frozen :class:`~tad_mctc.tree.Node` so a tensor ``kcn`` is a pytree leaf:
    it moves with :meth:`~tad_mctc.tree.Node.to` and participates in
    ``torch.func`` transforms on :class:`~tad_mctc.ncoord.common.CNModel`.

    Parameters
    ----------
    kcn : Tensor | float | int, optional
        Steepness of the counting function. Defaults to
        :data:`tad_mctc.ncoord.defaults.KCN_D3`.
    """

    kcn: Tensor | float | int = child(default=defaults.KCN_D3)

    def __call__(self, r: Tensor, r0: Tensor) -> Tensor:
        """
        Evaluate the exponential counting function.

        Parameters
        ----------
        r : Tensor
            Internuclear distances.
        r0 : Tensor
            Covalent atomic radii (``R_AB = R_A + R_B``).

        Returns
        -------
        Tensor
            Count of coordination number contribution.
        """
        # `1 / (1 + exp(-x))` with `x = kcn * (r0/r - 1)` is `sigmoid(x)`,
        # evaluated in one fused pass (~34% faster than `exp`/`+ 1`/`1 /` on
        # large pair arrays) whose backward reuses the saved output.
        return torch.sigmoid(self.kcn * (storch.safe_divide(r0, r) - 1.0))


class ErfCount(Node):
    """
    Error-function counting function for coordination number contributions.

    Frozen :class:`~tad_mctc.tree.Node` so tensor ``kcn`` or ``norm_exp``
    parameters are pytree leaves: they move with
    :meth:`~tad_mctc.tree.Node.to` and participate in ``torch.func``
    transforms on :class:`~tad_mctc.ncoord.common.CNModel`.

    Parameters
    ----------
    kcn : Tensor | float | int, optional
        Steepness of the counting function. Defaults to
        :data:`tad_mctc.ncoord.defaults.KCN_D4`.
    norm_exp : Tensor | float | int, optional
        Exponent applied to ``r0`` in the normalization (``0.75`` in the
        EEQBC2025 model; ``1.0`` in DFT-D4, EEQ, and g-xTB EEQBC). Defaults to
        ``1.0``.
    """

    _POST_SCALE: ClassVar[float] = 0.5

    kcn: Tensor | float | int = child(default=defaults.KCN_D4)
    norm_exp: Tensor | float | int = child(default=1.0)

    def _alpha(self, r0: Tensor) -> Tensor:
        """
        Precompute ``-kcn * r0**(-norm_exp)`` at ``r0``'s shape.

        Non-positive entries (such as dummy element 0) are masked before
        taking ``pow`` so gradients with respect to ``r0``, ``kcn``, and
        ``norm_exp`` remain finite.
        """
        valid = r0 > 0
        safe_r0 = torch.where(valid, r0, 1.0)
        if isinstance(self.norm_exp, (float, int)) and self.norm_exp == 1.0:
            alpha = -self.kcn / safe_r0
        else:
            alpha = -self.kcn * safe_r0.pow(-self.norm_exp)

        return torch.where(valid, alpha, 0.0)

    @staticmethod
    def _unscaled_from_alpha(r: Tensor, r0: Tensor, alpha: Tensor) -> Tensor:
        """
        Evaluate ``1 + erf(alpha * (r - r0))`` (twice the count), shared
        between dense :meth:`__call__` and the sparse species-pair LUT path
        which defers multiplying by :attr:`_POST_SCALE` until after summing.
        """
        # `torch.special.ndtr` would fold `0.5 * (1 + erf(...))` into one
        # call, but its CPU kernel is slower than `erf` (2.07s vs 1.32s on a
        # 188M-element float32 array), so `erf` stays.
        return 1.0 + torch.erf(alpha * (r - r0))

    def _build_lut(self, r0: Tensor, /) -> _CountLUT | None:
        """
        Return the precomputed ``alpha`` LUT unless a subclass overrides
        :meth:`__call__`.
        """
        if type(self).__call__ is not ErfCount.__call__:
            return None
        return _CountLUT(
            self._alpha(r0), self._unscaled_from_alpha, self._POST_SCALE
        )

    def __call__(self, r: Tensor, r0: Tensor) -> Tensor:
        """
        Evaluate the error-function counting function.

        Parameters
        ----------
        r : Tensor
            Internuclear distances.
        r0 : Tensor
            Covalent atomic radii (``R_AB = R_A + R_B``).

        Returns
        -------
        Tensor
            Count of coordination number contribution.
        """
        return self._POST_SCALE * self._unscaled_from_alpha(
            r, r0, self._alpha(r0)
        )


class GFN2Count(Node):
    """
    Double-exponential counting function as used in GFN2-xTB.

    Frozen :class:`~tad_mctc.tree.Node` so tensor ``ka``, ``kb`` or
    ``r_shift`` parameters are pytree leaves: they move with
    :meth:`~tad_mctc.tree.Node.to` and participate in ``torch.func``
    transforms on :class:`~tad_mctc.ncoord.common.CNModel`.

    Parameters
    ----------
    ka : Tensor | float | int, optional
        Steepness of the first counting function. Defaults to
        :data:`tad_mctc.ncoord.defaults.KA`.
    kb : Tensor | float | int, optional
        Steepness of the second counting function. Defaults to
        :data:`tad_mctc.ncoord.defaults.KB`.
    r_shift : Tensor | float | int, optional
        Offset of the second counting function. Defaults to
        :data:`tad_mctc.ncoord.defaults.R_SHIFT`.
    """

    ka: Tensor | float | int = child(default=defaults.KA)
    kb: Tensor | float | int = child(default=defaults.KB)
    r_shift: Tensor | float | int = child(default=defaults.R_SHIFT)

    def __call__(self, r: Tensor, r0: Tensor) -> Tensor:
        """
        Evaluate the double-exponential counting function.

        Parameters
        ----------
        r : Tensor
            Internuclear distances.
        r0 : Tensor
            Covalent atomic radii (``R_AB = R_A + R_B``) or cutoff radius.

        Returns
        -------
        Tensor
            Count of coordination number contribution.
        """
        inv_r = storch.safe_reciprocal(r)
        return torch.sigmoid(self.ka * (r0 * inv_r - 1.0)) * torch.sigmoid(
            self.kb * ((r0 + self.r_shift) * inv_r - 1.0)
        )

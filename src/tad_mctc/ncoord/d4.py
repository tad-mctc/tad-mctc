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
Coordination number: DFT-D4
===========================

Calculation of DFT-D4 coordination number. Includes electronegativity-
dependent term.
"""

from __future__ import annotations

from typing import Literal

import torch

from ..tree import Node, child
from ..typing import Tensor
from . import defaults
from .common import CNModel
from .count import ErfCount

__all__ = ["D4ENWeight", "cn_d4"]


class D4ENWeight(Node):
    """
    Electronegativity pair weight used by the DFT-D4 coordination number.

    Frozen :class:`~tad_mctc.tree.Node` so tensor ``k4``, ``k5`` or ``k6``
    parameters are pytree leaves: they move with
    :meth:`~tad_mctc.tree.Node.to` and participate in ``torch.func``
    transforms on :class:`~tad_mctc.ncoord.common.CNModel`.

    Parameters
    ----------
    k4, k5, k6 : Tensor | float | int, optional
        Parameters of the electronegativity scaling. Default to
        :data:`tad_mctc.ncoord.defaults.D4_K4`,
        :data:`tad_mctc.ncoord.defaults.D4_K5` and
        :data:`tad_mctc.ncoord.defaults.D4_K6`.
    """

    k4: Tensor | float | int = child(default=defaults.D4_K4)
    k5: Tensor | float | int = child(default=defaults.D4_K5)
    k6: Tensor | float | int = child(default=defaults.D4_K6)

    def _lut_sign(self) -> Literal[1, -1] | None:
        """Symmetric LUT tag unless a subclass overrides :meth:`__call__`."""
        return 1 if type(self).__call__ is D4ENWeight.__call__ else None

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        """
        Evaluate the DFT-D4 electronegativity pair weight.

        Parameters
        ----------
        en_i, en_j : Tensor
            Pauling electronegativities of the two atoms in a pair.

        Returns
        -------
        Tensor
            Elementwise pair weight, broadcastable over pairs.
        """
        en_diff = torch.abs(en_i - en_j)
        return self.k4 * torch.exp(-((en_diff + self.k5) ** 2) / self.k6)


cn_d4 = CNModel(
    count=ErfCount(kcn=defaults.KCN_D4),
    cutoff=defaults.CUTOFF_D4,
    pair_weight=D4ENWeight(),
)
"""
The D4 fractional coordination number: the error-function counting
function, DFT-D4's steepness and cutoff, and the electronegativity pair
weight :class:`D4ENWeight` (:mod:`tad_mctc.ncoord.defaults`). Callable as
``cn_d4(structure)`` for a molecule or a cell.
See :meth:`.CNModel.__call__` for how pairs are enumerated.
"""

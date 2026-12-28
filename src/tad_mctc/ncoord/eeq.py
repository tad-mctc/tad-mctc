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
Coordination number: EEQ
========================

Calculation of coordination number for the EEQ model.
"""

from __future__ import annotations

from typing import Literal

from ..tree import Node
from ..typing import Tensor
from . import defaults
from .common import CNModel
from .count import ErfCount

__all__ = ["ENDifference", "cn_eeq", "cn_eeq_en"]


class ENDifference(Node):
    """
    Antisymmetric electronegativity pair weight ``en_j - en_i`` used by the
    EN-weighted EEQ and EEQBC coordination numbers.
    """

    def _lut_sign(self) -> Literal[1, -1] | None:
        """Antisymmetric LUT tag unless a subclass overrides :meth:`__call__`."""
        return -1 if type(self).__call__ is ENDifference.__call__ else None

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        """
        Evaluate ``en_j - en_i``: the weight on atom ``j``'s count as it is
        added to ``cn[i]``.
        """
        return en_j - en_i


cn_eeq = CNModel(
    count=ErfCount(kcn=defaults.KCN_EEQ),
    cutoff=defaults.CUTOFF_EEQ,
    cn_max=defaults.CUTOFF_EEQ_MAX,
)
"""
The EEQ coordination number: the error-function counting function with
EEQ's steepness, cutoff and CN cap (:mod:`tad_mctc.ncoord.defaults`).
Callable as ``cn_eeq(structure)`` for a molecule or a cell.
See :meth:`.CNModel.__call__` for how pairs are enumerated.
"""

cn_eeq_en = CNModel(
    count=ErfCount(kcn=defaults.KCN_EEQ_EN),
    cutoff=defaults.CUTOFF_EEQ,
    pair_weight=ENDifference(),
)
"""
The electronegativity-weighted EEQ coordination number: same steepness
family as :data:`cn_eeq` but with :data:`defaults.KCN_EEQ_EN`, no CN cap,
and the antisymmetric electronegativity pair weight :class:`ENDifference`.
"""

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
Coordination number: EEQBC
==========================

Coordination numbers for the EEQBC (EEQ bond-capacitor) charge model family
(Froitzheim, Müller, Hansen, Grimme, *J. Chem. Phys.* **2025**, *162*, 214109,
DOI: `10.1063/5.0268978 <https://doi.org/10.1063/5.0268978>`__; g-xTB
parametrization: *ChemRxiv* **2025**, DOI:
`10.26434/chemrxiv-2025-bjxvt <https://doi.org/10.26434/chemrxiv-2025-bjxvt>`__).

All presets use :func:`tad_mctc.ncoord.count.erf_count`, element-specific
covalent radii in Bohr covering ``Z = 1`` to ``103`` (H--Lr), and **no** CN
cap (unlike :data:`tad_mctc.ncoord.eeq.cn_eeq`). Each parametrization provides
an unweighted preset and an electronegativity-weighted preset using the
antisymmetric pair weight :func:`tad_mctc.ncoord.eeq.en_difference`.

Parametrizations
----------------

.. list-table::
   :header-rows: 1

   * - Parametrization
     - Presets
     - ``kcn``
     - ``norm_exp``
     - ``cutoff`` (Bohr)
     - Radii
     - EN (``*_en``)
   * - Original EEQBC
     - :data:`cn_eeqbc`, :data:`cn_eeqbc_en`
     - ``2.0``
     - ``0.75``
     - ``25.0``
     - :func:`~tad_mctc.data.radii.EEQBC_COV_RADII`
     - :func:`~tad_mctc.data.en.PAULING`
   * - EEQBC2025
     - :data:`cn_eeqbc2025`, :data:`cn_eeqbc2025_en`
     - ``2.0``
     - ``0.75``
     - ``25.0``
     - :func:`~tad_mctc.data.radii.EEQBC2025_COV_RADII`
     - :func:`~tad_mctc.data.en.EEQBC2025_EN`
   * - EEQBC g-xTB
     - :data:`cn_eeqbc_gxtb`, :data:`cn_eeqbc_gxtb_en`
     - ``1.80``
     - ``1.0``
     - ``35.0``
     - :func:`~tad_mctc.data.radii.EEQBC_GXTB_COV_RADII`
     - :func:`~tad_mctc.data.en.EEQBC2025_EN`

Upstream references
-------------------

- **Original EEQBC** (:data:`cn_eeqbc`, :data:`cn_eeqbc_en`): preserves
  ``tad-mctc``'s original parametrization using unnormalized
  :func:`~tad_mctc.data.en.PAULING` electronegativities. Its covalent radii
  match ``thfroitzheim/multicharge`` (branch ``eeqbc2026``, commit
  ``8abf1566a13c9c343d42f27ba9ab7d63b2da2454``):
  `eeqbc2025.f90 <https://github.com/thfroitzheim/multicharge/blob/8abf1566a13c9c343d42f27ba9ab7d63b2da2454/src/multicharge/param/eeqbc2025.f90#L273-L299>`__
  and
  `param.f90 <https://github.com/thfroitzheim/multicharge/blob/8abf1566a13c9c343d42f27ba9ab7d63b2da2454/src/multicharge/param.f90#L75-L134>`__.
- **EEQBC2025** (:data:`cn_eeqbc2025`, :data:`cn_eeqbc2025_en`):
  ``grimme-lab/multicharge`` ``main`` (commit
  ``21be57d94b46525eda7b978c8116020580a8d444``):
  `param.f90 <https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param.f90#L77-L129>`__,
  `model/eeqbc.f90 <https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/model/eeqbc.f90#L107-L185>`__,
  and
  `eeqbc2025.f90 <https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param/eeqbc2025.f90#L292-L318>`__.
- **EEQBC g-xTB** (:data:`cn_eeqbc_gxtb`, :data:`cn_eeqbc_gxtb_en`):
  ``thfroitzheim/multicharge`` branch ``eeqbc-gxtb`` (commit
  ``cefa92a17c708315b222d387df15d751ac75adea``):
  `param.f90 <https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param.f90#L78-L140>`__,
  `model/eeqbc.f90 <https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/model/eeqbc.f90#L113-L192>`__,
  and
  `eeqbc2025.f90 <https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param/eeqbc2025.f90#L343-L369>`__.
"""

from __future__ import annotations

from functools import partial

from ..data import en, radii
from . import defaults
from .common import CNModel
from .count import erf_count
from .eeq import en_difference

__all__ = [
    "cn_eeqbc",
    "cn_eeqbc_en",
    "cn_eeqbc2025",
    "cn_eeqbc2025_en",
    "cn_eeqbc_gxtb",
    "cn_eeqbc_gxtb_en",
]


cn_eeqbc = CNModel(
    count=partial(
        erf_count,
        kcn=defaults.KCN_EEQBC,
        norm_exp=defaults.NORM_EXP_EEQBC,
    ),
    cutoff=defaults.CUTOFF_EEQBC,
    rcov=radii.EEQBC_COV_RADII,
)
"""
Unweighted coordination number of the original EEQBC parametrization
(:func:`~tad_mctc.data.radii.EEQBC_COV_RADII`,
:data:`~tad_mctc.ncoord.defaults.KCN_EEQBC`,
:data:`~tad_mctc.ncoord.defaults.NORM_EXP_EEQBC`,
:data:`~tad_mctc.ncoord.defaults.CUTOFF_EEQBC`). See
:mod:`tad_mctc.ncoord.eeqbc` and :class:`~tad_mctc.ncoord.common.CNModel`.
"""

cn_eeqbc_en = cn_eeqbc.replace(
    en=en.PAULING,
    pair_weight=en_difference,
)
"""
Electronegativity-weighted coordination number of the original EEQBC
parametrization: :data:`cn_eeqbc` weighted by
:func:`~tad_mctc.ncoord.eeq.en_difference` with
:func:`~tad_mctc.data.en.PAULING`. See :mod:`tad_mctc.ncoord.eeqbc`.
"""

cn_eeqbc2025 = CNModel(
    count=partial(
        erf_count,
        kcn=defaults.KCN_EEQBC2025,
        norm_exp=defaults.NORM_EXP_EEQBC2025,
    ),
    cutoff=defaults.CUTOFF_EEQBC2025,
    rcov=radii.EEQBC2025_COV_RADII,
)
"""
Unweighted coordination number of the EEQBC2025 parametrization from
``grimme-lab/multicharge`` (:func:`~tad_mctc.data.radii.EEQBC2025_COV_RADII`,
:data:`~tad_mctc.ncoord.defaults.KCN_EEQBC2025`,
:data:`~tad_mctc.ncoord.defaults.NORM_EXP_EEQBC2025`,
:data:`~tad_mctc.ncoord.defaults.CUTOFF_EEQBC2025`). See
:mod:`tad_mctc.ncoord.eeqbc` and :class:`~tad_mctc.ncoord.common.CNModel`.
"""

cn_eeqbc2025_en = cn_eeqbc2025.replace(
    en=en.EEQBC2025_EN,
    pair_weight=en_difference,
)
"""
Electronegativity-weighted coordination number of the EEQBC2025
parametrization: :data:`cn_eeqbc2025` weighted by
:func:`~tad_mctc.ncoord.eeq.en_difference` with
:func:`~tad_mctc.data.en.EEQBC2025_EN`. See :mod:`tad_mctc.ncoord.eeqbc`.
"""

cn_eeqbc_gxtb = CNModel(
    count=partial(
        erf_count,
        kcn=defaults.KCN_EEQBC_GXTB,
        norm_exp=defaults.NORM_EXP_EEQBC_GXTB,
    ),
    cutoff=defaults.CUTOFF_EEQBC_GXTB,
    rcov=radii.EEQBC_GXTB_COV_RADII,
)
"""
Unweighted coordination number of the g-xTB EEQBC parametrization
(:func:`~tad_mctc.data.radii.EEQBC_GXTB_COV_RADII`,
:data:`~tad_mctc.ncoord.defaults.KCN_EEQBC_GXTB`,
:data:`~tad_mctc.ncoord.defaults.NORM_EXP_EEQBC_GXTB`,
:data:`~tad_mctc.ncoord.defaults.CUTOFF_EEQBC_GXTB`). See
:mod:`tad_mctc.ncoord.eeqbc` and :class:`~tad_mctc.ncoord.common.CNModel`.
"""

cn_eeqbc_gxtb_en = cn_eeqbc_gxtb.replace(
    en=en.EEQBC2025_EN,
    pair_weight=en_difference,
)
"""
Electronegativity-weighted coordination number of the g-xTB EEQBC
parametrization: :data:`cn_eeqbc_gxtb` weighted by
:func:`~tad_mctc.ncoord.eeq.en_difference` with
:func:`~tad_mctc.data.en.EEQBC2025_EN`. See :mod:`tad_mctc.ncoord.eeqbc`.
"""

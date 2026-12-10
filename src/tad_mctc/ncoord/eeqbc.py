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
===========================

Calculation of the coordination number for the EEQBC (EEQ bond-capacitor)
charge model of Froitzheim, Müller, Hansen and Grimme, J. Chem. Phys. 2025,
162, 214109 (DOI: 10.1063/5.0268978), as implemented in ``multicharge``.

The counting function is the same error function used for D4 and EEQ,
generalized by an extra exponent on the covalent-radii normalization (see
:func:`tad_mctc.ncoord.count.erf_count`'s ``norm_exp`` argument), evaluated
with EEQBC's own covalent radii (:func:`tad_mctc.data.radii.EEQBC_COV_RADII`)
and steepness/normalization parameters. Unlike :func:`tad_mctc.ncoord.eeq.
cn_eeq`, the EEQBC coordination number is not capped.

The updated EEQBC model used by g-xTB (Froitzheim, Müller, Hansen, Grimme,
ChemRxiv 2025, DOI: 10.26434/chemrxiv-2025-bjxvt; ``new_eeqbc2025_model`` in
``multicharge``) has its own pair, :data:`cn_eeqbc2025` and
:data:`cn_eeqbc2025_en`. Compared to :data:`cn_eeqbc` and
:data:`cn_eeqbc_en`, they

- use a flatter counting function (``kcn=1.80`` instead of ``2.0``) with the
  plain radii-sum normalization (``norm_exp=1.0`` instead of ``0.75``),
- use different covalent radii
  (:func:`tad_mctc.data.radii.EEQBC2025_COV_RADII`),
- use a longer cutoff (35 instead of 25 Bohr), and
- weight the EN-weighted variant with Pauling electronegativities normalized
  to fluorine, with adjusted actinides
  (:func:`tad_mctc.data.en.EEQBC2025_EN`), instead of the plain Pauling ones.

Neither is capped. Their names follow ``multicharge`` and ``tblite``, whose
``new_eeqbc2025_model`` sets up the updated model in place of the original
one; :data:`cn_eeqbc` and :data:`cn_eeqbc_en` keep the original
parametrization.
"""

from __future__ import annotations

from functools import partial

from ..data import en, radii
from . import defaults
from .common import CNModel
from .count import erf_count
from .eeq import en_difference

__all__ = ["cn_eeqbc", "cn_eeqbc_en", "cn_eeqbc2025", "cn_eeqbc2025_en"]


cn_eeqbc = CNModel(
    count=partial(
        erf_count, kcn=defaults.KCN_EEQBC, norm_exp=defaults.NORM_EXP_EEQBC
    ),
    cutoff=defaults.CUTOFF_EEQBC,
    rcov=radii.EEQBC_COV_RADII,
)
"""
The coordination number used by the EEQBC charge model: the error-function
counting function generalized by EEQBC's ``norm_exp``
(:data:`defaults.NORM_EXP_EEQBC`), EEQBC's own covalent radii
(:func:`tad_mctc.data.radii.EEQBC_COV_RADII`) and steepness
(:data:`defaults.KCN_EEQBC`), and no CN cap. Callable as
``cn_eeqbc(structure)`` for a molecule or a cell. See
:meth:`.CNModel.__call__` for how pairs are enumerated.
"""

cn_eeqbc_en = CNModel(
    count=partial(
        erf_count, kcn=defaults.KCN_EEQBC, norm_exp=defaults.NORM_EXP_EEQBC
    ),
    cutoff=defaults.CUTOFF_EEQBC,
    rcov=radii.EEQBC_COV_RADII,
    pair_weight=en_difference,
)
"""
The electronegativity-weighted coordination number used by the EEQBC charge
model to build its local charge contribution: same counting function as
:data:`cn_eeqbc`, weighted by the antisymmetric electronegativity pair
weight :func:`tad_mctc.ncoord.eeq.en_difference`.
"""

cn_eeqbc2025 = CNModel(
    count=partial(erf_count, kcn=defaults.KCN_EEQBC2025),
    cutoff=defaults.CUTOFF_EEQBC2025,
    rcov=radii.EEQBC2025_COV_RADII,
)
"""
The coordination number of the updated EEQBC charge model used by g-xTB
(mctc-lib's ``erf`` counting function as set up by multicharge's
``new_eeqbc2025_model``): the error-function counting function with
steepness :data:`defaults.KCN_EEQBC2025` and the plain radii-sum
normalization, the covalent radii
:func:`tad_mctc.data.radii.EEQBC2025_COV_RADII`, the cutoff
:data:`defaults.CUTOFF_EEQBC2025` and no CN cap. See the module docstring
for how it differs from :data:`cn_eeqbc`.
"""

cn_eeqbc2025_en = CNModel(
    count=partial(erf_count, kcn=defaults.KCN_EEQBC2025),
    cutoff=defaults.CUTOFF_EEQBC2025,
    rcov=radii.EEQBC2025_COV_RADII,
    en=en.EEQBC2025_EN,
    pair_weight=en_difference,
)
"""
The electronegativity-weighted coordination number of the updated EEQBC
charge model used by g-xTB (mctc-lib's ``erf_en`` counting function as set
up by multicharge's ``new_eeqbc2025_model``), which gives its local
charges: same counting function as :data:`cn_eeqbc2025`, weighted by the
antisymmetric pair weight :func:`tad_mctc.ncoord.eeq.en_difference` of the
electronegativities :func:`tad_mctc.data.en.EEQBC2025_EN`.
"""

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
Data: Radii
===========

Covalent radii.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..typing import Tensor
from ..units import length

__all__ = [
    "ATOMIC_RADII",
    "COV_D3",
    "EEQBC_COV_RADII",
    "EEQBC2025_COV_RADII",
    "EEQBC_GXTB_COV_RADII",
    "VDW_D3",
    "VDW_PAIRWISE",
]


def ATOMIC_RADII(
    device: torch.device | None = None, dtype: torch.dtype | None = torch.double
) -> Tensor:
    """
    Atomic radii.

    Parameters
    ----------
    dtype : torch.dtype, optional
        Floating point precision for tensor. Defaults to `torch.double`.
    device : Optional[torch.device], optional
        Device of tensor. Defaults to None.

    Returns
    -------
    Tensor
        Atomic radii.
    """
    if dtype is None:
        dtype = torch.double

    # fmt: off
    _ATOMIC = [
        0.00,  # dummy
        0.32,0.37,  # H,He
        1.30,0.99,0.84,0.75,0.71,0.64,0.60,0.62,  # Li-Ne
        1.60,1.40,1.24,1.14,1.09,1.04,1.00,1.01,  # Na-Ar
        2.00,1.74,  # K,Ca
        1.59,1.48,1.44,1.30,1.29,  # Sc-
        1.24,1.18,1.17,1.22,1.20,  # -Zn
        1.23,1.20,1.20,1.18,1.17,1.16,  # Ga-Kr
        2.15,1.90,  # Rb,Sr
        1.76,1.64,1.56,1.46,1.38,  # Y-
        1.36,1.34,1.30,1.36,1.40,  # -Cd
        1.42,1.40,1.40,1.37,1.36,1.36,  # In-Xe
        2.38,2.06,  # Cs,Ba
        1.94,1.84,1.90,1.88,1.86,1.85,1.83,  # La-Eu
        1.82,1.81,1.80,1.79,1.77,1.77,1.78,  # Gd-Yb
        1.74,1.64,1.58,1.50,1.41,  # Lu-
        1.36,1.32,1.30,1.30,1.32,  # -Hg
        1.44,1.45,1.50,1.42,1.48,1.46,  # Tl-Rn
        2.42,2.11,  # Fr,Ra
        2.01,1.90,1.84,1.83,1.80,1.80,1.73,  # Ac-Am
        1.68,1.68,1.68,1.65,1.67,1.73,1.76,  # Cm-No
        1.61,1.57,1.49,1.43,1.41,  # Lr-
        1.34,1.29,1.28,1.21,1.22,   # -Cn
        1.36,1.43,1.62,1.75,1.65,1.57,  # Nh-Og
    ]
    # fmt: on

    return length.AA2AU * torch.tensor(
        _ATOMIC, dtype=dtype, device=device, requires_grad=False
    )


##############################################################################


def COV_D3(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
) -> Tensor:
    """
    Covalent radii (taken from Pyykko and Atsumi, Chem. Eur. J. 15, 2009,
    188-197). Values for metals decreased by 10 %.
    """

    # fmt: off
    _COV_2009 = [
        0.00,  # None
        0.32,0.46,  # H,He
        1.20,0.94,0.77,0.75,0.71,0.63,0.64,0.67,  # Li-Ne
        1.40,1.25,1.13,1.04,1.10,1.02,0.99,0.96,  # Na-Ar
        1.76,1.54,  # K,Ca
        1.33,1.22,1.21,1.10,1.07,  # Sc-
        1.04,1.00,0.99,1.01,1.09,  # -Zn
        1.12,1.09,1.15,1.10,1.14,1.17,  # Ga-Kr
        1.89,1.67,  # Rb,Sr
        1.47,1.39,1.32,1.24,1.15,  # Y-
        1.13,1.13,1.08,1.15,1.23,  # -Cd
        1.28,1.26,1.26,1.23,1.32,1.31,  # In-Xe
        2.09,1.76,  # Cs,Ba
        1.62,1.47,1.58,1.57,1.56,1.55,1.51,  # La-Eu
        1.52,1.51,1.50,1.49,1.49,1.48,1.53,  # Gd-Yb
        1.46,1.37,1.31,1.23,1.18,  # Lu-
        1.16,1.11,1.12,1.13,1.32,  # -Hg
        1.30,1.30,1.36,1.31,1.38,1.42,  # Tl-Rn
        2.01,1.81,  # Fr,Ra
        1.67,1.58,1.52,1.53,1.54,1.55,1.49,  # Ac-Am
        1.49,1.51,1.51,1.48,1.50,1.56,1.58,  # Cm-No
        1.45,1.41,1.34,1.29,1.27,  # Lr-
        1.21,1.16,1.15,1.09,1.22,  # -Cn
        1.36,1.43,1.46,1.58,1.48,1.57  # Nh-Og
    ]
    # fmt: on

    t = torch.tensor(_COV_2009, dtype=dtype, device=device, requires_grad=False)
    return length.AA2AU * 4.0 / 3.0 * t


##############################################################################


# fmt: off
_EEQBC_COV_RADII: tuple[float, ...] = tuple(
    0.5 * r
    for r in (
        0.0000000000,  # dummy
        1.0873678902, 0.0045628280, 2.8385414023, 2.2369359793,  # H-Be
        2.2631432568, 2.5556464299, 2.6528219471, 2.5471166478,  # B-O
        2.0970520036, 1.1527679853, 3.9222564151, 3.6628112720,  # F-Mg
        3.1200757440, 3.2311571633, 3.3714412240, 3.4966508157,  # Al-S
        3.1641167151, 1.4177781099, 4.2825156987, 4.0979720404,  # Cl-Ca
        3.4027683492, 3.1330930644, 3.2083129359, 3.1971240284,  # Sc-Cr
        3.0122827243, 3.0215412255, 2.9286697665, 2.9318983659,  # Mn-Ni
        2.9333228012, 3.4211414769, 3.5543149265, 3.3547895521,  # Cu-Ge
        3.8566746758, 4.0522579752, 3.7055903624, 2.1533955559,  # As-Kr
        4.8750192244, 4.2251415193, 3.8193395754, 3.7700784196,  # Rb-Zr
        3.8026660286, 3.4791250751, 3.3748738252, 3.3400607232,  # Nb-Ru
        3.3194948126, 3.5185381046, 3.6974620558, 4.2120386946,  # Rh-Cd
        4.2834967376, 4.0408029917, 4.1029792717, 4.5056357496,  # In-Te
        4.1912939737, 3.1889722321, 5.3761906399, 4.9848540155,  # I-Ba
        4.1643020686, 4.2242687055, 4.0906998457, 4.0483164017,  # La-Nd
        4.0130748483, 3.6618368303, 3.8161213688, 3.6044393411,  # Pm-Gd
        3.7159335631, 3.8610077243, 3.8543967507, 3.7804332520,  # Tb-Er
        3.6171475823, 3.6614908934, 3.9127576452, 3.7447075110,  # Tm-Hf
        3.7737132271, 3.3371881773, 3.3105897209, 3.3868061092,  # Ta-Os
        3.4036207674, 3.5310959808, 3.5697281366, 4.3942379403,  # Ir-Hg
        4.6313791191, 4.3952892419, 4.2961541488, 4.6294486870,  # Tl-Po
        4.5547581691, 3.6325616087, 5.0182872162, 4.4284455579,  # At-Ra
        3.7478960318, 2.9868700652, 3.6306659286, 3.8514208797,  # Ac-U
        3.4838982283, 3.5107992105, 3.4255592145, 3.5581888894,  # Np-Cm
        3.3079867688, 3.4972376288, 3.4590842861, 3.2327976004,  # Bk-Fm
        3.4619632872, 3.7360296053, 3.5692246969,  # Md-Lr
    )
)

_EEQBC2025_COV_RADII: tuple[float, ...] = tuple(
    0.5 * r
    for r in (
        0.0000000000,  # dummy
        1.1980006149, 2.2610217725, 2.3787175190, 2.4632164676,  # H-Be
        2.4613895807, 2.6763007964, 2.7655085211, 2.6466398902,  # B-O
        2.0647114131, 2.2964278893, 3.0473595746, 3.3597126173,  # F-Mg
        2.9413551863, 3.3593150082, 3.7124038217, 3.7950496861,  # Al-S
        3.6218412465, 2.3368507550, 3.2678005729, 2.6934639460,  # Cl-Ca
        3.0942813806, 3.1994190934, 3.1865351525, 3.0245247746,  # Sc-Cr
        2.9516405455, 2.7967091405, 2.8624752847, 2.9325871383,  # Mn-Ni
        2.8750457420, 3.2880254556, 3.4129389757, 3.5547538315,  # Cu-Ge
        3.8824044195, 4.1349986852, 3.9489265588, 3.6264077864,  # As-Kr
        3.8936921777, 3.5213571939, 3.2417303558, 3.5464510864,  # Rb-Zr
        3.6460575764, 3.4102131328, 3.4469009914, 3.3043609242,  # Nb-Ru
        3.3574938698, 3.4236287446, 3.6341385880, 3.8313216784,  # Rh-Cd
        3.8271624151, 4.1254263093, 3.9895425056, 4.5341418141,  # In-Te
        4.6758001321, 4.3188262237, 2.8314213049, 4.8914010315,  # I-Ba
        3.6004533315, 2.8758092017, 2.9967129499, 3.1042023757,  # La-Nd
        3.1982774792, 3.2789382603, 3.3461847191, 3.4000168555,  # Pm-Gd
        3.4404346695, 3.4674381612, 3.4810273305, 3.4812021775,  # Tb-Er
        3.4679627021, 3.4413089043, 3.4012407842, 3.5004027339,  # Tm-Hf
        3.6576246465, 3.2722427492, 3.4847840299, 3.3869572767,  # Ta-Os
        3.4600493844, 3.5857257632, 3.5138481825, 4.0752898970,  # Ir-Hg
        4.2705802544, 4.3281934906, 4.0616856521, 4.3269140322,  # Tl-Po
        4.7950102995, 4.0621301306, 4.7045604278, 4.3693314868,  # At-Ra
        3.2349557337, 2.0334056417, 2.5551666814, 3.0015806363,  # Ac-U
        3.3726475065, 3.6683672921, 3.8887399930, 4.0337656091,  # Np-Cm
        4.1034441406, 4.0977755873, 4.0167599494, 3.8603972267,  # Bk-Fm
        3.6286874194, 3.3216305273, 2.9392265506,  # Md-Lr
    )
)

_EEQBC_GXTB_COV_RADII: tuple[float, ...] = tuple(
    0.5 * r
    for r in (
        0.0000000000,  # dummy
        0.5930850061, 0.6828783524, 2.5060627321, 2.1530174721,  # H-Be
        2.0808370973, 2.1547612587, 2.3825166136, 2.3845548778,  # B-O
        2.2785689025, 1.5895245890, 3.2262348700, 3.0085723165,  # F-Mg
        2.4255063979, 2.8239473425, 3.1186237627, 3.3331763174,  # Al-S
        3.1216907679, 1.5732371114, 3.2900208529, 3.4202206471,  # Cl-Ca
        2.9200724722, 3.0066744258, 2.8630113712, 2.8148129713,  # Sc-Cr
        2.4967937635, 3.0257979292, 3.1144574229, 2.8415686668,  # Mn-Ni
        2.3076713228, 2.7929299468, 2.9384555000, 3.1211972610,  # Cu-Ge
        3.3019239452, 3.5482037468, 3.5268705061, 2.3017605635,  # As-Kr
        3.6453427844, 3.6627725418, 3.1732780680, 3.3336121647,  # Rb-Zr
        3.1865126417, 3.1583027293, 2.9482110819, 3.1853598435,  # Nb-Ru
        3.2430942807, 3.1951785079, 2.9793621882, 3.1543875559,  # Rh-Cd
        3.1850367978, 3.5529181164, 3.4500895536, 3.8418786490,  # In-Te
        3.8953057563, 2.8735372659, 3.7155011702, 3.9719089931,  # I-Ba
        3.1569703924, 3.4936913809, 3.3335208117, 3.9243845028,  # La-Nd
        3.8732096780, 3.1689369113, 3.4987436252, 3.5190884141,  # Pm-Gd
        3.6663276643, 3.7941855096, 3.6947440641, 3.7383619093,  # Tb-Er
        3.7065668579, 3.5989802683, 3.5113445936, 3.3622392888,  # Tm-Hf
        3.0067203462, 3.0264024510, 2.8716706964, 3.2964048554,  # Ta-Os
        3.3131562414, 3.4380505276, 2.9801688586, 3.6006573663,  # Ir-Hg
        3.4878494275, 4.0080167544, 3.4867375894, 3.8412537998,  # Tl-Po
        4.0986699510, 3.0264945260, 4.1292282410, 3.7772409489,  # At-Ra
        1.8907313528, 1.0395376590, 1.9323562902, 3.0573080720,  # Ac-U
        2.7107637944, 3.3756041761, 3.2094752255, 3.2207515613,  # Np-Cm
        2.7188494129, 2.7941335957, 3.2020860461, 1.5623494196,  # Bk-Fm
        2.8208057454, 2.8130190589, 2.7482546063,  # Md-Lr
    )
)
# fmt: on


def EEQBC_COV_RADII(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
) -> Tensor:
    """
    Covalent radii (Bohr) for the original EEQBC coordination numbers
    (:data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc`,
    :data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc_en`), covering ``Z = 1`` to ``103``
    (H--Lr) with a dummy ``0.0`` entry at ``Z = 0``.

    Values are already in atomic units (Bohr) with the upstream ``0.5`` factor
    applied once; no Angstrom-to-Bohr conversion is performed. Matches the
    ``eeqbc_cov_radii`` table of ``thfroitzheim/multicharge`` (branch
    ``eeqbc2026``, commit ``8abf1566a13c9c343d42f27ba9ab7d63b2da2454``;
    `eeqbc2025.f90 <https://github.com/thfroitzheim/multicharge/blob/8abf1566a13c9c343d42f27ba9ab7d63b2da2454/src/multicharge/param/eeqbc2025.f90#L273-L299>`__).
    See :mod:`tad_mctc.ncoord.eeqbc` for a comparison of all three EEQBC
    parametrizations.

    Parameters
    ----------
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.
    dtype : torch.dtype, optional
        Floating-point precision of the returned tensor. Defaults to
        ``torch.double``.

    Returns
    -------
    Tensor
        Covalent radii in Bohr, shape ``(104,)``.
    """
    return torch.tensor(
        _EEQBC_COV_RADII, dtype=dtype, device=device, requires_grad=False
    )


def EEQBC2025_COV_RADII(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
) -> Tensor:
    """
    Covalent radii (Bohr) for the EEQBC2025 coordination numbers
    (:data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc2025`,
    :data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc2025_en`), covering ``Z = 1`` to
    ``103`` (H--Lr) with a dummy ``0.0`` entry at ``Z = 0``.

    Values are already in atomic units (Bohr) with the upstream ``0.5`` factor
    applied once; no Angstrom-to-Bohr conversion is performed. Taken from
    ``grimme-lab/multicharge`` (commit
    ``21be57d94b46525eda7b978c8116020580a8d444``;
    `eeqbc2025.f90 <https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param/eeqbc2025.f90#L292-L318>`__).
    See :mod:`tad_mctc.ncoord.eeqbc` for a comparison of all three EEQBC
    parametrizations.

    Parameters
    ----------
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.
    dtype : torch.dtype, optional
        Floating-point precision of the returned tensor. Defaults to
        ``torch.double``.

    Returns
    -------
    Tensor
        Covalent radii in Bohr, shape ``(104,)``.
    """
    return torch.tensor(
        _EEQBC2025_COV_RADII, dtype=dtype, device=device, requires_grad=False
    )


def EEQBC_GXTB_COV_RADII(
    device: torch.device | None = None, dtype: torch.dtype = torch.double
) -> Tensor:
    """
    Covalent radii (Bohr) for the g-xTB EEQBC coordination numbers
    (:data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc_gxtb`,
    :data:`~tad_mctc.ncoord.eeqbc.cn_eeqbc_gxtb_en`), covering ``Z = 1`` to
    ``103`` (H--Lr) with a dummy ``0.0`` entry at ``Z = 0``.

    Values are already in atomic units (Bohr) with the upstream ``0.5`` factor
    applied once; no Angstrom-to-Bohr conversion is performed. Taken from
    ``thfroitzheim/multicharge`` (branch ``eeqbc-gxtb``, commit
    ``cefa92a17c708315b222d387df15d751ac75adea``;
    `eeqbc2025.f90 <https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param/eeqbc2025.f90#L343-L369>`__).
    See :mod:`tad_mctc.ncoord.eeqbc` for a comparison of all three EEQBC
    parametrizations.

    Parameters
    ----------
    device : torch.device | None, optional
        Device of the returned tensor. Defaults to ``None``.
    dtype : torch.dtype, optional
        Floating-point precision of the returned tensor. Defaults to
        ``torch.double``.

    Returns
    -------
    Tensor
        Covalent radii in Bohr, shape ``(104,)``.
    """
    return torch.tensor(
        _EEQBC_GXTB_COV_RADII, dtype=dtype, device=device, requires_grad=False
    )


##############################################################################


def VDW_D3(
    device: torch.device | None = None, dtype: torch.dtype | None = torch.double
) -> Tensor:
    """D3 pairwise van-der-Waals radii (only homoatomic pairs present here)"""
    if dtype is None:
        dtype = torch.double

    # fmt: off
    _VDW_D3 = [
        0.00000,                            # dummy value
        1.09155, 0.86735, 1.74780, 1.54910, # H-Be
        1.60800, 1.45515, 1.31125, 1.24085, # B-O
        1.14980, 1.06870, 1.85410, 1.74195, # F-Mg
        2.00530, 1.89585, 1.75085, 1.65535, # Al-S
        1.55230, 1.45740, 2.12055, 2.05175, # Cl-Ca
        1.94515, 1.88210, 1.86055, 1.72070, # Sc-Cr
        1.77310, 1.72105, 1.71635, 1.67310, # Mn-Ni
        1.65040, 1.61545, 1.97895, 1.93095, # Cu-Ge
        1.83125, 1.76340, 1.68310, 1.60480, # As-Kr
        2.30880, 2.23820, 2.10980, 2.02985, # Rb-Zr
        1.92980, 1.87715, 1.78450, 1.73115, # Nb-Ru
        1.69875, 1.67625, 1.66540, 1.73100, # Rh-Cd
        2.13115, 2.09370, 2.00750, 1.94505, # In-Te
        1.86900, 1.79445, 2.52835, 2.59070, # I-Ba
        2.31305, 2.31005, 2.28510, 2.26355, # La-Nd
        2.24480, 2.22575, 2.21170, 2.06215, # Pm-Gd
        2.12135, 2.07705, 2.13970, 2.12250, # Tb-Er
        2.11040, 2.09930, 2.00650, 2.12250, # Tm-Hf
        2.04900, 1.99275, 1.94775, 1.87450, # Ta-Os
        1.72280, 1.67625, 1.62820, 1.67995, # Ir-Hg
        2.15635, 2.13820, 2.05875, 2.00270, # Tl-Po
        1.93220, 1.86080, 2.53980, 2.46470, # At-Ra
        2.35215, 2.21260, 2.22970, 2.19785, # Ac-U
        2.17695, 2.21705                    # Np-Pu
    ]
    # fmt: on

    return length.AA2AU * torch.tensor(
        _VDW_D3, dtype=dtype, device=device, requires_grad=False
    )


##############################################################################


def _read_vdw_rad_pairwise() -> Tensor:
    """
    Read the reference VDW radii file, on the CPU in double precision.

    Regenerated with the following script whenever the Angstrom source or
    `length.AA2AU` changes:

    .. code-block:: python

        import re
        import torch
        from tad_mctc.units.length import AA2AU

        source = Path("s-dftd3/src/dftd3/data/vdwrad.f90").read_text()
        start = source.index("vdwrad(max_elem*(1+max_elem)/2)")
        body = source[source.index("[", start):source.index("]", start)]
        angstrom = [float(v) for v in re.findall(r"([0-9.]+)_wp", body)]

        max_elem = 103
        table = torch.zeros(max_elem + 1, max_elem + 1, dtype=torch.float64)
        for num1 in range(1, max_elem + 1):
            for num2 in range(1, max_elem + 1):
                hi, lo = max(num1, num2), min(num1, num2)
                index = lo + hi * (hi - 1) // 2 - 1
                table[num1, num2] = angstrom[index] * AA2AU
        torch.save(table, "vdw-pairwise.pt")

    Returns
    -------
    Tensor
        Pair-wise VDW radii, shape ``(104, 104)``.
    """
    path = Path(__file__).parent / "vdw-pairwise.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


# Read once at import, not on first use: file I/O is not traceable, so a
# lazily filled cache would make a cold first call fail under
# `torch.compile(fullgraph=True)` (and `torch.load` has no vmap/functorch
# story). The table is 104x104.
_VDW_PAIRWISE_TABLE = _read_vdw_rad_pairwise()


def _load_vdw_rad_pairwise(
    device: torch.device | None = None, dtype: torch.dtype | None = torch.double
) -> Tensor:
    """
    VDW radii on ``device`` as ``dtype``.

    Parameters
    ----------
    dtype : torch.dtype, optional
        Floating point precision for tensor. Defaults to `torch.double`.
    device : Optional[torch.device], optional
        Device of tensor. Defaults to None.

    Returns
    -------
    Tensor
        VDW radii, a fresh copy the caller may modify.
    """
    if dtype is None:
        dtype = torch.double

    return _VDW_PAIRWISE_TABLE.to(device=device, dtype=dtype, copy=True)


def VDW_PAIRWISE(
    device: torch.device | None = None, dtype: torch.dtype | None = torch.double
) -> Tensor:
    """
    Pair-wise Van-der-Waals radii, as a `(MAX_ELEMENT, MAX_ELEMENT)`
    tensor loaded from the packaged data file (see
    :func:`_load_vdw_rad_pairwise`).
    """
    return _load_vdw_rad_pairwise(dtype=dtype, device=device)

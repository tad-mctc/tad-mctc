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
Coordination numbers against the mctc-lib Fortran reference, for every
variant and every reference sample -- molecules and periodic cells alike
-- through every evaluation path that accepts the sample (see
`_paths.py`): the dense path and the neighbour list take both, the
precomputed periodic shifts only cells.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tad_mctc.batch import pack
from tad_mctc.data.structures import get_structure
from tad_mctc.ncoord import cn_eeq
from tad_mctc.typing import DD, Tensor

from ..conftest import DEVICE
from ..utils import load_batch, load_structure
from ._paths import (
    SPARSE_FLOAT_ABS_TOL,
    Bind,
    bind_dense,
    bind_precomputed,
    bind_sparse,
)
from ._variants import _FLOAT_ABS_TOLS, _REF_OVERRIDES, PRESETS, VARIANTS
from .samples import (
    CELL_PAIRS,
    CELL_REFS,
    LARGE_CRYSTALS,
    MOLECULE_PAIRS,
    MOLECULE_REFS,
    REFERENCES_DIR,
    REPRESENTATIVE_CELLS,
    REPRESENTATIVE_MOLECULES,
    SMALL_CELL_REFS,
    Source,
    SourcePair,
    get_refs,
    load_refs,
    pair_id,
    source_id,
)

ATOL_DOUBLE = 1e-11
"""Double-precision tolerance for every sample but `CUTOFF_SOURCE`."""

CUTOFF_SOURCE = ("other", "periodic_one_atom")
"""A 5 Bohr cubic cell with the default 25 Bohr cutoff: 30 images sit at
exactly the cutoff, each adding ~2.5e-10 to the CN, and `distance <= cutoff`
flips on a last-bit difference. CI saw this sample off by 5e-10 once
(py313, torch 2.6.0 and 2.7.1) and could not be reproduced locally."""

ATOL_CUTOFF_SOURCE = 1e-8
"""Covers a few images flipping (30 x 2.5e-10 = 7.5e-9 at most)."""


def _assert_close(
    ref: Tensor,
    cn: Tensor,
    dtype: torch.dtype,
    abs_tol: float | None,
    atol: float = ATOL_DOUBLE,
) -> None:
    """
    In double precision, every sample agrees with Fortran to ~1e-14, so
    compare with `rtol=0` and a tight `atol`: a relative tolerance hides
    ~1e-5 absolute errors on CNs of order 1, which once masked a reference
    generated from an unwrapped periodic cell (``x23/acetic``).

    In single precision, the default `pytest.approx` (1e-6 relative)
    suffices for d3/d4/eeq. `gfn2` multiplies two sigmoids and the EEQBC
    variants compound more roundoff (e.g. `r0**norm_exp` and EN weighting),
    up to ~1e-5, so they pass `abs_tol` instead.
    """
    if dtype == torch.double:
        # `assert_close` over `allclose`: on failure it reports the max
        # abs/rel deviation and the offending index instead of a bare
        # `False`, which is what a rare, tolerance-boundary mismatch
        # needs to be diagnosed rather than re-guessed at.
        torch.testing.assert_close(cn, ref, atol=atol, rtol=0)
    elif abs_tol is None:
        assert pytest.approx(ref.cpu()) == cn.cpu()
    else:
        torch.testing.assert_close(cn, ref, atol=abs_tol, rtol=0)


def _ref(source: Source, key: str, dd: DD) -> Tensor:
    """`get_refs(source)[key]`, moved to `dd`."""
    return get_refs(source)[key].to(**dd)


def _float_abs_tol(*tols: float | None) -> float | None:
    """The largest of the given `float32` tolerances, or `None` if none
    is set."""
    set_tols = [tol for tol in tols if tol is not None]
    return max(set_tols) if set_tols else None


def test_every_reference_file_is_listed() -> None:
    """Each reference file belongs to exactly one sample list, matches the
    structure's periodicity and atom count, and representative sets are
    valid subsets."""
    files = {
        (path.parent.name, path.stem)
        for path in REFERENCES_DIR.glob("*/*.json")
    }
    assert set(MOLECULE_REFS).isdisjoint(CELL_REFS)
    assert set(SMALL_CELL_REFS).isdisjoint(LARGE_CRYSTALS)
    assert files == set(MOLECULE_REFS) | set(CELL_REFS)
    assert set(REPRESENTATIVE_MOLECULES) <= set(MOLECULE_REFS)
    assert set(REPRESENTATIVE_CELLS) <= set(CELL_REFS)

    first_key = next(iter(VARIANTS.values())).ref_key
    for source in MOLECULE_REFS:
        structure = get_structure(*source)
        assert structure.lattice is None, source
        assert (
            get_refs(source)[first_key].shape[0] == structure.numbers.shape[0]
        )

    for source in CELL_REFS:
        structure = get_structure(*source)
        assert structure.lattice is not None, source
        assert (
            get_refs(source)[first_key].shape[0] == structure.numbers.shape[0]
        )


def test_every_preset_is_listed() -> None:
    """Every public `CNModel` preset exported by `tad_mctc.ncoord` is
    covered by `VARIANTS`, using the preset directly except where an
    explicit uncapped reference model is required."""
    assert _REF_OVERRIDES.keys() <= PRESETS.keys()
    assert _FLOAT_ABS_TOLS.keys() <= PRESETS.keys()
    assert VARIANTS.keys() == PRESETS.keys()

    for name, preset in PRESETS.items():
        variant = VARIANTS[name]
        if preset.cn_max is not None:
            assert variant.call is not preset
            assert variant.call.cn_max is None
            assert variant.call.count is preset.count
            assert variant.call.cutoff == preset.cutoff
            assert variant.call.rcov is preset.rcov
            assert variant.call.en is preset.en
            assert variant.call.pair_weight is preset.pair_weight
        else:
            assert variant.call is preset


def _minimal_ref_payload() -> dict[str, object]:
    """Minimal valid 1-atom reference payload covering every variant."""
    payload: dict[str, object] = {}
    for variant in VARIANTS.values():
        payload[variant.ref_key] = [0.0]
        payload[variant.dref_key] = [[[0.0, 0.0, 0.0]]]
    return payload


def _bad_ref_payload(case: str) -> object:
    """Build one invalid reference JSON payload for `load_refs` validation."""
    if case == "non-object":
        return []

    payload = _minimal_ref_payload()
    variant = next(iter(VARIANTS.values()))
    if case == "missing-key":
        del payload[variant.ref_key]
    elif case == "unexpected-key":
        payload["cn_stale_extra"] = [0.0]
    elif case == "non-1d-cn":
        payload[variant.ref_key] = [[0.0]]
    elif case == "bad-grad-shape":
        payload[variant.dref_key] = [[0.0, 0.0, 0.0]]
    elif case == "inconsistent-nat":
        payload[variant.ref_key] = [0.0, 0.0]
        payload[variant.dref_key] = [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    elif case == "non-finite":
        payload[variant.ref_key] = [float("nan")]

    return payload


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing-key", "missing keys"),
        ("unexpected-key", "unexpected keys.*cn_stale_extra"),
        ("non-1d-cn", "must be 1D"),
        ("bad-grad-shape", "shape .* does not match"),
        ("inconsistent-nat", "inconsistent atom count"),
        ("non-finite", "non-finite"),
        ("non-object", "expected a JSON object"),
    ],
)
def test_load_refs_rejects_invalid_payload(
    tmp_path: Path, case: str, match: str
) -> None:
    """Invalid reference JSON payloads fail with an informative error."""
    path = tmp_path / f"{case}.json"
    path.write_text(json.dumps(_bad_ref_payload(case)))

    with pytest.raises(ValueError, match=match):
        load_refs(path)


########################################################################
# Single structures


def _check_single(
    bind: Bind,
    source: Source,
    variant_name: str,
    dtype: torch.dtype,
    path_float_abs_tol: float | None = None,
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    variant = VARIANTS[variant_name]

    structure = load_structure(*source, dd)
    ref = _ref(source, variant.ref_key, dd)

    cn = bind(variant.call, structure)(structure)
    atol = ATOL_CUTOFF_SOURCE if source == CUTOFF_SOURCE else ATOL_DOUBLE
    abs_tol = _float_abs_tol(variant.abs_tol, path_float_abs_tol)
    _assert_close(ref, cn, dtype, abs_tol, atol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("source", MOLECULE_REFS + CELL_REFS, ids=source_id)
def test_single_dense(
    variant_name: str, source: Source, dtype: torch.dtype
) -> None:
    _check_single(bind_dense, source, variant_name, dtype)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("source", CELL_REFS, ids=source_id)
def test_single_precomputed(
    variant_name: str, source: Source, dtype: torch.dtype
) -> None:
    _check_single(bind_precomputed, source, variant_name, dtype)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("source", MOLECULE_REFS + CELL_REFS, ids=source_id)
def test_single_sparse(
    variant_name: str, source: Source, dtype: torch.dtype
) -> None:
    _check_single(
        bind_sparse, source, variant_name, dtype, SPARSE_FLOAT_ABS_TOL
    )


########################################################################
# Batches


def _check_batch(
    bind: Bind,
    pair: SourcePair,
    variant_name: str,
    dtype: torch.dtype,
    path_float_abs_tol: float | None = None,
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}
    variant = VARIANTS[variant_name]

    structure = load_batch(pair, dd)
    ref = pack([_ref(source, variant.ref_key, dd) for source in pair])

    cn = bind(variant.call, structure)(structure)
    atol = ATOL_CUTOFF_SOURCE if CUTOFF_SOURCE in pair else ATOL_DOUBLE
    abs_tol = _float_abs_tol(variant.abs_tol, path_float_abs_tol)
    _assert_close(ref, cn, dtype, abs_tol, atol)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("pair", MOLECULE_PAIRS + CELL_PAIRS, ids=pair_id)
def test_batch_dense(
    variant_name: str,
    pair: SourcePair,
    dtype: torch.dtype,
) -> None:
    _check_batch(bind_dense, pair, variant_name, dtype)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("pair", CELL_PAIRS, ids=pair_id)
def test_batch_precomputed(
    variant_name: str,
    pair: SourcePair,
    dtype: torch.dtype,
) -> None:
    _check_batch(bind_precomputed, pair, variant_name, dtype)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("variant_name", list(VARIANTS))
@pytest.mark.parametrize("pair", MOLECULE_PAIRS + CELL_PAIRS, ids=pair_id)
def test_batch_sparse(
    variant_name: str,
    pair: SourcePair,
    dtype: torch.dtype,
) -> None:
    _check_batch(bind_sparse, pair, variant_name, dtype, SPARSE_FLOAT_ABS_TOL)


########################################################################
# Coordination number cap


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("cn_max", [49, 51.0, torch.tensor(49)])
def test_single_cnmax(dtype: torch.dtype, cn_max: int | float | Tensor) -> None:
    """A cap far above every CN in the sample leaves it unchanged."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    source = ("mb16_43", "01")

    structure = load_structure(*source, dd)
    ref = _ref(source, "cn_eeq", dd)

    cn = cn_eeq.replace(cn_max=cn_max)(structure)
    _assert_close(ref, cn, dtype, abs_tol=1e-5)

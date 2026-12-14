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
Coordination number references computed by mctc-lib itself (see
``tools/refs``), one JSON file per structure under
``test/references/<collection>/<record>.json``. The molecules are listed
in `MOLECULE_REFS`, the periodic cells in `CELL_REFS`, and `get_refs`
loads and caches the references of both, keyed by the
``(collection, record)`` pair -- the same pair `test/utils.py`'s loaders
take.

Also the hand-built periodic structures that several tests share:
`carbon_pair`, a small cell, and `bulk_and_slab`, a batch of two cells.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import torch

from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.tree import Node, child
from tad_mctc.typing import DD, Tensor

from ..utils import load_structure
from ._variants import VARIANTS

REFERENCES_DIR = Path(__file__).resolve().parents[1] / "references"

Source = tuple[str, str]
"""One ``(collection, record)`` key accepted by `load_structure`."""

SourcePair = tuple[Source, Source]
"""Two structures paired for batched tests."""

Refs = dict[str, Tensor]
"""One CN/dCN-dr pair per counting-function variant: ``cn_<variant>`` is
the coordination number, ``dcn_<variant>dr`` its derivative w.r.t.
positions."""

_REF_KEYS: tuple[str, ...] = tuple(
    key
    for variant in VARIANTS.values()
    for key in (variant.ref_key, variant.dref_key)
)
_EXPECTED_KEYS: frozenset[str] = frozenset(_REF_KEYS)


def load_refs(path: Path) -> Refs:
    """Load and validate one Fortran reference JSON file."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: expected a JSON object, got {type(data).__name__}"
        )

    # Verify exact variant key set so missing or stale keys never go silent.
    actual = set(data)
    if actual != _EXPECTED_KEYS:
        parts = [
            f"{label}: {keys}"
            for label, keys in (
                ("missing keys", sorted(_EXPECTED_KEYS - actual)),
                ("unexpected keys", sorted(actual - _EXPECTED_KEYS)),
            )
            if keys
        ]
        raise ValueError(f"{path}: reference key mismatch ({'; '.join(parts)})")

    loaded: Refs = {
        key: torch.tensor(data[key], dtype=torch.double) for key in _REF_KEYS
    }

    # Verify 1D CNs, shared atom count, (nat, nat, 3) gradients, finiteness.
    nat: int | None = None
    for variant in VARIANTS.values():
        cn = loaded[variant.ref_key]
        dcn = loaded[variant.dref_key]
        if cn.ndim != 1:
            raise ValueError(
                f"{path}: '{variant.ref_key}' must be 1D, "
                f"got shape {tuple(cn.shape)}"
            )

        if nat is None:
            nat = cn.shape[0]
        elif cn.shape[0] != nat:
            raise ValueError(
                f"{path}: inconsistent atom count for '{variant.ref_key}' "
                f"({cn.shape[0]} vs {nat})"
            )

        expected_dshape = (nat, nat, 3)
        if tuple(dcn.shape) != expected_dshape:
            raise ValueError(
                f"{path}: '{variant.dref_key}' shape {tuple(dcn.shape)} "
                f"does not match expected {expected_dshape}"
            )

        if not (torch.isfinite(cn).all() and torch.isfinite(dcn).all()):
            raise ValueError(
                f"{path}: non-finite reference values for '{variant.name}'"
            )

    return loaded


MOLECULE_REFS: list[Source] = [
    ("heavy28", "pbh4_bih3"),
    ("mb16_43", "01"),
    ("mb16_43", "02"),
    ("mb16_43", "03"),
    ("mb16_43", "SiH4"),
    ("other", "C6H5I-CH3SH"),
    ("other", "AmF3"),  # actinide (EEQBC2025 / EEQBC g-xTB EN override)
]
"""The reference molecules."""

LARGE_CRYSTALS: list[Source] = [
    ("x23", "acetic"),
    ("x23", "anthracene"),
]
"""Cells whose all-pairs Jacobian takes ~1 s each (the sparse one takes
milliseconds). Run through the all-pairs paths for every variant and
dtype, they would be a third of the whole suite, and the smaller cells
already cover the all-pairs periodic code."""

SMALL_CELL_REFS: list[Source] = [
    ("other", "diamond"),
    ("other", "nacl"),
    ("other", "periodic_cubic"),
    ("other", "periodic_one_atom"),
    ("other", "periodic_triclinic"),
    ("x23", "ammonia"),
]
"""The reference cells except the `LARGE_CRYSTALS`."""

CELL_REFS: list[Source] = SMALL_CELL_REFS + LARGE_CRYSTALS
"""The reference cells."""


_KNOWN_REFS: frozenset[Source] = frozenset(MOLECULE_REFS + CELL_REFS)


@cache
def get_refs(source: Source) -> Refs:
    """Load and cache Fortran references for one listed
    ``(collection, record)`` source on first access."""
    if source not in _KNOWN_REFS:
        raise KeyError(source)

    collection, record = source
    return load_refs(REFERENCES_DIR / collection / f"{record}.json")


REPRESENTATIVE_MOLECULES: list[Source] = [
    ("mb16_43", "SiH4"),  # small molecule
    ("mb16_43", "01"),  # mid-size molecule, many elements
]
"""Molecules for the tests that do not need every reference sample
(gradients, autograd checks)."""

REPRESENTATIVE_CELLS: list[Source] = [
    ("other", "periodic_one_atom"),  # interacts only with its own images
    ("other", "periodic_triclinic"),  # non-orthogonal cell
]
"""Cells for the tests that do not need every reference sample."""

MOLECULE_PAIR: SourcePair = (("mb16_43", "01"), ("mb16_43", "SiH4"))
"""Two molecules of different sizes (the smaller one padded in a batch)."""

CELL_PAIR: SourcePair = (
    ("other", "periodic_triclinic"),
    ("other", "periodic_one_atom"),
)
"""Two cells of different sizes: the one-atom cell needs far more images,
so a shared shift table must cover the more demanding lattice."""

MOLECULE_PAIRS: list[SourcePair] = [MOLECULE_PAIR]
"""Molecules to batch. Molecules and periodic cells are never mixed, as
`pack_structures` rejects that."""

CELL_PAIRS: list[SourcePair] = [CELL_PAIR]
"""Cells to batch."""


def source_id(source: Source) -> str:
    """Readable pytest id for one sample, its record name."""
    return source[1]


def pair_id(pair: SourcePair) -> str:
    """Readable pytest id for a pair of samples, e.g. ``01+SiH4``."""
    (_, record1), (_, record2) = pair
    return f"{record1}+{record2}"


def bulk_and_slab(dd: DD) -> Structure:
    """A batch of two cells with different lattices and periodicity, so
    each pair must pick up its own system's cell. Not a `CELL_PAIRS`
    entry: the slab has no Fortran reference."""
    bulk = load_structure("other", "periodic_cubic", dd)
    triclinic = load_structure("other", "periodic_triclinic", dd)
    slab = triclinic.replace(
        periodic=torch.tensor([True, True, False], device=dd["device"])
    )
    return pack_structures([bulk, slab])


PLACEHOLDER = 1.0
"""A short lattice vector length for non-periodic axes, as the Turbomole
`$cell` reader writes for a slab or wire. Images along such an axis would
land inside the cutoff if they were not masked out."""


def carbon_pair(dd: DD, lattice: Tensor, periodic: list[bool]) -> Structure:
    """Two carbon atoms 2 Bohr apart in `lattice`, periodic along the axes
    `periodic` marks."""
    numbers = torch.tensor([6, 6], device=dd["device"])
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.4, 1.4, 0.0]], **dd)
    return Structure(
        numbers=numbers,
        positions=positions,
        lattice=lattice,
        periodic=torch.tensor(periodic, device=dd["device"]),
    )


def sample_molecule(dd: DD) -> Structure:
    """Small multi-element molecule (H, C, N, O) with padding-free indices."""
    numbers = torch.tensor([6, 7, 8, 1, 1, 6], device=dd["device"])
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.4, 0.3, 0.1],
            [-1.8, 1.5, -0.4],
            [0.5, -1.9, 0.8],
            [2.9, 1.8, -0.7],
            [-0.9, -1.2, 2.2],
        ],
        **dd,
    )
    return Structure(numbers=numbers, positions=positions)


class InverseENSumWeight(Node):
    """Custom pair weight singular at ``en_i + en_j == 0`` (e.g. ``Z = 0``)."""

    scale: Tensor | float = child(default=1.0)

    def __call__(self, en_i: Tensor, en_j: Tensor) -> Tensor:
        return self.scale / (en_i + en_j)

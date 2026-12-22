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
Test the `get_structure` resolver, the optional `charge`/`uhf` fields on
`Structure` and the mstore records that carry them.
"""

from __future__ import annotations

import pytest
import torch

from tad_mctc.data.structures import (
    collections,
    get_structure,
    get_structures,
    list_collections,
    list_records,
)
from tad_mctc.data.structures.mstore import mb16_43
from tad_mctc.io.structure import Structure


def test_structure_accepts_charge_and_uhf() -> None:
    structure = Structure(
        numbers=torch.tensor([3, 1]),
        positions=torch.zeros((2, 3)),
        charge=torch.tensor(1),
        uhf=torch.tensor(1),
    )

    assert structure.charge == 1
    assert structure.uhf == 1


def test_structure_charge_and_uhf_are_absent_by_default() -> None:
    # a `Structure` without `charge`/`uhf` is neutral, closed-shell: the
    # fields are `None` rather than present-and-zero.
    structure = Structure(
        numbers=torch.tensor([3, 1]),
        positions=torch.zeros((2, 3)),
    )

    assert structure.charge is None
    assert structure.uhf is None


def test_mb16_43_open_shell_records_have_uhf() -> None:
    # mstore's mindless02/07/08 are the three currently-mirrored mb16_43
    # records built with `uhf=1` upstream. `mb16_43` itself holds raw
    # per-record dicts, not `Structure` instances -- only `get_structure`
    # wraps a record -- so this stays a plain dict subscript.
    for record in ("02", "07", "08"):
        assert mb16_43[record]["uhf"] == torch.tensor(1)


def test_mb16_43_closed_shell_records_have_no_uhf_key() -> None:
    for record in ("01", "03", "H2", "LiH", "S2", "SiH4"):
        assert "uhf" not in mb16_43[record]


def test_list_collections_covers_every_source() -> None:
    names = list_collections()

    assert "other" in names
    assert "glu_ala" in names
    assert "x23" in names
    assert len(names) == len(set(names))


def test_get_structure_other_looks_up_real_record() -> None:
    structure = get_structure("other", "diamond")
    assert structure.lattice is not None
    assert structure.numbers.shape[-1] == 8


def test_get_structure_record_is_scoped_to_its_collection() -> None:
    # "diamond" exists only in "other"; another collection must not find it
    assert "diamond" not in collections["x23"]
    with pytest.raises(KeyError, match="in collection 'x23'"):
        get_structure("x23", "diamond")


def test_get_structure_defaults_to_float64_across_collections() -> None:
    """Floating-point structure fields default to float64 across collections."""
    for collection, record in (
        ("other", "H"),
        ("other", "diamond"),
        ("x23", "acetic"),
        ("glu_ala", "0001"),
    ):
        structure = get_structure(collection, record)
        assert structure.positions.dtype == torch.double
        if structure.lattice is not None:
            assert structure.lattice.dtype == torch.double


def test_get_structure_moves_to_device_and_dtype() -> None:
    structure = get_structure("other", "diamond", dtype=torch.float32)

    assert structure.positions.dtype == torch.float32
    assert structure.lattice is not None
    assert structure.lattice.dtype == torch.float32
    assert structure.numbers.dtype == torch.long


def test_get_structure_error_lists_valid_collections() -> None:
    with pytest.raises(KeyError, match="Unknown collection 'nope'"):
        get_structure("nope", "acetic")

    with pytest.raises(KeyError, match="x23"):
        get_structure("nope", "acetic")


def test_get_structure_error_lists_valid_records() -> None:
    with pytest.raises(KeyError, match="Unknown record 'nope'"):
        get_structure("other", "nope")

    with pytest.raises(KeyError, match="diamond"):
        get_structure("other", "nope")


def test_list_records_raises_on_unknown_collection() -> None:
    with pytest.raises(KeyError, match="Unknown collection 'nope'"):
        list_records("nope")


def test_get_structures_packs_a_batch() -> None:
    sources = [("mb16_43", "LiH"), ("mb16_43", "SiH4")]
    structure = get_structures(sources, dtype=torch.float64)

    assert structure.numbers.shape == (2, 5)
    assert structure.positions.dtype == torch.float64
    assert (structure.numbers[0, 2:] == 0).all()


def test_get_structures_broadcasts_scalar_charge() -> None:
    sources = [("mb16_43", "LiH"), ("mb16_43", "SiH4")]
    structure = get_structures(sources, charge=1.0)

    assert structure.charge is not None
    assert structure.charge.tolist() == [1.0, 1.0]


def test_get_structures_takes_one_charge_per_structure() -> None:
    sources = [("mb16_43", "LiH"), ("mb16_43", "SiH4")]
    structure = get_structures(sources, charge=[0.0, -1.0])

    assert structure.charge is not None
    assert structure.charge.tolist() == [0.0, -1.0]


def test_get_structures_rejects_charge_count_mismatch() -> None:
    sources = [("mb16_43", "LiH"), ("mb16_43", "SiH4")]
    with pytest.raises(ValueError, match="2 structures"):
        get_structures(sources, charge=[0.0])


def test_structures_lazy_unaliased_and_order_independent() -> None:
    """``data.structures`` loads dataset modules lazily, returns unaliased
    copies, and packs mixed collections in canonical ``float64`` regardless
    of input order."""
    import subprocess
    import sys

    script = (
        "import sys, tad_mctc.data.structures\n"
        "for mod in (\n"
        "    'tad_mctc.data.structures.mstore.polyalanine',\n"
        "    'tad_mctc.data.structures.other.molecules',\n"
        "):\n"
        "    assert mod not in sys.modules, f'Eagerly imported: {mod}'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    # Mutating one returned structure must not alias the stored record.
    first = get_structure("other", "HLi")
    orig = first.positions.clone()
    first.positions.zero_()
    assert torch.equal(get_structure("other", "HLi").positions, orig)

    # Mixed single-atom and molecule collections share canonical float64.
    fwd = get_structures([("other", "H"), ("other", "HLi")])
    rev = get_structures([("other", "HLi"), ("other", "H")])
    assert fwd.positions.dtype == torch.float64
    assert rev.positions.dtype == torch.float64
    torch.testing.assert_close(fwd.positions[1], rev.positions[0])


def test_mstore_lazy_attr_not_shadowed_by_get_structure() -> None:
    """Dataset attributes on ``mstore`` stay lazy and always resolve to dicts
    across all import orders (direct access, ``get_structure``, and direct
    submodule imports)."""
    import subprocess
    import sys

    cases = [
        # Bare package import stays lazy and direct attr returns dict.
        (
            "import sys\n"
            "import tad_mctc.data.structures.mstore as mstore\n"
            "assert 'tad_mctc.data.structures.mstore.x23' not in sys.modules\n"
            "assert isinstance(mstore.x23, dict), type(mstore.x23)\n"
            "assert 'acetic' in mstore.x23\n"
        ),
        # `get_structure` before `mstore.x23` / `from ...mstore import x23`.
        (
            "from tad_mctc.data.structures import get_structure\n"
            "import tad_mctc.data.structures.mstore as mstore\n"
            "get_structure('x23', 'acetic')\n"
            "assert isinstance(mstore.x23, dict), type(mstore.x23)\n"
            "assert 'acetic' in mstore.x23\n"
            "from tad_mctc.data.structures.mstore import x23\n"
            "assert isinstance(x23, dict), type(x23)\n"
        ),
        # Direct submodule imports before accessing `mstore.<dataset>`.
        (
            "from tad_mctc.data.structures.mstore.x23 import x23 as direct_x23\n"
            "import tad_mctc.data.structures.mstore.amino20x4\n"
            "import tad_mctc.data.structures.mstore as mstore\n"
            "from tad_mctc.data.structures.mstore import x23\n"
            "assert isinstance(mstore.x23, dict), type(mstore.x23)\n"
            "assert mstore.x23 is direct_x23\n"
            "assert x23 is direct_x23\n"
            "assert isinstance(mstore.amino20x4, dict), type(mstore.amino20x4)\n"
            "assert 'tad_mctc.data.structures.mstore.ice10' not in __import__('sys').modules\n"
        ),
    ]
    # One interpreter for all orders (importing PyTorch takes over a second);
    # before each, the package is unloaded.
    script = (
        "import sys\n"
        f"for case in {cases!r}:\n"
        "    for mod in [m for m in sys.modules if m.startswith('tad_mctc')]:\n"
        "        del sys.modules[mod]\n"
        "    exec(case, {})\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_structure_normalizes_mstore_integer_charge() -> None:
    """``Structure(**mstore.il16['008A'])`` normalizes the record's integer
    ``charge`` to ``positions.dtype`` so ``.to(dtype=...)`` converts it too."""
    from tad_mctc.data.structures.mstore import il16

    record = {k: v.clone() for k, v in il16["008A"].items()}
    assert not record["charge"].is_floating_point()

    structure = Structure(**record)
    assert structure.charge is not None
    assert structure.charge.dtype == structure.positions.dtype == torch.float64

    f32 = structure.to(dtype=torch.float32)
    assert f32.charge is not None
    assert f32.charge.dtype == torch.float32

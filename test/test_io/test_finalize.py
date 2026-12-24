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
Test the geometry checks that every structure reader shares, through the
general :func:`tad_mctc.io.read.read_structure` entry point.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tad_mctc.exceptions import StructureError
from tad_mctc.io import read

FILES = Path(__file__).parent.resolve() / "files"

# (file name, ftype) of the fixture files, one per reader that has one
FIXTURES = [
    ("mol.xyz", None),
    ("qm9.xyz", "qm9"),
    ("coord", "tmol"),
    ("mol.ein", None),
    ("mol.json", None),
    ("mol.mol", None),
    ("POSCAR", "vasp"),
]

# Two hydrogen atoms at the same position, one file per format. The shared
# position is away from the origin, so the padding check stays quiet.
FUSED = {
    "xyz": "2\n\nH 1.0 1.0 1.0\nH 1.0 1.0 1.0\n",
    "qm9": "2\n\nH 1.0 1.0 1.0 0.0\nH 1.0 1.0 1.0 0.0\n",
    "tmol": "$coord\n1.0 1.0 1.0 h\n1.0 1.0 1.0 h\n$end\n",
    "aims": "atom 1.0 1.0 1.0 H\natom 1.0 1.0 1.0 H\n",
    "gen": "2 C\nH\n1 1 1.0 1.0 1.0\n2 1 1.0 1.0 1.0\n",
    "qcjson": (
        '{"schema_version": 1, "molecule": {"symbols": ["H", "H"], '
        '"geometry": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}}'
    ),
}


def _write_fused(tmp_path: Path, ftype: str) -> Path:
    filepath = tmp_path / "fused"
    filepath.write_text(FUSED[ftype], encoding="utf-8")
    return filepath


@pytest.mark.parametrize("name,ftype", FIXTURES)
def test_read_structure_fixtures_pass_coldfusion_check(
    name: str, ftype: str | None
) -> None:
    """Every fixture passes the cold-fusion check, periodic ones with their
    images."""
    structure = read.read_structure(
        FILES / name, ftype=ftype, check_coldfusion=True
    )
    assert structure.numbers.shape[-1] == structure.positions.shape[-2]


@pytest.mark.parametrize("ftype", FUSED)
def test_read_structure_fused_atoms(tmp_path: Path, ftype: str) -> None:
    """`read_structure` checks for fused atoms in every format, and only
    when asked."""
    filepath = _write_fused(tmp_path, ftype)

    structure = read.read_structure(filepath, ftype=ftype)
    assert structure.numbers.shape == (2,)

    with pytest.raises(StructureError):
        read.read_structure(filepath, ftype=ftype, check_coldfusion=True)


@pytest.mark.parametrize("ftype", FUSED)
def test_read_fused_atoms(tmp_path: Path, ftype: str) -> None:
    """`read` checks for fused atoms too, and only when asked."""
    filepath = _write_fused(tmp_path, ftype)

    structure = read.read(filepath, ftype=ftype)
    assert structure.numbers.shape == (2,)

    with pytest.raises(StructureError):
        read.read(filepath, ftype=ftype, check_coldfusion=True)


@pytest.mark.parametrize("option", ["check_coldfusion", "coldfusion_cutoff"])
def test_format_reader_rejects_coldfusion_options(
    tmp_path: Path, option: str
) -> None:
    """A single format's reader does not run the distance check, so it
    rejects the options instead of ignoring them."""
    filepath = _write_fused(tmp_path, "xyz")

    with pytest.raises(TypeError, match=option):
        read.read_xyz(filepath, **{option: True})  # type: ignore[arg-type]


@pytest.mark.parametrize("name,ftype", FIXTURES)
@pytest.mark.parametrize("option", ["padding_valu", "charge"])
def test_read_rejects_unknown_reader_option(
    name: str, ftype: str | None, option: str
) -> None:
    """A misspelled option is rejected by every reader, instead of being
    ignored because the positions do not clash with the padding. The charge
    comes from the file and is no option either."""
    with pytest.raises(TypeError, match=rf"Unknown reader option.*{option}"):
        read.read(FILES / name, ftype=ftype, **{option: 0.0})


@pytest.mark.parametrize("name,ftype", FIXTURES)
def test_read_accepts_every_reader_option(name: str, ftype: str | None) -> None:
    """The shared padding options pass for every format, also when the
    padding check never reads them."""
    structure = read.read(
        FILES / name,
        ftype=ftype,
        padding_value=0.0,
        raise_padding_exception=False,
        raise_padding_warning=False,
        shift_for_last=False,
        shift_value=1.0,
    )
    assert structure.numbers.ndim == 1


def test_batch_agnostic_accepted_by_xyz() -> None:
    """``batch_agnostic`` is supported by the XYZ reader."""
    structure = read.read(FILES / "mol.xyz", batch_agnostic=True)
    assert structure.numbers.ndim == 2
    assert structure.numbers.shape[0] == 1


@pytest.mark.parametrize(
    "name,ftype",
    [item for item in FIXTURES if item != ("mol.xyz", None)],
)
def test_batch_agnostic_rejected_by_non_xyz_readers(
    name: str, ftype: str | None
) -> None:
    """Non-XYZ formats reject ``batch_agnostic`` instead of silently
    ignoring it."""
    with pytest.raises(TypeError, match="batch_agnostic"):
        read.read(FILES / name, ftype=ftype, batch_agnostic=True)


def test_read_structure_forwards_reader_kwargs() -> None:
    """``read_structure`` forwards reader options (such as padding controls)
    through to ``read``."""
    structure = read.read_structure(
        FILES / "atom.xyz",
        raise_padding_warning=False,
        shift_for_last=True,
        shift_value=1.0,
    )
    assert structure.positions.shape == (1, 3)
    assert float(structure.positions[0, 0]) == pytest.approx(1.0)


def test_checks_run_without_asserts(tmp_path: Path) -> None:
    """The checks raise instead of asserting, so `python -O` keeps them."""
    filepath = _write_fused(tmp_path, "xyz")
    script = (
        "from tad_mctc.exceptions import StructureError\n"
        "from tad_mctc.io.read import read_structure\n"
        "try:\n"
        f"    read_structure({str(filepath)!r}, 'xyz', check_coldfusion=True)\n"
        "except StructureError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_io_format_parsers_are_loaded_lazily() -> None:
    """Importing ``tad_mctc`` and ``tad_mctc.io.read`` must not eagerly pull
    in unused format parsers or writers."""
    script = (
        "import sys\n"
        "import tad_mctc\n"
        "from tad_mctc.io import read, write\n"
        "eager = [\n"
        "    m for m in (\n"
        "        'tad_mctc.io.read.aims',\n"
        "        'tad_mctc.io.read.cjson',\n"
        "        'tad_mctc.io.read.ctfile',\n"
        "        'tad_mctc.io.read.gaussian',\n"
        "        'tad_mctc.io.read.genformat',\n"
        "        'tad_mctc.io.read.json',\n"
        "        'tad_mctc.io.read.pdbfile',\n"
        "        'tad_mctc.io.read.pymatgen',\n"
        "        'tad_mctc.io.read.qchem',\n"
        "        'tad_mctc.io.read.qcschema',\n"
        "        'tad_mctc.io.read.turbomole',\n"
        "        'tad_mctc.io.read.vasp',\n"
        "        'tad_mctc.io.read.xyz',\n"
        "        'tad_mctc.io.write.turbomole',\n"
        "        'tad_mctc.io.write.xyz',\n"
        "    ) if m in sys.modules\n"
        "]\n"
        "assert not eager, f'Eagerly loaded format modules: {eager}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

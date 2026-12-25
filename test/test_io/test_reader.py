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
Test the general file reader.
"""

from __future__ import annotations

import dataclasses
import inspect
import io
import json
import pickle
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tad_mctc.exceptions import StructureWarning
from tad_mctc.io import read, write
from tad_mctc.io.structure import Structure
from tad_mctc.typing import DD
from tad_mctc.units import length

from ..conftest import DEVICE


def test_fail_crystal() -> None:
    # "crystal" (the CRYSTAL quantum-chemistry code's format) is a distinct,
    # still-unimplemented format that happens to share the VASP dispatch
    # branch's neighbourhood; content is irrelevant since dispatch raises
    # before the file is parsed.
    p = Path(__file__).parent.resolve() / "files" / "mol.xyz"
    with pytest.raises(NotImplementedError):
        read.read(p, ftype="crystal")


def test_fail_unknown() -> None:
    p = Path(__file__).parent.resolve() / "files" / "mol.xyz"
    with pytest.raises(ValueError):
        read.read(p, ftype="something")


def test_fail_notfound() -> None:
    p = Path(__file__).parent.resolve() / "files" / "notfound"
    with pytest.raises(FileNotFoundError):
        read.read(p)


def test_read_gaussian_dispatch() -> None:
    """The general dispatcher recognizes the ``.ein`` extension."""
    p = Path(__file__).parent.resolve() / "files" / "mol.ein"

    result = read.read(p)
    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([7, 1, 1, 1], device=DEVICE)).all()
    assert positions.shape == (4, 3)


def test_read_qcjson_dispatch() -> None:
    """The general dispatcher recognizes the ``.qcjson`` extension
    (mctc-lib's actual QCSchema extension) and routes it straight to
    qcschema, not through the ``.json`` sniffer."""
    content = (
        '{"schema_version": 1, "molecule": {"symbols": ["O", "H"], '
        '"geometry": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]}}'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.qcjson"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions
    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_qchem_dispatch() -> None:
    """The general dispatcher recognizes the ``.qchem`` extension."""
    content = "$molecule\n0 1\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n$end\n"

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.qchem"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_pdb_dispatch() -> None:
    """The general dispatcher recognizes the ``.pdb`` extension."""
    content = (
        "ATOM      1  N   GLY Z   1      -0.821  -2.072  16.609  1.00  9.93           N\n"
        "ATOM      2  CA  GLY Z   1      -1.705  -2.345  15.487  1.00  7.38           C\n"
        "END\n"
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.pdb"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([7, 6], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_genformat_dispatch() -> None:
    """The general dispatcher recognizes the ``.gen`` extension."""
    content = "2 C\nO H\n1 1 0.0 0.0 0.0\n2 2 1.0 0.0 0.0\n"

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.gen"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_pymatgen_dispatch() -> None:
    """The general dispatcher recognizes the ``.pmgjson`` extension."""
    content = (
        '{"@module": "pymatgen.core.structure", "@class": "Molecule", '
        '"sites": [{"label": "O", "xyz": [0.0, 0.0, 0.0]}, '
        '{"label": "H", "xyz": [1.0, 0.0, 0.0]}]}'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.pmgjson"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_cjson_dispatch() -> None:
    """The general dispatcher recognizes the ``.cjson`` extension and
    returns a structure without lattice/periodic and bonds/bond_orders,
    since this fixture has neither."""
    content = (
        '{"chemicalJson": 1, "atoms": {"elements": {"number": [8, 1]}, '
        '"coords": {"3d": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]}}}'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.cjson"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    numbers, positions = result.numbers, result.positions
    lattice, periodic = result.lattice, result.periodic
    bonds, bond_orders = result.bonds, result.bond_orders

    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)
    assert lattice is None
    assert periodic is None
    assert bonds is None
    assert bond_orders is None


def test_read_json_dispatch_sniffs_cjson() -> None:
    """A bare ``.json`` extension goes through the sniff-and-dispatch
    reader, not straight to qcschema -- a ``chemicalJson`` key routes it
    to cjson, distinct from ``.cjson`` itself only in how the format was
    inferred."""
    content = (
        '{"chemicalJson": 1, "atoms": {"elements": {"number": [8, 1]}, '
        '"coords": {"3d": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]}}}'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.json"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    numbers, positions = result.numbers, result.positions
    assert (numbers == torch.tensor([8, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)


def test_read_structure_cjson_bonds_and_lattice() -> None:
    """``read_structure`` threads both bond connectivity and a periodic
    lattice from a cjson file into the returned ``Structure`` at once --
    the combination no other format in this dispatcher produces."""
    content = (
        '{"chemicalJson": 1, '
        '"unitCell": {"a": 5.0, "b": 5.0, "c": 5.0, '
        '"alpha": 90.0, "beta": 90.0, "gamma": 90.0}, '
        '"atoms": {"elements": {"number": [8, 1]}, '
        '"coords": {"3d": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]}}, '
        '"bonds": {"connections": {"index": [0, 1]}, "order": [1]}}'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.cjson"
        filepath.write_text(content, encoding="utf-8")

        structure = read.read_structure(filepath)

    assert isinstance(structure, Structure)
    assert structure.lattice is not None
    assert structure.periodic is not None
    assert structure.bonds is not None
    assert structure.bond_orders is not None
    assert structure.bonds.shape == (1, 2)


_V2000_ETHANE_FRAGMENT = (
    "\n\n\n"
    "  2  1  0  0  0  0            999 V2000\n"
    "    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "    1.0000    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "  1  2  1  0  0  0  0\n"
    "M  END\n"
)


def test_read_molfile_dispatch() -> None:
    """The general dispatcher recognizes the ``.mol`` extension and
    returns a structure with bonds/bond_orders set and no lattice/periodic
    (molfiles are never periodic)."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.mol"
        filepath.write_text(_V2000_ETHANE_FRAGMENT, encoding="utf-8")

        result = read.read(filepath)

    numbers, positions = result.numbers, result.positions
    lattice, periodic = result.lattice, result.periodic
    bonds, bond_orders = result.bonds, result.bond_orders

    assert (numbers == torch.tensor([7, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)
    assert lattice is None
    assert periodic is None
    assert bonds is not None and bonds.shape == (1, 2)
    assert bond_orders is not None


def test_read_sdf_dispatch() -> None:
    """The general dispatcher recognizes the ``.sdf`` extension."""
    content = _V2000_ETHANE_FRAGMENT + ">  <note>\nsome value\n\n$$$$\n"

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.sdf"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    numbers, positions, bonds = result.numbers, result.positions, result.bonds

    assert (numbers == torch.tensor([7, 1], device=DEVICE)).all()
    assert positions.shape == (2, 3)
    assert bonds is not None and bonds.shape == (1, 2)


def test_read_structure_molfile_bonds() -> None:
    """``read_structure`` threads bond connectivity from a molfile into
    the returned ``Structure``, with ``lattice``/``periodic`` left unset."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.mol"
        filepath.write_text(_V2000_ETHANE_FRAGMENT, encoding="utf-8")

        structure = read.read_structure(filepath)

    assert isinstance(structure, Structure)
    assert structure.lattice is None
    assert structure.periodic is None
    assert structure.bonds is not None
    assert structure.bonds.shape == (1, 2)


################################################################################


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("file", ["mol.xyz", "mol.json", "coord", "qm9.xyz"])
def test_types(dtype: torch.dtype, file: str) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    p = Path(__file__).parent.resolve() / "files" / file

    ref_numbers = torch.tensor([8, 1, 1], device=DEVICE)
    ref_positions = torch.tensor(
        [
            [+0.00000000000000, +0.00000000000000, -0.74288549752983],
            [-1.43472674945442, +0.00000000000000, +0.37144274876492],
            [+1.43472674945442, +0.00000000000000, +0.37144274876492],
        ],
        **dd,
    )

    ftype = None if "qm9" not in file else "qm9"
    structure = read.read(p, ftype=ftype, **dd)
    numbers, positions = structure.numbers, structure.positions

    assert (ref_numbers == numbers).all()
    torch.testing.assert_close(positions, ref_positions, atol=1e-12, rtol=1e-6)


################################################################################


def _poscar_reference() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ref_numbers = torch.tensor([6, 6], device=DEVICE)
    ref_lattice = (
        torch.tensor(
            [
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
            ],
            dtype=torch.double,
        )
        * 3.7
        * length.AA2AU
    )
    frac = torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=torch.double
    )
    ref_positions = frac @ ref_lattice
    return ref_numbers, ref_positions, ref_lattice


@pytest.mark.parametrize("ftype", [None, "poscar", "vasp"])
def test_read_poscar_dispatch_by_filename(ftype: str | None) -> None:
    """The general dispatcher recognizes a bare ``POSCAR`` filename (no
    extension to infer from) and returns a structure with a lattice."""
    p = Path(__file__).parent.resolve() / "files" / "POSCAR"

    result = read.read(p, ftype=ftype)
    assert result.lattice is not None
    numbers, positions = result.numbers, result.positions
    lattice = result.lattice

    ref_numbers, ref_positions, ref_lattice = _poscar_reference()
    assert (ref_numbers == numbers).all()
    torch.testing.assert_close(lattice, ref_lattice, atol=1e-12, rtol=1e-6)
    torch.testing.assert_close(positions, ref_positions, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("suffix", ["poscar", "vasp", "contcar"])
def test_read_poscar_dispatch_by_extension(suffix: str) -> None:
    """The general dispatcher infers the POSCAR reader from a
    ``.poscar``/``.vasp``/``.contcar`` extension."""
    content = (Path(__file__).parent.resolve() / "files" / "POSCAR").read_text(
        encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / f"structure.{suffix}"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is not None
    numbers, positions = result.numbers, result.positions
    lattice = result.lattice

    ref_numbers, ref_positions, ref_lattice = _poscar_reference()
    assert (ref_numbers == numbers).all()
    torch.testing.assert_close(lattice, ref_lattice, atol=1e-12, rtol=1e-6)
    torch.testing.assert_close(positions, ref_positions, atol=1e-12, rtol=1e-6)


def test_read_structure_poscar_lattice() -> None:
    """``read_structure`` threads the lattice from a periodic file (VASP
    POSCAR) into the returned ``Structure``."""
    p = Path(__file__).parent.resolve() / "files" / "POSCAR"

    structure = read.read_structure(p)

    assert isinstance(structure, Structure)
    assert structure.lattice is not None
    assert structure.lattice.shape == (3, 3)


def test_read_structure_non_periodic_lattice_is_none() -> None:
    """``read_structure`` leaves ``lattice`` unset for a non-periodic file,
    i.e., a lattice appears only for periodic formats."""
    p = Path(__file__).parent.resolve() / "files" / "mol.xyz"

    structure = read.read_structure(p)

    assert isinstance(structure, Structure)
    assert structure.lattice is None


################################################################################


@pytest.mark.parametrize("ftype", [None, "aims"])
def test_read_aims_dispatch_by_filename(ftype: str | None) -> None:
    """The general dispatcher recognizes the bare ``geometry.in`` filename
    (mctc-lib's own detection rule; ``.in`` alone is not distinctive
    enough to infer from)."""
    content = "atom 0.0 0.0 0.0 C\natom 1.0 0.0 0.0 H\n"

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "geometry.in"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath, ftype=ftype)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([6, 1])).all()
    ref_positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.double
    ) * (length.AA2AU)
    torch.testing.assert_close(positions, ref_positions, atol=1e-12, rtol=1e-6)


def test_read_structure_aims_periodic() -> None:
    """``read_structure`` threads lattice and periodicity mask from a
    periodic FHI-aims file into the returned ``Structure``."""
    content = (
        "lattice_vector 1.0 0.0 0.0\n"
        "lattice_vector 0.0 1.0 0.0\n"
        "lattice_vector 0.0 0.0 1.0\n"
        "atom 0.0 0.0 0.0 C\n"
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "geometry.in"
        filepath.write_text(content, encoding="utf-8")

        # The single atom sits at the origin, which collides with the
        # deflate padding check's default padding value.
        with pytest.warns(StructureWarning):
            structure = read.read_structure(filepath)

    assert isinstance(structure, Structure)
    assert structure.lattice is not None
    assert structure.periodic is not None
    assert (structure.periodic == torch.tensor([True, True, True])).all()


################################################################################


def test_read_coord_dispatch_by_extension() -> None:
    """The general dispatcher recognizes a ``.coord`` *extension* (mctc-lib's
    ``get_filetype`` maps both the bare filename ``coord`` and the extension
    ``.coord``/``.tmol`` to its ``tmol`` filetype; only the bare-filename case
    was dispatch-tested here before, via ``test_types``)."""
    content = (Path(__file__).parent.resolve() / "files" / "coord").read_text(
        encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "structure.coord"
        filepath.write_text(content, encoding="utf-8")

        result = read.read(filepath)

    assert result.lattice is None
    numbers, positions = result.numbers, result.positions

    assert (numbers == torch.tensor([8, 1, 1], device=DEVICE)).all()
    assert positions.shape == (3, 3)


################################################################################


def test_read_structure_extxyz_periodic() -> None:
    """The general dispatcher should recognize the ``.extxyz`` extension
    and, via ``read_structure``, report the structure as periodic --
    mirroring mctc-lib's ``test_extxyz``."""
    content = (
        '2\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        'pbc="T T T"\nH 0.0 0.0 0.0\nO 1.0 1.0 1.0\n'
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.extxyz"
        filepath.write_text(content, encoding="utf-8")

        structure = read.read_structure(filepath)

    assert structure.periodic is not None
    assert bool(structure.periodic.all())


################################################################################


def test_read_structure_chrg_uhf_sidecars() -> None:
    """``read_structure`` picks up ``.CHRG``/``.UHF`` sidecar files from the
    same directory as the geometry file (mctc-lib's ``read_structure`` does
    the same, though ``test_read.f90`` itself has no dedicated case for it --
    this closes that gap directly against the dispatcher's documented
    behavior)."""
    content = (Path(__file__).parent.resolve() / "files" / "mol.xyz").read_text(
        encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / "mol.xyz"
        filepath.write_text(content, encoding="utf-8")
        (Path(tmpdirname) / ".CHRG").write_text("1\n", encoding="utf-8")
        (Path(tmpdirname) / ".UHF").write_text("2\n", encoding="utf-8")

        structure = read.read_structure(filepath)

    assert isinstance(structure, Structure)
    assert structure.positions.dtype == torch.double
    assert structure.charge is not None
    assert structure.charge.dtype == torch.double
    assert structure.charge.item() == pytest.approx(1.0)
    assert structure.uhf is not None
    assert structure.uhf.dtype == torch.long
    assert structure.uhf.item() == 2


@pytest.mark.parametrize(
    "ftype, content, uhf",
    [
        (
            "cjson",
            json.dumps(
                {
                    "chemicalJson": 1,
                    "atoms": {
                        "elements": {"number": [8, 8]},
                        "coords": {"3d": [0.0, 0.0, 0.0, 0.0, 0.0, 1.33]},
                        # only used without a total charge
                        "formalCharges": [1, 0],
                    },
                    "properties": {
                        "totalCharge": -1,
                        "totalSpinMultiplicity": 2,
                    },
                }
            ),
            1,
        ),
        (
            "gaussian",
            "         2         1        -1         2\n"
            "         8      0.000000000000      0.000000000000"
            "      0.000000000000      0.000000000000\n"
            "         8      0.000000000000      0.000000000000"
            "      2.513000000000      0.000000000000\n",
            1,
        ),
        (
            "mol",
            "\n\n\n"
            "  2  1  0  0  0  0            999 V2000\n"
            "    0.0000    0.0000    0.0000 O   0  0  0\n"
            "    0.0000    0.0000    1.3300 O   0  5  0\n"
            "  1  2  1  0\n"
            "M  END\n",
            None,
        ),
        (
            "mol",
            "\n\n\n"
            "  0  0  0     0  0            999 V3000\n"
            "M  V30 BEGIN CTAB\n"
            "M  V30 COUNTS 2 0 0 0 0\n"
            "M  V30 BEGIN ATOM\n"
            "M  V30 1 O 0.0 0.0 0.0 0\n"
            "M  V30 2 O 0.0 0.0 1.33 0 CHG=-1\n"
            "M  V30 END ATOM\n"
            "M  V30 END CTAB\n"
            "M  END\n",
            None,
        ),
        (
            "pdb",
            "HETATM    1  O1  OXY A   1       0.000   0.000   0.000"
            "  1.00  0.00           O\n"
            "HETATM    2  O2  OXY A   1       0.000   0.000   1.330"
            "  1.00  0.00           O1-\n",
            None,
        ),
        (
            "pymatgen",
            json.dumps(
                {
                    "@module": "pymatgen.core.structure",
                    "@class": "Molecule",
                    "charge": -1,
                    "spin_multiplicity": 2,
                    "sites": [
                        {"label": "O", "xyz": [0.0, 0.0, 0.0]},
                        {"label": "O", "xyz": [0.0, 0.0, 1.33]},
                    ],
                }
            ),
            1,
        ),
        (
            "qchem",
            "$molecule\n-1 2\nO 0.0 0.0 0.0\nO 0.0 0.0 1.33\n$end\n",
            1,
        ),
        (
            "qcschema",
            json.dumps(
                {
                    "symbols": ["O", "O"],
                    "geometry": [0.0, 0.0, 0.0, 0.0, 0.0, 2.513],
                    "molecular_charge": -1,
                    # Some programs write every number as a float.
                    "molecular_multiplicity": 2.0,
                }
            ),
            1,
        ),
        (
            "tmol",
            "$coord\n0.0 0.0 0.0 o\n0.0 0.0 2.513 o\n"
            "$eht charge=-1, unpaired=1\n$end\n",
            1,
        ),
    ],
    ids=[
        "cjson",
        "gaussian",
        "mol-v2000",
        "mol-v3000",
        "pdb",
        "pymatgen",
        "qchem",
        "qcschema",
        "tmol",
    ],
)
def test_read_charge_and_unpaired_electrons(
    ftype: str, content: str, uhf: int | None
) -> None:
    """A superoxide ion keeps its charge in every format that stores it, and
    its unpaired electron if the format stores the multiplicity."""
    structure = read.read_from_fileobj(io.StringIO(content), ftype)

    assert structure.numbers.tolist() == [8, 8]
    assert structure.charge is not None
    assert structure.charge.item() == -1
    unpaired = None if structure.uhf is None else structure.uhf.item()
    assert unpaired == uhf


@pytest.mark.parametrize(
    "sidecar, charge, uhf", [(".CHRG", 3, 1), (".UHF", -1, 3)]
)
def test_read_structure_prefers_sidecars_over_the_file(
    tmp_path: Path, sidecar: str, charge: int, uhf: int
) -> None:
    """A ``.CHRG`` or ``.UHF`` file overrides its value in the structure file,
    which keeps the other one."""
    filepath = tmp_path / "coord"
    filepath.write_text(
        "$coord\n0.0 0.0 1.0 o\n$eht charge=-1 unpaired=1\n$end\n",
        encoding="utf-8",
    )
    (tmp_path / sidecar).write_text("3\n", encoding="utf-8")

    structure = read.read_structure(filepath)
    assert structure.charge is not None
    assert structure.charge.item() == charge
    assert structure.uhf is not None
    assert structure.uhf.item() == uhf


def test_read_structure_multiframe_vmap_safe_sidecars(tmp_path: Path) -> None:
    """``read_structure`` attaches batched floating ``charge`` and integer
    ``uhf`` on multi-frame XYZ so ``torch.func.vmap`` works directly."""
    from torch.func import vmap

    traj = tmp_path / "traj.xyz"
    traj.write_text(
        "2\nf1\nH 0.0 0.0 0.0\nH 1.0 0.0 0.0\n"
        "2\nf2\nH 0.0 0.0 0.0\nH 1.5 0.0 0.0\n",
        encoding="utf-8",
    )

    structure = read.read_structure(traj)

    assert structure.charge is not None
    assert structure.charge.dtype == structure.positions.dtype
    assert structure.charge.shape == (2,)
    assert structure.uhf is not None
    assert structure.uhf.shape == (2,)

    def frame_total(frame: Structure) -> torch.Tensor:
        assert frame.charge is not None
        return frame.positions.sum() + frame.charge

    totals = vmap(frame_total)(structure)
    assert totals.shape == (2,)


################################################################################


@pytest.mark.parametrize(
    "name, function",
    [("read_xyz", read.read_xyz), ("write_xyz", write.write_xyz)],
)
def test_path_function_describes_itself(
    name: str, function: Callable[..., Any]
) -> None:
    """A function that takes a path has its own name and signature, and its
    docstring lists its own parameters instead of the open file."""
    assert function.__name__ == name
    assert pickle.loads(pickle.dumps(function)) is function

    assert "filepath" in inspect.signature(function, eval_str=True).parameters
    assert "filepath : PathLike" in str(function.__doc__)
    assert "fileobj" not in str(function.__doc__)


def test_read_fail_mode(tmp_path: Path) -> None:
    """A mode for writing raises before it can truncate the file."""
    filepath = tmp_path / "he.xyz"
    filepath.write_text("1\n\nHe 0.0 0.0 1.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="read in mode 'r'"):
        read.read(filepath, mode="w")

    assert filepath.stat().st_size > 0


def test_read_from_fileobj_nameless_stream() -> None:
    """``read_from_fileobj`` works on nameless in-memory streams such as
    ``io.StringIO`` when ``ftype`` is supplied (case-insensitively), and
    raises ``ValueError`` (not ``AttributeError``) when ``ftype`` is omitted."""
    xyz_text = "2\n\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n"

    for ftype in ("xyz", "XYZ"):
        structure = read.read_from_fileobj(io.StringIO(xyz_text), ftype)
        assert (structure.numbers == torch.tensor([8, 1])).all()
        assert structure.positions.shape == (2, 3)

    with pytest.raises(ValueError, match="Cannot infer filetype"):
        read.read_from_fileobj(io.StringIO(xyz_text))


def test_read_explicit_ftype_overrides_bare_filename(tmp_path: Path) -> None:
    """An explicit ``ftype`` takes precedence over bare filenames like
    ``coord`` rather than being silently overridden by them."""
    coord_named = tmp_path / "coord"
    coord_named.write_text(
        "2\n\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n", encoding="utf-8"
    )

    structure = read.read(coord_named, ftype="xyz")
    assert (structure.numbers == torch.tensor([8, 1])).all()

    with pytest.raises(ValueError, match="Unknown filetype"):
        read.read(coord_named, ftype="something")


def test_format_registry_lazy_entries_resolve() -> None:
    """Every lazy reader/writer reference in ``_formats`` resolves cleanly."""
    from tad_mctc.io import _formats

    for spec in _formats._FORMAT_SPECS:
        if spec.reader is not None:
            assert callable(_formats.resolve_reader(spec.extensions[0]))
        if spec.writer is not None:
            assert callable(_formats.resolve_writer(spec.extensions[0]))


def test_finalize_structure_validates_before_deflatable_check() -> None:
    """``finalize_structure`` validates ``Structure`` shape and dtype before
    ``deflatable_check`` and clones positions on ``shift_for_last=True``."""
    import warnings

    from tad_mctc.exceptions import DtypeError
    from tad_mctc.io.read._finalize import finalize_structure

    stream = io.StringIO("")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="Cartesian directions"):
            finalize_structure(
                torch.tensor([1, 1], dtype=torch.long),
                torch.zeros((2, 2), dtype=torch.double),
                stream,
                {"raise_padding_exception": True},
            )
    assert caught == []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(DtypeError):
            finalize_structure(
                torch.tensor([1, 1], dtype=torch.uint8),
                torch.zeros((2, 3), dtype=torch.double),
                stream,
                {"raise_padding_exception": True},
            )
    assert caught == []

    origin = torch.zeros((1, 3), dtype=torch.double)
    shifted = finalize_structure(
        torch.tensor([1], dtype=torch.long),
        origin,
        stream,
        {"shift_for_last": True, "shift_value": 1.0},
    )
    assert torch.equal(origin, torch.zeros((1, 3), dtype=torch.double))
    assert torch.equal(
        shifted.positions, torch.ones((1, 3), dtype=torch.double)
    )


@pytest.mark.parametrize("field", ["extensions", "filenames"])
def test_format_registry_rejects_duplicates(
    field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two formats must not claim the same extension or filename."""
    from tad_mctc.io import _formats

    first = _formats.FormatSpec(
        name="first", label="First", extensions=("a",), filenames=("same",)
    )
    second = dataclasses.replace(first, extensions=("b",))
    if field == "extensions":
        second = dataclasses.replace(first, filenames=("other",))
    monkeypatch.setattr(_formats, "_FORMAT_SPECS", (first, second))

    # `__wrapped__` leaves the cached registry of the package alone.
    with pytest.raises(RuntimeError, match="Duplicate format"):
        _formats._registry.__wrapped__()


def test_finalize_structure_rejects_a_batch() -> None:
    """A single-structure reader must not hand over batched ``numbers``."""
    from tad_mctc.io.read._finalize import finalize_structure

    with pytest.raises(RuntimeError, match="unbatched 1D"):
        finalize_structure(
            torch.ones((2, 1), dtype=torch.long),
            torch.zeros((2, 1, 3), dtype=torch.double),
            io.StringIO(""),
            {},
        )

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
Test the general file writer.
"""

from __future__ import annotations

import io
import tempfile
import warnings
from pathlib import Path

import pytest
import torch

from tad_mctc.batch import pack
from tad_mctc.exceptions import StructureWarning
from tad_mctc.io import read, write
from tad_mctc.io.structure import Structure
from tad_mctc.io.write.topath import open_for_write
from tad_mctc.typing import DD

from ..conftest import DEVICE
from ..utils import load_sample

_SAMPLE_SOURCES: list[tuple[str, str]] = [("heavy28", "h2o")]


@pytest.mark.parametrize(
    "file",
    [
        "mol.mol",
        "mol.sdf",
        "mol.gen",
        "mol.pdb",
        "mol.qchem",
        "mol.ein",
        "POSCAR",
        "geometry.in",
        "mol.extxyz",
        "mol.qcjson",
        "mol.pmgjson",
        "mol.cjson",
        "mol.crystal",
    ],
)
def test_fail(file: str) -> None:
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.zeros(3, 3, device=DEVICE)

    p = Path(__file__).parent.resolve() / "output" / file
    with pytest.raises(NotImplementedError):
        write.write(p, numbers, positions)


def test_fail_already_exists() -> None:
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.zeros(3, 3, device=DEVICE)

    p = Path(__file__).parent.resolve() / "files" / "mol.xyz"
    with pytest.raises(FileExistsError):
        write.write(p, numbers, positions, overwrite=False)


def test_fail_ftype() -> None:
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.zeros(3, 3, device=DEVICE)

    p = Path(__file__).parent.resolve() / "output" / "notfound"
    with pytest.raises(ValueError):
        write.write(p, numbers, positions)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("collection,record", _SAMPLE_SOURCES)
@pytest.mark.parametrize("fname", ["mol.xyz", "coord", "mol.coord"])
def test_write_and_read(
    dtype: torch.dtype, collection: str, record: str, fname: str
) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    numbers, positions = load_sample(collection, record, dd)

    # Create a temporary directory to save the file
    with tempfile.TemporaryDirectory() as tmpdirname:
        filepath = Path(tmpdirname) / fname

        write.write(filepath, numbers, positions)
        structure = read.read(filepath, **dd)
        read_numbers, read_positions = structure.numbers, structure.positions

    # Check if the read data matches the written data
    assert read_numbers.dtype == numbers.dtype
    assert read_numbers.shape == numbers.shape
    assert (read_numbers == numbers).all()
    torch.testing.assert_close(read_positions, positions, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("fname", ["mol.xyz", "coord", "mol.coord"])
def test_write_structure_roundtrip(tmp_path: Path, fname: str) -> None:
    """``write``, ``write_xyz``, ``write_turbomole``, and ``write_to_fileobj``
    all accept a ``Structure`` directly."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)
    structure = Structure(numbers=numbers, positions=positions)

    filepath = tmp_path / fname
    write.write(filepath, structure)
    loaded = read.read(filepath, **dd)

    assert (loaded.numbers == numbers).all()
    torch.testing.assert_close(
        loaded.positions, positions, atol=1e-12, rtol=1e-6
    )


def test_write_to_fileobj_roundtrip() -> None:
    """``write_to_fileobj`` writes to nameless streams and round-trips via
    ``read_from_fileobj``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)
    structure = Structure(numbers=numbers, positions=positions)

    for ftype in ("xyz", "tmol"):
        buf = io.StringIO()
        write.write_to_fileobj(buf, structure, ftype=ftype)
        buf.seek(0)
        loaded = read.read_from_fileobj(buf, ftype=ftype, **dd)
        assert (loaded.numbers == numbers).all()
        torch.testing.assert_close(
            loaded.positions, positions, atol=1e-12, rtol=1e-6
        )

    with pytest.raises(ValueError, match="Cannot infer filetype"):
        write.write_to_fileobj(io.StringIO(), structure)


def test_open_for_write_preserves_name_for_write_to_fileobj(
    tmp_path: Path,
) -> None:
    """``open_for_write`` exposes ``.name`` so ``write_to_fileobj`` infers the
    format from the target path without an explicit ``ftype``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)
    structure = Structure(numbers=numbers, positions=positions)

    for fname in ("mol.xyz", "coord"):
        filepath = tmp_path / fname
        with open_for_write(filepath) as f:
            assert f.name == str(filepath)
            write.write_to_fileobj(f, structure)

        loaded = read.read(filepath, **dd)
        assert (loaded.numbers == numbers).all()
        torch.testing.assert_close(
            loaded.positions, positions, atol=1e-12, rtol=1e-6
        )


def test_write_xyz_batched_planar_molecules() -> None:
    """Batched XYZ writing uses atomic-number masks rather than value-guessing
    ``deflate``, so planar molecules with all ``z == 0`` write cleanly."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers = torch.tensor([[1, 1, 0], [8, 1, 1]], device=DEVICE)
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        ],
        **dd,
    )
    buf = io.StringIO()
    write.write_to_fileobj(buf, numbers, positions, ftype="xyz")
    lines = buf.getvalue().splitlines()
    assert lines[0] == "2"
    assert lines[4] == "3"


def test_write_structure_rejects_periodic_and_bad_args(tmp_path: Path) -> None:
    """Periodic structures raise ``NotImplementedError`` rather than silently
    dropping the unit cell, and mismatched arguments raise ``TypeError``."""
    numbers = torch.tensor([8, 1, 1], device=DEVICE)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        device=DEVICE,
        dtype=torch.double,
    )
    periodic = Structure(
        numbers=numbers,
        positions=positions,
        lattice=10.0 * torch.eye(3, device=DEVICE, dtype=torch.double),
        periodic=torch.ones(3, dtype=torch.bool, device=DEVICE),
    )

    out = tmp_path / "cell.xyz"
    with pytest.raises(NotImplementedError):
        write.write(out, periodic)
    assert not out.exists()

    mol = Structure(numbers=numbers, positions=positions)
    with pytest.raises(ValueError, match="line breaks"):
        write.write(out, mol, comment="line1\nline2")
    assert not out.exists()

    with pytest.raises(TypeError):
        write.write(out, mol, positions)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        write.write(out, numbers)  # type: ignore[call-overload]


@pytest.mark.parametrize("charge, uhf", [(-1, 0), (0, 2), (0, 0)])
def test_write_charge_and_unpaired_electrons(charge: int, uhf: int) -> None:
    """A Turbomole file keeps both. An XYZ file has no place for them, which
    gives a warning unless they are zero. A fractional charge fits into
    neither."""
    structure = Structure(
        numbers=torch.tensor([8, 8], device=DEVICE),
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.513]], device=DEVICE
        ),
        charge=torch.tensor(charge, device=DEVICE),
        uhf=torch.tensor(uhf, device=DEVICE),
    )
    is_neutral = charge == uhf == 0

    buf = io.StringIO()
    write.write_to_fileobj(buf, structure, ftype="tmol")
    assert ("$eht" in buf.getvalue()) != is_neutral

    if not is_neutral:
        buf.seek(0)
        loaded = read.read_from_fileobj(buf, ftype="tmol")
        assert loaded.charge is not None and loaded.charge.item() == charge
        assert loaded.uhf is not None and loaded.uhf.item() == uhf

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write.write_to_fileobj(io.StringIO(), structure, ftype="xyz")
    expected = [] if is_neutral else [StructureWarning]
    assert [w.category for w in caught] == expected

    fractional = structure.replace(charge=torch.tensor(0.5, device=DEVICE))
    with pytest.raises(ValueError, match="not an integer"):
        write.write_to_fileobj(io.StringIO(), fractional, ftype="tmol")


@pytest.mark.parametrize("mode", ["r+", "wb"])
def test_write_fail_mode(tmp_path: Path, mode: str) -> None:
    """``r+`` would replace only the beginning of a file, and the writers have
    no bytes for ``wb``. Both raise and leave the file alone."""
    filepath = tmp_path / "mol.xyz"
    filepath.write_text("original\n", encoding="utf-8")

    numbers = torch.tensor([2], device=DEVICE)
    positions = torch.ones(1, 3, device=DEVICE)
    with pytest.raises(ValueError, match="mode"):
        write.write(filepath, numbers, positions, mode=mode, overwrite=True)

    assert filepath.read_text(encoding="utf-8") == "original\n"


def test_write_append_mode(tmp_path: Path) -> None:
    """``write(..., mode="a")`` appends to an existing file without requiring
    ``overwrite=True``, matching ``write_xyz(..., mode="a")``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)

    filepath = tmp_path / "traj.xyz"
    write.write(filepath, numbers, positions, mode="w")
    write.write(filepath, numbers, positions, mode="a")

    loaded = read.read(filepath, **dd)
    assert (loaded.numbers == pack((numbers, numbers))).all()
    torch.testing.assert_close(
        loaded.positions,
        pack((positions, positions)),
        atol=1e-12,
        rtol=1e-6,
    )


def test_write_matches_format_writer_output(tmp_path: Path) -> None:
    """``write`` and the format-specific ``write_xyz``/``write_turbomole``
    writers use the exact same default coordinate precision."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)
    structure = Structure(numbers=numbers, positions=positions)

    xyz_general = tmp_path / "general.xyz"
    xyz_direct = tmp_path / "direct.xyz"
    write.write(xyz_general, numbers, positions)
    write.write_xyz(xyz_direct, structure)
    assert xyz_general.read_text(encoding="utf-8") == xyz_direct.read_text(
        encoding="utf-8"
    )

    tm_general = tmp_path / "general.coord"
    tm_direct = tmp_path / "direct.coord"
    write.write(tm_general, numbers, positions)
    write.write_turbomole(tm_direct, structure)
    assert tm_general.read_text(encoding="utf-8") == tm_direct.read_text(
        encoding="utf-8"
    )


def test_open_for_write_returns_real_io_and_truncates_empty_writes(
    tmp_path: Path,
) -> None:
    """``open_for_write`` yields a real ``IO`` stream and truncates existing
    files even when the ``with`` block writes nothing."""
    filepath = tmp_path / "stale.xyz"
    filepath.write_text("stale contents\n", encoding="utf-8")

    with open_for_write(filepath, overwrite=True) as f:
        raw_stream: object = f
        assert isinstance(raw_stream, io.TextIOBase)
        assert raw_stream.encoding == "utf-8"
        assert f.name == str(filepath)
        assert f.writable()
        assert f.tell() == 0
        f.seek(0)

    assert filepath.read_text(encoding="utf-8") == ""


def test_write_invalid_fmt_leaves_no_truncated_file(tmp_path: Path) -> None:
    """A mid-write formatting error raises without creating a truncated file
    or clobbering an existing file under ``overwrite=True``."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    numbers, positions = load_sample("heavy28", "h2o", dd)
    structure = Structure(numbers=numbers, positions=positions)

    xyz_new = tmp_path / "bad.xyz"
    with pytest.raises(ValueError):
        write.write_xyz(xyz_new, structure, fmt="%q")
    assert not xyz_new.exists()

    with pytest.raises(ValueError):
        write.write(xyz_new, structure, fmt="%q")
    assert not xyz_new.exists()

    tm_new = tmp_path / "bad.coord"
    with pytest.raises(ValueError):
        write.write_turbomole(tm_new, structure, fmt="%q")
    assert not tm_new.exists()

    existing = tmp_path / "existing.xyz"
    existing.write_text("original\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write.write_xyz(existing, structure, fmt="%q", overwrite=True)
    assert existing.read_text(encoding="utf-8") == "original\n"

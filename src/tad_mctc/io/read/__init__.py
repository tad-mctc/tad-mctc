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
I/O: Read
=========

This module contains functions for reading files.

The simplest interface is provided by the `read` function, which tries to infer
the file type from the file name or extension.

Example
-------
>>> import tempfile
>>> from pathlib import Path
>>> from tad_mctc.io import read
>>>
>>> path = Path(tempfile.mkdtemp()) / "water.xyz"
>>> _ = path.write_text(
...     "3\\nwater\\n"
...     "O 0.000 0.000 0.119\\n"
...     "H 0.000 0.763 -0.477\\n"
...     "H 0.000 -0.763 -0.477\\n"
... )
>>> structure = read.read(path)
>>> structure.numbers
tensor([8, 1, 1])
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import (
        aims,
        cjson,
        ctfile,
        dotfiles,
        frompath,
        gaussian,
        genformat,
        json,
        orca,
        pdbfile,
        pymatgen,
        qchem,
        qcschema,
        reader,
        tblite,
        turbomole,
        vasp,
        xyz,
    )
    from .aims import read_aims
    from .cjson import read_cjson
    from .ctfile import read_molfile, read_sdf
    from .dotfiles import read_chrg, read_spin, read_uhf
    from .gaussian import read_gaussian
    from .genformat import read_genformat
    from .json import read_json
    from .orca import read_orca_engrad
    from .pdbfile import read_pdb
    from .pymatgen import read_pymatgen
    from .qchem import read_qchem
    from .qcschema import read_qcschema
    from .reader import read, read_from_fileobj, read_structure
    from .tblite import read_tblite_engrad
    from .turbomole import read_coord, read_turbomole, read_turbomole_energy
    from .vasp import read_poscar
    from .xyz import read_xyz, read_xyz_qm9

_EXPORTS: dict[str, str] = {
    "read": ".reader",
    "read_aims": ".aims",
    "read_chrg": ".dotfiles",
    "read_cjson": ".cjson",
    "read_coord": ".turbomole",
    "read_from_fileobj": ".reader",
    "read_gaussian": ".gaussian",
    "read_genformat": ".genformat",
    "read_json": ".json",
    "read_molfile": ".ctfile",
    "read_orca_engrad": ".orca",
    "read_pdb": ".pdbfile",
    "read_poscar": ".vasp",
    "read_pymatgen": ".pymatgen",
    "read_qchem": ".qchem",
    "read_qcschema": ".qcschema",
    "read_sdf": ".ctfile",
    "read_spin": ".dotfiles",
    "read_structure": ".reader",
    "read_tblite_engrad": ".tblite",
    "read_turbomole": ".turbomole",
    "read_turbomole_energy": ".turbomole",
    "read_uhf": ".dotfiles",
    "read_xyz": ".xyz",
    "read_xyz_qm9": ".xyz",
}

_SUBMODULES: frozenset[str] = frozenset(
    {
        "aims",
        "cjson",
        "ctfile",
        "dotfiles",
        "frompath",
        "gaussian",
        "genformat",
        "json",
        "orca",
        "pdbfile",
        "pymatgen",
        "qchem",
        "qcschema",
        "reader",
        "tblite",
        "turbomole",
        "vasp",
        "xyz",
    }
)

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily load format readers so importing ``tad_mctc.io.read`` only loads
    the requested format parser."""
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(module_name, __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | _SUBMODULES)

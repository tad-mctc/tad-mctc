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
Torch Autodiff Utilities
========================

This library is a collection of utility functions that are used in PyTorch (re-)
implementations of projects from the
`Grimme group <https://github.com/grimme-lab>`__.
In particular, the *tad-mctc* library provides:

- autograd utilities (gradient checks, unwrapping, custom autograd functions)

- atomic data (radii, EN, example molecules, ...)

- batch utility (packing, masks, ...)

- conversion functions (numpy, atomic symbols/numbers, ...)

- coordination numbers (DFT-D3, DFT-D4, GFN2-xTB, EEQ, EEQBC)

- io (reading/writing coordinate files)

- molecular properties (bond lengths/orders/angles, moment of inertia, ...)

- storch (autograd-safe operations, broadened eigensolver, implicit/linear solvers)

- typing (PyTorch type aliases and Python-version compatibility shims)

- tree (frozen tensor containers that work under `torch.func` transforms and
  `torch.compile`)

- units

The name is inspired by the Fortran pendant "modular computation tool chain
library" (`mctc-lib <https://github.com/grimme-lab/mctc-lib/>`__).

.. note::

   This project is still in early development and the API is subject to change.
   Contributions are welcome, please checkout our
   `contributing guidelines <https://github.com/tad-mctc/tad-mctc/blob/main/CONTRIBUTING.md>`_.

Example
-------
>>> import torch
>>> import tad_mctc as mctc
>>>
>>> # S22 system 4: formamide dimer
>>> numbers = mctc.batch.pack((
...     mctc.convert.symbol_to_number("C C N N H H H H H H O O".split()),
...     mctc.convert.symbol_to_number("C O N H H H".split()),
... ))
>>>
>>> # coordinates in Bohr
>>> positions = mctc.batch.pack((
...     torch.tensor([
...         [-3.81469488143921, +0.09993441402912, 0.00000000000000],
...         [+3.81469488143921, -0.09993441402912, 0.00000000000000],
...         [-2.66030049324036, -2.15898251533508, 0.00000000000000],
...         [+2.66030049324036, +2.15898251533508, 0.00000000000000],
...         [-0.73178529739380, -2.28237795829773, 0.00000000000000],
...         [-5.89039325714111, -0.02589114569128, 0.00000000000000],
...         [-3.71254944801331, -3.73605775833130, 0.00000000000000],
...         [+3.71254944801331, +3.73605775833130, 0.00000000000000],
...         [+0.73178529739380, +2.28237795829773, 0.00000000000000],
...         [+5.89039325714111, +0.02589114569128, 0.00000000000000],
...         [-2.74426102638245, +2.16115570068359, 0.00000000000000],
...         [+2.74426102638245, -2.16115570068359, 0.00000000000000],
...     ]),
...     torch.tensor([
...         [-0.55569743203406, +1.09030425468557, 0.00000000000000],
...         [+0.51473634678469, +3.15152550263611, 0.00000000000000],
...         [+0.59869690244446, -1.16861263789477, 0.00000000000000],
...         [-0.45355203669134, -2.74568780438064, 0.00000000000000],
...         [+2.52721209544999, -1.29200800956867, 0.00000000000000],
...         [-2.63139587595376, +0.96447869452240, 0.00000000000000],
...     ]),
... ))
>>>
>>> # calculate coordination number
>>> structure = mctc.Structure(numbers=numbers, positions=positions)
>>> cn = mctc.ncoord.cn_d4(structure)
>>>
>>> torch.set_printoptions(precision=4, linewidth=80)
>>> print(cn)
tensor([[2.6886, 2.6886, 2.6314, 2.6314, 0.8595, 0.9231, 0.8605, 0.8605, 0.8595,
         0.9231, 0.8568, 0.8568],
        [2.6886, 0.8568, 2.6314, 0.8605, 0.8595, 0.9231, 0.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 0.0000]])
>>> torch.set_printoptions(profile="default")
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from . import (
        autograd,
        batch,
        convert,
        data,
        ewald,
        exceptions,
        io,
        kpoints,
        math,
        ncoord,
        neighbor,
        properties,
        storch,
        tools,
        tree,
        typing,
        units,
    )
    from .io.read import read, read_chrg, read_uhf
    from .io.structure import Structure
    from .io.write import write

__all__ = [
    "Structure",
    "__version__",
    "autograd",
    "batch",
    "convert",
    "data",
    "ewald",
    "exceptions",
    "io",
    "kpoints",
    "math",
    "ncoord",
    "neighbor",
    "properties",
    "read",
    "read_chrg",
    "read_uhf",
    "storch",
    "tools",
    "tree",
    "typing",
    "units",
    "write",
]

_LAZY_ATTRS: dict[str, str] = {
    "Structure": ".io.structure",
    "read": ".io.read",
    "read_chrg": ".io.read",
    "read_uhf": ".io.read",
    "write": ".io.write",
}

_SUBMODULES: frozenset[str] = frozenset(__all__) - {
    "__version__",
    *_LAZY_ATTRS,
}


def __getattr__(name: str) -> Any:
    """Lazily load subpackages and top-level I/O helpers on first access."""
    if name in _SUBMODULES:
        value: Any = importlib.import_module(f".{name}", __name__)
    elif name in _LAZY_ATTRS:
        value = getattr(
            importlib.import_module(_LAZY_ATTRS[name], __name__), name
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

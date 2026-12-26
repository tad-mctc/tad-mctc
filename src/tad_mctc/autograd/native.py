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
Autograd Utility: Native Code
=============================

The default backend of ``torch.compile`` generates native code. Before PyTorch
2.14, this code can crash or silently return wrong results, even for energies
and gradients. The errors come from sums and lookups by an index, such as
``index_add``, ``scatter_add`` and ``x[index]``:

- On the CPU, a loop can read a sum before all terms were added. PyTorch loses
  track of their order if it merges a loop over the flat sums with one over
  their rows and columns.
- Sums that start from zeros without memory of their own add up the wrong rows.
  All rows of a Jacobian or ``vmap`` share such zeros. The derivative of a lookup
  ``x[index]`` is such a sum, too.
- In forward mode, lookups by an index have wrong derivatives if they were
  differentiated in reverse mode before, as in ``hessian``.
- In forward mode, a missing tangent is a zero tensor without memory, which can
  crash the code.

Whether a function is affected also depends on the code around it, and no
choice of operations avoids all of these errors. Functions that add up or look
up values of atoms or pairs by an index, as all sums over a neighbour list do,
therefore call :func:`reject_native_code`, which raises an error instead. So do
the functions from which sums over all pairs of atoms start. PyTorch's own
operations are not checked, so code that uses them directly has to do the same.

Other backends, such as ``"aot_eager"``, are not affected. A function that is
passed as the backend and generates native code itself is not recognized.
"""

from __future__ import annotations

from .._version import __tversion__
from ._runtime import compiles_natively, raise_while_tracing

__all__ = ["reject_native_code"]


# A plain Python constant, which is read when a function runs.
_NATIVE_CODE_BUGS = __tversion__ < "2.14.0"


def reject_native_code(name: str) -> None:
    """
    Raise if ``torch.compile`` traces the call with its default backend before
    PyTorch 2.14.

    Call this in functions that add up or look up values by an index, since their
    native code can crash or be wrong (see the description of this module).

    Parameters
    ----------
    name : str
        What is compiled, for the error message.

    Raises
    ------
    RuntimeError
        The default backend of ``torch.compile`` before PyTorch 2.14 traces the
        call.
    """
    if _NATIVE_CODE_BUGS and compiles_natively():
        raise_while_tracing(
            "Before PyTorch 2.14, the default backend of `torch.compile` can "
            f'return wrong results for {name}. Use `backend="aot_eager"` or a '
            "later version."
        )

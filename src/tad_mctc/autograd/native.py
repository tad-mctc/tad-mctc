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
2.14, this code can crash or silently return wrong results, mostly for
derivatives beyond a gradient:

- On the CPU, it can read the sums of a batch or of ``vmap``, which also maps
  over the rows of a Jacobian, before all terms were added. If a loop over the
  flat sums is merged with a loop over the systems and their atoms (a value per
  atom times one per system), it forgets that the merged loop has to wait for
  the sums.
- In forward mode, lookups by an index (``x[index]``) have wrong derivatives if
  they were differentiated in reverse mode before, as in ``hessian``.
- In forward mode, a missing tangent is a zero tensor without memory. PyTorch
  replaces it by true zeros while tracing, except if another tensor of the same
  shape was expanded before. Then, native code crashes.

Whether a function is affected also depends on the code around it.
:func:`reject_native_code` raises an error instead. Other backends, such as
``"aot_eager"``, have none of these errors.
"""

from __future__ import annotations

from .._version import __tversion__
from ._runtime import (
    compiles_natively,
    raise_while_tracing,
    traced_derivatives,
)

__all__ = ["reject_native_code"]


# A plain Python constant, which is read when a function runs.
_NATIVE_CODE_BUGS = __tversion__ < "2.14.0"


def is_unreliable_native_code() -> bool:
    """
    Whether native code with the errors described in this module is generated
    for the call.

    Returns
    -------
    bool
        ``True`` while ``torch.compile`` traces with its default backend before
        PyTorch 2.14.
    """
    return _NATIVE_CODE_BUGS and compiles_natively()


def reject_native_code(name: str, *, only_forward_mode: bool = False) -> None:
    """
    Raise if ``torch.compile`` traces the call with its default backend before
    PyTorch 2.14.

    Call this in functions, or for derivatives, whose native code can crash or
    be wrong (see the description of this module).

    Parameters
    ----------
    name : str
        What is compiled, for the error message.
    only_forward_mode : bool, optional
        Raise only inside of forward-mode transforms (``jvp``, ``jacfwd``,
        ``hessian``). Defaults to ``False``.

    Raises
    ------
    RuntimeError
        The default backend of ``torch.compile`` before PyTorch 2.14 traces the
        call.
    """
    if not is_unreliable_native_code():
        return

    remedy = '`backend="aot_eager"` or a later version'
    if only_forward_mode:
        if "Jvp" not in traced_derivatives().layers:
            return

        name = (
            f"forward-mode derivatives (`jvp`, `jacfwd`, `hessian`) of {name}"
        )
        remedy = f"reverse mode (`grad`, `jacrev`), {remedy}"

    raise_while_tracing(
        "Before PyTorch 2.14, the default backend of `torch.compile` can crash "
        f"or return wrong results for {name}. Use {remedy}."
    )

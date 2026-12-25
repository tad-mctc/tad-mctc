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
Neighbour search: optional Triton availability leaf
===================================================

Pure-leaf dependency probe shared by the optional CUDA Triton kernels
(:mod:`.triton_pairs`, :mod:`.triton_atm`, :mod:`.triton_tile_atm`).
"""

from __future__ import annotations

import functools
import os
import shutil

import torch

from ...tools.compile import has_python_headers
from ...typing import Tensor

__all__ = [
    "TRITON_DTYPES",
    "TRITON_MAX_TILE",
    "is_available",
    "triton_atm_applicable",
]

TRITON_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)
"""Floating-point dtypes supported by the CUDA Triton neighbour kernels."""

TRITON_MAX_TILE: int = 64
"""Widest tile the fused CUDA Triton pair filter accepts."""


def _has_c_compiler() -> bool:
    """Return whether a C compiler is available for Triton driver builds."""
    if os.name != "posix":
        return True

    # Triton runs `CC` as the name of a program, also if it has arguments
    # (`gcc -pthread`), and looks for a compiler only without it.
    cc = os.environ.get("CC")
    candidates = ("gcc", "clang") if cc is None else (cc,)
    return any(shutil.which(name) is not None for name in candidates)


@functools.lru_cache(maxsize=1)
def is_available() -> bool:
    """
    Whether the optional ``triton`` package can import and compile.

    Probed lazily on first call so CPU-only imports never pay ``triton``'s
    import cost.

    Returns
    -------
    bool
        ``True`` if a C compiler, Python's headers and ``triton`` are installed.
    """
    if not _has_c_compiler():
        return False
    if not has_python_headers():
        return False

    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except ImportError:
        return False

    return True


def triton_atm_applicable(
    index: tuple[Tensor, ...], factors: tuple[Tensor, ...]
) -> bool:
    """
    Whether an atomic CUDA Triton ATM kernel runs for `index`/`factors`.

    Parameters
    ----------
    index : tuple[Tensor, ...]
        Index tensors of the triangles.
    factors : tuple[Tensor, ...]
        Factors of the entries.

    Returns
    -------
    bool
        ``True`` if all tensors are on a CUDA device, the dtype is supported,
        ``triton`` is available and deterministic algorithms are not enforced:
        the order of the atomic additions varies from run to run.
    """
    dtypes = {t.dtype for t in factors}
    return (
        len(dtypes) == 1
        and dtypes <= set(TRITON_DTYPES)
        and all(t.device.type == "cuda" for t in (*index, *factors))
        and not torch.are_deterministic_algorithms_enabled()
        and is_available()
    )

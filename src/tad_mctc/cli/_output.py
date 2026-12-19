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
Command line interface: output
==============================

:class:`RunReport` and rendering functions that format it (or individual
sections of it) to a ``TextIO`` stream.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TextIO

import torch

from ..batch import real_atoms
from ..data import pse
from ..io.structure import Structure
from ..neighbor import NativeBuildInfo
from ..neighbor.list import NeighborList
from ..properties.general import sum_formula
from ..typing import Tensor
from ._timing import print_timings

__all__ = [
    "RunReport",
    "describe_atom",
    "print_native_build",
    "print_neighborlist",
    "print_results",
    "print_system_info",
    "render_report",
]


@dataclass(frozen=True)
class RunReport:
    """Structured result of :func:`~._main.run`, decoupled from text formatting."""

    source: str
    cn_name: str
    structure: Structure
    cn: Tensor | None = None
    neighborlist: NeighborList | None = None
    native_build: NativeBuildInfo | None = None
    timings: tuple[tuple[str, float], ...] = ()


def _format_integers(values: Tensor) -> str:
    """A charge or unpaired-electron count, one value per frame of a
    batch unless all frames share it."""
    if values.numel() == 1:
        return f"{values.item():.0f}"
    return " ".join(f"{v:.0f}" for v in values.flatten().tolist())


def print_system_info(
    path: str, structure: Structure, *, stream: TextIO | None = None
) -> None:
    """Print a short summary of the structure that was read: path, frame
    count of a batch (a multi-frame file), atom count and element
    composition over all frames, charge/unpaired-electron count if set,
    and whether it is periodic."""
    out = sys.stdout if stream is None else stream
    numbers = structure.numbers
    # Padding atoms of the shorter frames of a batch are not atoms.
    is_real = real_atoms(numbers)

    print(file=out)
    print("System", file=out)
    print("------", file=out)
    print(f"  file      {path}", file=out)
    if numbers.ndim > 1:
        print(f"  frames    {numbers.shape[:-1].numel()}", file=out)
    print(f"  atoms     {int(is_real.count_nonzero())}", file=out)
    print(f"  elements  {sum_formula(numbers[is_real])}", file=out)
    if structure.charge is not None:
        print(f"  charge    {_format_integers(structure.charge)}", file=out)
    if structure.uhf is not None:
        print(f"  uhf       {_format_integers(structure.uhf)}", file=out)
    print(
        f"  periodic  {'yes' if structure.lattice is not None else 'no'}",
        file=out,
    )


def describe_atom(numbers: Tensor, index: Tensor) -> str:
    """Name the atom at ``index``, ``(frame, atom)`` for a batch, one-based
    as in the structure file."""
    position = index.tolist()
    symbol = pse.Z2S[int(numbers[tuple(position)])]
    if len(position) == 1:
        return f"atom {position[0] + 1} {symbol}"
    frame, atom = position
    return f"frame {frame + 1}, atom {atom + 1} {symbol}"


_describe_atom = describe_atom


def print_native_build(
    info: NativeBuildInfo, *, stream: TextIO | None = None
) -> None:
    """Print how this run obtained the native CPU extension of the
    neighbour search, and whether it had to compile it."""
    out = sys.stdout if stream is None else stream
    if info.origin == "jit":
        origin = "compiled on first use (JIT), " + (
            "compiled in this run" if info.compiled_now else "cached build"
        )
    else:
        origin = {
            "precompiled": "precompiled (TAD_MCTC_BUILD_NATIVE=1 install)",
            "off": "not requested (set TAD_MCTC_NATIVE=1), pure Python",
            "disabled": "disabled by TAD_MCTC_DISABLE_NATIVE, pure Python",
            "unavailable": "failed to load or compile, pure Python",
        }[info.origin]

    print(file=out)
    print("Native extension", file=out)
    print("----------------", file=out)
    print(f"  origin    {origin}", file=out)
    if info.library is not None:
        print(f"  library   {info.library}", file=out)
    if info.compiler is not None:
        print(f"  compiler  {info.compiler}", file=out)
    if info.cflags:
        print(f"  flags     {' '.join(info.cflags)}", file=out)
    if info.origin == "jit":
        print(f"  ninja     {info.ninja or 'not found'}", file=out)
    if info.error is not None:
        print(f"  error     {info.error}", file=out)
    print(f"  threads   {torch.get_num_threads()}", file=out)


def print_results(
    cn_name: str,
    cn: Tensor,
    structure: Structure,
    *,
    stream: TextIO | None = None,
) -> None:
    """Print summary statistics of the computed coordination number
    instead of the raw per-atom tensor, which is unreadable past a
    handful of atoms. For a batch, the statistics run over the real atoms
    of all frames; the zero CN of a padding atom is left out."""
    out = sys.stdout if stream is None else stream
    is_real = real_atoms(structure.numbers)
    real_cn = cn[is_real]
    # `nonzero` lists the real atoms in the same order as `cn[is_real]`.
    real_index = is_real.nonzero()
    imin = int(torch.argmin(real_cn))
    imax = int(torch.argmax(real_cn))

    print(file=out)
    print(f"Results ({cn_name})", file=out)
    print("-" * (10 + len(cn_name)), file=out)
    print(f"  mean      {real_cn.mean().item():.6f}", file=out)
    # Population std (`correction=0`): the real atoms are the whole set,
    # not a sample, and Bessel's correction is `nan` for a single atom.
    print(f"  std       {real_cn.std(correction=0).item():.6f}", file=out)
    print(
        f"  min       {real_cn[imin].item():.6f}  "
        f"({describe_atom(structure.numbers, real_index[imin])})",
        file=out,
    )
    print(
        f"  max       {real_cn[imax].item():.6f}  "
        f"({describe_atom(structure.numbers, real_index[imax])})",
        file=out,
    )


def print_neighborlist(
    nbl: NeighborList, *, stream: TextIO | None = None
) -> None:
    """Print the size of the neighbour list that was built."""
    out = sys.stdout if stream is None else stream
    # `sum` would first copy the boolean mask to int64, 8 bytes per slot.
    n_pairs = int(nbl.mask.count_nonzero())

    print(file=out)
    print("Neighbour list", file=out)
    print("--------------", file=out)
    print(f"  cutoff    {nbl.cutoff:.4f}", file=out)
    print(f"  skin      {nbl.skin:.4f}", file=out)
    print(f"  pairs     {n_pairs}", file=out)
    print(f"  capacity  {nbl.mask.numel()}", file=out)
    print(f"  overflow  {'yes' if nbl.overflow else 'no'}", file=out)


def render_report(report: RunReport, stream: TextIO | None = None) -> None:
    """Render all sections of a :class:`RunReport` to ``stream``."""
    print_system_info(report.source, report.structure, stream=stream)
    if report.native_build is not None:
        print_native_build(report.native_build, stream=stream)
    if report.cn is not None:
        print_results(
            report.cn_name, report.cn, report.structure, stream=stream
        )
    elif report.neighborlist is not None:
        print_neighborlist(report.neighborlist, stream=stream)
    if report.timings:
        print_timings(report.timings, stream=stream)

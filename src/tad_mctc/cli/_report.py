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
Command line interface: timing and report rendering
===================================================

Immutable run results (:class:`RunReport`), stage timing (:class:`Timings`),
and pure text rendering (:func:`render_report`) to a ``TextIO`` stream.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Generator, Sequence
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

__all__ = [
    "RunReport",
    "Timings",
    "describe_atom",
    "print_native_build",
    "print_system_info",
    "print_timings",
    "render_report",
]

# Initial column width of live step labels; widens dynamically if a longer
# label arrives.
_DEFAULT_LABEL_WIDTH = 28


def _format_duration(seconds: float) -> str:
    """Format ``seconds`` as ``"xx min xx sec xxx ms"``."""
    total_ms = round(seconds * 1000)
    ms, total_s = total_ms % 1000, total_ms // 1000
    s, m = total_s % 60, total_s // 60
    return f"{m:d} min {s:02d} sec {ms:03d} ms"


# Width of `_format_duration`'s output for up to (and including) 99
# minutes, used to right-align it in both the live lines and the table.
_DURATION_WIDTH = len(_format_duration(99 * 60 + 59.999))


def _synchronize_cuda() -> None:
    """Wait for queued CUDA kernels, which launch asynchronously, to finish."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


@dataclass(frozen=True)
class RunReport:
    """Structured result of :func:`run`, decoupled from text formatting."""

    source: str
    cn_name: str
    structure: Structure
    cn: Tensor | None = None
    neighborlist: NeighborList | None = None
    native_build: NativeBuildInfo | None = None
    timings: tuple[tuple[str, float], ...] = ()
    num_threads: int | None = None


class Timings:
    """
    Collects wall times of named computation stages and optionally prints
    each stage live to ``stream`` as it runs.

    When ``enabled=False``, :meth:`stage` is a no-op and records nothing.
    When ``enabled=True`` and ``stream`` is ``None``, stages are recorded
    silently without live progress output.
    """

    def __init__(
        self,
        enabled: bool,
        *,
        stream: TextIO | None = None,
        label_width: int = _DEFAULT_LABEL_WIDTH,
        min_label_width: int = 0,
    ) -> None:
        self.enabled = enabled
        self._stream = stream
        self._label_width = max(label_width, min_label_width)
        self._entries: list[tuple[str, float]] = []

    @property
    def entries(self) -> tuple[tuple[str, float], ...]:
        """Recorded ``(label, seconds)`` stage timings in execution order."""
        return tuple(self._entries)

    @contextlib.contextmanager
    def stage(self, label: str) -> Generator[None, None, None]:
        """
        Time the ``with`` block under ``label``.

        Parameters
        ----------
        label : str
            Name of the step.

        Yields
        ------
        None
            Nothing; the time is recorded on exit.
        """
        if not self.enabled:
            yield
            return

        if len(label) > self._label_width:
            self._label_width = len(label)
        width = self._label_width

        if self._stream is not None:
            print(
                f"  {label:<{width}} ...", end="", flush=True, file=self._stream
            )
        _synchronize_cuda()
        start = time.perf_counter()

        try:
            yield
        except BaseException:
            if self._stream is not None:
                print(file=self._stream, flush=True)
            raise

        _synchronize_cuda()
        elapsed = time.perf_counter() - start
        self._entries.append((label, elapsed))

        if self._stream is not None:
            duration = _format_duration(elapsed)
            done = (
                f"  {label:<{width}} ... done ({duration:>{_DURATION_WIDTH}})"
            )
            print(f"\r{done}", file=self._stream)

    def report(self, stream: TextIO | None = None) -> None:
        """
        Print the recorded steps as an aligned table, with a total row.

        Parameters
        ----------
        stream : TextIO | None, optional
            Stream to print to. Defaults to ``None``, which resolves to
            ``sys.stdout``.
        """
        if not self.enabled or not self._entries:
            return
        print_timings(self._entries, stream=stream)


def _format_frames(values: Tensor) -> str:
    """
    A charge or unpaired-electron count, one value per frame of a
    batch unless all frames share it.
    """
    frames = values.flatten().tolist()
    if len(set(frames)) == 1:
        frames = frames[:1]

    return " ".join(f"{value:g}" for value in frames)


def print_system_info(
    path: str, structure: Structure, *, stream: TextIO | None = None
) -> None:
    """
    Print a summary of the structure.

    It lists the path, frames, atoms, formula, charge, unpaired electrons, and
    periodicity.

    Parameters
    ----------
    path : str
        Path or label of the structure.
    structure : Structure
        Single or batched structure.
    stream : TextIO | None, optional
        Stream to print to. Defaults to ``None``, which resolves to
        ``sys.stdout``.
    """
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
        print(f"  charge    {_format_frames(structure.charge)}", file=out)
    if structure.uhf is not None:
        print(f"  uhf       {_format_frames(structure.uhf)}", file=out)
    print(
        f"  periodic  {'yes' if structure.lattice is not None else 'no'}",
        file=out,
    )


def describe_atom(numbers: Tensor, index: Tensor) -> str:
    """
    Name an atom by its one-based position, as in the structure file.

    Parameters
    ----------
    numbers : Tensor
        Atomic numbers of shape ``(nat,)`` or ``(nframes, nat)``.
    index : Tensor
        Zero-based index of the atom, ``(atom,)`` or ``(frame, atom)`` for a
        batch.

    Returns
    -------
    str
        Position and element symbol of the atom.
    """
    position = index.tolist()
    symbol = pse.Z2S[int(numbers[tuple(position)])]
    if len(position) == 1:
        return f"atom {position[0] + 1} {symbol}"
    frame, atom = position
    return f"frame {frame + 1}, atom {atom + 1} {symbol}"


def print_native_build(
    info: NativeBuildInfo,
    *,
    num_threads: int | None = None,
    stream: TextIO | None = None,
) -> None:
    """
    Print how the run obtained the native CPU extension.

    The thread count active during the run is printed as well.

    Parameters
    ----------
    info : NativeBuildInfo
        Origin and build options of the extension.
    num_threads : int | None, optional
        Thread count active during the run. Defaults to ``None``, which resolves
        to the current one.
    stream : TextIO | None, optional
        Stream to print to. Defaults to ``None``, which resolves to
        ``sys.stdout``.
    """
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

    threads = torch.get_num_threads() if num_threads is None else num_threads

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
    print(f"  threads   {threads}", file=out)


def _print_results(
    cn_name: str, cn: Tensor, structure: Structure, *, stream: TextIO
) -> None:
    """
    Print summary statistics of the computed coordination number over real
    atoms.
    """
    is_real = real_atoms(structure.numbers)
    real_cn = cn[is_real]

    print(file=stream)
    print(f"Results ({cn_name})", file=stream)
    print("-" * (10 + len(cn_name)), file=stream)
    if real_cn.numel() == 0:
        print("  (no real atoms)", file=stream)
        return

    # `nonzero` lists the real atoms in the same order as `cn[is_real]`.
    real_index = is_real.nonzero()
    imin = int(torch.argmin(real_cn))
    imax = int(torch.argmax(real_cn))

    print(f"  mean      {real_cn.mean().item():.6f}", file=stream)
    # Population std (`correction=0`): the real atoms are the whole set,
    # not a sample, and Bessel's correction is `nan` for a single atom.
    print(f"  std       {real_cn.std(correction=0).item():.6f}", file=stream)
    print(
        f"  min       {real_cn[imin].item():.6f}  "
        f"({describe_atom(structure.numbers, real_index[imin])})",
        file=stream,
    )
    print(
        f"  max       {real_cn[imax].item():.6f}  "
        f"({describe_atom(structure.numbers, real_index[imax])})",
        file=stream,
    )


def _print_neighborlist(nbl: NeighborList, *, stream: TextIO) -> None:
    """Print the size of the neighbour list that was built."""
    # `sum` would first copy the boolean mask to int64, 8 bytes per slot.
    n_pairs = int(nbl.mask.count_nonzero())

    print(file=stream)
    print("Neighbour list", file=stream)
    print("--------------", file=stream)
    print(f"  cutoff    {nbl.cutoff:.4f}", file=stream)
    print(f"  skin      {nbl.skin:.4f}", file=stream)
    print(f"  pairs     {n_pairs}", file=stream)
    print(f"  capacity  {nbl.mask.numel()}", file=stream)
    print(f"  overflow  {'yes' if nbl.overflow else 'no'}", file=stream)


def print_timings(
    entries: Sequence[tuple[str, float]], stream: TextIO | None = None
) -> None:
    """
    Print timings as an aligned table with a total row.

    Parameters
    ----------
    entries : Sequence[tuple[str, float]]
        ``(label, seconds)`` of each step.
    stream : TextIO | None, optional
        Stream to print to. Defaults to ``None``, which resolves to
        ``sys.stdout``.
    """
    if not entries:
        return

    out = sys.stdout if stream is None else stream
    total = sum(elapsed for _, elapsed in entries)
    width = max(len(label) for label, _ in entries)

    print(file=out)
    print("Timing", file=out)
    print("------", file=out)
    for label, elapsed in entries:
        share = 100 * elapsed / total if total > 0 else 0.0
        print(
            f"  {label:<{width}}  "
            f"{_format_duration(elapsed):>{_DURATION_WIDTH}}  "
            f"{share:5.1f} %",
            file=out,
        )
    print(
        f"  {'total':<{width}}  "
        f"{_format_duration(total):>{_DURATION_WIDTH}}  100.0 %",
        file=out,
    )


def render_report(report: RunReport, stream: TextIO | None = None) -> None:
    """
    Print all sections of a :class:`RunReport`.

    Parameters
    ----------
    report : RunReport
        Result of :func:`run`.
    stream : TextIO | None, optional
        Stream to print to. Defaults to ``None``, which resolves to
        ``sys.stdout``.
    """
    out = sys.stdout if stream is None else stream
    print_system_info(report.source, report.structure, stream=out)
    if report.native_build is not None:
        print_native_build(
            report.native_build, num_threads=report.num_threads, stream=out
        )
    if report.cn is not None:
        _print_results(report.cn_name, report.cn, report.structure, stream=out)
    elif report.neighborlist is not None:
        _print_neighborlist(report.neighborlist, stream=out)
    if report.timings:
        print_timings(report.timings, stream=out)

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
Command line interface: the run
===============================

Separates CLI execution (:class:`RunConfig`, :func:`run` -> :class:`RunReport`)
from text rendering (:func:`~._output.render_report`) so programmatic callers
and tests inspect structured results without parsing stdout.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any, Literal, TextIO

import torch

from ..io.checks import coldfusion_check, coldfusion_uses_neighborlist
from ..io.read import read_structure
from ..io.structure import Structure
from ..ncoord.common import CNModel, NeighborListMode
from ..neighbor import NativeBuildInfo, native_build_info, native_is_available
from ..neighbor.images import build_periodic_shifts
from ..neighbor.list import NeighborList, build_neighborlist
from ..typing import Tensor
from ._args import CN_MODELS, DTYPES, build_parser
from ._output import render_report
from ._timing import _LABEL_WIDTH, Timings

__all__ = ["RunConfig", "RunReport", "main", "parse_config", "run"]


@dataclass(frozen=True)
class RunConfig:
    """Validated configuration for a single CLI run."""

    structure: str | Structure
    cn: str = "d3"
    neighbor: Literal["dense", "sparse"] = "sparse"
    nlist_only: bool = False
    mode: NeighborListMode = "graph"
    compile: bool = False
    coldfusion_check: bool = False
    timing: bool = False
    dtype: Literal["float32", "float64"] = "float64"
    cuda: bool = False
    omp: int | None = None
    source_label: str | None = None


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


def _cn_stage_label(config: RunConfig) -> str:
    """Stage label for evaluating the chosen coordination-number model."""
    if config.neighbor == "sparse":
        return f"cn_{config.cn} (sparse, {config.mode})"
    return f"cn_{config.cn} (dense)"


def _initial_label_width(config: RunConfig) -> int:
    """Initial live timing column width sized for this run's CN stage."""
    if config.nlist_only:
        return _LABEL_WIDTH

    cn_label = _cn_stage_label(config)
    if config.compile:
        cn_label = f"torch.compile ({cn_label})"
    return max(_LABEL_WIDTH, len(cn_label))


def _build_timed_neighborlist(
    structure: Structure, cutoff: float, timings: Timings
) -> NeighborList:
    """Build the neighbour list, timing each step of the build."""

    def nlist_stage(label: str) -> contextlib.AbstractContextManager[None]:
        return timings.stage(f"nlist: {label}")

    return build_neighborlist(structure, cutoff, stage=nlist_stage)


def _evaluate(
    config: RunConfig,
    func: Callable[[Structure, Any], Tensor],
    structure: Structure,
    pairs: Any,
    label: str,
    timings: Timings,
) -> Tensor:
    """Call ``func(structure, pairs)`` as the step ``label``. With
    ``compile=True``, ``func`` goes through ``torch.compile(fullgraph=True)``
    and the first call, which traces and compiles, is timed separately."""
    if not config.compile:
        with timings.stage(label):
            return func(structure, pairs)

    compiled = torch.compile(func, fullgraph=True)
    with timings.stage(f"torch.compile ({label})"):
        compiled(structure, pairs)
    with timings.stage(f"{label}, compiled"):
        return compiled(structure, pairs)


def _evaluate_cn(
    config: RunConfig,
    model: CNModel,
    structure: Structure,
    timings: Timings,
) -> tuple[Tensor, NeighborList | None]:
    """Evaluate ``model`` on ``structure`` through the configured path."""
    label = _cn_stage_label(config)

    if config.neighbor == "sparse":
        nbl = _build_timed_neighborlist(structure, model.cutoff, timings)
        mode = config.mode

        def eval_sparse(s: Structure, p: NeighborList) -> Tensor:
            return model(s, pairs=p, mode=mode)

        cn = _evaluate(config, eval_sparse, structure, nbl, label, timings)
        return cn, nbl

    if structure.lattice is None:

        def eval_dense_molecule(s: Structure, _p: Any) -> Tensor:
            return model(s)

        cn = _evaluate(
            config, eval_dense_molecule, structure, None, label, timings
        )
        return cn, None

    assert structure.periodic is not None
    with timings.stage("build periodic shifts"):
        shifts = build_periodic_shifts(
            structure.lattice, structure.periodic, model.cutoff
        )

    def eval_dense_periodic(s: Structure, p: Any) -> Tensor:
        return model(s, pairs=p)

    cn = _evaluate(
        config, eval_dense_periodic, structure, shifts, label, timings
    )
    return cn, None


@contextlib.contextmanager
def _torch_threads(n_threads: int | None) -> Generator[None, None, None]:
    """Run the ``with`` block with ``n_threads`` intra-op threads, then
    restore the previous count."""
    if n_threads is None:
        yield
        return

    previous = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def parse_config(argv: list[str] | None = None) -> RunConfig:
    """Parse and validate CLI arguments into a :class:`RunConfig`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.nlist_only and args.neighbor == "dense":
        parser.error(
            "--nlist-only builds a neighbour list, so it cannot be "
            "combined with '--neighbor dense'."
        )

    if args.compile and args.mode == "recompute" and args.neighbor == "sparse":
        parser.error(
            "--compile needs '--mode graph': 'recompute' checkpoints the "
            "pair loop, which is not meant for a compiled function."
        )

    if args.cuda and not torch.cuda.is_available():
        raise SystemExit("--cuda given but no CUDA device is available.")

    return RunConfig(
        structure=args.structure,
        cn=args.cn,
        neighbor=args.neighbor,
        nlist_only=args.nlist_only,
        mode=args.mode,
        compile=args.compile,
        coldfusion_check=args.coldfusion_check,
        timing=args.timing,
        dtype=args.dtype,
        cuda=args.cuda,
        omp=args.omp,
    )


def run(config: RunConfig, *, live_stream: TextIO | None = None) -> RunReport:
    """Execute a CLI run described by ``config`` and return a :class:`RunReport`."""
    model = CN_MODELS[config.cn]
    timings = Timings(
        config.timing,
        stream=live_stream,
        label_width=_initial_label_width(config),
    )

    with _torch_threads(config.omp):
        if isinstance(config.structure, Structure):
            structure = config.structure
            source = (
                config.source_label
                if config.source_label is not None
                else "<structure>"
            )
        else:
            source = (
                config.source_label
                if config.source_label is not None
                else config.structure
            )
            with timings.stage("read structure"):
                structure = read_structure(
                    config.structure, dtype=DTYPES[config.dtype]
                )

        # A neighbour search on the CPU runs through the native extension if it
        # is requested, and so does the optional check on the structure just
        # read, unless it is a small molecule compared densely. Loading the
        # extension can mean compiling it, so it is timed separately rather
        # than folded into whichever search runs first.
        checks_with_native = config.coldfusion_check and (
            coldfusion_uses_neighborlist(structure)
        )
        uses_native = checks_with_native or (
            not config.cuda and config.neighbor == "sparse"
        )
        if uses_native:
            with timings.stage("native extension"):
                native_is_available()

        if config.coldfusion_check:
            with timings.stage("cold-fusion check"):
                coldfusion_check(structure)
        if config.cuda:
            with timings.stage("move to device"):
                structure = structure.to(torch.device("cuda"))

        cn: Tensor | None = None
        nbl: NeighborList | None = None
        if config.nlist_only:
            nbl = _build_timed_neighborlist(structure, model.cutoff, timings)
        else:
            cn, nbl = _evaluate_cn(config, model, structure, timings)

        build = native_build_info() if uses_native else None

    return RunReport(
        source=source,
        cn_name=f"cn_{config.cn}",
        structure=structure,
        cn=cn,
        neighborlist=nbl,
        native_build=build,
        timings=timings.entries,
    )


def main(argv: list[str] | None = None, *, stream: TextIO | None = None) -> int:
    """Entry point for the ``tad_mctc`` command line tool."""
    config = parse_config(argv)
    out = sys.stdout if stream is None else stream
    report = run(config, live_stream=out if config.timing else None)
    render_report(report, stream=out)
    return 0

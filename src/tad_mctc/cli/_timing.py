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
Command line interface: timing
==============================

Wall times of the steps of a run, reported live to an optional stream and
rendered as an aligned summary table.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Generator, Sequence
from typing import TextIO

import torch

__all__ = ["Timings", "print_timings"]

# Initial column width of live step labels; widens dynamically if a longer
# label arrives.
_LABEL_WIDTH = 28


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
        label_width: int = _LABEL_WIDTH,
    ) -> None:
        self.enabled = enabled
        self._stream = stream
        self._label_width = label_width
        self._entries: list[tuple[str, float]] = []

    @property
    def entries(self) -> tuple[tuple[str, float], ...]:
        """Recorded ``(label, seconds)`` stage timings in execution order."""
        return tuple(self._entries)

    @contextlib.contextmanager
    def stage(self, label: str) -> Generator[None, None, None]:
        """Time the ``with`` block under ``label``."""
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

        yield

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
        """Print the recorded steps as an aligned table, with a total row."""
        if not self.enabled or not self._entries:
            return
        print_timings(self._entries, stream=stream)


def print_timings(
    entries: Sequence[tuple[str, float]], stream: TextIO | None = None
) -> None:
    """Print ``(label, seconds)`` entries as an aligned table with a total row."""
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

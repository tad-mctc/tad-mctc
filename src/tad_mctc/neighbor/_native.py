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
Neighbour search: optional native CPU acceleration
==================================================

An OpenMP-parallel C++ implementation (:file:`_native_pairs.cpp`) of the
per-candidate "filter down to exact atom pairs" step inside
:func:`tad_mctc.neighbor.list._atom_pairs_within_thresholds`, opt-in and
compiled lazily.

Why this exists
----------------
Profiling a 1.7M-atom CPU build showed close to half of wall time in two
things that do not parallelize under PyTorch's CPU backend at all:
``torch.nonzero`` (a serial compaction, regardless of thread count) and
the Python-level loop dispatching one chunk at a time. mctc-lib's Fortran
CSR neighbour list (``mctc-lib/src/mctc/csrlist/type.f90``,
``generate_hybrid``) avoids both: there is no filter-then-compact step,
and a prefix sum over pair counts gives every writer its place in the
output. :file:`_native_pairs.cpp` applies that idea to this library's own
candidate structure (:class:`tad_mctc.neighbor._tiles.Tiles` and
:func:`tad_mctc.neighbor._tiles.tile_pairs`) rather than mctc-lib's
linked-cell grid: porting the grid too would replace a different,
already-measured front-end for no reason, so only the filter-and-compact
body is replaced. Where mctc-lib's threads append to private buffers
that are stitched together afterwards, the kernel here counts the pairs
of every candidate tile pair first and then writes them straight into
the output (see the comment at the top of :file:`_native_pairs.cpp`).

Why it is opt-in, not a runtime dependency
------------------------------------------
This library has no compiled dependency at runtime, and the neighbour
search uses the pure-Python path unless the extension is asked for, in one
of three ways:

- ``TAD_MCTC_NATIVE=1`` (any non-empty value) at runtime compiles the C++
  source just-in-time, on first use, via
  :func:`torch.utils.cpp_extension.load`.
- ``distance_kernel="native"`` selects it for one neighbour-list build
  (:func:`tad_mctc.neighbor.build_neighborlist` and the functions built on
  it), compiling it just-in-time if need be. A caller that selects it gets
  an error instead of the pure-Python path if it cannot be used.
- ``TAD_MCTC_BUILD_NATIVE=1 pip install --no-build-isolation .`` builds
  ``tad_mctc.neighbor._native_pairs_ext`` ahead of time, against the
  installed torch, as a normal compiled extension module installed
  alongside the package, via ``setup.py``'s ``ext_modules``/``cmdclass``.
  Building it is the request, so it is used without ``TAD_MCTC_NATIVE``.

Since the extension was asked for, any failure at all -- no C++ compiler,
no OpenMP support, a build-toolchain quirk, whatever -- is reported with a
warning by :func:`_load_with_info`, and native support is off;
:func:`tad_mctc.neighbor.list._atom_pairs_within_thresholds` falls back to
the pure-Python path, or raises for an explicit ``distance_kernel="native"``.
The pure-Python path also handles positions of a dtype the kernel is not
compiled for (see :data:`SUPPORTED_DTYPES`). Installing or importing
``tad_mctc`` never requires a compiler. Set the ``TAD_MCTC_DISABLE_NATIVE``
environment variable (any non-empty value) to force the pure-Python path
even with a pre-built module installed, e.g. to reproduce a result
independent of the extension; an explicit ``distance_kernel="native"`` then
raises.

The JIT compile happens once per environment, not once per process: the
first run with ``TAD_MCTC_NATIVE`` after a fresh install, a wiped cache, or
in a new container pays a one-off compile-and-link cost (measured at
~13.5s) before :func:`torch.utils.cpp_extension.load` finds its own on-disk
build cache and every subsequent process just loads the cached ``.so``. On
something rebuilt often (CI, an ephemeral container image), the pre-built
module avoids that cost. :func:`_load_with_info` tries importing it first.
If it is not there, does not load, or was built from another source than
the installed one (as after editing :file:`_native_pairs.cpp` in an
editable install), the JIT build replaces it with ``TAD_MCTC_NATIVE``, and
the pure-Python path without.

Whether the JIT build is reused is decided by ``ninja``, the first one on
``PATH``. Two ``ninja`` versions with different build-log formats (1.11
and 1.13, say) do not recognise each other's builds, which happens when a
conda environment's activation hides the ``ninja`` of the base
environment. So every build configuration -- the source file, the
compiler, the flags, the ``ninja``, Python and PyTorch -- gets its own
cache directory (see :func:`_jit_name`), and each compiles once. :func:`build_info`
reports which way this process got the extension, whether it compiled it,
and which compiler and ``ninja`` it used.

On Linux, the kernel asks for transparent huge pages (``madvise``) for its
own large buffers, the hit masks and the output, which spares most of the
page faults of writing them. It changes no setting of the process, so the
memory of a program that embeds this library is unaffected; where huge
pages are off, nothing changes.

Machine-specific compiler flags
---------------------------------
Both builds use flags that run on any x86-64 CPU. On a known machine,
``TAD_MCTC_NATIVE_CFLAGS`` adds flags, split like a shell command line,
for example ``TAD_MCTC_NATIVE_CFLAGS="-mavx2"``. It applies to the JIT
build and to a ``TAD_MCTC_BUILD_NATIVE=1`` install; an already
installed pre-built module is used as it is. Each set of flags gets its
own JIT build, so runs with and without them do not recompile over each
other. The added flags come before ``-fno-fast-math -ffp-contract=off``,
which the kernel relies on (see :file:`_native_pairs.cpp`) and which they
therefore cannot undo. A library built with ``-march=native`` crashes on
an older CPU, and the JIT cache in ``~/.cache/torch_extensions`` may be
shared between machines, for example through a cluster's home directory.
If a build with added flags fails, a warning says why and the pure-Python
path is used.

Other compilers
-----------------
Both builds use the compiler named by ``CXX``, or ``c++`` if it is not
set. Each compiler gets its own JIT build, like each set of added flags.
Intel's ``icpx`` (``module load intel``) builds the kernel, with the
same output as GCC's, but three things differ:

- PyTorch warns that the compiler is not the one it was built with. This
  module silences that warning, since ``icpx`` uses GCC's C++ standard
  library, and :func:`build_info` names the compiler instead.
- The library needs Intel's runtime libraries (``libiomp5``, ``libsvml``,
  ...), which loading the compiler's module puts on the library path. A
  pre-built module that cannot find them is reported (see
  :func:`build_info`) and replaced by a JIT build with the compiler at
  hand.
- ``icpx`` links Intel's OpenMP runtime next to PyTorch's own. Its threads
  would keep spinning after the search while PyTorch's threads run; the
  kernel turns that off for the duration of a search.

Two failures of a JIT build
-----------------------------
PyTorch builds extensions with its own C++ standard, ``-std=c++20`` from
PyTorch 2.13 on, which an older default compiler (``c++`` of GCC 7, say)
rejects. The warning of such a build then says so, and names a newer
versioned GCC on ``PATH`` to set as ``CXX`` if there is one.

Before PyTorch 2.14, :func:`torch.utils.cpp_extension.load` takes the
lock of the build directory by creating a file in it and waits, without a
timeout, while the file exists. A build that was killed leaves it behind,
and every later process would wait forever. A lock older than ten minutes
is therefore taken to be such a leftover: the pure-Python path is used,
with a warning that names the file to delete. It is never deleted here,
since a build of another process might still hold it. From PyTorch 2.14
on, the lock is an operating-system file lock, which ends with its
process, so there is no such leftover.

What the native op must match, exactly
-----------------------------------------
The native op returns the same pairs, in the same order, for every
threshold, as the Python path with the ``"broadcast"`` distance kernel.
A list truncated to a too-small fixed ``capacity`` keeps the first
pairs, so this order is observable, not an internal detail:

- A distance is ``dx * dx + dy * dy + dz * dz`` of the direct coordinate
  differences, in the positions' dtype, and it is compared against the
  squared threshold rounded once to that dtype. A pair right at a
  threshold therefore lands on the same side in both paths. The Python
  path's automatic CPU kernel, ``"baddbmm"``, computes the distance by
  another formula, so it can disagree with both for a pair within
  rounding of a threshold; it runs whenever the native extension is not
  in use, which is the default.

- Global order matches ``torch.nonzero``'s row-major ``(block, row,
  col)`` walk over ``(tile_a, tile_b)``'s candidates, exactly as the
  Python path's ``collected_i[k].append(...)`` sequence produces it. The
  native op counts the pairs of every candidate first and writes each
  candidate's pairs into its own range of the output, so the order does
  not depend on how the candidates were shared among threads.
- A same-tile candidate (``tile_a[c] == tile_b[c]``) keeps only its
  strict upper triangle (``row < col``); a cross-tile candidate keeps
  every ``(row, col)``. Both sides of a pair must come from a real
  (``valid``) slot.
- Every threshold is compared against the same computed distance, so a
  pair within a smaller threshold is within every larger one too.
- With ``anchor_atoms``, a pair needs at least one anchor atom.
- With ``padding``, the output has the capacity of ``_capacity_for`` in
  :mod:`tad_mctc.neighbor.list`, the pairs first and the padding value
  after them.

``test/test_neighbor/test_native.py`` checks this directly: build a
mid-size system both ways and assert ``torch.equal`` on every
``idx_i``/``idx_j``, plus an explicit undersized-``capacity`` case so the
truncation path is exercised.

Triangles
---------
The extension also decodes the triangles of a triangle index, for
:meth:`tad_mctc.neighbor.triangles.Triangles.chunk` with ``compact=True``
(see :func:`triangles_native`). The Python path decodes every candidate
and finds its closing side by a binary search over all keys, then keeps
the triangles with ``nonzero``. The native op finds the closing sides of
the candidates of one pair by a single binary search and a walk along the
sorted keys, and writes only the triangles: more than ten times faster on
one thread. It returns exactly the triangles of the Python path, in the order
of the candidates, which ``test/test_neighbor/test_triangles.py`` checks
with ``torch.equal``. It is index math without a gradient, so a consumer
differentiates exactly what it would on the Python path. It is used
whenever the extension is requested and loads, for an index on the CPU.

Without ``compact``, the same walk decodes all candidates of a chunk, the
triangles and the others, value for value as the Python path does
(:func:`triangle_candidates`): a fixed shape, so also under ``vmap`` and
``torch.compile``, which keeps it in its graph as a custom operator when
:func:`is_available` is true at trace time.

Three-body sums
---------------
For the Axilrod-Teller-Muto term with averaged zero damping (D3's and
D4's), the extension also sums the energies of the triangles of an index
from factors of its pairs, forward and backward, in one pass over the
triangles each, keeping nothing per triangle (see
:mod:`tad_mctc.neighbor.atm`, which says why). The threads take whole
centres; in the backward pass, the derivatives by the closing sides are
added atomically, in an order that varies from run to run, unless
``torch.use_deterministic_algorithms`` is on, which takes one thread.
Its results are those of a PyTorch sum up to the order of summation,
which ``test/test_neighbor/test_atm.py`` checks.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Generator
from typing import Any, Literal, NamedTuple

import torch

from ..autograd.checks import is_vmapped
from ..autograd.unwrap import unwrap_primal, without_transforms
from ..typing import Tensor
from . import _native_flags
from ._distance_kernels import squared_threshold

__all__ = [
    "BuildInfo",
    "SUPPORTED_DTYPES",
    "atom_pairs_within_thresholds_native",
    "build_info",
    "is_available",
    "triangle_candidates",
    "triangles_native",
]

_SOURCE_NAME = "_native_pairs.cpp"
_SOURCE = os.path.join(os.path.dirname(__file__), _SOURCE_NAME)
_PRECOMPILED = f"{__package__}._native_pairs_ext"

# The positions' dtypes the kernel is compiled for, by its
# `AT_DISPATCH_FLOATING_TYPES` in `_native_pairs.cpp`.
SUPPORTED_DTYPES = (torch.float32, torch.float64)


class BuildInfo(NamedTuple):
    """How this process obtained the native extension."""

    origin: Literal["precompiled", "jit", "off", "disabled", "unavailable"]
    """
    ``"precompiled"``: the ``TAD_MCTC_BUILD_NATIVE=1`` install's module.
    ``"jit"``: compiled from source by :func:`torch.utils.cpp_extension.load`.
    ``"off"``: not requested, neither by ``TAD_MCTC_NATIVE`` nor by a
    pre-built module (the default).
    ``"disabled"``: ``TAD_MCTC_DISABLE_NATIVE`` is set.
    ``"unavailable"``: loading or compiling failed. The last three use the
    pure-Python path.
    """

    library: str | None = None
    """Path of the loaded shared library."""

    compiled_now: bool = False
    """JIT only: whether this process compiled the library, instead of
    reusing the cached build."""

    ninja: str | None = None
    """JIT only: the ``ninja`` that decided whether to recompile, with its
    version."""

    cflags: tuple[str, ...] = ()
    """JIT only: the compiler flags of the build, including those added by
    ``TAD_MCTC_NATIVE_CFLAGS``."""

    error: str | None = None
    """Why loading or compiling failed, if it did. For a JIT build, why the
    pre-built module could not be used, if one was installed."""

    compiler: str | None = None
    """JIT only: the C++ compiler of the build, with its version."""


def _compiler() -> str | None:
    """
    The C++ compiler set by ``CXX``, which the JIT build runs instead of
    ``c++``, as a full path if it is on ``PATH``, or ``None`` if ``CXX`` is
    not set.
    """
    compiler = os.environ.get("CXX")
    if not compiler:
        return None
    return shutil.which(compiler) or compiler


def _jit_name(
    compiler: str | None, ninja: str | None, cflags: tuple[str, ...]
) -> str:
    """
    Name of the JIT build of the source by ``compiler`` with ``cflags``,
    run by ``ninja`` (both with their versions, as in :class:`BuildInfo`),
    for this Python and PyTorch, which is also the name of its cache
    directory. Every configuration gets its own, so that processes with
    different ones do not recompile over each other. Environments with
    different PyTorch versions that share ``TORCH_EXTENSIONS_DIR`` neither
    load each other's libraries nor wait for each other's locks (taken in
    different ways from PyTorch 2.14 on).
    """
    key = "\n".join(
        (
            _SOURCE,
            compiler or "",
            ninja or "",
            torch.__version__,
            sys.implementation.cache_tag or "",
            *cflags,
        )
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:8]
    return f"tad_mctc_native_pairs_{digest}"


def _source_digest() -> str | None:
    """Digest of the installed source (see
    :func:`._native_flags.source_digest`), or ``None`` if there is none to
    read."""
    try:
        with open(_SOURCE, "rb") as f:
            return _native_flags.source_digest(f.read())
    except OSError:
        return None


def _jit_requested() -> bool:
    """Whether ``TAD_MCTC_NATIVE`` asks for the just-in-time build."""
    return bool(os.environ.get("TAD_MCTC_NATIVE"))


def _not_requested(selected: bool = False) -> BuildInfo | None:
    """
    Why the pure-Python path is used without trying to load the extension,
    or ``None`` if the extension is requested: by ``TAD_MCTC_NATIVE``, by a
    pre-built module or, with ``selected``, by a caller that selects it
    explicitly (see the module docstring). ``TAD_MCTC_DISABLE_NATIVE`` wins
    over all of them. Read on every call, so that the environment variables
    take effect at any time; only loading is done once.
    """
    if os.environ.get("TAD_MCTC_DISABLE_NATIVE"):
        return BuildInfo("disabled")
    if (
        selected
        or _jit_requested()
        or importlib.util.find_spec(_PRECOMPILED) is not None
    ):
        return None
    return BuildInfo("off")


@functools.lru_cache(maxsize=2)
def _load_with_info(jit: bool) -> tuple[Any | None, BuildInfo]:
    """
    Load the requested native extension, once per process (and value of
    ``jit``).

    Tries the ahead-of-time-compiled ``_native_pairs_ext`` module first
    (present only when the package was installed with
    ``TAD_MCTC_BUILD_NATIVE=1``, see the module docstring) so that install
    never pays any JIT compile cost; otherwise, with ``jit``
    (``TAD_MCTC_NATIVE`` or an explicit selection), compiles the same
    source just-in-time via :func:`torch.utils.cpp_extension.load`. A
    pre-built module that is installed but does not import, or that was
    built from another source than the installed one (its
    ``source_digest``), is replaced by the JIT build, or without ``jit`` by
    the pure-Python path. Both, and a failed JIT build, come with a
    warning, since the extension was asked for, and
    :attr:`BuildInfo.error` says why.

    Returns the loaded module, or ``None`` on any failure (missing
    compiler, missing OpenMP, or any other compile/load error), and how it
    was obtained. Never raises: the caller decides whether a failure falls
    back to the pure-Python path or is an error.
    """
    # A pre-built module that does not load, such as one built with `icpx`
    # whose runtime libraries are not on the library path, is reported, and
    # so is one built from another source, such as that of an editable
    # install before the source was edited.
    fallback = (
        "it is compiled just-in-time instead"
        if jit
        else "the pure-Python path is used instead"
    )
    module: Any  # the pre-built or the just-in-time compiled extension
    precompiled_error = None
    if importlib.util.find_spec(_PRECOMPILED) is not None:
        try:
            module = importlib.import_module(_PRECOMPILED)
        except ImportError as error:
            precompiled_error = f"pre-built module: {_error_summary(error)}"
            warnings.warn(
                f"The pre-built native neighbour search did not load, so "
                f"{fallback}:\n{error}",
                stacklevel=2,
            )
        else:
            # Without the source to compare with, the module cannot be
            # checked, but there is no JIT build to fall back to either.
            digest = _source_digest()
            if digest is None or digest == getattr(
                module, "source_digest", None
            ):
                return module, BuildInfo("precompiled", module.__file__)
            precompiled_error = (
                f"pre-built module: built from another {_SOURCE_NAME}"
            )
            warnings.warn(
                f"The pre-built native neighbour search "
                f"({module.__file__}) was built from another "
                f"{_SOURCE_NAME} than the installed one, so {fallback}. "
                f"Reinstall with TAD_MCTC_BUILD_NATIVE=1 to update it.",
                stacklevel=2,
            )

    if not jit:
        return None, BuildInfo("unavailable", error=precompiled_error)

    compiler_path = _compiler() or shutil.which("c++")
    compiler = _with_version(compiler_path)
    ninja = _with_version(shutil.which("ninja"))
    extra = _native_flags.extra_cflags()
    cflags = _native_flags.cflags(extra)
    name = _jit_name(compiler, ninja, cflags)

    # PyTorch waits for the lock of a build directory without a timeout, so
    # the lock of an interrupted build would block every later process.
    lock = _stale_lock(name)
    if lock is not None:
        warnings.warn(
            f"The lock file {lock} of a build of the native neighbour search "
            f"is older than {_STALE_LOCK_SECONDS / 60:.0f} minutes, so the "
            "pure-Python path is used instead of waiting for it. An "
            "interrupted build leaves it behind: delete it if no other "
            "process is compiling the extension.",
            stacklevel=2,
        )
        return None, BuildInfo(
            "unavailable",
            cflags=cflags,
            error=f"stale lock file: {lock}",
            compiler=compiler,
        )

    try:
        from torch.utils.cpp_extension import load

        started = time.time()
        with _without_wrong_compiler_warning():
            module = load(
                name=name,
                sources=[_SOURCE],
                extra_cflags=list(cflags),
                extra_ldflags=["-fopenmp"],
                verbose=False,
            )
    except Exception as error:
        # The build was asked for, so its failure is reported. With added
        # flags, it is most likely a flag the compiler rejects.
        standard = _rejected_standard(compiler_path, str(error))
        if standard is not None:
            # The most common failure on an older system: PyTorch builds its
            # extensions with a C++ standard the default compiler lacks.
            summary = (
                f"the C++ compiler {compiler} does not support {standard}, "
                "which PyTorch builds its extensions with"
            )
            warnings.warn(
                f"The native neighbour search did not build, since {summary}, "
                "so the pure-Python path is used instead. Set CXX to a newer "
                f"compiler{_compiler_suggestion(standard)}.\n"
                f"{_error_summary(error)}",
                stacklevel=2,
            )
            return None, BuildInfo(
                "unavailable", cflags=cflags, error=summary, compiler=compiler
            )

        flags = (
            f" with TAD_MCTC_NATIVE_CFLAGS={' '.join(extra)!r}" if extra else ""
        )
        warnings.warn(
            f"The native neighbour search did not build{flags}, so the "
            f"pure-Python path is used instead:\n{error}",
            stacklevel=2,
        )
        return None, BuildInfo(
            "unavailable", cflags=cflags, error=_error_summary(error)
        )

    # A library written after the load started was compiled by it.
    compiled_now = os.path.getmtime(module.__file__) >= started
    info = BuildInfo(
        "jit",
        library=module.__file__,
        compiled_now=compiled_now,
        ninja=ninja,
        cflags=cflags,
        error=precompiled_error,
        compiler=compiler,
    )
    return module, info


@contextlib.contextmanager
def _without_wrong_compiler_warning() -> Generator[None, None, None]:
    """
    Silence PyTorch's warning that the compiler is not the one PyTorch was
    built with. It comes on every load of a build by a compiler such as
    Intel's ``icpx``, which is compatible (see the module docstring), and
    recent PyTorch versions garble it into a logging traceback.
    :func:`build_info` names the compiler instead. Older PyTorch versions
    raise the warning with :func:`warnings.warn`, newer ones log it.
    """
    from torch.utils import cpp_extension

    logged_warning = getattr(cpp_extension, "WRONG_COMPILER_WARNING", None)

    def is_not_the_warning(record: logging.LogRecord) -> bool:
        return record.msg is not logged_warning

    logger = logging.getLogger(cpp_extension.__name__)
    logger.addFilter(is_not_the_warning)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"(?s).*Your compiler .* is not compatible"
            )
            yield
    finally:
        logger.removeFilter(is_not_the_warning)


_STALE_LOCK_SECONDS = 600.0
"""Age of the lock file of a JIT build beyond which it is taken to be left
behind by an interrupted build (a build takes well under a minute)."""


def _stale_lock(name: str) -> str | None:
    """
    The lock file of the build directory of the JIT build ``name`` if it is
    older than :data:`_STALE_LOCK_SECONDS`, else ``None``.

    PyTorch before 2.14 takes the lock of the build directory by creating
    the file (``FileBaton``) and waits, without a timeout, while it exists.
    A build that is killed leaves it behind, and every later process would
    then wait forever. Only reported, never deleted: a build of another
    process might still hold it. From PyTorch 2.14 on, the lock is an OS
    file lock (``FileLock``), released when its process ends, and the file
    stays without holding anything, so there is nothing to detect.
    """
    from torch.utils import cpp_extension

    if getattr(cpp_extension, "FileLock", None) is not None:
        return None

    try:
        directory = cpp_extension._get_build_directory(name, verbose=False)
        lock = os.path.join(directory, "lock")
        age = time.time() - os.path.getmtime(lock)
    except Exception:  # no lock, or another private API of PyTorch
        return None
    return lock if age > _STALE_LOCK_SECONDS else None


def _rejected_standard(compiler: str | None, message: str) -> str | None:
    """
    The C++ standard flag (``-std=c++20``) of the failed build that
    ``compiler`` rejects, or ``None`` if it accepts all of them (or that
    cannot be told, e.g. without a compiler to ask). The flags are read from
    the build's message, which holds its compile command, and probed with
    the compiler itself, so that neither PyTorch's choice of standard nor
    the language of the compiler's messages has to be known.
    """
    if compiler is None:
        return None
    for flag in dict.fromkeys(re.findall(r"-std=(?:c|gnu)\+\+\w+", message)):
        if _accepts_flag(compiler, flag) is False:
            return flag
    return None


def _accepts_flag(compiler: str, flag: str) -> bool | None:
    """
    Whether ``compiler`` (a command line, e.g. ``"ccache g++"``) compiles an
    empty C++ file with ``flag``, or ``None`` if it could not be run.
    """
    try:
        subprocess.run(
            [
                *shlex.split(compiler),
                flag,
                "-fsyntax-only",
                "-x",
                "c++",
                os.devnull,
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except subprocess.CalledProcessError:
        return False
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return True


def _compiler_suggestion(flag: str) -> str:
    """
    ``", e.g. CXX=g++-13"`` for the newest versioned GCC on ``PATH`` that
    accepts ``flag``, or ``""`` if there is none.
    """
    for version in range(20, 8, -1):
        candidate = shutil.which(f"g++-{version}")
        if candidate is not None and _accepts_flag(candidate, flag):
            return f", e.g. CXX=g++-{version}"
    return ""


def _error_summary(error: Exception) -> str:
    """
    One line saying why a build failed: the compiler's first ``error:``
    line if there is one, since a failed build's message starts with the
    whole compile command, otherwise the message's first line.
    """
    lines = str(error).splitlines() or [repr(error)]
    compiler_errors = [line for line in lines if "error:" in line]
    return (compiler_errors or lines)[0].strip()


def _with_version(program: str | None) -> str | None:
    """``program`` with the first line of its ``--version`` output, or
    ``None`` if there is no program."""
    if program is None:
        return None
    try:
        output = subprocess.run(
            [program, "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return program
    lines = output.strip().splitlines()
    return f"{program} ({lines[0]})" if lines else program


def _load(selected: bool = False) -> Any | None:
    """The native extension if it is requested (also by ``selected``) and
    loads, else ``None`` (see :func:`_not_requested` and
    :func:`_load_with_info`)."""
    if _not_requested(selected) is not None:
        return None

    module, _ = _load_with_info(selected or _jit_requested())
    return module


@torch.compiler.assume_constant_result
def is_available() -> bool:
    """Whether the native CPU extension is requested and loaded
    successfully. Treated as a trace-time constant under ``torch.compile``."""
    return _load() is not None


def build_info(selected: bool = False) -> BuildInfo:
    """How this process obtained the native extension, or why it does not
    use it; with ``selected``, for a caller that selects it explicitly.
    Loads it (and may compile it) if it is requested and that has not
    happened yet."""
    reason = _not_requested(selected)
    if reason is not None:
        return reason
    _, info = _load_with_info(selected or _jit_requested())
    return info


def atom_pairs_within_thresholds_native(
    index: Tensor,
    valid: Tensor,
    tile_a: Tensor,
    tile_b: Tensor,
    positions: Tensor,
    thresholds: tuple[float, ...],
    anchor_atoms: Tensor | None = None,
    padding: tuple[int | None, int] | None = None,
    capacity_bucket: int = 1,
    *,
    min_capacity: tuple[int, ...] = (),
    owner: Tensor | None = None,
    shift: Tensor | None = None,
    selected: bool = False,
) -> list[tuple[Tensor, Tensor, Tensor | None, int]] | None:
    """
    Native (OpenMP, CPU-only) equivalent of the exact-pair filter inside
    :func:`tad_mctc.neighbor.list._atom_pairs_within_thresholds`.

    Parameters mirror that function's own ``tiles.index``, ``tiles.valid``,
    ``tile_a``, ``tile_b``, ``reference_positions``, ``thresholds`` and
    ``anchor_atoms``. ``padding`` is ``(capacity, value)``, ``capacity_bucket``
    is the multiple a ``None`` capacity is rounded up to, and ``min_capacity``
    gives the optional per-threshold capacity floor. When ``owner`` and
    ``shift`` are passed (without ``anchor_atoms``), ghost pairs are remapped
    directly into atom indices and relative image shifts in the write pass,
    assuming ``tile_a`` already holds the primary side. ``selected`` requests
    the extension for a caller that selects it explicitly (see
    :func:`_not_requested`).

    Returns
    -------
    list[tuple[Tensor, Tensor, Tensor | None, int]] | None
        ``(idx_i, idx_j, pair_shift, n_found)`` per threshold, in the same
        order as ``thresholds``: 1D ``torch.int32`` index tensors (padded to
        their capacity when ``padding`` is given), the ``(length, 3)`` shift
        tensor (or ``None`` when ``owner``/``shift`` are omitted), and the
        number of pairs found -- or ``None`` if the native extension is not
        requested or did not load (see the module docstring); the caller then
        falls back to the pure-Python path.
    """
    module = _load(selected)
    if module is None:
        return None

    capacity, pad_value = (None, None) if padding is None else padding
    thresholds_sq = [squared_threshold(t, positions.dtype) for t in thresholds]
    result = module.atom_pairs_within_thresholds_cpu(
        index,
        valid,
        tile_a,
        tile_b,
        positions,
        thresholds_sq,
        anchor=anchor_atoms,
        pad_value=pad_value,
        capacity=capacity,
        capacity_bucket=capacity_bucket,
        owner=owner,
        shift=shift,
        min_capacity=list(min_capacity),
    )
    return list(result)


def triangles_native(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    *,
    n_point: int,
    start: int,
    size: int,
) -> Tensor | None:
    """
    Native (OpenMP, CPU-only) decoding of the triangles among the
    candidates ``start`` to ``start + size`` of a triangle index, the
    fields of :class:`~tad_mctc.neighbor.triangles.Triangles` (`code`
    ``None`` for a molecule).

    Returns
    -------
    Tensor | None
        ``(6, n)``, ``torch.int64``: the atoms ``idx_c``, ``idx_j``,
        ``idx_k`` and entries ``side_cj``, ``side_ck``, ``side_jk`` of
        the `n` triangles, in the order of the candidates -- or ``None``
        if the extension is not requested or did not load, the index is
        not on the CPU, or execution is under ``vmap``; the caller then
        decodes them in Python.
    """
    if first.device.type != "cpu" or is_vmapped(first):
        return None

    module = _load()
    if module is None:
        return None

    plain_first = unwrap_primal(first)
    plain_centre = unwrap_primal(centre)
    plain_other = unwrap_primal(other)
    plain_code = None if code is None else unwrap_primal(code)
    plain_key = unwrap_primal(key)
    n_code = int(unwrap_primal(base).item()) ** 3
    with without_transforms():
        return module.triangles_cpu(
            plain_first,
            plain_centre,
            plain_other,
            plain_code,
            plain_key,
            n_point,
            n_code,
            start,
            size,
        )


@torch.library.custom_op(
    "tad_mctc::triangle_candidates",
    mutates_args=(),
    schema=(
        "(Tensor first, Tensor centre, Tensor other, Tensor? code, "
        "Tensor key, Tensor base, int n_point, int start, int size) "
        "-> (Tensor, Tensor)"
    ),
)
def triangle_candidates(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[Tensor, Tensor]:
    """
    Native (OpenMP, CPU-only) decoding of all candidates ``start`` to
    ``start + size`` of a triangle index, the fields of
    :class:`~tad_mctc.neighbor.triangles.Triangles` (`code` ``None`` for a
    molecule): what :meth:`~tad_mctc.neighbor.triangles.Triangles.chunk`
    computes without ``compact``, value for value. A custom operator, so
    that ``vmap`` and ``torch.compile`` dispatch it directly once
    :func:`is_available` is checked by the caller.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(6, size)``, ``torch.int64``: the atoms ``idx_c``, ``idx_j``,
        ``idx_k`` and entries ``side_cj``, ``side_ck``, ``side_jk`` of the
        candidates; and their ``valid``, ``(size,)``.
    """
    module = _load()
    assert module is not None, "checked by the caller"
    return module.triangle_candidates_cpu(
        first,
        centre,
        other,
        code,
        key,
        n_point,
        int(base.item()) ** 3,
        start,
        size,
    )


@triangle_candidates.register_fake
def _(
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[Tensor, Tensor]:
    return first.new_empty((6, size)), first.new_empty(size, dtype=torch.bool)


@triangle_candidates.register_vmap
def _(
    info: Any,
    in_dims: tuple[int | None, ...],
    first: Tensor,
    centre: Tensor,
    other: Tensor,
    code: Tensor | None,
    key: Tensor,
    base: Tensor,
    n_point: int,
    start: int,
    size: int,
) -> tuple[tuple[Tensor, Tensor], tuple[int, int]]:
    # A stacked index (one per system, see `Triangles.build` on a stacked
    # list), traced under `torch.compile`: each system's candidates in turn.
    if info.batch_size == 0:
        return (
            first.new_empty((0, 6, size)),
            first.new_empty((0, size), dtype=torch.bool),
        ), (0, 0)

    def system(t: Tensor | None, dim: int | None, i: int) -> Tensor | None:
        return t if t is None or dim is None else t.select(dim, i)

    tensors = (first, centre, other, code, key, base)
    rows, valid = zip(
        *(
            triangle_candidates(
                *(system(t, d, i) for t, d in zip(tensors, in_dims[:6])),
                n_point,
                start,
                size,
            )
            for i in range(info.batch_size)
        )
    )
    return (torch.stack(rows), torch.stack(valid)), (0, 0)

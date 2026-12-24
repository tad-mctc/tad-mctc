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
Test the optional native (OpenMP, CPU-only) neighbour-list filter
(`tad_mctc.neighbor._backends.native`) against the pure-Python path it stands in
for, and that `build_neighborlist` picks it up transparently on CPU where
it is available.

See `tad_mctc.neighbor._backends.native`'s module docstring for the exact-output
contract these tests check: same pairs, same order, for every threshold,
including the truncation path a too-small `capacity` exercises.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import types
import warnings
from typing import Any

import pytest
import torch
import torch.utils.cpp_extension

from tad_mctc.io.structure import pack_structures
from tad_mctc.neighbor._backends import native as _native
from tad_mctc.neighbor._backends import native_atm as _native_atm
from tad_mctc.neighbor._backends import native_flags as _native_flags
from tad_mctc.neighbor._backends.native import _NativeLoader, _Probe
from tad_mctc.neighbor._index import bucket_capacity
from tad_mctc.neighbor._pair_filter import Padding, filter_tile_pairs
from tad_mctc.neighbor._tiles import Tiles, tile_pairs
from tad_mctc.neighbor.list import build_neighborlist, build_neighborlists
from tad_mctc.neighbor.triangles import _triangles_native
from tad_mctc.typing import DD

from ..utils import hydrogens, load_structure


def test_is_available_type() -> None:
    """Whatever the outcome (compiler present or not), `is_available`
    must return a plain `bool`, never raise."""
    assert isinstance(_native.is_available(), bool)


def test_added_flags_are_split_like_a_shell_command_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TAD_MCTC_NATIVE_CFLAGS", "-mavx2  -mfma")
    assert _native_flags.extra_cflags() == ("-mavx2", "-mfma")

    monkeypatch.delenv("TAD_MCTC_NATIVE_CFLAGS")
    assert _native_flags.extra_cflags() == ()


def test_added_flags_cannot_turn_fast_math_or_contraction_back_on() -> None:
    """The kernel relies on `-fno-fast-math -ffp-contract=off`, so they
    must come after the added flags, where the compiler's last-one-wins
    rule keeps them."""
    cflags = _native_flags.cflags(("-march=native", "-ffast-math"))
    assert cflags == (
        "-O3",
        "-march=native",
        "-ffast-math",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fopenmp",
    )


def test_every_build_configuration_gets_its_own_jit_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate cache directories, so that processes with a different
    source, compiler, flags, `ninja`, Python or PyTorch do not recompile over
    each other or share lock files. Two `ninja` versions do not recognise
    each other's builds, and none looks at the content of the source."""
    source = "0123456789abcdef"
    gcc = "/usr/bin/c++ (c++ 13.3.0)"
    icpx = "/opt/intel/bin/icpx (Intel(R) oneAPI DPC++/C++ Compiler)"
    ninja_1_11 = "/usr/bin/ninja (1.11.1)"
    ninja_1_13 = "/opt/conda/bin/ninja (1.13.0)"
    default = _native_flags.cflags(())
    avx2 = _native_flags.cflags(("-mavx2",))

    base = _native._jit_name(source, gcc, ninja_1_13, default)
    names = {
        base,
        _native._jit_name(source[::-1], gcc, ninja_1_13, default),
        _native._jit_name(source, gcc, ninja_1_11, default),
        _native._jit_name(source, gcc, ninja_1_13, avx2),
        _native._jit_name(source, icpx, ninja_1_13, default),
        _native._jit_name(None, None, None, default),
    }
    with monkeypatch.context() as patch:
        patch.setattr(torch, "__version__", f"{torch.__version__}.other")
        names.add(_native._jit_name(source, gcc, ninja_1_13, default))
    with monkeypatch.context() as patch:
        patch.setattr(
            sys.implementation,
            "cache_tag",
            f"{sys.implementation.cache_tag}_other",
        )
        names.add(_native._jit_name(source, gcc, ninja_1_13, default))

    assert len(names) == 8
    assert _native._jit_name(source, gcc, ninja_1_13, default) == base


def test_compiler_is_the_one_cxx_names(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = _NativeLoader()
    monkeypatch.delenv("CXX", raising=False)
    assert loader.compiler() is None

    monkeypatch.setenv("CXX", "/no/such/compiler")
    assert loader.compiler() == "/no/such/compiler"


def test_only_the_wrong_compiler_warning_is_silenced() -> None:
    """PyTorch's warning about a compiler other than its own is dropped
    while the extension loads, whether PyTorch logs it or warns it; other
    warnings still come through."""
    from torch.utils import cpp_extension

    logger = logging.getLogger(cpp_extension.__name__)

    def log_record(message: str) -> logging.LogRecord:
        return logging.LogRecord(
            logger.name, logging.WARNING, __file__, 0, message, None, None
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _native._without_wrong_compiler_warning():
            warnings.warn("Your compiler (icpx) is not compatible with g++")
            warnings.warn("something else")
            assert logger.filter(log_record("something else"))
            if hasattr(cpp_extension, "WRONG_COMPILER_WARNING"):
                wrong_compiler = cpp_extension.WRONG_COMPILER_WARNING
                assert not logger.filter(log_record(wrong_compiler))

    assert [str(w.message) for w in caught] == ["something else"]


def test_error_summary_prefers_the_compiler_error() -> None:
    error = RuntimeError(
        "Error building extension 'x': [1/2] c++ -mfancy -c x.cpp\n"
        "c++: error: unrecognized command-line option '-mfancy'\n"
        "ninja: build stopped: subcommand failed."
    )
    assert _native._error_summary(error) == (
        "c++: error: unrecognized command-line option '-mfancy'"
    )


def _must_not_load(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("the native extension must not be loaded")


def _touch_lock(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    stale: bool = False,
) -> Any:
    """Create a JIT lock file in `tmp_path`, optionally aged past the stale
    threshold, and point `TORCH_EXTENSIONS_DIR` at it."""
    lock = tmp_path / name / "lock"
    lock.parent.mkdir(exist_ok=True)
    lock.touch()
    if stale:
        old = lock.stat().st_mtime - 2.0 * _native._STALE_LOCK_SECONDS
        os.utime(lock, (old, old))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    return lock


def test_a_stale_lock_is_reported_instead_of_waited_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """The lock of an interrupted build is not waited for (PyTorch would wait
    forever): the pure-Python path is used, and the warning names the file,
    which is left in place. A fresh lock is a build in progress."""
    name = "tad_mctc_native_pairs_test"
    _touch_lock(tmp_path, monkeypatch, name)
    # the lock by the existence of a file, as before PyTorch 2.14
    monkeypatch.delattr(torch.utils.cpp_extension, "FileLock", raising=False)
    assert _native._default_stale_lock(name) is None

    lock = _touch_lock(tmp_path, monkeypatch, name, stale=True)
    assert _native._default_stale_lock(name) == str(lock)

    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: False,
            jit_load=_must_not_load,
            stale_lock=lambda _name: str(lock),
        )
    )
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    with pytest.warns(UserWarning, match="delete it"):
        module, info = loader.load(selected=True)

    assert module is None
    assert info.origin == "unavailable"
    assert info.error == f"stale lock file: {lock}"
    assert lock.exists()


def test_an_os_file_lock_is_never_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """From PyTorch 2.14 on, the lock is an OS file lock, whose file stays
    after every build: an old file is no leftover."""
    name = "tad_mctc_native_pairs_test"
    _touch_lock(tmp_path, monkeypatch, name, stale=True)
    monkeypatch.setattr(
        torch.utils.cpp_extension, "FileLock", object, raising=False
    )
    assert _native._default_stale_lock(name) is None


def test_a_compiler_without_the_cxx_standard_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A build that fails since the compiler lacks PyTorch's C++ standard
    says so, in any language of the compiler's messages, and names a newer
    GCC on `PATH` that has it."""

    def find(program: str) -> str | None:
        if program.startswith("g++-"):
            return f"/usr/bin/{program}" if program == "g++-13" else None
        return None

    def run_cmd(cmd: list[str], **kwargs: Any) -> Any:
        if "--version" in cmd:
            return types.SimpleNamespace(stdout="old-c++ 7.5")
        if "g++-13" in cmd[0]:
            return types.SimpleNamespace(stdout="")
        raise subprocess.CalledProcessError(1, cmd)

    def fail_on_the_standard(**kwargs: Any) -> Any:
        raise RuntimeError(
            "Error building extension 'x': [1/2] /old/c++ -std=c++20 -c x.cpp\n"
            "c++: Fehler: unbekannte Kommandozeilenoption »-std=c++20«\n"
            "ninja: build stopped: subcommand failed."
        )

    monkeypatch.setenv("CXX", "/old/c++")
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: False,
            which=find,
            run=run_cmd,
            jit_load=fail_on_the_standard,
            stale_lock=lambda _name: None,
        )
    )
    with pytest.warns(UserWarning, match=r"e\.g\. CXX=g\+\+-13"):
        module, info = loader.load(selected=True)

    assert module is None
    assert info.origin == "unavailable"
    assert info.error is not None
    assert "does not support -std=c++20" in info.error


def test_a_compiler_that_does_not_run_is_not_blamed_for_the_standard() -> None:
    """A compiler that cannot be run tells nothing about the standard, so a
    failed build is reported with its own error."""
    loader = _NativeLoader()
    assert loader.accepts_flag("/no/such/compiler", "-std=c++20") is None
    assert loader.rejected_standard(None, "c++ -std=c++20") is None
    assert (
        loader.rejected_standard("/no/such/compiler", "c++ -std=c++20") is None
    )


@pytest.mark.parametrize("value", ["", "0"])
def test_the_extension_is_off_by_default(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Without `TAD_MCTC_NATIVE` and without a pre-built module, nothing is
    loaded or compiled, and the neighbour search runs in pure Python. Setting
    a variable to `0` is the same as not setting it."""
    monkeypatch.setenv("TAD_MCTC_NATIVE", value)
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", value)
    monkeypatch.setattr(
        _native,
        "_LOADER",
        _NativeLoader(
            _Probe(
                has_precompiled=lambda: False,
                import_precompiled=_must_not_load,
                jit_load=_must_not_load,
            )
        ),
    )

    assert _native.build_info() == _native.BuildInfo("off")
    assert not _native.is_available()

    positions = torch.rand(20, 3, dtype=torch.float64) * 5.0
    neighbors = build_neighborlist(hydrogens(positions), 3.0)
    assert bool(neighbors.mask.any())


def test_a_precompiled_module_that_does_not_load_without_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without `TAD_MCTC_NATIVE`, a pre-built module that does not load is
    replaced by the pure-Python path, not by a JIT build."""

    def fail_to_load_it() -> Any:
        raise ImportError("libiomp5.so: cannot open shared object file")

    monkeypatch.delenv("TAD_MCTC_NATIVE", raising=False)
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: True,
            import_precompiled=fail_to_load_it,
            jit_load=_must_not_load,
        )
    )
    with pytest.warns(UserWarning, match="pure-Python path"):
        _, info = loader.load()

    assert info.origin == "unavailable"
    assert info.error == (
        "pre-built module: libiomp5.so: cannot open shared object file"
    )


@pytest.mark.native
def test_build_info_names_the_loaded_library() -> None:
    """A loaded extension reports where it came from and its library; a
    JIT build also names the `ninja` that decided whether to rebuild."""
    info = _native.build_info()

    assert info.origin in ("precompiled", "jit")
    assert info.library is not None and os.path.isfile(info.library)
    if info.origin == "jit":
        assert info.ninja is not None
        assert info.compiler is not None


@pytest.mark.native
def test_a_precompiled_module_that_does_not_load_is_reported() -> None:
    """A pre-built module that exists but does not load, such as one built
    with `icpx` without Intel's runtime libraries on the library path, is
    replaced by the JIT build, with a warning and the reason in the build
    info."""

    def fail_to_load_it() -> Any:
        raise ImportError("libiomp5.so: cannot open shared object file")

    fake_jit = types.SimpleNamespace(__file__="/jit/mod.so")
    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: True,
            import_precompiled=fail_to_load_it,
            jit_load=lambda **kwargs: fake_jit,
            getmtime=lambda _path: 0.0,
        )
    )
    with pytest.warns(UserWarning, match="pre-built"):
        module, info = loader.load(selected=True)

    assert module is fake_jit
    assert info.origin == "jit"
    assert info.error == (
        "pre-built module: libiomp5.so: cannot open shared object file"
    )


@pytest.mark.native
def test_a_precompiled_module_of_another_source_is_reported() -> None:
    """A pre-built module built from another source than the installed
    one, such as that of an editable install before the source was edited,
    is replaced by the JIT build, with a warning and the reason in the
    build info."""
    outdated = types.SimpleNamespace(
        source_digest="0" * 16, __file__="/outdated/_native_pairs_ext.so"
    )
    fake_jit = types.SimpleNamespace(__file__="/jit/mod.so")
    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: True,
            import_precompiled=lambda: outdated,
            jit_load=lambda **kwargs: fake_jit,
            getmtime=lambda _path: 0.0,
        )
    )
    with pytest.warns(UserWarning, match="built from another"):
        module, info = loader.load(selected=True)

    assert module is fake_jit
    assert info.origin == "jit"
    assert info.error == (
        "pre-built module: built from another native_pairs.cpp"
    )


@pytest.mark.native
def test_a_precompiled_module_of_the_installed_source_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pre-built module built from the installed source is used as is,
    without a JIT build."""
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    current = types.SimpleNamespace(
        source_digest=_native._LOADER.source_digest(),
        __file__="/current/_native_pairs_ext.so",
    )
    loader = _NativeLoader(
        _Probe(
            has_precompiled=lambda: True,
            import_precompiled=lambda: current,
            jit_load=_must_not_load,
        )
    )
    module, info = loader.load()

    assert module is current
    assert info == _native.BuildInfo(
        "precompiled", "/current/_native_pairs_ext.so"
    )


@pytest.mark.native
def test_the_loaded_module_reports_its_source_digest() -> None:
    """A pre-built module carries the digest of the installed source (it
    would not have been used otherwise); a JIT build, which `setup.py`
    does not configure, carries an empty one."""
    module, info = _native.load()
    assert module is not None

    if info.origin == "precompiled":
        assert module.source_digest == _native._LOADER.source_digest()
    else:
        assert module.source_digest == ""


@pytest.mark.native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tile", [4, 32, 40, 96])
def test_matches_python_path(dtype: torch.dtype, tile: int) -> None:
    """The native path must return exactly the same `idx_i`/`idx_j`, in
    the same order, as the pure-Python path -- for both floating dtypes
    and both a tile width smaller and larger than a typical system, so
    the same-tile strict-upper-triangle case is exercised either way.
    Rows of tiles wider than 32 atoms span several words of the native
    path's hit masks.

    Compared against the ``"broadcast"`` kernel specifically, not the
    CPU-automatic ``"baddbmm"`` one: ``_baddbmm_distance_squared``'s
    ``|a|^2 + |b|^2 - 2 a.b`` reformulation rounds differently from the
    direct subtraction. Native matches ``"broadcast"`` -- the
    direct-subtraction, dtype- and device-agnostic reference formula --
    exactly; it is not expected to match ``"baddbmm"`` bit-for-bit for a
    pair within rounding of the threshold."""
    torch.manual_seed(0)
    positions = torch.randn(600, 3, dtype=dtype, device="cpu") * 15.0
    cutoff = 4.0

    tiles = Tiles(positions, tile=tile)
    tile_a, tile_b = tile_pairs(tiles, cutoff)

    (native_pairs,) = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (cutoff,), distance_kernel="native"
    )
    (python_pairs,) = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        (cutoff,),
        distance_kernel="broadcast",
    )

    assert (
        native_pairs.idx_i.shape[0] > 0
    ), "test needs a system with real pairs"
    assert torch.equal(native_pairs.idx_i, python_pairs.idx_i)
    assert torch.equal(native_pairs.idx_j, python_pairs.idx_j)


@pytest.mark.native
@pytest.mark.parametrize("tile", [1, 2])
def test_pair_right_at_a_float32_threshold_matches_python_path(
    tile: int,
) -> None:
    """A float32 pair whose squared distance equals the squared threshold
    rounded to float32 -- which is larger than the exact square -- is kept
    by both paths, since both compare in float32. With one atom per tile
    (``tile=1``) it also passes the native path's bounding-box skip, which
    must compare in the same precision as the exact test."""
    cutoff = 1.1
    distance = torch.tensor(cutoff, dtype=torch.float32, device="cpu")
    positions = torch.zeros(2, 3, dtype=torch.float32, device="cpu")
    positions[1, 0] = distance

    distance_squared = float(distance * distance)
    threshold_squared = float(
        torch.tensor(cutoff * cutoff, dtype=torch.float32, device="cpu")
    )
    assert distance_squared == threshold_squared
    assert distance_squared > cutoff * cutoff, "not a boundary case"

    tiles = Tiles(positions, tile=tile)
    tile_a, tile_b = tile_pairs(tiles, cutoff)

    (native_pairs,) = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (cutoff,), distance_kernel="native"
    )
    (python_pairs,) = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        (cutoff,),
        distance_kernel="broadcast",
    )

    assert python_pairs.idx_i.shape[0] == 1
    assert torch.equal(native_pairs.idx_i, python_pairs.idx_i)
    assert torch.equal(native_pairs.idx_j, python_pairs.idx_j)


@pytest.mark.native
def test_matches_python_path_multiple_thresholds() -> None:
    """Two thresholds sharing one candidate scan (as D3's CN and two-body
    cutoffs do via `build_neighborlists`) must each independently match
    the Python ``"broadcast"`` path, not just the largest one."""
    torch.manual_seed(1)
    positions = torch.randn(400, 3, device="cpu") * 12.0
    thresholds = (2.5, 5.0)

    tiles = Tiles(positions, tile=16)
    tile_a, tile_b = tile_pairs(tiles, max(thresholds))

    native_results = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, thresholds, distance_kernel="native"
    )
    python_results = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        thresholds,
        distance_kernel="broadcast",
    )

    for native, python in zip(native_results, python_results):
        assert torch.equal(native.idx_i, python.idx_i)
        assert torch.equal(native.idx_j, python.idx_j)


@pytest.mark.native
def test_undersized_capacity_truncation_matches() -> None:
    """When `capacity` is too small, truncation keeps the first `capacity`
    pairs, which makes pair *order* observable -- build a `NeighborList` both
    ways (`distance_kernel="native"` and `"broadcast"`) with a deliberately
    undersized `capacity` and check the truncated, padded tensors agree
    exactly, not just the full untruncated ones."""
    torch.manual_seed(2)
    positions = torch.randn(300, 3, device="cpu") * 12.0
    cutoff = 4.0
    structure = hydrogens(positions)

    full = build_neighborlist(structure, cutoff=cutoff, tile=16)
    npair = int(full.mask.sum().item())
    assert npair > 16, "test needs a system with more than 16 real pairs"

    small_capacity = npair // 2
    native_nbl = build_neighborlist(
        structure,
        cutoff=cutoff,
        tile=16,
        capacity=small_capacity,
        distance_kernel="native",
    )
    python_nbl = build_neighborlist(
        structure,
        cutoff=cutoff,
        tile=16,
        capacity=small_capacity,
        distance_kernel="broadcast",
    )
    assert native_nbl.overflow
    assert python_nbl.overflow

    assert torch.equal(native_nbl.idx_i, python_nbl.idx_i)
    assert torch.equal(native_nbl.idx_j, python_nbl.idx_j)


@pytest.mark.native
@pytest.mark.parametrize(
    "capacity, minimum",
    [
        (None, ()),  # rounded up
        (None, (8193, 1)),  # rounded up, to at least a floor (of the first)
        (10_000, ()),  # fixed and large
        (100, ()),  # fixed and too small
    ],
)
def test_padded_output_matches_python_path(
    capacity: int | None, minimum: tuple[int, ...]
) -> None:
    """With `padding`, the native path writes its pairs straight into the
    padded buffer. It must give exactly what the Python path gives: the
    same capacity, the pairs first (truncated if the capacity is too
    small), the padding value after them, and the number of pairs found.
    """
    torch.manual_seed(3)
    positions = torch.randn(300, 3, dtype=torch.float64, device="cpu") * 12.0
    thresholds = (3.0, 4.0)
    padding = Padding(capacity=capacity, value=300, min_capacity=minimum)

    tiles = Tiles(positions, tile=16)
    tile_a, tile_b = tile_pairs(tiles, max(thresholds))

    native_results = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        thresholds,
        distance_kernel="native",
        padding=padding,
    )
    python_results = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        thresholds,
        distance_kernel="broadcast",
        padding=padding,
    )
    unpadded_results = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, thresholds, distance_kernel="native"
    )

    for k, (native, python, unpadded) in enumerate(
        zip(native_results, python_results, unpadded_results)
    ):
        assert torch.equal(native.idx_i, python.idx_i)
        assert torch.equal(native.idx_j, python.idx_j)
        assert native.n_found == python.n_found == unpadded.idx_i.shape[0]

        n_kept = min(native.n_found, native.idx_i.shape[0])
        assert torch.equal(native.idx_i[:n_kept], unpadded.idx_i[:n_kept])
        assert bool((native.idx_i[n_kept:] == 300).all())
        if capacity is None:
            rounded = bucket_capacity(native.n_found)
            floor = minimum[k] if minimum else 0
            assert native.idx_i.shape[0] == max(rounded, floor)
        else:
            assert native.idx_i.shape[0] == capacity


@pytest.mark.native
def test_padded_output_without_candidates() -> None:
    """No candidate tile pairs at all still give a padded, empty list."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], device="cpu")
    tiles = Tiles(positions, tile=1)
    tile_a, tile_b = tile_pairs(tiles, 2.0)
    tile_a, tile_b = tile_a[:0], tile_b[:0]

    (pairs,) = filter_tile_pairs(
        tiles,
        tile_a,
        tile_b,
        positions,
        (2.0,),
        distance_kernel="native",
        padding=Padding(capacity=None, value=2),
    )

    assert pairs.n_found == 0
    assert pairs.idx_i.shape[0] == pairs.idx_j.shape[0] == 0


@pytest.mark.native
def test_periodic_min_capacity_matches_python_path() -> None:
    """Fused native periodic search and the Python fallback apply the same
    `min_capacity` floor and produce identical pairs and zero-padded shifts."""
    generator = torch.Generator().manual_seed(4)
    dd: DD = {"device": torch.device("cpu"), "dtype": torch.float64}
    positions = torch.rand(60, 3, generator=generator, **dd)
    lattice = torch.eye(3, **dd) * 10.0
    structure = hydrogens(positions * 10.0, lattice=lattice)
    cutoffs = (3.0, 4.5)
    plain = build_neighborlists(structure, cutoffs, distance_kernel="broadcast")
    floor = (plain[0].idx_i.shape[-1] + 5000, 1)

    native_lists = build_neighborlists(
        structure, cutoffs, min_capacity=floor, distance_kernel="native"
    )
    python_lists = build_neighborlists(
        structure, cutoffs, min_capacity=floor, distance_kernel="broadcast"
    )
    for nat_nbl, py_nbl in zip(native_lists, python_lists):
        assert torch.equal(nat_nbl.idx_i, py_nbl.idx_i)
        assert torch.equal(nat_nbl.idx_j, py_nbl.idx_j)
        assert torch.equal(nat_nbl.shift, py_nbl.shift)
        assert nat_nbl.overflow == py_nbl.overflow
    assert native_lists[0].idx_i.shape[-1] == floor[0]
    assert native_lists[1].idx_i.shape[-1] == plain[1].idx_i.shape[-1]


@pytest.mark.native
def test_native_matches_dense_reference() -> None:
    """Cross-check against an independent, dense all-pairs computation --
    not just against the Python chunked path -- so a bug shared by both
    the native and Python tile-based implementations would still be
    caught.

    Compares *unordered* pairs: a tile pair only guarantees
    ``tile_a <= tile_b``, not ``atom_i < atom_j`` -- two different tiles'
    atom indices need not be sorted relative to each other, so either
    orientation of a real pair is valid and the Python path itself
    returns a mix of both (confirmed empirically before writing this
    test, rather than assumed)."""
    torch.manual_seed(3)
    positions = torch.randn(120, 3) * 8.0
    cutoff = 3.5

    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, cutoff)
    (found,) = filter_tile_pairs(tiles, tile_a, tile_b, positions, (cutoff,))
    native_pairs = {
        frozenset((i, j))
        for i, j in zip(found.idx_i.tolist(), found.idx_j.tolist())
    }

    nat = positions.shape[0]
    dense_pairs = set()
    for i in range(nat):
        for j in range(i + 1, nat):
            if torch.norm(positions[i] - positions[j]) <= cutoff:
                dense_pairs.add(frozenset((i, j)))

    assert native_pairs == dense_pairs


@pytest.mark.cuda
def test_native_kernel_not_applicable_off_cpu() -> None:
    """`distance_kernel="native"` is CPU-only; requesting it on another device
    must raise rather than silently falling back to the Python path."""
    device = torch.device("cuda")
    positions = torch.randn(20, 3, device=device)
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, 3.0)

    with pytest.raises(ValueError, match="not applicable"):
        filter_tile_pairs(
            tiles, tile_a, tile_b, positions, (3.0,), distance_kernel="native"
        )


@pytest.mark.native
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_uses_the_python_path(dtype: torch.dtype) -> None:
    """The native kernel is compiled for float32 and float64 only. On CPU,
    the automatic choice must use the pure-Python path for other dtypes
    instead of failing inside the native dispatch."""
    torch.manual_seed(0)
    positions = (torch.randn(60, 3, device="cpu") * 5.0).to(dtype)
    cutoff = 4.0

    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, cutoff)

    (automatic,) = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (cutoff,)
    )
    (python,) = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (cutoff,), distance_kernel="baddbmm"
    )

    assert automatic.idx_i.shape[0] > 0, "test needs a system with real pairs"
    assert torch.equal(automatic.idx_i, python.idx_i)
    assert torch.equal(automatic.idx_j, python.idx_j)


def test_native_kernel_not_applicable_for_half_precision() -> None:
    """`distance_kernel="native"` with positions of a dtype the kernel is not
    compiled for must raise and name the dtype, not fail inside the
    native dispatch."""
    positions = torch.randn(20, 3, dtype=torch.float16)
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, 3.0)

    with pytest.raises(ValueError, match="float32 or float64"):
        filter_tile_pairs(
            tiles, tile_a, tile_b, positions, (3.0,), distance_kernel="native"
        )


def test_source_digest_is_none_without_the_source() -> None:
    loader = _NativeLoader(_Probe(read_source=lambda: None))
    assert loader.source_digest() is None


def test_with_version_of_no_program_is_none() -> None:
    assert _NativeLoader().with_version(None) is None


def test_with_version_of_a_program_that_does_not_run_is_its_name() -> None:
    def fail_to_run(*args: Any, **kwargs: Any) -> Any:
        raise OSError("exec format error")

    loader = _NativeLoader(_Probe(run=fail_to_run))
    assert loader.with_version("/usr/bin/c++") == "/usr/bin/c++"


def test_with_version_of_a_program_without_output_is_its_name() -> None:
    def run_silently(*args: Any, **kwargs: Any) -> Any:
        return types.SimpleNamespace(stdout="")

    loader = _NativeLoader(_Probe(run=run_silently))
    assert loader.with_version("/usr/bin/c++") == "/usr/bin/c++"


def _install_failing_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a loader whose JIT build fails, as without a C++ toolchain."""

    def fail(**kwargs: Any) -> Any:
        raise RuntimeError("c++: error: no such compiler")

    monkeypatch.setattr(
        _native,
        "_LOADER",
        _NativeLoader(
            _Probe(
                has_precompiled=lambda: False,
                jit_load=fail,
                stale_lock=lambda _name: None,
            )
        ),
    )


def test_disabled_native_extension_is_reported_and_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")

    module, info = _native.load()
    assert module is None
    assert info.origin == "disabled"
    assert _native.build_info().origin == "disabled"
    assert not _native.is_available()


def test_native_kernel_without_the_extension_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requested explicitly, a missing extension is an error, where the
    automatic choice falls back to the Python path."""
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    positions = torch.randn(20, 3, device="cpu")
    tiles = Tiles(positions, tile=8)
    tile_a, tile_b = tile_pairs(tiles, 3.0)

    with pytest.raises(ValueError, match="selected, but it is disabled"):
        filter_tile_pairs(
            tiles, tile_a, tile_b, positions, (3.0,), distance_kernel="native"
        )

    (automatic,) = filter_tile_pairs(tiles, tile_a, tile_b, positions, (3.0,))
    (python,) = filter_tile_pairs(
        tiles, tile_a, tile_b, positions, (3.0,), distance_kernel="baddbmm"
    )
    assert torch.equal(automatic.idx_i, python.idx_i)
    assert torch.equal(automatic.idx_j, python.idx_j)


def test_a_failed_build_is_reported_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build was asked for, so its failure warns; the build info
    carries the reason, and the pure-Python path is used."""
    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    monkeypatch.delenv("TAD_MCTC_NATIVE_CFLAGS", raising=False)
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    _install_failing_loader(monkeypatch)

    with pytest.warns(UserWarning, match="did not build, so the pure-Python"):
        info = _native.build_info()

    assert info.origin == "unavailable"
    assert info.error == "c++: error: no such compiler"
    assert not _native.is_available()


def _structure_and_cutoff() -> tuple[Any, float]:
    positions = torch.rand(60, 3, dtype=torch.float64, device="cpu") * 8.0
    return hydrogens(positions), 3.0


def test_selecting_the_native_kernel_opts_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`distance_kernel="native"` uses the extension without
    `TAD_MCTC_NATIVE`, compiling it if need be, with the pairs of the
    pure-Python path."""
    monkeypatch.delenv("TAD_MCTC_NATIVE", raising=False)
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    if _native.build_info(selected=True).origin not in ("jit", "precompiled"):
        pytest.skip("Native CPU neighbour-list extension did not compile.")

    structure, cutoff = _structure_and_cutoff()
    native = build_neighborlist(structure, cutoff, distance_kernel="native")
    python = build_neighborlist(structure, cutoff, distance_kernel="broadcast")
    assert torch.equal(native.idx_i, python.idx_i)
    assert torch.equal(native.idx_j, python.idx_j)


def test_selecting_the_native_kernel_when_disabled_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`TAD_MCTC_DISABLE_NATIVE` wins over a selection, which then fails
    instead of using the pure-Python path."""
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    structure, cutoff = _structure_and_cutoff()
    with pytest.raises(ValueError, match="selected, but it is disabled"):
        build_neighborlist(structure, cutoff, distance_kernel="native")


def test_selecting_a_native_kernel_that_does_not_build_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A selected extension that does not build is an error naming the
    reason, not a silent fallback."""
    monkeypatch.delenv("TAD_MCTC_NATIVE", raising=False)
    monkeypatch.delenv("TAD_MCTC_NATIVE_CFLAGS", raising=False)
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    _install_failing_loader(monkeypatch)
    structure, cutoff = _structure_and_cutoff()

    with pytest.warns(UserWarning, match="did not build"):
        with pytest.raises(ValueError, match="no such compiler"):
            build_neighborlist(structure, cutoff, distance_kernel="native")


def test_a_failed_build_with_added_flags_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With flags the user added, a failure is likely theirs to fix."""
    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    monkeypatch.setenv("TAD_MCTC_NATIVE_CFLAGS", "-mno-such-flag")
    _install_failing_loader(monkeypatch)

    with pytest.warns(UserWarning, match="TAD_MCTC_NATIVE_CFLAGS"):
        info = _native.build_info()

    assert info.origin == "unavailable"


def _skewed_periodic_cell(dtype: torch.dtype) -> Any:
    """40-atom skewed 3D periodic cell on CPU for native/Python parity tests."""
    cpu = torch.device("cpu")
    dd: DD = {"device": cpu, "dtype": dtype}
    gen = torch.Generator(device="cpu").manual_seed(9)
    lat = torch.tensor(
        [[9.0, 0.0, 0.0], [1.5, 8.5, 0.0], [0.5, -1.0, 9.5]], **dd
    )
    per = torch.tensor([True, True, True], device=cpu)
    pos = torch.rand((40, 3), generator=gen, **dd) @ lat
    return hydrogens(pos, lattice=lat, periodic=per)


@pytest.mark.native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_neighborlist_native_matches_python_bit_for_bit(
    dtype: torch.dtype,
) -> None:
    """
    Periodic `build_neighborlist` with `distance_kernel="native"` matches
    `distance_kernel="broadcast"` bit-for-bit across wrapped, unwrapped,
    int64-shift, truncated-capacity, empty, and batched cells.
    """
    dd: DD = {"device": torch.device("cpu"), "dtype": dtype}
    wrapped_cell = _skewed_periodic_cell(dtype)
    lat = wrapped_cell.lattice
    per = wrapped_cell.periodic
    assert lat is not None and per is not None

    # Unwrapped cell with moderate offsets (int16 shifts).
    unwrapped_pos = wrapped_cell.positions.clone()
    unwrapped_pos[::2] += 12.0 * lat[0] - 7.0 * lat[1]
    unwrapped_cell = wrapped_cell.replace(positions=unwrapped_pos)

    # Batched mixed periodicity with atom padding (6, 4, and 2 atoms).
    cpu = torch.device("cpu")
    cubic = load_structure("other", "periodic_cubic", dd)
    slab = cubic.replace(
        numbers=cubic.numbers[:4],
        positions=cubic.positions[:4],
        periodic=torch.tensor([True, True, False], device=cpu),
    )
    wire = cubic.replace(
        numbers=cubic.numbers[:2],
        positions=cubic.positions[:2],
        periodic=torch.tensor([True, False, False], device=cpu),
    )
    mixed_batch = pack_structures([cubic, slab, wire])
    assert bool((mixed_batch.numbers == 0).any())

    cases = [
        (wrapped_cell, 5.5, None),
        (wrapped_cell, 5.5, 32),  # truncated capacity + phantom padding
        (unwrapped_cell, 5.5, None),
        (mixed_batch, 6.0, None),
        (
            hydrogens(
                torch.tensor([[0.0, 0.0, 0.0], [4.0, 4.0, 4.0]], **dd),
                lattice=lat,
                periodic=per,
            ),
            0.05,  # empty 0-pair periodic list
            None,
        ),
    ]
    if dtype == torch.float64:
        # Huge unwrapped offset forces int64 shifts (> 16383 cells away).
        far_pos = wrapped_cell.positions.clone()
        far_pos[0] += 20_000.0 * lat[0]
        cases.append((wrapped_cell.replace(positions=far_pos), 5.5, None))

    for structure, cutoff, capacity in cases:
        nbl_nat = build_neighborlist(
            structure, cutoff, capacity=capacity, distance_kernel="native"
        )
        nbl_py = build_neighborlist(
            structure, cutoff, capacity=capacity, distance_kernel="broadcast"
        )
        assert nbl_nat.overflow == nbl_py.overflow
        assert torch.equal(nbl_nat.idx_i, nbl_py.idx_i)
        assert torch.equal(nbl_nat.idx_j, nbl_py.idx_j)
        assert torch.equal(nbl_nat.shift, nbl_py.shift)
        assert torch.equal(nbl_nat.mask, nbl_py.mask)


@pytest.mark.native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_neighborlists_multi_threshold_native_matches_python(
    dtype: torch.dtype,
) -> None:
    """Multi-threshold periodic `build_neighborlists` matches Python exactly."""
    wrapped_cell = _skewed_periodic_cell(dtype)
    multi_nat = build_neighborlists(
        wrapped_cell, (3.5, 5.5), distance_kernel="native"
    )
    multi_py = build_neighborlists(
        wrapped_cell, (3.5, 5.5), distance_kernel="broadcast"
    )
    for nbl_nat, nbl_py in zip(multi_nat, multi_py):
        assert torch.equal(nbl_nat.idx_i, nbl_py.idx_i)
        assert torch.equal(nbl_nat.idx_j, nbl_py.idx_j)
        assert torch.equal(nbl_nat.shift, nbl_py.shift)
        assert torch.equal(nbl_nat.mask, nbl_py.mask)


def test_default_probe_without_module_or_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default probe finds and imports the pre-built module by its name
    and reports a source file that is not installed as ``None``."""
    monkeypatch.setattr(_native, "_PRECOMPILED", "json")
    assert _native._default_has_precompiled()
    assert _native._default_import_precompiled().__name__ == "json"

    monkeypatch.setattr(_native, "_PRECOMPILED", "no_such_extension")
    assert not _native._default_has_precompiled()
    with pytest.raises(ImportError):
        _native._default_import_precompiled()

    monkeypatch.setattr(_native, "_SOURCE", "/no/such/native_pairs.cpp")
    assert _native._default_read_source() is None


def test_no_compiler_to_suggest() -> None:
    """Without a versioned GCC on the path, none is suggested."""
    loader = _NativeLoader(_Probe(which=lambda _name: None))
    assert loader._compiler_suggestion("-std=c++20") == ""


def test_atm_and_triangle_kernels_step_aside(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native ATM sum needs CPU tensors, and the native decoding of
    triangles falls back where the extension is not loaded."""
    meta = torch.empty(2, dtype=torch.float64, device="meta")
    assert _native_atm.atm_backend((), (meta,)) is None

    monkeypatch.setattr(
        _native, "load", lambda **_: (None, _native.BuildInfo("off"))
    )
    index = torch.zeros(1, dtype=torch.long)
    assert (
        _triangles_native(
            index, index, index, None, index, index, n_point=1, start=0, size=1
        )
        is None
    )

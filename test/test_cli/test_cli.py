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
Test the command line tool (:mod:`tad_mctc.cli`): structured execution
(:class:`RunConfig`, :func:`run` -> :class:`RunReport`), stream rendering
(:func:`render_report`), and CLI argument handling (:func:`main`).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch

from tad_mctc.cli import (
    CN_MODELS,
    RunConfig,
    RunReport,
    Timings,
    main,
    parse_config,
    print_timings,
    render_report,
    run,
)
from tad_mctc.exceptions import StructureWarning
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord import PRESETS
from tad_mctc.neighbor import NativeBuildInfo
from tad_mctc.neighbor._backends import native as _native
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD

from ..conftest import DEVICE
from ..utils import COMPILE_BACKEND, load_structure

_WATER = """3
water
O  0.000  0.000  0.000
H  0.757  0.586  0.000
H -0.757  0.586  0.000
"""

_WATER_AND_HYDROGEN = """3
water
O  0.000  0.000  0.000
H  0.757  0.586  0.000
H -0.757  0.586  0.000
2
hydrogen
H  0.000  0.000  0.000
H  0.000  0.000  0.740
"""


def _stage_names(report: RunReport) -> list[str]:
    return [label for label, _ in report.timings]


@pytest.mark.native
def test_sparse_run_times_and_reports_the_native_extension(
    tmp_path: Path,
) -> None:
    """Loading the extension, which may compile it, is its own timed step,
    and the report records how the extension was obtained."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    report = run(
        RunConfig(structure=str(structure), timing=True, nlist_only=True)
    )
    assert "native extension" in _stage_names(report)
    assert report.native_build is not None
    assert report.native_build.library is not None
    assert report.neighborlist is not None
    assert report.cn is None

    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()
    assert "Native extension" in out
    assert "library" in out
    assert "Timing" in out


def test_dense_run_does_not_load_the_native_extension(tmp_path: Path) -> None:
    """The dense path builds no neighbour list, so it neither loads the
    extension nor reports it."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    report = run(
        RunConfig(structure=str(structure), timing=True, neighbor="dense")
    )
    assert report.native_build is None
    assert "native extension" not in _stage_names(report)

    buf = io.StringIO()
    render_report(report, stream=buf)
    assert "Native extension" not in buf.getvalue()


def test_coldfusion_check_of_a_small_molecule_does_not_load_the_native_extension(
    tmp_path: Path,
) -> None:
    """A tiny molecule is checked with ``distance_kernel="broadcast"``, so a
    dense run with the check still leaves the native extension alone. The
    check is its own timed step."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    report = run(
        RunConfig(
            structure=str(structure),
            timing=True,
            neighbor="dense",
            coldfusion_check=True,
        )
    )
    stages = _stage_names(report)
    assert "cold-fusion check" in stages
    assert "native extension" not in stages
    assert report.native_build is None


def _assert_cli_list_matches_library(structure: Structure) -> None:
    """The timed sparse CLI build matches ``build_neighborlist`` exactly and
    records every build stage."""
    model = CN_MODELS["d3"]
    report = run(
        RunConfig(structure=structure, cn="d3", nlist_only=True, timing=True)
    )
    got = report.neighborlist
    assert got is not None
    want = build_neighborlist(structure, model.cutoff)

    assert torch.equal(got.idx_i, want.idx_i)
    assert torch.equal(got.idx_j, want.idx_j)
    assert torch.equal(got.shift, want.shift)
    assert torch.equal(got.mask, want.mask)

    stages = _stage_names(report)
    assert "nlist: tiles" in stages
    assert "nlist: pair filter" in stages


def test_timed_build_matches_the_library_for_a_molecule() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    _assert_cli_list_matches_library(load_structure("mb16_43", "01", dd))


def test_timed_build_matches_the_library_for_a_cell() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    _assert_cli_list_matches_library(
        load_structure("other", "periodic_triclinic", dd)
    )


def test_multi_frame_file_reports_real_atoms_of_all_frames(
    tmp_path: Path,
) -> None:
    """A multi-frame file is read as a padded batch. The summary counts
    and names only real atoms, and the statistics leave out the zero CN
    of the hydrogen frame's padding atom."""
    structure = tmp_path / "frames.xyz"
    structure.write_text(_WATER_AND_HYDROGEN)

    report = run(RunConfig(structure=str(structure), neighbor="dense"))
    assert report.cn is not None
    real_cn = report.cn[report.structure.numbers > 0]
    assert float(real_cn.min()) > 0.5

    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()
    assert "frames    2" in out
    assert "atoms     5" in out
    assert "elements  H4O" in out
    assert "(frame 1, atom 1 O)" in out


def test_multi_frame_file_with_the_neighbour_list_only(tmp_path: Path) -> None:
    """``nlist_only`` renders the same batch summary and the neighbour list."""
    structure = tmp_path / "frames.xyz"
    structure.write_text(_WATER_AND_HYDROGEN)

    buf = io.StringIO()
    assert main(["--nlist-only", str(structure)], stream=buf) == 0
    out = buf.getvalue()

    assert "frames    2" in out
    assert "atoms     5" in out
    assert "Neighbour list" in out


def test_omp_setting_is_reported_and_restored_after_the_run(
    tmp_path: Path,
) -> None:
    """``--omp`` applies to the run, is snapshotted in the rendered report,
    and leaves the caller's thread count unchanged afterward."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)
    before = torch.get_num_threads()
    during = before + 1

    buf = io.StringIO()
    assert main(["--omp", str(during), str(structure)], stream=buf) == 0
    assert torch.get_num_threads() == before
    assert f"threads   {during}" in buf.getvalue()


def test_single_atom_has_a_finite_std(tmp_path: Path) -> None:
    """The CN statistics of a one-atom structure report a zero spread,
    not the ``nan`` of a sample std over one value."""
    structure = tmp_path / "he.xyz"
    structure.write_text("1\nhelium\nHe  0.000  0.000  0.000\n")

    with pytest.warns(StructureWarning, match="padding value"):
        report = run(RunConfig(structure=str(structure), neighbor="dense"))
    assert report.cn is not None
    assert float(report.cn.std(correction=0)) == 0.0

    buf = io.StringIO()
    render_report(report, stream=buf)
    assert "std       0.000000" in buf.getvalue()


@pytest.mark.parametrize("n_threads", ["0", "-1"])
def test_non_positive_omp_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], n_threads: str
) -> None:
    """A thread count below one is rejected by the parser before torch sees it."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    with pytest.raises(SystemExit) as exc:
        main(["--omp", n_threads, str(structure)])

    assert exc.value.code == 2
    assert "--omp: must be at least 1" in capsys.readouterr().err


def test_non_integer_omp_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    with pytest.raises(SystemExit) as exc:
        main(["--omp", "many", str(structure)])

    assert exc.value.code == 2
    assert "invalid int value: 'many'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content, message",
    [
        (None, "does not exist"),
        (b"", "No valid data"),
        (b"\xff\xfe", "can't decode"),
        (b"2\n\nH 0 0 0\n", "declared number of atoms"),
        (b"2\n\nH 0 0 0\nH 0 0 0.01\n", "Too close"),
        (b"2\n\nH 0 0 0\nH 0 0 nan\n", "finite positions"),
    ],
    ids=["missing", "empty", "binary", "malformed", "fused-atoms", "nan"],
)
def test_unreadable_structure_is_an_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: bytes | None,
    message: str,
) -> None:
    """A structure that cannot be read, or that is impossible, gives a message
    and not a traceback."""
    structure = tmp_path / "mol.xyz"
    if content is not None:
        structure.write_bytes(content)

    assert main([str(structure), "--coldfusion-check"]) == 1
    assert message in capsys.readouterr().err


def test_unknown_file_type_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The file type is checked together with the other arguments."""
    with pytest.raises(SystemExit) as exc:
        main(["mol.unknown"])

    assert exc.value.code == 2
    assert "Unknown filetype 'unknown'" in capsys.readouterr().err


def test_nlist_only_cannot_be_combined_with_a_dense_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    with pytest.raises(SystemExit) as exc:
        main(["--nlist-only", "--neighbor", "dense", str(structure)])

    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_cuda_without_a_cuda_device_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit, match="no CUDA device"):
        main(["--cuda", str(structure)])


def test_cuda_run_moves_the_structure_to_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The move is its own timed step."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)
    moved_to: list[torch.device] = []

    def record_move(self: Structure, device: torch.device) -> Structure:
        moved_to.append(device)
        return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Structure, "to", record_move)

    report = run(
        RunConfig(
            structure=str(structure), timing=True, cuda=True, neighbor="dense"
        )
    )
    assert moved_to == [torch.device("cuda")]
    assert "move to device" in _stage_names(report)


@pytest.mark.parametrize("nlist_only", [False, True])
def test_sparse_run_without_the_native_extension_reports_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nlist_only: bool,
) -> None:
    """With the extension disabled, the sparse run uses pure Python and reports it."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    _native.reset_cache()

    argv = ["--nlist-only"] if nlist_only else []
    buf = io.StringIO()
    try:
        assert main([*argv, str(structure)], stream=buf) == 0
    finally:
        _native.reset_cache()
    out = buf.getvalue()

    assert "disabled by TAD_MCTC_DISABLE_NATIVE" in out
    assert ("Neighbour list" in out) == nlist_only
    assert ("Results" in out) != nlist_only


def test_dense_run_of_a_cell_builds_its_periodic_shifts() -> None:
    """A periodic structure is summed over its images through shifts built
    for the model's cutoff, recorded as its own timed step."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    structure = load_structure("other", "periodic_triclinic", dd)

    report = run(
        RunConfig(structure=structure, cn="d3", neighbor="dense", timing=True)
    )
    assert "build periodic shifts" in _stage_names(report)
    assert report.cn is not None
    assert report.cn.shape == structure.numbers.shape
    assert bool(torch.isfinite(report.cn).all())


def test_render_report_omits_unset_charge_and_uhf() -> None:
    structure = Structure(
        numbers=torch.tensor([2]), positions=torch.zeros(1, 3)
    )
    report = RunReport(source="he.xyz", cn_name="cn_d3", structure=structure)

    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()

    assert "charge" not in out
    assert "uhf" not in out
    assert "periodic  no" in out


def test_render_report_lists_charge_and_uhf_of_every_frame() -> None:
    """A value that all frames share is printed only once."""
    structure = Structure(
        numbers=torch.tensor([[2, 0], [1, 1]]),
        positions=torch.zeros(2, 2, 3),
        charge=torch.tensor([0.0, 0.5]),
        uhf=torch.tensor([1, 1]),
    )
    report = RunReport(
        source="frames.xyz", cn_name="cn_d3", structure=structure
    )

    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()

    assert "charge    0 0.5\n" in out
    assert "uhf       1\n" in out


@pytest.mark.parametrize(
    ("info", "expected", "absent"),
    [
        (
            NativeBuildInfo("precompiled", "/lib/ext.so"),
            ["precompiled (TAD_MCTC_BUILD_NATIVE=1 install)", "/lib/ext.so"],
            ["compiler", "flags", "ninja", "error"],
        ),
        (
            NativeBuildInfo("off"),
            ["not requested (set TAD_MCTC_NATIVE=1), pure Python"],
            ["library", "compiler", "ninja"],
        ),
        (
            NativeBuildInfo("disabled"),
            ["disabled by TAD_MCTC_DISABLE_NATIVE, pure Python"],
            ["library", "compiler", "ninja"],
        ),
        (
            NativeBuildInfo("unavailable", error="no compiler"),
            ["failed to load or compile, pure Python", "error     no compiler"],
            ["library", "ninja"],
        ),
        (
            NativeBuildInfo(
                "jit",
                "/lib/ext.so",
                compiled_now=True,
                ninja="/bin/ninja (1.11)",
                cflags=("-O3", "-fno-fast-math"),
                compiler="/bin/c++ (gcc 13)",
            ),
            [
                "compiled on first use (JIT), compiled in this run",
                "compiler  /bin/c++ (gcc 13)",
                "flags     -O3 -fno-fast-math",
                "ninja     /bin/ninja (1.11)",
            ],
            ["error"],
        ),
        (
            NativeBuildInfo("jit", "/lib/ext.so"),
            ["compiled on first use (JIT), cached build", "not found"],
            ["compiler", "flags"],
        ),
    ],
    ids=[
        "precompiled",
        "off",
        "disabled",
        "unavailable",
        "jit-compiled",
        "jit-cached",
    ],
)
def test_native_build_report(
    info: NativeBuildInfo,
    expected: list[str],
    absent: list[str],
) -> None:
    structure = Structure(
        numbers=torch.tensor([2]), positions=torch.zeros(1, 3)
    )
    report = RunReport(
        source="he.xyz",
        cn_name="cn_d3",
        structure=structure,
        native_build=info,
    )
    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()

    for text in expected:
        assert text in out
    for text in absent:
        assert text not in out.replace("Native extension", "")


@pytest.mark.parametrize("cuda_initialized", [True, False])
def test_timings_synchronize_cuda_only_when_initialized(
    monkeypatch: pytest.MonkeyPatch, cuda_initialized: bool
) -> None:
    """Timed stages synchronize queued CUDA kernels only when CUDA is active."""
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))

    structure = Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )
    run(RunConfig(structure=structure, neighbor="dense", timing=True))

    assert bool(calls) is cuda_initialized


def test_cuda_neighbour_list_does_not_report_the_native_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search on a CUDA device does not run through the CPU extension."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Structure, "to", lambda self, device: self)

    report = run(
        RunConfig(structure=str(structure), cuda=True, nlist_only=True)
    )
    assert report.neighborlist is not None
    assert report.native_build is None


@requires_compile
def test_compiled_run_matches_the_eager_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``compile=True`` times compilation separately and matches eager CN."""
    compile_ = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_(fn, **kwargs, backend=COMPILE_BACKEND),
    )
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    eager = run(RunConfig(structure=str(structure), neighbor="dense"))
    compiled = run(
        RunConfig(
            structure=str(structure),
            neighbor="dense",
            compile=True,
            timing=True,
        )
    )

    assert eager.cn is not None and compiled.cn is not None
    torch.testing.assert_close(compiled.cn, eager.cn, rtol=1e-13, atol=1e-13)
    stages = _stage_names(compiled)
    assert "torch.compile (cn_d3 (dense))" in stages
    assert "cn_d3 (dense), compiled" in stages


def test_compile_cannot_be_combined_with_recompute_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    with pytest.raises(SystemExit) as exc:
        main(["--compile", "--mode", "recompute", str(structure)])

    assert exc.value.code == 2
    assert "--compile needs '--mode graph'" in capsys.readouterr().err


def test_cli_eeqbc_choices_and_en_omission() -> None:
    """CLI exposes every non-``_en`` public CN preset from ``ncoord.PRESETS``."""
    expected = {
        name.removeprefix("cn_"): model
        for name, model in PRESETS.items()
        if not name.endswith("_en")
    }
    assert CN_MODELS.keys() == expected.keys()
    for name, model in expected.items():
        assert CN_MODELS[name] is model

    for choice in CN_MODELS:
        config = parse_config(["--cn", choice, "water.xyz"])
        assert config.cn == choice


def test_cli_selects_distinct_eeqbc_parametrizations(tmp_path: Path) -> None:
    """Running the CLI with ``eeqbc2025`` and ``eeqbc_gxtb`` evaluates each
    distinct parametrization cleanly."""
    structure = tmp_path / "water.xyz"
    structure.write_text(_WATER)

    r_2025 = run(
        RunConfig(structure=str(structure), cn="eeqbc2025", neighbor="dense")
    )
    r_gxtb = run(
        RunConfig(structure=str(structure), cn="eeqbc_gxtb", neighbor="dense")
    )
    assert r_2025.cn is not None and r_gxtb.cn is not None
    assert r_2025.cn_name == "cn_eeqbc2025"
    assert r_gxtb.cn_name == "cn_eeqbc_gxtb"
    assert not torch.allclose(r_2025.cn, r_gxtb.cn)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cn": "unknown"},
        {"neighbor": "invalid"},
        {"mode": "invalid"},
        {"dtype": "float16"},
        {"omp": 0},
        {"omp": True},
        {"nlist_only": True, "neighbor": "dense"},
        {"compile": True, "mode": "recompute", "neighbor": "sparse"},
    ],
)
def test_run_config_enforces_invariants(kwargs: dict[str, object]) -> None:
    """Direct ``RunConfig`` construction rejects invalid combinations."""
    with pytest.raises(ValueError):
        RunConfig(structure="water.xyz", **kwargs)  # type: ignore[arg-type]


def test_run_rejects_cuda_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Programmatic ``run(RunConfig(..., cuda=True))`` fails cleanly without CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        run(RunConfig(structure="water.xyz", cuda=True, neighbor="dense"))


@pytest.mark.parametrize(
    ("src_dtype", "cfg_dtype", "expected_dtype"),
    [
        (torch.float32, "float64", torch.float64),
        (torch.float64, "float32", torch.float32),
    ],
)
def test_run_applies_config_dtype_to_in_memory_structure(
    src_dtype: torch.dtype,
    cfg_dtype: str,
    expected_dtype: torch.dtype,
) -> None:
    """``RunConfig.dtype`` casts an in-memory ``Structure`` consistently with path reads."""
    structure = Structure(
        numbers=torch.tensor([1, 1]),
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], dtype=src_dtype
        ),
    )
    report = run(
        RunConfig(
            structure=structure,
            neighbor="dense",
            dtype=cfg_dtype,  # type: ignore[arg-type]
        )
    )
    assert report.structure.positions.dtype == expected_dtype
    assert report.cn is not None
    assert report.cn.dtype == expected_dtype


def test_timings_stage_ends_live_line_on_exception() -> None:
    """An exception inside a live ``Timings.stage`` terminates the partial line."""
    buf = io.StringIO()
    timings = Timings(True, stream=buf)

    with pytest.raises(ValueError, match="boom"):
        with timings.stage("failing step"):
            int("boom")

    assert buf.getvalue().endswith("\n")
    assert timings.entries == ()


def test_render_report_handles_zero_real_atoms() -> None:
    """``render_report`` handles a report with zero real atoms without crashing."""
    structure = Structure(
        numbers=torch.zeros(2, dtype=torch.long),
        positions=torch.zeros(2, 3, dtype=torch.double),
    )
    report = RunReport(
        source="empty.xyz",
        cn_name="cn_d3",
        structure=structure,
        cn=torch.zeros(2, dtype=torch.double),
    )
    buf = io.StringIO()
    render_report(report, stream=buf)
    out = buf.getvalue()
    assert "atoms     0" in out
    assert "(no real atoms)" in out


def test_timings_live_stream_and_report() -> None:
    """A live ``Timings`` prints each step as it finishes and widens for a
    long label; ``report`` prints the table only if a step was recorded."""
    buf = io.StringIO()
    timings = Timings(True, stream=buf, label_width=4)
    timings.report(stream=buf)
    assert buf.getvalue() == ""

    label = "a label wider than the column"
    with timings.stage(label):
        pass
    live = buf.getvalue()
    assert f"  {label} ..." in live
    assert "... done (" in live

    timings.report(stream=buf)
    table = buf.getvalue().removeprefix(live)
    assert "Timing" in table and label in table

    disabled = Timings(False, stream=buf)
    with disabled.stage("not recorded"):
        pass
    assert disabled.entries == ()


def test_print_timings_without_entries() -> None:
    """``print_timings`` prints no empty table."""
    buf = io.StringIO()
    print_timings([], stream=buf)
    assert buf.getvalue() == ""

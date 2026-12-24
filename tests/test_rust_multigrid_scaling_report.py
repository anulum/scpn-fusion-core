# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Rust Multigrid Scaling Report Tests
"""Tests of the report on the convergence and scaling of the Rust multigrid solver."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from validation import benchmark_rust_multigrid_scaling as scaling


def test_the_written_reports_name_no_directory_of_this_machine(tmp_path: Path) -> None:
    """The place of the build and the messages of the compiler lose their directories."""
    report = json.loads(scaling.JSON_REPORT.read_text(encoding="utf-8"))
    report["environment"]["cargo_target_dir"] = "/srv/user/target"
    report["stderr"] = f"warning: unused import --> {scaling.ROOT}/scpn-fusion-rs/src/lib.rs:3"
    scaling.write_reports(report, directory=tmp_path / "new")
    written = json.loads((tmp_path / "new" / scaling.JSON_REPORT.name).read_text(encoding="utf-8"))
    assert written["environment"]["cargo_target_dir"] == "target"
    assert written["stderr"] == "warning: unused import --> scpn-fusion-rs/src/lib.rs:3"
    assert written["rows"] == report["rows"]
    page = (tmp_path / "new" / scaling.MD_REPORT.name).read_text(encoding="utf-8")
    assert page == scaling.MD_REPORT.read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs Cargo")
def test_the_tool_measures_every_grid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The Rust example runs, each grid converges, and the tracked reports stay as they are."""
    before = scaling.JSON_REPORT.read_bytes()
    assert scaling.main(["--report-dir", str(tmp_path)]) == 0
    assert f"passed: <external>/{scaling.MD_REPORT.name}" in capsys.readouterr().out
    written = json.loads((tmp_path / scaling.JSON_REPORT.name).read_text(encoding="utf-8"))
    assert [row["grid"] for row in written["rows"]] == [33, 65, 129]
    assert all(check["passed"] for check in written["checks"])
    assert str(scaling.ROOT) not in (tmp_path / scaling.JSON_REPORT.name).read_text()
    assert scaling.JSON_REPORT.read_bytes() == before

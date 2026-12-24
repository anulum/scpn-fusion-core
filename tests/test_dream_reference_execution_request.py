# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""Tests for DREAM public reference execution request reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import run_dream_reference_artifact as dream_reference
from tools.run_dream_reference_artifact import build_dream_reference_execution_report


def test_dream_reference_execution_report_is_fail_closed_without_backend(tmp_path: Path) -> None:
    report = build_dream_reference_execution_report(write=True, report_dir=tmp_path)

    assert report["schema"] == "dream-reference-execution-request.v1"
    assert report["source_family"] == "DREAM"
    assert report["settings_deck_generated"] is True
    assert report["settings_deck_sha256"]
    assert report["reference_output_ready"] is False
    assert report["accepted_full_fidelity_ready"] is False
    assert report["required_backend"]["dreami_available"] in {True, False}

    if not report["required_backend"]["dreami_available"]:
        assert report["status"] == "blocked_missing_dream_backend"
        assert "PETSc" in report["next_action"]

    written = json.loads((tmp_path / dream_reference.JSON_REPORT.name).read_text(encoding="utf-8"))
    assert written["settings_deck_sha256"] == report["settings_deck_sha256"]


def test_the_program_writes_to_the_named_directory_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run with a report directory leaves the published reports as they are."""
    published = [dream_reference.JSON_REPORT, dream_reference.MD_REPORT]
    before = [path.read_bytes() for path in published]
    arguments = ["--no-execute-backend", "--report-dir", str(tmp_path)]
    assert dream_reference.main(arguments) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == [path.name for path in published]
    assert [path.read_bytes() for path in published] == before
    shown = json.loads(capsys.readouterr().out)
    assert shown["schema"] == "dream-reference-execution-request.v1"


def test_dream_reference_execution_uses_tracked_deck_evidence_without_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_repo = dream_reference.ROOT / "data" / "external" / "missing_dream_cache"
    missing_example = missing_repo / "examples" / "2kinetic"
    monkeypatch.setattr(dream_reference, "DREAM_REPO", missing_repo)
    monkeypatch.setattr(dream_reference, "DREAM_EXAMPLE", missing_example)
    monkeypatch.setattr(
        dream_reference,
        "DREAM_SETTINGS",
        missing_example / "dream_settings.h5",
    )
    monkeypatch.setattr(
        dream_reference,
        "DREAM_OUTPUT",
        missing_example / "output.h5",
    )

    report = build_dream_reference_execution_report(write=False)

    assert report["source_cache_available"] is False
    assert report["settings_deck_generated"] is True
    assert report["settings_generation"]["mode"] == "tracked_report_fallback"
    assert report["reference_output_ready"] is False


def test_the_written_reports_name_no_directory_of_this_machine(tmp_path: Path) -> None:
    """Places of the solver libraries and messages of programs lose their directories."""
    report = build_dream_reference_execution_report(write=False, execute_backend=False)
    report["required_backend"]["petsc_dir"] = "/srv/user/petsc"
    report["next_action"] = f"dreami failed: {dream_reference.ROOT}/data/a.h5: cannot open"
    dream_reference.write_reports(report, directory=tmp_path)
    written = json.loads((tmp_path / dream_reference.JSON_REPORT.name).read_text(encoding="utf-8"))
    assert written["required_backend"]["petsc_dir"] == "petsc"
    assert written["next_action"] == "dreami failed: data/a.h5: cannot open"
    page = (tmp_path / dream_reference.MD_REPORT.name).read_text(encoding="utf-8")
    assert "dreami failed: data/a.h5: cannot open" in page

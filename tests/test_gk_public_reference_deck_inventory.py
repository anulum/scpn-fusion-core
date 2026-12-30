# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""Tests for public nonlinear GK deck inventory reporting."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.inventory_gk_public_reference_decks import (
    ARTIFACT_PATH,
    JSON_REPORT,
    MD_REPORT,
    METADATA_PATH,
    build_gk_public_deck_inventory,
    main,
)

ROOT = Path(__file__).resolve().parents[1]


def test_gk_public_deck_inventory_is_fail_closed() -> None:
    """The inventory of the present sources stays blocked and changes no file."""
    before = (ARTIFACT_PATH.read_bytes(), JSON_REPORT.read_bytes())
    report = build_gk_public_deck_inventory(write=False)
    assert (ARTIFACT_PATH.read_bytes(), JSON_REPORT.read_bytes()) == before

    assert report["schema"] == "gk-public-reference-deck-inventory-report.v1"
    assert report["status"].startswith("blocked_")
    assert report["accepted_full_fidelity_ready"] is False
    assert report["missing_full_fidelity_requirements"]
    assert report["reference_output_ready"] is False
    assert report["public_output_candidate_ready"] is False
    assert {row["solver_family"] for row in report["public_output_candidate_matrix"]} == {
        "GENE",
        "CGYRO",
        "GS2",
    }
    for row in report["public_output_candidate_matrix"]:
        assert row["ready"] is False
        assert row["same_deck_output_ready"] is False
        assert "nonlinear_distribution_function" in row["required_observables"]
        assert "electromagnetic_apar_energy" in row["required_observables"]
        assert row["required_output_schema"] == "gk-nonlinear-external-output.v1"

    if report["deck_count"] == 0:
        assert report["status"] == "blocked_missing_gk_public_source_cache"
        return

    assert report["deck_count"] >= 2
    assert report["output_summary_count"] >= 1
    assert len(report["sha256"]) == 64


def test_the_committed_inventory_holds_public_decks_of_both_codes() -> None:
    """The committed artefact fits its metadata and names nonlinear decks."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["sha256"] == hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest()
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    assert artifact["output_acceptance_contract"]["required_solver_families"] == [
        "GENE",
        "CGYRO",
        "GS2",
    ]
    assert artifact["output_acceptance_contract"]["required_manifest_schema"] == (
        "gk-nonlinear-external-output-manifest.v1"
    )
    solvers = {deck["solver_family"] for deck in artifact["decks"]}
    assert {"GS2", "CGYRO"}.issubset(solvers)
    assert any(deck["nonlinear"] for deck in artifact["decks"] if deck["solver_family"] == "GS2")
    assert any(deck["nonlinear"] for deck in artifact["decks"] if deck["solver_family"] == "CGYRO")
    assert all(output["finite_numeric_payload"] for output in artifact["output_summaries"])


def test_the_command_needs_its_sources_and_writes_nothing_without_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The four committed files stay as they are when no public source is found."""
    present = build_gk_public_deck_inventory(write=False)
    if present["status"] != "blocked_missing_gk_public_source_cache":
        assert present["deck_count"] >= 2
        return
    kept = (ARTIFACT_PATH, METADATA_PATH, JSON_REPORT, MD_REPORT)
    before = [path.read_bytes() for path in kept]
    assert main([]) == 1
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.startswith("no public source below data/external/")
    assert [path.read_bytes() for path in kept] == before


def test_a_checkout_without_sources_keeps_the_committed_inventory(tmp_path: Path) -> None:
    """The command refuses to replace the evidence when it finds no public source."""
    tool = tmp_path / "tools" / "inventory_gk_public_reference_decks.py"
    tool.parent.mkdir()
    shutil.copyfile(ROOT / "tools" / tool.name, tool)
    kept = tmp_path / ARTIFACT_PATH.relative_to(ROOT)
    kept.parent.mkdir(parents=True)
    shutil.copyfile(ARTIFACT_PATH, kept)
    completed = subprocess.run(
        [sys.executable, str(tool)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 1
    assert completed.stderr.splitlines() == [
        "no public source below data/external/full_fidelity_public_sources; "
        "the committed inventory stays"
    ]
    assert kept.read_bytes() == ARTIFACT_PATH.read_bytes()
    assert not (tmp_path / JSON_REPORT.relative_to(ROOT)).exists()

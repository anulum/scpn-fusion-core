# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the pulsed Hall-MHD benchmark
"""The tracked report of the pulsed Hall-MHD carrier follows from the present source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks import bench_hall_mhd_pulsed as bench

STATE_FIELDS = (
    "final_time_s",
    "final_energy_proxy_J_m",
    "source_residual_linf",
    "external_parity_status",
)


def _tracked() -> dict[str, Any]:
    """Return the report of the repository."""
    report: dict[str, Any] = json.loads(bench.REPORT_PATH.read_text(encoding="utf-8"))
    return report


def test_the_tracked_report_belongs_to_the_present_source() -> None:
    """A change of a bound source without new states is found here."""
    report = _tracked()

    assert report["schema"] == bench.SCHEMA
    assert report["source_checksums"] == {
        path.relative_to(bench.REPO_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in bench.SOURCE_PATHS
    }


def test_the_present_source_gives_the_tracked_states() -> None:
    """Every Python row holds the final energy that the solver computes now."""
    tracked = _tracked()

    renewed = bench.renew_states(tracked)

    rows = [row for row in tracked["results"] if row["language"] == "python"]
    again = [row for row in renewed["results"] if row["language"] == "python"]
    assert [row["n_grid"] for row in rows] == [64, 256, 1024]
    for old, new in zip(rows, again, strict=True):
        assert new["final_energy_proxy_J_m"] == pytest.approx(
            old["final_energy_proxy_J_m"], rel=1.0e-9
        )
        assert new["final_time_s"] == pytest.approx(old["final_time_s"], rel=1.0e-12)
        assert new["source_residual_linf"] < 1.0e-9


def test_new_states_keep_the_times_and_name_their_source(tmp_path: Path) -> None:
    """Times measured with an older source stay, and the report says with which one."""
    report = bench.build_report(cases=((16, 4),))
    assert report["timing_source"]["source_checksums"] == report["source_checksums"]
    old = {key: value for key, value in report.items() if key != "timing_source"}
    old["source_checksums"] = {"src/earlier.py": "0" * 64}
    old["environment"] = {"platform": "another host"}
    old["results"] = [
        {**row, "final_energy_proxy_J_m": -1.0} if row["language"] == "python" else row
        for row in report["results"]
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    bench.main(["--states-only", "--report", str(path)])
    once = json.loads(path.read_text(encoding="utf-8"))
    bench.main(["--states-only", "--report", str(path)])
    twice = json.loads(path.read_text(encoding="utf-8"))

    assert once["timing_source"] == {
        "environment": {"platform": "another host"},
        "source_checksums": {"src/earlier.py": "0" * 64},
    }
    assert once["source_checksums"] == report["source_checksums"]
    measured, renewed = report["results"][0], once["results"][0]
    for key in STATE_FIELDS:
        assert renewed[key] == measured[key]
    assert renewed["samples_seconds"] == measured["samples_seconds"]
    assert renewed["mean_seconds"] == measured["mean_seconds"]
    assert once["results"][1:] == report["results"][1:]
    assert twice == once


def test_a_full_run_writes_times_and_states(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the option the program measures again and binds the times to this source."""
    path = tmp_path / "new" / "report.json"

    bench.main(["--report", str(path)])

    written = json.loads(path.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"report": str(path), "rows": len(written["results"])}
    assert written["timing_source"]["environment"] == written["environment"]
    python_rows = [row for row in written["results"] if row["language"] == "python"]
    assert [row["n_grid"] for row in python_rows] == [64, 256, 1024]
    assert all(len(row["samples_seconds"]) == 5 for row in python_rows)

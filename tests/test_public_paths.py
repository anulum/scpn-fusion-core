# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — machine-independence test of the public files
"""No tracked file locates itself, a tool or a sibling on the machine of its author."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# A home directory of a named user, or a removable or shared disk.
MACHINE_PATH = re.compile(rb"/(?:home|Users|media|mnt)/[A-Za-z0-9_][\w.-]*/")
# Paths inside a hosted runner or a container image are the same for everybody.
SHARED_MACHINES = (b"/home/runner/", b"/home/appuser/")
# Measured evidence keeps its bytes while another record binds its digest. Each
# entry names that record; a new measurement writes labels and ends the entry.
BOUND_EVIDENCE = {
    "validation/reports/stress_test_campaign.json": (
        "papers/submissions/002_neuromorphic_vertical_stability_control/evidence/schema_v3_wiring_assessment.json"
    ),
}


def machine_paths(content: bytes) -> list[str]:
    """Return each path that exists on one machine only."""
    found = {match.group().rstrip(b"/") + b"/" for match in MACHINE_PATH.finditer(content)}
    return sorted(path.decode() for path in found if path not in SHARED_MACHINES)


def test_no_tracked_file_names_a_directory_of_one_machine() -> None:
    """Every tracked text or data file can be read on another machine without a dead path."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, check=True, capture_output=True
    ).stdout
    files = [REPO / name for name in listed.decode("utf-8").split("\0") if name]
    assert len(files) > 100
    # A deletion that is not staged yet is still listed.
    found = {
        str(path.relative_to(REPO)): machine_paths(path.read_bytes())
        for path in files
        if path.is_file()
    }
    assert sorted(name for name, paths in found.items() if paths) == sorted(BOUND_EVIDENCE)


@pytest.mark.parametrize(("report", "record"), BOUND_EVIDENCE.items())
def test_an_excepted_report_is_bound_by_its_digest(report: str, record: str) -> None:
    """An entry holds only while the named record contains the digest of the report."""
    digest = hashlib.sha256((REPO / report).read_bytes()).hexdigest()
    assert digest in (REPO / record).read_text(encoding="utf-8")


# The examples are put together here, so that this file itself names no such place.
HOME, DISK = "/home/" + "someone/", "/media/" + "disk/"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f'JULIA = "{HOME}.juliaup/bin/julia"', [HOME]),
        (f"root: {DISK}DATA/code, again {DISK}DATA, home {HOME}", [HOME, DISK]),
        ("/home/runner/work and /home/appuser/.streamlit", []),
        ("https://example.org/home/ and $HOME/.pixi", []),
    ],
)
def test_the_rule_finds_machine_paths_only(text: str, expected: list[str]) -> None:
    """A user's home and a named disk are found; runner, container and variable paths are not."""
    assert machine_paths(text.encode()) == expected

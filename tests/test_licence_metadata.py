# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — licence metadata of the published packages
"""The package metadata name and ship every licence of the files inside."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "scpn-fusion-rs" / "crates" / "fusion-python"
# Directories whose content the wheel of scpn-fusion carries.
PACKAGED = ("src/scpn_fusion/", "validation/", "weights/")


def toml(path: Path) -> dict[str, Any]:
    """Return a TOML document."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def packaged_licences(annotations: list[dict[str, Any]]) -> set[str]:
    """Return the licence of every annotation that covers a packaged file.

    Parameters
    ----------
    annotations
        The ``annotations`` tables of ``REUSE.toml``.

    Returns
    -------
    set[str]
        The SPDX identifiers.
    """
    found = set()
    for entry in annotations:
        paths = [entry["path"]] if isinstance(entry["path"], str) else entry["path"]
        if any(path == "**" or path.startswith(PACKAGED) for path in paths):
            found.add(str(entry["SPDX-License-Identifier"]))
    return found


def shipped(root: Path) -> list[Path]:
    """Return the licence files that the metadata of a package select."""
    patterns = toml(root / "pyproject.toml")["project"]["license-files"]
    matches = [sorted(root.glob(pattern)) for pattern in patterns]
    assert all(matches), "a pattern selects no file"
    return [path for paths in matches for path in paths]


def test_the_package_states_every_licence_of_its_content() -> None:
    """The licence expression equals the set that REUSE.toml records."""
    project = toml(REPO / "pyproject.toml")["project"]
    recorded = packaged_licences(toml(REPO / "REUSE.toml")["annotations"])
    assert set(project["license"].split(" AND ")) == recorded
    assert {"AGPL-3.0-or-later", "MIT"} < recorded


def test_only_annotations_of_packaged_files_count() -> None:
    """Terms of files outside the package stay out of its expression."""
    annotations: list[dict[str, Any]] = [
        {"path": "docs/page.html", "SPDX-License-Identifier": "BSD-3-Clause"},
        {"path": ["docs/a.css", "weights/a.npz"], "SPDX-License-Identifier": "MIT"},
    ]
    assert packaged_licences(annotations) == {"MIT"}


@pytest.mark.parametrize("root", [REPO, NATIVE], ids=["scpn-fusion", "scpn-fusion-rs"])
def test_a_package_ships_the_text_of_every_licence(root: Path) -> None:
    """Each identifier has its text, equal to the one of the repository."""
    texts = {path.name: path.read_bytes() for path in shipped(root)}
    for identifier in toml(root / "pyproject.toml")["project"]["license"].split(" AND "):
        name = f"{identifier}.txt"
        assert texts[name] == (REPO / "LICENSES" / name).read_bytes(), name


def test_the_package_ships_the_notice_of_the_sparc_files() -> None:
    """The MIT terms require the copyright and permission notice in every copy."""
    notice = REPO / "validation" / "reference_data" / "sparc" / "LICENSE"
    assert notice in shipped(REPO)
    assert "Copyright (c) 2022 aqkuang" in notice.read_text(encoding="utf-8")


def test_the_readme_ends_with_the_reservation_that_the_notice_carries() -> None:
    """Both documents carry the same dated reservation for text and data mining."""
    heading = "## Text and data mining reservation\n"
    readme, notice = (
        (REPO / name).read_text(encoding="utf-8") for name in ("README.md", "NOTICE.md")
    )
    assert readme.count(heading) == notice.count(heading) == 1
    section = readme.split(heading)[1]
    assert section == notice.split(heading)[1]
    assert "\n## " not in section
    assert "Article 4(3) of\nDirective (EU) 2019/790" in section
    assert "Reservation made on 2026-10-19." in section

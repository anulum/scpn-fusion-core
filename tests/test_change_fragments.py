# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — names and headers of the change fragments
"""Every change fragment has a name that the release tool can use, and its header.

A fragment with another name would be left out of the changelog without a word.
The documentation job renders the fragments with the locked tool.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = ROOT / "changelog.d"
GUIDE_AND_TEMPLATE = {"README.md", "changes.md.j2"}
SETTINGS = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["towncrier"]


def is_fragment(name: str) -> bool:
    """Return whether a file name is ``<short-name>.<configured type>.md``."""
    types = "|".join(item["directory"] for item in SETTINGS["type"])
    return re.fullmatch(rf"[a-z0-9]+(?:-[a-z0-9]+)*\.(?:{types})\.md", name) is not None


def test_the_directory_holds_its_guide_its_template_and_fragments_only() -> None:
    """Each fragment starts with the ownership header and says something after it."""
    names = {path.name for path in FRAGMENTS.iterdir()}
    assert names >= GUIDE_AND_TEMPLATE
    header = (FRAGMENTS / "README.md").read_text(encoding="utf-8").splitlines()[:7]
    for name in sorted(names - GUIDE_AND_TEMPLATE):
        assert is_fragment(name), name
        text = (FRAGMENTS / name).read_text(encoding="utf-8")
        assert text.splitlines()[:7] == header, name
        assert text.partition("-->")[2].strip(), name


@pytest.mark.parametrize("name", ["site.md", "site.feature.md", "New Site.added.md", "x.fixed.txt"])
def test_another_name_is_no_fragment(name: str) -> None:
    """The check refuses what the release tool would pass over."""
    assert not is_fragment(name)
    assert is_fragment("dead-links.fixed.md")


def test_the_changelog_has_one_place_for_new_releases() -> None:
    """The tool writes a release below its mark, above every earlier heading."""
    text = (ROOT / SETTINGS["filename"]).read_text(encoding="utf-8")
    mark = SETTINGS["start_string"]
    assert text.count(mark) == 1
    assert text.index(mark) < text.index("\n## [")

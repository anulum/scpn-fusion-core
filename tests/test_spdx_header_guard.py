# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core SPDX header guard tests

"""Regression guard for the ownership header of tracked source/config files."""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_HEADER_SUFFIXES = frozenset({".py", ".rs", ".sh", ".toml", ".yaml", ".yml"})
SOURCE_HEADER_FILENAMES = frozenset({"Makefile"})


def ownership(year: int) -> tuple[str, ...]:
    """Return the ownership lines of a file that was last changed in a year."""
    return (
        "SPDX-License-Identifier: AGPL-3.0-or-later",
        "Commercial license available",
        f"© Concepts 1996–{year} Miroslav Šotek. All rights reserved.",
        f"© Code 2020–{year} Miroslav Šotek. All rights reserved.",
        "ORCID: 0009-0009-3560-0851",
        "Contact: www.anulum.li | protoscience@anulum.li",
    )


def has_ownership(text: str, today: date) -> bool:
    """Say whether a text opens with the ownership lines of one year begun by a day.

    A changed file takes the year of its change, an unchanged one keeps its year.
    """
    window = "\n".join(text.splitlines()[:9])
    years = range(2026, today.year + 1)
    return any(all(line in window for line in ownership(year)) for year in years)


def _tracked_source_config_files() -> tuple[Path, ...]:
    """Return tracked source/config files that must carry the ownership header."""
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=600.0,
    )
    paths: list[Path] = []
    for line in result.stdout.splitlines():
        rel_path = Path(line.strip())
        if not rel_path.name:
            continue
        if rel_path.suffix in SOURCE_HEADER_SUFFIXES or rel_path.name in SOURCE_HEADER_FILENAMES:
            paths.append(rel_path)
    return tuple(paths)


def test_tracked_source_config_files_have_ownership_header() -> None:
    """Every tracked source and config file opens with the ownership header."""
    today = datetime.now(UTC).date()
    missing = [
        rel_path.as_posix()
        for rel_path in _tracked_source_config_files()
        if not has_ownership((ROOT / rel_path).read_text(encoding="utf-8", errors="ignore"), today)
    ]
    assert missing == []


def test_a_new_year_is_accepted_from_its_first_day() -> None:
    """A year that has not begun and two different years are refused."""
    old, new = "\n".join(ownership(2026)), "\n".join(ownership(2027))
    assert has_ownership(old, date(2027, 1, 1))
    assert has_ownership(new, date(2027, 1, 1))
    assert not has_ownership(new, date(2026, 12, 31))
    mixed = new.replace("2020–2027", "2020–2026")
    assert not has_ownership(mixed, date(2027, 1, 1))


def test_a_licence_line_holds_the_licence_expression_only() -> None:
    """Licence readers take the whole line, so the commercial offer has its own line."""
    listed = subprocess.run(
        ["git", "grep", "-nI", "-E", "^(#|//|<!--|/\\*|;|--) *SPDX-License-Identifier:"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=600.0,
    ).stdout.splitlines()
    plain = re.compile(r"SPDX-License-Identifier: [A-Za-z0-9.+() -]+?( -->| \*/)?$")
    assert len(listed) > 1000
    assert [line for line in listed if plain.search(line) is None] == []

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — lint hook and configuration contract tests
"""The lint hooks run, and their configurations exempt only generated files.

Pre-commit runs yamllint (strict), markdownlint-cli2 and taplo on every change,
and checks the commit message's conventional form next to the repository's own
trailer guard. The Markdown linter may leave a file alone only when the file
says in its first lines that a tool generates it, or when it lies in a
directory of tool output; taplo leaves only the byte-exact parser fixtures
alone. A configuration that quietly widens either exemption fails here.
"""

from __future__ import annotations

import fnmatch
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIRECTORIES = {
    "validation/reports/**",
    "artifacts/**",
    "docs/_generated/**",
}
"""Directories of tool output: validation reports, build artefacts, the capability snapshot."""
NEVER_TRACKED = {"docs/internal/**", "**/node_modules/**", "**/target/**", ".venv*/**"}
"""Paths the linter skips because they are never part of the repository."""
COMMIT_TYPES = [
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "release",
    "revert",
    "style",
    "test",
]


def hooks() -> dict[str, dict[str, Any]]:
    """Return every pre-commit hook by id.

    Returns
    -------
    dict[str, dict[str, Any]]
        Hook id to hook mapping, across all repositories of the configuration.
    """
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    return {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}


def markdown_ignores() -> list[str]:
    """Return the markdownlint-cli2 ignore globs.

    Returns
    -------
    list[str]
        The ``ignores`` entries of ``.markdownlint-cli2.yaml``.
    """
    config = yaml.safe_load((ROOT / ".markdownlint-cli2.yaml").read_text(encoding="utf-8"))
    ignores = config["ignores"]
    assert isinstance(ignores, list)
    return [str(entry) for entry in ignores]


def test_lint_hooks_are_configured() -> None:
    """yamllint is strict, markdownlint and taplo run, and both message checks run at commit-msg."""
    by_id = hooks()
    assert by_id["yamllint"]["args"] == ["--strict"]
    assert "markdownlint-cli2" in by_id
    assert by_id["taplo-format"]["exclude"] == "^validation/polyglot/"
    conventional = by_id["conventional-pre-commit"]
    assert conventional["stages"] == ["commit-msg"]
    assert conventional["args"] == COMMIT_TYPES
    assert by_id["commit-trailers"]["stages"] == ["commit-msg"]


def test_markdown_exemptions_are_generated_files_only() -> None:
    """Each ignored file names its generator in its first lines; each ignored directory is tool output."""
    for entry in markdown_ignores():
        if entry in GENERATED_DIRECTORIES or entry in NEVER_TRACKED:
            continue
        path = ROOT / entry
        assert "*" not in entry and path.is_file(), entry
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:6])
        assert "enerated" in head, entry


def test_every_tracked_markdown_file_outside_the_exemptions_is_linted() -> None:
    """The exemptions do not reach any hand-written Markdown by accident."""
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.md"], capture_output=True, text=True, check=True
    ).stdout.split()
    ignores = markdown_ignores()
    exempt = [path for path in tracked if any(fnmatch.fnmatch(path, glob) for glob in ignores)]
    for path in exempt:
        head = "\n".join((ROOT / path).read_text(encoding="utf-8").splitlines()[:6])
        in_tool_output = any(fnmatch.fnmatch(path, glob) for glob in GENERATED_DIRECTORIES)
        assert in_tool_output or "enerated" in head, path
    assert len(exempt) < len(tracked)


def test_taplo_keeps_parser_fixtures_byte_exact() -> None:
    """taplo's own configuration also leaves the polyglot parser fixtures alone."""
    config = tomllib.loads((ROOT / "taplo.toml").read_text(encoding="utf-8"))
    assert config["exclude"] == ["validation/polyglot/**"]


def test_yaml_lines_stay_within_the_limit_unless_unbreakable() -> None:
    """yamllint keeps its 160-column limit; only a single unbreakable value may overflow."""
    config = yaml.safe_load((ROOT / ".yamllint.yaml").read_text(encoding="utf-8"))
    line_length = config["rules"]["line-length"]
    assert line_length["max"] == 160
    assert line_length["allow-non-breakable-inline-mappings"] is True


def test_a_hand_written_file_in_the_ignores_would_be_detected() -> None:
    """A hand-written file added to the ignores has no generator marker and fails the check."""
    head = "\n".join((ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:6])
    assert "enerated" not in head

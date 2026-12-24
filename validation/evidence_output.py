# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — explicit benchmark evidence output policy
"""Keep routine benchmark runs from overwriting tracked evidence."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DIRECTORIES = re.compile(r"(?<!\S)/(?:[^\s/]+/)*")
"""Directories of an absolute path that starts a word of a command line."""

_DIRECTORIES_IN_TEXT = re.compile(
    r"""(?:(?<![\w./])|(?<=^-[A-Z])|(?<=[^\w-]-[A-Z])|(?<=file://))"""
    r"""/(?!/)(?:[^\s/"'`<>:]+/)+"""
)
"""Directories of an absolute path anywhere in the output of a program.

The path may follow a quote, a bracket, a colon, ``file://`` or an option such as
``-L``. A relative path and the address of a web page are no such path.
"""


@dataclass(frozen=True)
class EvidenceOutputPaths:
    """Resolved JSON and Markdown destinations for one benchmark run."""

    json: Path
    markdown: Path


def add_evidence_output_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared explicit-evidence output switches to ``parser``."""
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="JSON output path (default: gitignored artifacts/_local_*.json).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Markdown output path (default: gitignored artifacts/_local_*.md).",
    )
    parser.add_argument(
        "--commit-evidence",
        action="store_true",
        help="Write canonical tracked evidence defaults instead of local outputs.",
    )


def evidence_label(path: str | Path, *, root: Path) -> str:
    """Return the name of a file as a public report may carry it.

    Parameters
    ----------
    path
        File or directory; a relative path belongs to ``root``.
    root
        Root of the repository.

    Returns
    -------
    str
        Path relative to the repository, or ``<external>/<name>`` for a file
        outside it, so that no directory of the measuring machine is published.
    """
    location = Path(os.path.normpath(root / path))
    try:
        return location.relative_to(root).as_posix()
    except ValueError:
        return f"<external>/{location.name}"


def evidence_command(command: Sequence[str], *, root: Path) -> list[str]:
    """Return a command line as a public report may carry it.

    Parameters
    ----------
    command
        Program and arguments as they were started.
    root
        Root of the repository.

    Returns
    -------
    list[str]
        The same command with files of the repository named relative to it and
        programs outside it by their name only.
    """
    return [
        evidence_label(part, root=root).removeprefix("<external>/") if os.path.isabs(part) else part
        for part in command
    ]


def evidence_text(text: str, *, root: Path) -> str:
    """Return the output of a program as a public report may carry it.

    Parameters
    ----------
    text
        Output of the program. Clean it before cutting it to a length: a cut inside
        a path leaves directories that cannot be told from a relative path.
    root
        Root of the repository.

    Returns
    -------
    str
        The same text with files of the repository named relative to it and files
        elsewhere by their name only. A directory outside the repository whose own
        name contains a blank is recognised up to that blank.
    """
    inside = re.sub(
        rf"{re.escape(str(root))}(/|(?![\w.-]))", lambda found: "" if found[1] else ".", text
    )
    return _DIRECTORIES_IN_TEXT.sub("", inside)


def public_report(report: Mapping[str, Any], *, root: Path) -> dict[str, Any]:
    """Return a report whose texts name no directory of the measuring machine.

    Parameters
    ----------
    report
        Report as a tool builds it, with any nesting of mappings and lists.
    root
        Root of the repository.

    Returns
    -------
    dict[str, Any]
        The same report with every text as :func:`evidence_text` returns it. A text
        that was cut to a length has to be cleaned before the cut.
    """

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return evidence_text(value, root=root)
        if isinstance(value, Mapping):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value

    return {key: clean(item) for key, item in report.items()}


def public_row(row: Mapping[str, Any], *, root: Path, files: Sequence[str] = ()) -> dict[str, Any]:
    """Return a row of a report without the directories of the measuring machine.

    Parameters
    ----------
    row
        Row as the measurement returns it. Its ``command``, when there is one, is a
        list, or a line whose words are separated by blanks; a path outside the
        repository that contains a blank needs the list.
    root
        Root of the repository.
    files
        Keys whose value is a path or a list of paths; an absent or empty one stays.

    Returns
    -------
    dict[str, Any]
        A copy in which files of the repository are named relative to it and
        everything else by its name only.
    """
    public = dict(row)
    command = public.get("command")
    if isinstance(command, str):
        inside = command.replace(f"{root}{os.sep}", "")
        public["command"] = _DIRECTORIES.sub("", inside)
    elif command:
        public["command"] = evidence_command(command, root=root)
    for name in files:
        value = public.get(name)
        if isinstance(value, str):
            public[name] = evidence_label(value, root=root)
        elif value:
            public[name] = [evidence_label(path, root=root) for path in value]
    return public


def _absolute(path: Path, *, root: Path) -> Path:
    candidate = path if path.is_absolute() else root / path
    return candidate.resolve(strict=False)


def _is_protected_evidence_path(path: Path, *, root: Path) -> bool:
    try:
        relative = path.relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    parts = relative.parts
    if len(parts) >= 2 and parts[:2] == ("validation", "reports"):
        return True
    if parts and parts[0] == "artifacts":
        is_ignored_local_file = (
            len(parts) == 2 and path.name.startswith("_local_") and path.suffix in {".json", ".md"}
        )
        return not is_ignored_local_file
    return False


def resolve_evidence_outputs(
    *,
    root: Path,
    canonical_json: Path,
    canonical_markdown: Path,
    requested_json: Path | None,
    requested_markdown: Path | None,
    commit_evidence: bool,
) -> EvidenceOutputPaths:
    """Resolve benchmark outputs and reject implicit writes to evidence roots.

    Explicit caller paths outside ``artifacts/`` and ``validation/reports/``
    remain supported for tests and one-off exports. Inside those repository
    evidence roots, routine runs may write only direct ``_local_*`` files.
    ``--commit-evidence`` is therefore required for every canonical or other
    non-local evidence destination.
    """
    root = root.resolve(strict=False)
    canonical_json = _absolute(canonical_json, root=root)
    canonical_markdown = _absolute(canonical_markdown, root=root)
    local_json = root / "artifacts" / f"_local_{canonical_json.name}"
    local_markdown = root / "artifacts" / f"_local_{canonical_markdown.name}"

    default_json = canonical_json if commit_evidence else local_json
    default_markdown = canonical_markdown if commit_evidence else local_markdown

    output_json = _absolute(
        requested_json if requested_json is not None else default_json,
        root=root,
    )
    output_markdown = _absolute(
        requested_markdown if requested_markdown is not None else default_markdown,
        root=root,
    )

    if not commit_evidence:
        protected = [
            path
            for path in (output_json, output_markdown)
            if _is_protected_evidence_path(path, root=root)
        ]
        if protected:
            labels = ", ".join(path.relative_to(root).as_posix() for path in protected)
            raise ValueError(
                f"refusing tracked evidence output without --commit-evidence: {labels}"
            )
    return EvidenceOutputPaths(json=output_json, markdown=output_markdown)

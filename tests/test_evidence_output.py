# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — labels of files and commands in public reports
"""A report names files relative to the repository and no directory of a machine."""

from __future__ import annotations

from pathlib import Path

import pytest

from validation.evidence_output import evidence_command, evidence_label


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("validation/reports/a.json", "validation/reports/a.json"),
        ("validation/../data/b.npz", "data/b.npz"),
        ("", "."),
        ("../other/c.json", "<external>/c.json"),
    ],
)
def test_a_relative_path_belongs_to_the_repository(tmp_path: Path, path: str, label: str) -> None:
    """A relative path is read from the root, with or without a step back."""
    root = tmp_path / "repository"
    assert evidence_label(path, root=root) == label
    assert evidence_label(root / path, root=root) == label


def test_a_file_elsewhere_keeps_its_name_only(tmp_path: Path) -> None:
    """The label of an external file holds no directory."""
    root = tmp_path / "repository"
    assert evidence_label(tmp_path / "cache" / "shot.npz", root=root) == "<external>/shot.npz"
    assert evidence_label(tmp_path / "repository-old" / "a.json", root=root) == "<external>/a.json"


def test_a_link_inside_the_repository_is_named_where_it_lies(tmp_path: Path) -> None:
    """The interpreter of an environment is a link; its target is not published."""
    root = tmp_path / "repository"
    program = tmp_path / "python3"
    program.touch()
    link = root / ".venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(program)
    assert evidence_label(link, root=root) == ".venv/bin/python"


def test_a_command_keeps_its_arguments_and_loses_the_directories(tmp_path: Path) -> None:
    """Programs elsewhere appear by name, repository files by relative path."""
    root = tmp_path / "repository"
    command = [
        str(tmp_path / "bin/mpiexec"),
        "-n",
        "4",
        str(root / "validation/run.py"),
        "--output",
        "out/a.json",
    ]
    assert evidence_command(command, root=root) == [
        "mpiexec",
        "-n",
        "4",
        "validation/run.py",
        "--output",
        "out/a.json",
    ]

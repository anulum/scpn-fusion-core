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

from validation.evidence_output import (
    evidence_command,
    evidence_label,
    evidence_text,
    public_report,
    public_row,
)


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


def test_a_row_loses_the_directories_of_its_command_and_files(tmp_path: Path) -> None:
    """A command may be a line or a list, a file value one path or several."""
    root = tmp_path / "repository"
    words = [str(tmp_path / "bin/cargo"), "run", str(root / "validation/run.py"), "a/b", "--n=1"]
    row = {
        "command": " ".join(words),
        "library": str(root / ".venv/lib/libone.so"),
        "libraries": [str(tmp_path / "libtwo.so"), "libs/libthree.so"],
        "status": "accepted",
    }
    before = dict(row)
    public = public_row(row, root=root, files=("library", "libraries", "absent"))
    assert public == {
        "command": "cargo run validation/run.py a/b --n=1",
        "library": ".venv/lib/libone.so",
        "libraries": ["<external>/libtwo.so", "libs/libthree.so"],
        "status": "accepted",
    }
    assert row == before
    listed = public_row({"command": words}, root=root)
    assert " ".join(listed["command"]) == public["command"]


@pytest.mark.parametrize(
    ("text", "public"),
    [
        ('  File "{root}/validation/run.py", line 3', '  File "validation/run.py", line 3'),
        ("cd {root}: refused", "cd .: refused"),
        ("{root}-old/run.py is gone", "a repository-old/run.py is gone"),
        ('File "/usr/lib/python3.12/subprocess.py", line 9', 'File "subprocess.py", line 9'),
        ("`/opt/rust tools/bin/rustc -vV` failed", "`rust tools/bin/rustc -vV` failed"),
        ("PATH=/srv/user/bin:/usr/local/bin", "PATH=bin:bin"),
        ("ld -L/srv/user/lib -lm", "ld -Llib -lm"),
        ('-I/usr/include/mpi "-L/opt/mpi/lib"', '-Impi "-Llib"'),
        ("src-A/usr/lib and a-b/c/d.py", "src-A/usr/lib and a-b/c/d.py"),
        ("see file:///srv/user/report.html", "see file://report.html"),
        (
            "see https://docs.python.org/3/library/re.html",
            "see https://docs.python.org/3/library/re.html",
        ),
        ("kept src/a/b.py, ./c/d.py and ../e/f.py", "kept src/a/b.py, ./c/d.py and ../e/f.py"),
        ("ratio 1/2, a / b\nsecond line", "ratio 1/2, a / b\nsecond line"),
        ("", ""),
    ],
)
def test_a_text_loses_the_directories_wherever_they_stand(
    tmp_path: Path, text: str, public: str
) -> None:
    """A path may follow a quote, a colon, an option or ``file://``; an address stays.

    A blank in the name of a directory outside the repository ends what is recognised.
    """
    root = tmp_path / "a repository"
    assert evidence_text(text.format(root=root), root=root) == public


def test_a_row_without_paths_stays_as_it_is(tmp_path: Path) -> None:
    """A lane that did not run has no command and no library."""
    row: dict[str, object] = {
        "status": "blocked",
        "command": None,
        "library": None,
        "libraries": [],
    }
    assert public_row(row, root=tmp_path, files=("library", "libraries")) == row


def test_every_text_of_a_report_loses_the_directories(tmp_path: Path) -> None:
    """Nested mappings, lists and tuples are read; other values stay as they are."""
    root = tmp_path / "repository"
    report = {
        "root": str(root),
        "runs": [{"error": f"{root}/src/a.py: line 3", "tries": 2}, None],
        "tools": ("/opt/solver/bin/run", 1.5, True),
        "page": "https://example.org/a/b",
    }
    assert public_report(report, root=root) == {
        "root": ".",
        "runs": [{"error": "src/a.py: line 3", "tries": 2}, None],
        "tools": ["run", 1.5, True],
        "page": "https://example.org/a/b",
    }
    assert report["root"] == str(root)

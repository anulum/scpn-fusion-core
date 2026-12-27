# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — names of distributions that the project asks for
"""Every distribution that the project asks for by name is one the registry serves.

A name that nobody has registered belongs to whoever registers it first, and an
installer would run that code. A lock holds digests of files from the registry, so a
name in a lock is registered. The few names that no lock holds stand in a reviewed
list below.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REVIEWED = {
    "scpn-fusion": "this project",
    "scpn-fusion-rs": "native part of this project",
    "scpn-studio-platform": "sibling project, extra studio",
    "cupy-cuda12x": "extra gpu",
    "nvidia-cuda-nvrtc-cu12": "extra gpu",
    "mpi4py": "extra mpi",
    "torax": "optional partner of the comparison between codes",
    "uv": "makes the locks",
}
"""Registered names outside the locks, last compared with the registry on 2026-12-27."""

COMMAND = re.compile(
    r"\b(?:pipx?|uv) (?:install|add)\b"
    r"((?:\\\n\s*|\\[\"']| (?! )|[^\n`)#;&|\\ ])*)"
)
"""An installation with its arguments, over continued lines, in a script or in prose.

Two blanks end it, and so does a line break that a program prints.
"""

VALUED = {"-r", "-c", "-e", "--requirement", "--constraint", "--editable", "--target"}
"""Options that take the next word as their value."""


def normal(name: str) -> str:
    """Return the form in which the registry compares two names."""
    return re.sub(r"[-_.]+", "-", name).lower()


def registered() -> set[str]:
    """Return the names in the hash-locked requirements and in the reviewed list."""
    locks = [path.read_text(encoding="utf-8") for path in (ROOT / "requirements").glob("*.txt")]
    pins = re.findall(r"(?m)^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==", "\n".join(locks))
    return {normal(name) for name in [*pins, *REVIEWED]}


def asked_for(text: str) -> list[str]:
    """Return the names that the installations of a text ask the registry for.

    Paths, archives and requirements with an address of their own need no registry.
    """
    found: list[str] = []
    for command in COMMAND.findall(text):
        # an expression of a workflow stands for a directory of the job, and the
        # target of a redirection is a file
        plain = re.sub(r"[\"'\\]", " ", re.sub(r"\$\{\{.*?\}\}|(?<!\S)\d?>+\s*\S*", "/", command))
        words = re.sub(r"\S+ @ \S+", " ", plain).split()
        for before, word in zip(["", *words], words, strict=False):
            name = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", word)
            if before in VALUED or not name or "/" in word or word.endswith(".whl"):
                continue
            found.append(normal(name[0]))
    return found


def text_of(name: str) -> str:
    """Return the text of a tracked file; of a notebook the lines of its cells."""
    text = (ROOT / name).read_text(encoding="utf-8")
    if not name.endswith(".ipynb"):
        return text
    return "\n".join("".join(cell["source"]) for cell in json.loads(text)["cells"])


def tracked(*patterns: str) -> list[str]:
    """Return the tracked files that a reader or a machine takes commands from."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *patterns],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    # The change log tells what earlier releases said; it is no instruction.
    return [name for name in listed.split("\0") if name and name != "CHANGELOG.md"]


@pytest.mark.parametrize("name", tracked("*pyproject.toml"))
def test_every_declared_dependency_is_registered(name: str) -> None:
    """The extras and the build requirements count as much as the dependencies."""
    document = tomllib.loads((ROOT / name).read_text(encoding="utf-8"))
    project = document.get("project", {})
    wanted = [*project.get("dependencies", []), *document["build-system"]["requires"]]
    for extra in project.get("optional-dependencies", {}).values():
        wanted.extend(extra)
    names = {normal(re.split(r"[^A-Za-z0-9._-]", one)[0]) for one in wanted}
    assert names
    assert names <= registered()


def test_every_install_command_names_a_registered_distribution() -> None:
    """Documents, notebooks, workflows, scripts and messages are read alike."""
    patterns = (
        "*.md",
        "*.rst",
        "*.ipynb",
        "*.py",
        "*.sh",
        "*.yml",
        "*.yaml",
        "*Dockerfile*",
        "Makefile",
    )
    asked: dict[str, list[str]] = {}
    for name in tracked(*patterns):
        if name.startswith("tests/"):
            continue
        for one in asked_for(text_of(name)):
            asked.setdefault(one, []).append(name)
    assert "scpn-fusion" in asked
    assert {one: names for one, names in asked.items() if one not in registered()} == {}


def test_every_extra_in_a_text_exists() -> None:
    """An installer only warns about an unknown extra and leaves its packages out."""
    document = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    offered = set(document["project"]["optional-dependencies"])
    asked: dict[str, list[str]] = {}
    for name in tracked("*.md", "*.rst", "*.ipynb", "*.py", "*.yml"):
        if name.startswith("tests/"):
            continue
        for extras in re.findall(r"\bscpn-fusion\[([\w, -]+)\]", text_of(name)):
            for extra in re.split(r"[ ,]+", extras):
                asked.setdefault(extra, []).append(name)
    assert "rl" in asked
    assert {extra: names for extra, names in asked.items() if extra not in offered} == {}


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("pip install one 'Two[extra]>=2' three_x==1", ["one", "two", "three-x"]),
        ("run `pip install one`, then two", ["one"]),
        ("pip install \\\n  --no-deps one \\\n  two\nthree", ["one", "two"]),
        ("pip install -r requirements/ci.txt -e . ./part dist/a.whl", []),
        ('pip install "one[x] @ git+https://example.org/one.git@v1" two', ["two"]),
        ("pip install one 2>&1 || pip install two > log.txt", ["one", "two"]),
        ("print('Install with: pip install one\\n')", ["one"]),
        ("install it with pip install one  from the root", ["one"]),
        ("%pip install one[demo] && uv add two; pipx install three", ["one", "two", "three"]),
    ],
)
def test_the_reader_finds_the_names_of_a_command(text: str, names: list[str]) -> None:
    """Options, paths and addresses are no names; a continued line is one command."""
    assert asked_for(text) == names

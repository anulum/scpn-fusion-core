# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — contract of the container files
"""The container files fit the repository that the image is built from.

``tools/check_container.sh`` builds and starts the image in the hosted run.
These tests find a missing file, a wrong lock or a loose base without a build.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")


def enters_the_build(name: str) -> bool:
    """Return whether ``.dockerignore`` lets a file into the build.

    The last pattern that matches the file or one of its parents decides.

    Parameters
    ----------
    name
        Path of the file relative to the repository.

    Returns
    -------
    bool
        ``True`` when the builder receives the file.
    """
    path = PurePosixPath(name)
    parts = [str(path), *(str(parent) for parent in path.parents if parent.name)]
    admitted = True
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        pattern = line.removeprefix("!").rstrip("/")
        if not pattern or pattern.startswith("#"):
            continue
        anywhere = pattern.startswith("**/") and pattern[3:] in path.parts
        if pattern == "*" or pattern in parts or anywhere:
            admitted = line.startswith("!")
    return admitted


def test_every_base_image_is_pinned_by_digest() -> None:
    """A moved tag cannot change the image."""
    bases = re.findall(r"(?m)^FROM (\S+)", DOCKERFILE)
    assert len(bases) == 2
    assert all(re.search(r":[^@]+@sha256:[0-9a-f]{64}$", base) for base in bases)


def test_the_dependencies_come_from_locks_with_hashes() -> None:
    """The image installs the dashboard lock, or the CI lock for the test tools."""
    assert "lock=ci-py312" in DOCKERFILE
    assert "lock=dashboard" in DOCKERFILE
    assert '--require-hashes -r "requirements/$lock.txt"' in DOCKERFILE
    for lock in ("ci-py312", "dashboard"):
        text = (ROOT / "requirements" / f"{lock}.txt").read_text(encoding="utf-8")
        assert re.search(r"(?m)^streamlit==[\d.]+ \\\n    --hash=sha256:", text), lock


def test_the_dashboard_lock_agrees_with_the_tested_versions() -> None:
    """The image runs the versions that the test suite runs with."""
    pins = [
        dict(
            re.findall(
                r"(?m)^([\w.-]+)==([^ ;]+)",
                (ROOT / "requirements" / name).read_text(encoding="utf-8"),
            )
        )
        for name in ("dashboard.txt", "full.txt")
    ]
    dashboard, full = pins
    assert len(dashboard) > 30
    assert {name: full.get(name) for name in dashboard} == dashboard


def test_the_package_finds_its_metadata_in_the_build() -> None:
    """The README and every licence file of the metadata enter the build."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = [project["readme"], *project["license-files"], "pyproject.toml"]
    assert all((ROOT / name).is_file() for name in names)
    assert [name for name in names if not enters_the_build(name)] == []


def test_every_admitted_name_exists() -> None:
    """An entry for a file that is gone would hide a broken image."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    admitted = [line[1:] for line in lines if line.startswith("!")]
    assert admitted
    assert [name for name in admitted if not (ROOT / name).exists()] == []


@pytest.mark.parametrize(
    ("name", "admitted"),
    [
        ("src/scpn_fusion/ui/server.py", True),
        ("scpn-fusion-rs/Cargo.lock", True),
        ("scpn-fusion-rs/target/release/libscpn.so", False),
        ("src/scpn_fusion/__pycache__/cli.pyc", False),
        ("weights/neural_equilibrium_sparc.npz", True),
        ("weights/fno_turbulence_jax.npz", False),
        (".git/config", False),
        ("docs/BENCHMARKS.md", False),
        ("tests/test_container_image.py", False),
    ],
)
def test_only_needed_files_enter_the_build(name: str, admitted: bool) -> None:
    """Sources and shipped weights enter; history, tests, builds and training data stay out."""
    assert enters_the_build(name) is admitted


def test_the_shipped_weights_enter_the_build() -> None:
    """The dashboard loads the weights that the package data name."""
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    weights = package_data["tool"]["setuptools"]["package-data"]["weights"]
    assert weights
    assert [name for name in weights if not enters_the_build(f"weights/{name}")] == []


def test_the_image_starts_the_server_with_the_security_headers() -> None:
    """The command names the server module, and the user is numeric."""
    command = re.search(r'(?m)^CMD \["streamlit", "run", "([^"]+)"', DOCKERFILE)
    assert command is not None
    assert command[1] == "src/scpn_fusion/ui/server.py"
    assert (ROOT / command[1]).is_file()
    assert re.findall(r"(?m)^USER (.*)$", DOCKERFILE) == ["10001"]


def test_the_hosted_run_builds_and_starts_the_image() -> None:
    """The smoke category, which the required gate needs, runs the container check."""
    workflow = (ROOT / ".github/workflows/ci-smoke-install.yml").read_text(encoding="utf-8")
    assert "run: bash tools/check_container.sh" in workflow

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — development container contract tests
"""The development container is reproducible.

Its base image and its Rust feature are pinned by digest, and it installs the
Python dependencies from the hash-locked CI lock before the package itself, so
two containers built from the same commit hold the same environment as the
Python 3.12 CI lane.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def config() -> dict[str, Any]:
    """Return the parsed development container configuration.

    Returns
    -------
    dict[str, Any]
        ``.devcontainer/devcontainer.json``.
    """
    data = json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_image_and_features_are_pinned_by_digest() -> None:
    """The base image and every feature reference carry a sha256 digest."""
    data = config()
    assert DIGEST.search(data["image"])
    assert data["features"]
    assert all(DIGEST.search(reference) for reference in data["features"])


def test_dependencies_come_from_the_hash_locked_ci_lock() -> None:
    """The container installs the Python 3.12 CI lock with hashes, then the package without dependencies."""
    command = config()["postCreateCommand"]
    assert "--require-hashes -r requirements/ci-py312.txt" in command
    assert command.endswith("python -m pip install --no-deps -e .")
    assert (ROOT / "requirements" / "ci-py312.txt").is_file()
    assert config()["image"].startswith("mcr.microsoft.com/devcontainers/python:1-3.12-")


def test_rust_is_the_release_that_the_checkout_takes() -> None:
    """The Rust feature installs the pinned release, so that Cargo has nothing to fetch."""
    rust = next(
        options for reference, options in config()["features"].items() if "/rust@" in reference
    )
    pin = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]
    assert rust["version"] == pin["channel"]
    assert rust["profile"] == pin["profile"]

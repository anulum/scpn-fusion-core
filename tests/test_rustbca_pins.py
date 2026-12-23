# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — RustBCA Pin Tests
"""The digests that admit a RustBCA build are those of the files the repository holds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from validation.rustbca_build_receipt import (
    BUILD_SOURCE_MANIFEST_SHA256,
    CARGO_LOCK_SHA256,
    DEPENDENCY_PATCH_SHA256,
    SOURCE_COMMIT,
    SOURCE_MANIFEST_SHA256,
    UPSTREAM_CARGO_SHA256,
)

DATA = Path(__file__).resolve().parents[1] / "validation" / "reference_data"


def _inventory_digest(files: dict[str, str]) -> str:
    """Return the digest of a source inventory in its canonical form."""
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_the_pins_are_the_digests_of_the_stored_files() -> None:
    """A new lock or patch without its new pin, or the reverse, is refused before a build."""
    lock = (DATA / "rustbca.Cargo.lock").read_bytes()
    patch = (DATA / "rustbca_dependency_patch.json").read_bytes()
    assert hashlib.sha256(lock).hexdigest() == CARGO_LOCK_SHA256
    assert hashlib.sha256(patch).hexdigest() == DEPENDENCY_PATCH_SHA256


def test_the_patched_inventory_differs_in_the_cargo_manifest_only() -> None:
    """The pinned inventory of the build is the original one with the patched manifest."""
    patch = json.loads((DATA / "rustbca_dependency_patch.json").read_bytes())
    files = json.loads((DATA / "rustbca_source_files.json").read_bytes())
    assert _inventory_digest(files) == SOURCE_MANIFEST_SHA256
    assert patch["source_commit"] == SOURCE_COMMIT
    assert patch["original_sha256"] == files["Cargo.toml"] == UPSTREAM_CARGO_SHA256
    files["Cargo.toml"] = patch["patched_sha256"]
    assert _inventory_digest(files) == BUILD_SOURCE_MANIFEST_SHA256

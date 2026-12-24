# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the decoder of the MAST magnetic archive
"""A whole archive is described; an archive with a harmful chunk or type is refused."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from scpn_fusion.io import (
    MastMagneticArchiveDependencyError,
    MastMagneticArchiveValidationError,
    MastMagneticDiagnosticQualificationError,
    build_mast_complete_magnetic_archive_envelope,
    build_mast_magnetic_diagnostic_qualification,
    require_reviewed_zarr,
    verify_mast_complete_magnetic_archive_source,
)
from scpn_fusion.io.mast_ingestor import MastIngestor

_SHOT = 27707
_GROUP = {
    "name": "magnetics",
    "imas": "magnetics",
    "description": "Two arrays of a test",
    "ingested_at": "2026-12-24T12:00:00Z",
    "license_name": "Creative Commons 4.0 BY-SA",
    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "commit_url": "https://github.com/ukaea/fair-mast-ingestion/tree/" + "a" * 40,
}
_TIMES = np.linspace(0.0, 0.3, 4)
_CURRENTS = np.array([0.0, 4.0e5, 6.0e5, np.nan])

needs_zarr = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the repaired releases of Zarr need Python 3.12"
)


def write_archive(parent: Path) -> Path:
    """Write a magnetic group of a clock and a current with Zarr itself."""
    import zarr
    from zarr.codecs import GzipCodec

    root = parent / f"{_SHOT}.zarr"
    group = zarr.create_group(root / "magnetics", attributes=dict(_GROUP))
    for name, values, units in (("time", _TIMES, "s"), ("ip", _CURRENTS, "A")):
        array = group.create_array(
            name,
            shape=values.shape,
            dtype=values.dtype,
            compressors=GzipCodec(),
            dimension_names=["time"],
            attributes={"units": units},
        )
        array[...] = values
    return root


def write_provenance(root: Path) -> Path:
    """Write the manifest that binds every object of an archive as it is now."""
    files = [
        {
            "path": f"raw/{root.name}/{path.relative_to(root).as_posix()}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            "source_url": "https://s3.echo.stfc.ac.uk/mast/level2/shots/"
            f"{root.name}/{path.relative_to(root).as_posix()}",
        }
        for path in root.rglob("*")
        if path.is_file()
    ]
    files.sort(key=lambda item: str(item["path"]))
    lines = "".join(f"{item['sha256']}:{item['size_bytes']}:{item['path']}\n" for item in files)
    manifest = {
        "schema": "scpn-fusion-open-disruption-data-provenance.v1",
        "license": {
            "attribution": "An archive of a test",
            "authoritative_statement": "https://mastapp.site/",
            "name": "Creative Commons Attribution-ShareAlike 4.0 International",
            "spdx": "CC-BY-SA-4.0",
            "statement_scope": "An archive of a test",
            "url": "https://creativecommons.org/licenses/by-sa/4.0/",
        },
        "limitations": ["An archive of a test"],
        "retrieved_at_utc": "2026-12-24T12:00:00Z",
        "dataset": {
            "device": "MAST",
            "shot_id": _SHOT,
            "downloaded_groups": ["magnetics"],
            "download_manifest_sha256": hashlib.sha256(lines.encode()).hexdigest(),
            "files": files,
        },
    }
    path = root.parent / "provenance.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def change_metadata(root: Path, **fields: Any) -> None:
    """Replace fields in the metadata of the current."""
    path = root / "magnetics/ip/zarr.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | fields), encoding="utf-8")


@needs_zarr
def test_a_complete_archive_is_described_from_its_decoded_arrays(tmp_path: Path) -> None:
    """The document holds the clock, the array and the count of values that are not finite."""
    root = write_archive(tmp_path)
    envelope = build_mast_complete_magnetic_archive_envelope(write_provenance(root), root)

    arrays = {str(item["name"]): item for item in cast(list[Any], envelope.payload["arrays"])}
    assert (arrays["ip"]["shape"], arrays["ip"]["decoded_nonfinite_count"]) == ([4], 1)
    clocks = cast(list[Any], envelope.payload["clocks"])
    assert [(c["name"], c["sample_count"], c["last_value_s"]) for c in clocks] == [("time", 4, 0.3)]
    verify_mast_complete_magnetic_archive_source(envelope.to_bytes(), root)


@needs_zarr
def test_a_chunk_that_expands_beyond_its_declared_size_is_refused(tmp_path: Path) -> None:
    """Sixty-four mebibytes in a chunk of 32 bytes end before they are unpacked."""
    root = write_archive(tmp_path)
    (root / "magnetics/ip/c/0").write_bytes(gzip.compress(bytes(64 * 1024 * 1024)))
    with pytest.raises(
        MastMagneticArchiveValidationError, match="ip cannot .* larger than the 32 bytes"
    ):
        build_mast_complete_magnetic_archive_envelope(write_provenance(root), root)


@needs_zarr
def test_a_filter_that_returns_another_data_type_is_refused(tmp_path: Path) -> None:
    """A filter that turns the stored numbers into another type does not reach the arrays."""
    root = write_archive(tmp_path)
    (root / "magnetics/ip/c/0").write_bytes(_CURRENTS.astype("<f4").tobytes())
    change = {"encode_dtype": "<f4", "decode_dtype": "<c16"}
    change_metadata(
        root,
        codecs=[
            {"name": "numcodecs.astype", "configuration": change},
            {"name": "bytes", "configuration": {"endian": "little"}},
        ],
    )
    with pytest.raises(
        MastMagneticArchiveValidationError, match="ip cannot .* data type complex128"
    ):
        build_mast_complete_magnetic_archive_envelope(write_provenance(root), root)


@needs_zarr
def test_a_structured_type_beyond_the_address_range_is_refused(tmp_path: Path) -> None:
    """The archive is refused when it is opened, before a field points outside its memory."""
    root = write_archive(tmp_path)
    field = {"name": "null_terminated_bytes", "configuration": {"length_bytes": 2**31 - 8}}
    fields = {"fields": [[name, field] for name in ("first", "second", "third")]}
    change_metadata(root, data_type={"name": "structured", "configuration": fields}, fill_value="")
    with pytest.raises(
        MastMagneticArchiveValidationError, match="cannot open .* at most 2147483647 bytes"
    ):
        build_mast_complete_magnetic_archive_envelope(write_provenance(root), root)


@needs_zarr
def test_a_qualification_without_its_archive_is_refused(tmp_path: Path) -> None:
    """The document of an archive does not stand in for the archive itself."""
    root = write_archive(tmp_path)
    envelope = build_mast_complete_magnetic_archive_envelope(write_provenance(root), root)
    mapping = tmp_path / "mast.yml"
    mapping.write_text(
        "facility: MAST\nlicense: {}\ndatasets: {magnetics: {profiles: {}, interpolate: {}}}\n"
    )
    with pytest.raises(MastMagneticDiagnosticQualificationError, match="cannot be opened"):
        build_mast_magnetic_diagnostic_qualification(envelope, tmp_path / "absent.zarr", mapping)


@needs_zarr
def test_an_ingestor_starts_with_the_reviewed_release(tmp_path: Path) -> None:
    """The reader of the shot summaries creates its cache once its libraries are there."""
    MastIngestor(tmp_path / "cache")
    assert (tmp_path / "cache").is_dir()


@pytest.mark.parametrize(
    ("version", "message"),
    [
        (None, "need Python >=3.12"),
        ("3.1.6", r"need Zarr >=3\.5,<3\.6; found 3\.1\.6"),
        ("3.4.2", "found 3.4.2"),
        ("3.6.0", "found 3.6.0"),
        ("4.0b1", "found 4.0b1"),
    ],
)
def test_an_installation_without_the_reviewed_release_is_refused(
    tmp_path: Path, version: str | None, message: str
) -> None:
    """No release, an older one and one that nobody has reviewed do not read an archive."""
    install(tmp_path, version)
    with pytest.raises(MastMagneticArchiveDependencyError, match=message):
        require_reviewed_zarr([str(tmp_path)])


def test_every_repair_of_the_reviewed_release_is_accepted(tmp_path: Path) -> None:
    """A later repair release needs no change here."""
    install(tmp_path, "3.5.7")
    require_reviewed_zarr([str(tmp_path)])


def install(site: Path, version: str | None) -> None:
    """Record an installed release of Zarr the way an installer does."""
    if version is not None:
        record = site / f"zarr-{version}.dist-info"
        record.mkdir()
        (record / "METADATA").write_text(f"Metadata-Version: 2.4\nName: zarr\nVersion: {version}\n")

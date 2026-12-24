# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — complete FAIR-MAST magnetic archive acquisition tests
"""Tests of the acquisition through its public function and a real HTTP service."""

import copy
import hashlib
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from scpn_fusion.io import acquire_mast_complete_magnetic_archive
from scpn_fusion.io.mast_magnetic_archive_acquisition import MastMagneticArchiveAcquisitionError
from scpn_fusion.io.mast_magnetic_archive_codec import MastMagneticArchiveValidationError

_PROVENANCE = Path(
    "validation/reference_data/mast/disruption_shots/MAGNETIC_ARCHIVE_PROVENANCE.json"
)
_CLIENT = find_spec("s3fs") is not None
_NEEDS_CLIENT = pytest.mark.skipif(not _CLIENT, reason="needs the S3 client of the mast profile")
_ROOT = "https://s3.echo.stfc.ac.uk/mast/level2/shots/"
_OBJECTS = {
    "raw/27707.zarr/magnetics/zarr.json": b"{}",
    "raw/27707.zarr/magnetics/ip/c/0": bytes(range(256)),
}


class ArchiveService(ThreadingHTTPServer):
    """S3 service on this machine that holds the objects and can fall silent."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ArchiveRequest)
        self.objects = {
            path.replace("raw/", "/mast/level2/shots/", 1): data for path, data in _OBJECTS.items()
        }
        self.away_seconds = 0.0
        self.outage = "silence"
        self.first_request: float | None = None
        self.failed = 0
        self.exchanged: dict[str, bytes] = {}
        self.downloads: list[str] = []

    @property
    def url(self) -> str:
        """Address of the service."""
        return f"http://127.0.0.1:{self.server_port}"

    def is_away(self) -> bool:
        """Tell whether the outage, which begins with the first request, still lasts."""
        now = time.monotonic()
        if self.first_request is None:
            self.first_request = now
        return now < self.first_request + self.away_seconds


class ArchiveRequest(BaseHTTPRequestHandler):
    """Answer to one request for the head or the content of an object."""

    server: ArchiveService

    def do_HEAD(self) -> None:
        """Send the size of an object."""
        self._answer(with_content=False)

    def do_GET(self) -> None:
        """Send an object."""
        self._answer(with_content=True)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the output of the tests free of the access log."""

    def _answer(self, *, with_content: bool) -> None:
        self.close_connection = True
        cut = self.server.outage == "half an object"
        away = self.server.is_away() and (with_content or not cut)
        self.server.failed += away
        if away and not cut:
            if self.server.outage == "status 503":
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        path = self.path.split("?")[0]
        data = self.server.objects.get(path)
        if with_content:
            data = self.server.exchanged.get(path, data)
        self.send_response(404 if data is None else 200)
        self.send_header("Content-Length", str(len(data or b"")))
        self.send_header("ETag", '"object"')
        self.send_header("Last-Modified", "Thu, 24 Dec 2026 12:00:00 GMT")
        self.end_headers()
        if with_content and data is not None:
            self.server.downloads.append(path)
            self.wfile.write(data[: len(data) // 2] if away else data)


@pytest.fixture
def service() -> Iterator[ArchiveService]:
    """Run the service for one test."""
    with ArchiveService() as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def manifest_digest(files: list[dict[str, Any]]) -> str:
    """Return the digest that binds the list of objects."""
    ordered = sorted(files, key=lambda item: str(item["path"]))
    lines = "".join(f"{item['sha256']}:{item['size_bytes']}:{item['path']}\n" for item in ordered)
    return hashlib.sha256(lines.encode()).hexdigest()


def manifest() -> dict[str, Any]:
    """Return the provenance manifest of the objects that the service holds."""
    files: list[dict[str, Any]] = [
        {
            "path": path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
            "source_url": _ROOT + path.removeprefix("raw/"),
        }
        for path, data in _OBJECTS.items()
    ]
    return {
        "schema": "scpn-fusion-open-disruption-data-provenance.v1",
        "license": {"spdx": "CC-BY-SA-4.0"},
        "dataset": {
            "device": "MAST",
            "shot_id": 27707,
            "downloaded_groups": ["magnetics"],
            "download_manifest_sha256": manifest_digest(files),
            "files": files,
        },
    }


@pytest.fixture
def provenance(tmp_path: Path) -> Path:
    """Write the provenance manifest of the objects that the service holds."""
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(manifest()), encoding="utf-8")
    return path


def acquire_every_object(provenance: Path, parent: Path, url: str, outage_seconds: float) -> None:
    """Acquire the objects and compare them with those that the service holds.

    The two objects are no complete magnetic group, so the verifier at the end of
    the acquisition refuses them once all are there.
    """
    with pytest.raises(MastMagneticArchiveValidationError, match="group zarr format"):
        acquire_mast_complete_magnetic_archive(
            provenance, parent, outage_seconds=outage_seconds, endpoint_url=url
        )
    acquired = {
        f"raw/{path.relative_to(parent).as_posix()}": path.read_bytes()
        for path in parent.rglob("*")
        if path.is_file()
    }
    assert acquired == _OBJECTS


@_NEEDS_CLIENT
@pytest.mark.parametrize("outage", ["silence", "status 503", "half an object"])
def test_acquisition_outlasts_an_outage(
    service: ArchiveService, provenance: Path, tmp_path: Path, outage: str
) -> None:
    """The acquisition goes on when the service comes back within the limit."""
    service.outage = outage
    service.away_seconds = 3.0
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=60.0)
    assert service.failed > 1


@_NEEDS_CLIENT
def test_acquisition_gives_up_after_the_limit_of_an_outage(
    provenance: Path, tmp_path: Path
) -> None:
    """A service that refuses every connection ends in the documented error, not before the limit."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    began = time.monotonic()
    with pytest.raises(
        MastMagneticArchiveAcquisitionError, match=r"out of reach for more than 2 s"
    ):
        acquire_mast_complete_magnetic_archive(
            provenance,
            tmp_path / "archive",
            outage_seconds=2.0,
            endpoint_url=f"http://127.0.0.1:{port}",
        )
    assert time.monotonic() - began >= 1.0


@_NEEDS_CLIENT
def test_acquisition_downloads_only_what_is_missing(
    service: ArchiveService, provenance: Path, tmp_path: Path
) -> None:
    """A second acquisition replaces a damaged object and leaves the others alone."""
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=0.0)
    damaged = tmp_path / "archive/27707.zarr/magnetics/ip/c/0"
    damaged.write_bytes(b"damaged")
    service.downloads.clear()
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=0.0)
    assert service.downloads == ["/mast/level2/shots/27707.zarr/magnetics/ip/c/0"]


@_NEEDS_CLIENT
def test_acquisition_of_complete_objects_asks_nothing_of_the_service(
    service: ArchiveService, provenance: Path, tmp_path: Path
) -> None:
    """Objects that all agree with the manifest are verified without a connection."""
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=0.0)
    service.first_request = None
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=0.0)
    assert service.first_request is None


@_NEEDS_CLIENT
def test_acquisition_replaces_an_object_that_cannot_be_read(
    service: ArchiveService, provenance: Path, tmp_path: Path
) -> None:
    """An object on disk that the process may not read counts as damaged."""
    unreadable = tmp_path / "archive/27707.zarr/magnetics/ip/c/0"
    unreadable.parent.mkdir(parents=True)
    unreadable.write_bytes(b"damaged")
    unreadable.chmod(0)
    acquire_every_object(provenance, tmp_path / "archive", service.url, outage_seconds=0.0)


@_NEEDS_CLIENT
def test_acquisition_refuses_an_object_exchanged_between_the_two_calls(
    service: ArchiveService, provenance: Path, tmp_path: Path
) -> None:
    """The size is compared again with the bytes that arrived."""
    service.exchanged["/mast/level2/shots/27707.zarr/magnetics/ip/c/0"] = b"other size"
    with pytest.raises(MastMagneticArchiveAcquisitionError, match="downloaded size differs"):
        acquire_mast_complete_magnetic_archive(
            provenance, tmp_path / "archive", attempts=1, endpoint_url=service.url
        )


@pytest.mark.skipif(_CLIENT, reason="the S3 client is installed")
def test_acquisition_names_the_missing_profile(provenance: Path, tmp_path: Path) -> None:
    """Without the S3 client the acquisition says what has to be installed."""
    with pytest.raises(MastMagneticArchiveAcquisitionError, match="hash-locked mast profile"):
        acquire_mast_complete_magnetic_archive(provenance, tmp_path / "archive")


@_NEEDS_CLIENT
@pytest.mark.parametrize(
    ("served", "message"),
    [
        (b"other size", "remote size differs"),
        (bytes(256), "failed integrity"),
        (None, "Not Found"),
    ],
    ids=["size", "digest", "absent"],
)
def test_acquisition_refuses_an_object_that_is_not_the_declared_one(
    service: ArchiveService, provenance: Path, tmp_path: Path, served: bytes | None, message: str
) -> None:
    """An answer with other content is no outage: the attempts are counted and nothing stays."""
    key = "/mast/level2/shots/27707.zarr/magnetics/ip/c/0"
    if served is None:
        del service.objects[key]
    else:
        service.objects[key] = served
    with pytest.raises(MastMagneticArchiveAcquisitionError, match=f"after 2 attempts.*{message}"):
        acquire_mast_complete_magnetic_archive(
            provenance, tmp_path / "archive", attempts=2, endpoint_url=service.url
        )
    assert not list((tmp_path / "archive/27707.zarr/magnetics/ip/c").iterdir())


def _set(*keys: str | int, value: object) -> Callable[[dict[str, Any]], None]:
    """Return a change of one value of the manifest."""

    def change(document: dict[str, Any]) -> None:
        target: Any = document
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value

    return change


def _move_object(path: str) -> Callable[[dict[str, Any]], None]:
    """Return a change that gives the last object another path and the address that belongs to it."""

    def change(document: dict[str, Any]) -> None:
        record = document["dataset"]["files"][1]
        record["path"] = path
        record["source_url"] = _ROOT + path.removeprefix("raw/")

    return change


def _repeat_object(document: dict[str, Any]) -> None:
    """Name one object twice."""
    document["dataset"]["files"].append(copy.deepcopy(document["dataset"]["files"][1]))


def _leave_the_group(document: dict[str, Any]) -> None:
    """Name only objects of another group, under a digest that is right."""
    dataset = document["dataset"]
    for record in dataset["files"]:
        record["path"] = record["path"].replace("/magnetics/", "/summary/")
        record["source_url"] = _ROOT + record["path"].removeprefix("raw/")
    dataset["download_manifest_sha256"] = manifest_digest(dataset["files"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set("schema", value="other"), "schema is unsupported"),
        (_set("license", value=[]), "provenance.license must be an object"),
        (_set("license", "spdx", value="MIT"), "licence is unsupported"),
        (_set("dataset", "shot_id", value="27707"), "shot_id must be a non-negative integer"),
        (_set("dataset", "shot_id", value=0), "shot_id must be positive"),
        (_set("dataset", "device", value="JET"), "device is not MAST"),
        (_set("dataset", "downloaded_groups", value=["summary"]), "omits the magnetics group"),
        (_set("dataset", "files", value={}), "files must be an array"),
        (_set("dataset", "files", 1, "extra", value=1), "source object keys differ"),
        (_move_object("raw/1.zarr/magnetics/zarr.json"), "path is cross-shot"),
        (_move_object("raw/27707.zarr/magnetics/../../x"), "path is unsafe"),
        (_move_object("raw/27707.zarr/magnetics//x"), "path is unsafe"),
        (
            _set("dataset", "files", 1, "source_url", value="https://example.org/x"),
            "source URL does not bind",
        ),
        (_set("dataset", "files", 1, "sha256", value="A" * 64), "source digest is invalid"),
        (_set("dataset", "files", 1, "size_bytes", value=-1), "must be a non-negative integer"),
        (_repeat_object, "inventory is duplicate"),
        (
            _set("dataset", "download_manifest_sha256", value="0" * 64),
            "download manifest digest differs",
        ),
        (_leave_the_group, "magnetic object inventory is empty"),
    ],
)
def test_acquisition_refuses_a_manifest_that_does_not_bind_the_source(
    service: ArchiveService,
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    """A wrong manifest ends the acquisition before the service is asked for anything."""
    document = manifest()
    change(document)
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(MastMagneticArchiveValidationError, match=message):
        acquire_mast_complete_magnetic_archive(path, tmp_path / "archive", endpoint_url=service.url)
    assert service.first_request is None


def test_acquisition_refuses_a_manifest_that_is_no_regular_json_file(
    provenance: Path, tmp_path: Path
) -> None:
    """A link to a manifest and a file without JSON are refused."""
    link = tmp_path / "link.json"
    link.symlink_to(provenance)
    with pytest.raises(MastMagneticArchiveValidationError, match="not a regular file"):
        acquire_mast_complete_magnetic_archive(link, tmp_path / "archive")
    provenance.write_text("{", encoding="utf-8")
    with pytest.raises(MastMagneticArchiveValidationError, match="not valid JSON"):
        acquire_mast_complete_magnetic_archive(provenance, tmp_path / "archive")


@_NEEDS_CLIENT
@pytest.mark.parametrize("linked", ["27707.zarr", "27707.zarr/magnetics/zarr.json"])
def test_acquisition_writes_through_no_link(
    service: ArchiveService, provenance: Path, tmp_path: Path, linked: str
) -> None:
    """A link in the place of the archive or of an object is refused and its target stays as it is."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    place = tmp_path / "archive" / linked
    place.parent.mkdir(parents=True)
    place.symlink_to(elsewhere)
    with pytest.raises(MastMagneticArchiveAcquisitionError, match="is a symlink"):
        acquire_mast_complete_magnetic_archive(
            provenance, tmp_path / "archive", endpoint_url=service.url
        )
    assert not list(elsewhere.iterdir())


def test_acquisition_rejects_nonpositive_attempts(tmp_path: Path) -> None:
    """A nonpositive attempt count fails before any remote operation."""
    with pytest.raises(ValueError, match="attempts"):
        acquire_mast_complete_magnetic_archive(
            _PROVENANCE,
            tmp_path,
            attempts=0,
            timeout_seconds=60.0,
        )


def test_acquisition_rejects_nonpositive_timeout(tmp_path: Path) -> None:
    """A nonpositive timeout fails before any remote operation."""
    with pytest.raises(ValueError, match="timeout_seconds"):
        acquire_mast_complete_magnetic_archive(
            _PROVENANCE,
            tmp_path,
            attempts=1,
            timeout_seconds=0.0,
        )


@pytest.mark.parametrize("seconds", [-1.0, float("nan")])
def test_acquisition_rejects_an_invalid_outage_limit(tmp_path: Path, seconds: float) -> None:
    """A negative or undefined limit fails before any remote operation."""
    with pytest.raises(ValueError, match="outage_seconds"):
        acquire_mast_complete_magnetic_archive(_PROVENANCE, tmp_path, outage_seconds=seconds)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the QLKNN-10D downloader
"""Tests of the downloader against a real server on this machine."""

from __future__ import annotations

import hashlib
import json
import socket
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from tools.download_qlknn10d import DOI, check, download, fetch_zenodo_files

PAYLOAD = b"qlknn-test-payload"


@pytest.fixture
def record(tmp_path: Path) -> Iterator[str]:
    """Serve one file and the record that describes it, as Zenodo does."""
    served = tmp_path / "served"
    served.mkdir()
    handler = partial(SimpleHTTPRequestHandler, directory=str(served))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        address = f"http://127.0.0.1:{server.server_address[1]}"
        digest = hashlib.md5(PAYLOAD, usedforsecurity=False).hexdigest()
        row = {
            "key": "sample.h5",
            "size": len(PAYLOAD),
            "checksum": f"md5:{digest}",
            "links": {"self": f"{address}/sample.h5"},
        }
        (served / "sample.h5").write_bytes(PAYLOAD)
        (served / "record").write_text(json.dumps({"files": [row]}), encoding="utf-8")
        thread = Thread(target=server.serve_forever)
        thread.start()
        yield f"{address}/record"
        server.shutdown()
        thread.join()


def test_a_download_is_verified_and_names_its_origin(tmp_path: Path, record: str) -> None:
    """The file arrives with its checksum, and a changed file is found out."""
    target = tmp_path / "qlknn"
    assert [row["filename"] for row in fetch_zenodo_files(record)] == ["sample.h5"]
    download(target, record)
    assert (target / "sample.h5").read_bytes() == PAYLOAD
    assert DOI in (target / "README.md").read_text(encoding="utf-8")
    assert check(target, record)
    (target / "sample.h5").write_bytes(PAYLOAD[::-1])
    assert not check(target, record)
    (target / "sample.h5").write_bytes(b"corrupt")
    assert not check(target, record)


def test_a_silent_server_ends_the_query_and_the_transfer(tmp_path: Path) -> None:
    """A server that accepts the connection and never answers cannot hold the run."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        address = f"http://127.0.0.1:{silent.getsockname()[1]}/sample.h5"
        with pytest.raises(TimeoutError):
            fetch_zenodo_files(address, timeout_s=0.2)
        row = {"key": "sample.h5", "size": 1, "links": {"self": address}}
        listing = tmp_path / "record"
        listing.write_text(json.dumps({"files": [row]}), encoding="utf-8")
        with pytest.raises(TimeoutError):
            download(tmp_path / "qlknn", listing.as_uri(), timeout_s=0.2)

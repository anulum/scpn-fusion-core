# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""The launcher starts the real dashboard with its header policy and protections."""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="The dashboard requires the optional ui dependency group.")

from scpn_fusion.ui import launch_dashboard, server
from scpn_fusion.ui.security_headers import SECURITY_HEADERS

WEAK_SETTINGS = """\
[server]
address = "127.0.0.1"
port = {port}
enableCORS = false
enableXsrfProtection = false
"""


def _write_settings(directory: Path, port: int) -> None:
    """Write project settings that switch the protections off."""
    settings = directory / ".streamlit" / "config.toml"
    settings.parent.mkdir()
    settings.write_text(WEAK_SETTINGS.format(port=port), encoding="utf-8")


@pytest.fixture
def dashboard(tmp_path: Path) -> Iterator[str]:
    """Launch the dashboard from a directory whose settings weaken it."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    _write_settings(tmp_path, port)
    log = tmp_path / "dashboard.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from scpn_fusion.ui import launch_dashboard as run; raise SystemExit(run())",
            ],
            cwd=tmp_path,
            # The process runs the package under test, wherever it is installed.
            env={**os.environ, "PYTHONPATH": str(Path(server.__file__).parents[2])},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    address = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 600
        while True:
            assert process.poll() is None, log.read_text(encoding="utf-8")
            assert time.monotonic() < deadline, log.read_text(encoding="utf-8")
            with contextlib.suppress(urllib.error.URLError):
                urllib.request.urlopen(f"{address}/_stcore/health", timeout=600).close()
                break
            time.sleep(0.2)
        yield address
    finally:
        # The launcher waits for Streamlit in a process of its own.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=600)


def _headers(url: str) -> Message:
    """Return the headers of a successful response."""
    with urllib.request.urlopen(url, timeout=600) as response:
        headers: Message = response.headers
    return headers


def test_the_launched_dashboard_is_protected(dashboard: str) -> None:
    """The policy stands on page and service, and weaker settings do not apply."""
    page, health = _headers(f"{dashboard}/"), _headers(f"{dashboard}/_stcore/health")
    for headers in (page, health):
        assert {name: headers[name] for name in SECURITY_HEADERS} == dict(SECURITY_HEADERS)
    # Streamlit hands out this cookie only while its request-forgery protection is on.
    assert "_streamlit_xsrf=" in health["Set-Cookie"]


def test_the_server_runs_the_dashboard_app() -> None:
    """The ASGI application stands on the script of the dashboard."""
    script = Path(server.__file__).with_name("app.py")
    assert script.is_file()
    assert server.app.script_path == script


def test_the_launcher_returns_the_status_of_streamlit(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Streamlit refuses a port that another program holds."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        _write_settings(tmp_path, port)
        with contextlib.chdir(tmp_path):
            assert launch_dashboard() == 1
    assert f"Port {port} is not available" in "".join(capfd.readouterr())

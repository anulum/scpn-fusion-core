# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""The header policy on the responses of a running server."""

from __future__ import annotations

import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message

import pytest

uvicorn = pytest.importorskip(
    "uvicorn", reason="The dashboard server requires the optional ui dependency group."
)
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket
from websockets.sync.client import connect

from scpn_fusion.ui.security_headers import SECURITY_HEADERS, SecurityHeadersMiddleware


async def _page(request: Request) -> PlainTextResponse:
    """Answer with a header of its own and with a weaker framing rule."""
    return PlainTextResponse("page", headers={"X-Own": "kept", "x-frame-options": "SAMEORIGIN"})


async def _echo(websocket: WebSocket) -> None:
    """Send the first message back."""
    await websocket.accept()
    await websocket.send_text(await websocket.receive_text())
    await websocket.close()


@pytest.fixture(scope="module")
def address() -> Iterator[str]:
    """Serve a Starlette application behind the middleware on a free local port."""
    app = Starlette(
        routes=[Route("/", _page), WebSocketRoute("/echo", _echo)],
        middleware=[Middleware(SecurityHeadersMiddleware)],
    )
    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        yield f"127.0.0.1:{listener.getsockname()[1]}"
        server.should_exit = True
        thread.join(timeout=600)
    assert not thread.is_alive()


def _headers(address: str, path: str, status: int) -> Message:
    """Return the headers of a response with the expected status."""
    try:
        with urllib.request.urlopen(f"http://{address}{path}", timeout=600) as response:
            assert response.status == status
            headers: Message = response.headers
    except urllib.error.HTTPError as error:
        with error:
            assert error.code == status
            headers = error.headers
    return headers


@pytest.mark.parametrize(("path", "status"), [("/", 200), ("/missing", 404)])
def test_every_response_carries_the_policy_once(address: str, path: str, status: int) -> None:
    """A page and an error page have each header once, with the value of the policy."""
    headers = _headers(address, path, status)
    assert {name: headers.get_all(name) for name in SECURITY_HEADERS} == {
        name: [value] for name, value in SECURITY_HEADERS.items()
    }


def test_the_policy_replaces_only_its_own_headers(address: str) -> None:
    """The weaker framing rule of the page is gone, its other headers stay."""
    headers = _headers(address, "/", 200)
    assert headers.get_all("X-Frame-Options") == ["DENY"]
    assert headers["X-Own"] == "kept"
    assert headers["Content-Type"] == "text/plain; charset=utf-8"


def test_websocket_traffic_passes_unchanged(address: str) -> None:
    """The dashboard talks to its page through a WebSocket."""
    with connect(f"ws://{address}/echo", open_timeout=600) as websocket:
        websocket.send("state")
        assert websocket.recv(timeout=600) == "state"


def test_the_policy_refuses_other_sources_and_framing() -> None:
    """The four headers keep the values that SECURITY.md describes."""
    assert set(SECURITY_HEADERS) == {
        "Content-Security-Policy",
        "Referrer-Policy",
        "X-Content-Type-Options",
        "X-Frame-Options",
    }
    policy = SECURITY_HEADERS["Content-Security-Policy"]
    assert policy.startswith("default-src 'self'; ")
    assert "object-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert SECURITY_HEADERS["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({}, "security headers must not be empty"),
        ({" ": "DENY"}, "security header names must be non-empty"),
        ({"X-Test": " "}, "security header 'X-Test' must have a non-empty value"),
    ],
)
def test_a_policy_without_effect_is_refused(headers: dict[str, str], message: str) -> None:
    """An empty policy, a blank name and a blank value stop the server at its start."""
    with pytest.raises(ValueError, match=message):
        SecurityHeadersMiddleware(Starlette(), headers)


def test_a_later_change_of_the_mapping_has_no_effect() -> None:
    """The policy is read once, when the server starts."""
    headers = {"X-Frame-Options": "DENY"}
    app = Starlette(
        routes=[Route("/", _page)],
        middleware=[Middleware(SecurityHeadersMiddleware, headers=headers)],
    )
    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        address = f"127.0.0.1:{listener.getsockname()[1]}"
        assert _headers(address, "/", 200)["X-Frame-Options"] == "DENY"
        headers["X-Frame-Options"] = "SAMEORIGIN"
        assert _headers(address, "/", 200)["X-Frame-Options"] == "DENY"
        server.should_exit = True
        thread.join(timeout=600)
    assert not thread.is_alive()

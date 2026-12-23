# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""Browser security headers for the responses of the dashboard server."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: Mapping[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "base-uri 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
        "connect-src 'self' ws: wss:; "
        "font-src 'self' data:"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def _encoded_items(headers: Mapping[str, str]) -> tuple[tuple[bytes, bytes], ...]:
    """Validate a header mapping and freeze it in the form that ASGI sends.

    Parameters
    ----------
    headers : Mapping[str, str]
        Header names and values.

    Returns
    -------
    tuple of tuple of bytes
        Pairs of a lower-case name and its value.

    Raises
    ------
    ValueError
        If the mapping is empty or contains blank names or values.
    """
    if not headers:
        raise ValueError("security headers must not be empty.")
    for name, value in headers.items():
        if not name.strip():
            raise ValueError("security header names must be non-empty.")
        if not value.strip():
            raise ValueError(f"security header {name!r} must have a non-empty value.")
    return tuple((n.lower().encode("latin-1"), v.encode("latin-1")) for n, v in headers.items())


class SecurityHeadersMiddleware:
    """ASGI middleware that puts a fixed header policy on every HTTP response.

    A header of the same name that the application set is replaced, so that no
    page can weaken the policy. WebSocket and lifespan traffic passes unchanged.

    Parameters
    ----------
    app : ASGIApp
        Application that answers the request.
    headers : Mapping[str, str]
        Policy to send, read once when the server starts.

    Raises
    ------
    ValueError
        If ``headers`` is empty or contains blank names or values.
    """

    def __init__(self, app: ASGIApp, headers: Mapping[str, str] = SECURITY_HEADERS) -> None:
        self.app = app
        self._policy = _encoded_items(headers)
        self._names = frozenset(name for name, _ in self._policy)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer one ASGI connection.

        Parameters
        ----------
        scope : Scope
            Description of the connection.
        receive : Receive
            Source of the client's messages.
        send : Send
            Sink of the server's messages.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                kept = [
                    pair
                    for pair in message.get("headers", ())
                    if pair[0].lower() not in self._names
                ]
                message = {**message, "headers": [*kept, *self._policy]}
            await send(message)

        await self.app(scope, receive, send_with_policy)


__all__ = ["SECURITY_HEADERS", "SecurityHeadersMiddleware"]

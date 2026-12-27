# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — WebSocket Phase Stream Tests
"""Tests of the WebSocket phase stream: a real server and real clients on loopback."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from scpn_fusion.phase import ws_phase_stream
from scpn_fusion.phase.realtime_monitor import RealtimeMonitor
from scpn_fusion.phase.ws_phase_stream import PhaseStreamServer

PATIENCE = 600.0
"""Seconds a step may take on a loaded machine before the test gives up."""
TOKEN = "héslo-λ"


def make_monitor(psi_driver: float = 0.0) -> RealtimeMonitor:
    """Return a small deterministic phase monitor."""
    return RealtimeMonitor.from_paper27(L=4, N_per=10, zeta_uniform=0.5, psi_driver=psi_driver)


@pytest.fixture(scope="module", autouse=True)
def _loaded_solver() -> None:
    """Load what the first tick of a process loads, which can take many seconds."""
    make_monitor().tick()


def free_port(host: str = "127.0.0.1") -> int:
    """Return a port of the loopback interface that nothing uses."""
    with socket.socket() as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def run(steps: Callable[[], Coroutine[Any, Any, None]]) -> None:
    """Run the steps of one test and end them when they hang."""

    async def limited() -> None:
        await asyncio.wait_for(steps(), 4 * PATIENCE)

    asyncio.run(limited())


@dataclass
class Served:
    """A running stream: its address and the task that serves it."""

    port: int
    task: asyncio.Task[None]

    def client(self, authorization: str | None = None) -> connect:
        """Return a connection to the stream, with an ``Authorization`` header if given."""
        headers = None if authorization is None else {"Authorization": authorization}
        address = f"ws://127.0.0.1:{self.port}"
        return connect(address, additional_headers=headers, max_queue=None)


async def listening(host: str, port: int, ended: Callable[[], bool]) -> None:
    """Wait until the server accepts connections or has ended."""
    deadline = time.monotonic() + PATIENCE
    while not ended():
        try:
            _, writer = await asyncio.open_connection(host, port)
        except OSError:
            assert time.monotonic() < deadline, "the server never listened"
            await asyncio.sleep(0.02)
            continue
        writer.close()
        return


@contextlib.asynccontextmanager
async def serving(server: PhaseStreamServer, host: str = "127.0.0.1") -> AsyncIterator[Served]:
    """Serve a phase stream on a free port for the length of the block."""
    port = free_port()
    task = asyncio.create_task(server.serve(host, port))
    try:
        await listening("127.0.0.1", port, task.done)
        yield Served(port, task)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def until(met: Callable[[], bool]) -> None:
    """Wait until a condition on the served monitor holds."""
    deadline = time.monotonic() + PATIENCE
    while not met():
        assert time.monotonic() < deadline, "the condition was never met"
        await asyncio.sleep(0.005)


async def frame(client: ClientConnection) -> dict[str, Any]:
    """Return the next snapshot a client is sent."""
    snapshot = json.loads(await asyncio.wait_for(client.recv(), PATIENCE))
    assert isinstance(snapshot, dict)
    return snapshot


async def command(client: ClientConnection, **fields: object) -> None:
    """Send one command."""
    await client.send(json.dumps(fields))


async def close_code(client: ClientConnection) -> int:
    """Read until the server ends the connection and return the code it gives."""
    with pytest.raises(ConnectionClosed) as ended:
        while True:
            await asyncio.wait_for(client.recv(), PATIENCE)
    assert ended.value.rcvd is not None
    return ended.value.rcvd.code


def test_every_client_receives_the_snapshots_of_the_monitor() -> None:
    """Two clients are sent the ticks; without a client the monitor stands still."""

    async def steps() -> None:
        async with serving(PhaseStreamServer(monitor=make_monitor())) as served:
            await asyncio.sleep(0.2)  # nobody listens, so no tick is lost
            async with served.client() as first:
                opening = await frame(first)
                assert opening["tick"] == 1
                assert opening["R_global"] == make_monitor().tick()["R_global"]
                async with served.client() as second:
                    ticks = [(await frame(second))["tick"] for _ in range(3)]
                    assert ticks == list(range(ticks[0], ticks[0] + 3))

    run(steps)


def test_stream_outlives_clients_that_leave() -> None:
    """Clients that close, or vanish without a word, never end the stream of another."""

    async def steps() -> None:
        async with serving(PhaseStreamServer(monitor=make_monitor())) as served:

            async def visit(vanish: bool) -> None:
                for _ in range(8):
                    async with served.client() as guest:
                        await frame(guest)
                        if vanish:
                            guest.transport.abort()

            async with served.client() as staying:
                await asyncio.gather(*(visit(vanish=number % 2 == 0) for number in range(8)))
                before = (await frame(staying))["tick"]
                assert (await frame(staying))["tick"] == before + 1
            assert not served.task.done()
            async with served.client() as late:
                assert (await frame(late))["tick"] > before

    run(steps)


async def silent_client(port: int) -> ClientConnection:
    """Connect a client that takes one frame from its socket and then no more.

    The kernel sizes the send buffer of the server by the length of a segment. With the
    segments of the loopback interface it holds megabytes, and a loaded machine needs
    minutes to fill it; with short ones a few frames are enough.
    """
    line = socket.socket()
    line.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    line.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, 536)
    line.setblocking(False)
    await asyncio.get_running_loop().sock_connect(line, ("127.0.0.1", port))
    return await connect(f"ws://127.0.0.1:{port}", sock=line, max_queue=1, ping_interval=None)


def test_a_client_that_does_not_read_holds_up_nobody(caplog: pytest.LogCaptureFixture) -> None:
    """The others keep their frames, and the silent one is disconnected in the end."""

    async def steps() -> None:
        monitor = RealtimeMonitor.from_paper27(L=128, N_per=1, zeta_uniform=0.5)
        server = PhaseStreamServer(monitor=monitor, tick_interval_s=0.0, slow_client_timeout_s=0.5)
        async with serving(server) as served, served.client() as reading:
            silent = await silent_client(served.port)
            deadline = time.monotonic() + PATIENCE
            while "does not read" not in caplog.text:
                assert time.monotonic() < deadline, "the silent client was never disconnected"
                await frame(reading)
            before = (await frame(reading))["tick"]
            assert (await frame(reading))["tick"] == before + 1
            silent.transport.abort()

    run(steps)


def test_commands_change_the_monitor_and_stop_the_stream() -> None:
    """The commands set the driver and the gain, and ``stop`` ends the server."""

    async def steps() -> None:
        monitor = make_monitor()
        async with serving(PhaseStreamServer(monitor=monitor)) as served, served.client() as client:
            await command(client, action="set_psi", value=0.5)
            await command(client, action="set_pac_gamma", value=3)
            await until(lambda: monitor.psi_driver == 0.5 and monitor.pac_gamma == 3.0)
            await command(client, action="stop")
            await asyncio.wait_for(served.task, PATIENCE)

    run(steps)


@pytest.mark.parametrize(("fields", "seed"), [({"seed": 99}, 99), ({}, 42)])
def test_reset_starts_again_from_the_seed(fields: dict[str, int], seed: int) -> None:
    """After a reset the ticks count from one with the phases of the seed, by default 42."""

    async def steps() -> None:
        expected = make_monitor()
        expected.reset(seed=seed)
        async with (
            serving(PhaseStreamServer(monitor=make_monitor())) as served,
            served.client() as client,
        ):
            while (await frame(client))["tick"] < 2:
                pass
            await command(client, action="reset", **fields)
            while (snapshot := await frame(client))["tick"] != 1:
                pass
            assert snapshot["R_global"] == expected.tick()["R_global"]

    run(steps)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not-json", id="no-json"),
        pytest.param('["not", "a", "dict"]', id="no-object"),
        pytest.param(b"\xff\xfe\xfd", id="no-utf-8"),
        pytest.param("[" * 200_000, id="nested-too-deep"),
        pytest.param('{"action": "set_psi", "value": ' + "1" * 5_000 + "}", id="too-many-digits"),
        pytest.param('{"action": "unknown"}', id="unknown-command"),
        pytest.param('{"action": "set_psi"}', id="no-value"),
        pytest.param('{"action": "set_psi", "value": NaN}', id="nan"),
        pytest.param('{"action": "set_psi", "value": Infinity}', id="infinity"),
        pytest.param('{"action": "set_psi", "value": 25.0}', id="above-the-bound"),
        pytest.param('{"action": "set_psi", "value": -25.0}', id="below-the-bound"),
        pytest.param('{"action": "set_psi", "value": "boom"}', id="text"),
        pytest.param('{"action": "set_psi", "value": true}', id="truth-value"),
        pytest.param('{"action": "set_pac_gamma", "value": 1e9}', id="gain-above-the-bound"),
        pytest.param('{"action": "reset", "seed": "x"}', id="seed-text"),
        pytest.param('{"action": "reset", "seed": -1}', id="seed-negative"),
        pytest.param('{"action": "reset", "seed": 1.5}', id="seed-fraction"),
        pytest.param('{"action": "reset", "seed": true}', id="seed-truth-value"),
        pytest.param('{"action": "reset", "seed": null}', id="seed-null"),
    ],
)
def test_hostile_payloads_change_nothing(payload: str | bytes) -> None:
    """A malformed payload leaves monitor and connection alone; the next command works."""

    async def steps() -> None:
        monitor = make_monitor(psi_driver=0.25)
        gain = monitor.pac_gamma
        server = PhaseStreamServer(monitor=monitor, command_value_bound=10.0)
        async with serving(server) as served, served.client() as client:
            tick = (await frame(client))["tick"]
            await client.send(payload)
            await command(client, action="set_psi", value=1.5)
            while monitor.psi_driver != 1.5:
                assert monitor.psi_driver == 0.25
                assert (await frame(client))["tick"] == (tick := tick + 1)  # and no reset
            assert monitor.pac_gamma == gain

    run(steps)


def test_a_client_without_the_token_is_sent_nothing() -> None:
    """Frames start with the authorisation, not with the connection."""

    async def steps() -> None:
        server = PhaseStreamServer(monitor=make_monitor(), auth_token=TOKEN)
        async with serving(server) as served, served.client() as silent, served.client() as member:
            await command(member, action="auth", token=TOKEN)
            for _ in range(20):  # each tick reaches every client that is let in
                await frame(member)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(silent.recv(), 0.2)
            await command(silent, action="auth", token=TOKEN)
            assert (await frame(silent))["tick"] > 20

    run(steps)


def test_the_bearer_header_authorises() -> None:
    """A client with the token in its opening handshake may command at once."""

    async def steps() -> None:
        monitor = make_monitor()
        server = PhaseStreamServer(monitor=monitor, auth_token="secret")
        async with serving(server) as served, served.client("Bearer secret") as client:
            await frame(client)
            await command(client, action="set_psi", value=0.5)
            await until(lambda: monitor.psi_driver == 0.5)

    run(steps)


@pytest.mark.parametrize(
    "authorization", [None, "Token secret", "Bearer   ", "Bearer secre", "Bearer Secret"]
)
def test_a_wrong_header_does_not_authorise(authorization: str | None) -> None:
    """Without the right header the first command ends the connection."""

    async def steps() -> None:
        monitor = make_monitor()
        server = PhaseStreamServer(monitor=monitor, auth_token="secret")
        async with serving(server) as served, served.client(authorization) as client:
            await command(client, action="set_psi", value=0.5)
            assert await close_code(client) == 1008
            assert monitor.psi_driver == 0.0

    run(steps)


@pytest.mark.parametrize(
    "fields",
    [
        {"action": "auth"},
        {"action": "auth", "token": 42},
        {"action": "auth", "token": "heslo-l"},
        {"action": "set_psi", "token": TOKEN, "value": 0.5},
    ],
)
def test_a_wrong_first_message_does_not_authorise(fields: dict[str, object]) -> None:
    """Only the ``auth`` command with exactly the token lets a client in."""

    async def steps() -> None:
        monitor = make_monitor()
        server = PhaseStreamServer(monitor=monitor, auth_token=TOKEN)
        async with serving(server) as served, served.client() as client:
            await command(client, **fields)
            assert await close_code(client) == 1008
            assert monitor.psi_driver == 0.0

    run(steps)


def test_the_token_is_only_compared_in_constant_time() -> None:
    """The token is only asked for ``None``; ``hmac.compare_digest`` decides the rest."""
    tree = ast.parse(inspect.getsource(ws_phase_stream))
    seen = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and "auth_token" in ast.dump(node):
            seen += 1
            assert all(isinstance(it, (ast.Is, ast.IsNot)) for it in node.ops), node.lineno
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert seen
    assert "compare_digest" in {call.attr for call in calls if isinstance(call, ast.Attribute)}


def test_a_client_above_the_command_rate_is_closed() -> None:
    """The second command within a second ends the connection of a limited client."""

    async def steps() -> None:
        monitor = make_monitor()
        server = PhaseStreamServer(monitor=monitor, max_command_messages_per_second=1)
        async with serving(server) as served, served.client() as client:
            await client.send('{"action": "set_psi", "value": 0.1}')
            await client.send('{"action": "set_psi", "value": 0.2}')
            assert await close_code(client) == 1008
            assert monitor.psi_driver == 0.1

    run(steps)


@pytest.mark.parametrize(
    ("limits", "named"),
    [
        ({"max_command_messages_per_second": 0}, "max_command_messages_per_second"),
        ({"command_value_bound": 0.0}, "command_value_bound"),
        ({"command_value_bound": float("inf")}, "command_value_bound"),
        ({"slow_client_timeout_s": 0.0}, "slow_client_timeout_s"),
        ({"slow_client_timeout_s": float("nan")}, "slow_client_timeout_s"),
    ],
)
def test_limits_that_limit_nothing_are_refused(limits: dict[str, Any], named: str) -> None:
    """The server does not start with a rate or a bound that is no limit."""
    with pytest.raises(ValueError, match=named):
        PhaseStreamServer(monitor=make_monitor(), **limits)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.1", "example.org"])
def test_exposed_hosts_need_a_token(host: str) -> None:
    """Without a token, or with an empty one, only loopback is served."""

    async def steps() -> None:
        server = PhaseStreamServer(monitor=make_monitor(), auth_token="")
        with pytest.raises(ValueError, match="SCPN_PHASE_STREAM_TOKEN"):
            await asyncio.wait_for(server.serve(host, free_port()), PATIENCE)

    run(steps)


def test_a_token_opens_an_exposed_host() -> None:
    """With a token the stream serves on all interfaces."""

    async def steps() -> None:
        server = PhaseStreamServer(monitor=make_monitor(), auth_token=TOKEN)
        async with serving(server, "0.0.0.0") as served, served.client() as client:
            await command(client, action="auth", token=TOKEN)
            await frame(client)

    run(steps)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_need_no_token(host: str) -> None:
    """Loopback names are served; a machine without IPv6 only lacks the address."""

    async def steps() -> None:
        port = free_port()
        server = PhaseStreamServer(monitor=make_monitor(), auth_token="")
        task = asyncio.create_task(server.serve(host, port))
        await listening(host, port, task.done)
        ended = task.exception() if task.done() else None
        assert ended is None or (host == "::1" and isinstance(ended, OSError))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    run(steps)


def python(code: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """Run code in an interpreter of its own with added environment variables."""
    setup = (
        "import asyncio, sys\n"
        "from scpn_fusion.phase.realtime_monitor import RealtimeMonitor\n"
        "from scpn_fusion.phase.ws_phase_stream import PhaseStreamServer\n"
        "monitor = RealtimeMonitor.from_paper27(L=2, N_per=4)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", setup + code],
        env={**os.environ, **variables},
        capture_output=True,
        text=True,
        timeout=4 * PATIENCE,
        check=False,
    )


@pytest.mark.parametrize(("value", "token"), [("from-env", "'from-env'"), ("", "None")])
def test_the_token_comes_from_the_environment(value: str, token: str) -> None:
    """The variable gives the token when the caller names none; empty means none."""
    shown = python(
        "print(repr(PhaseStreamServer(monitor=monitor).auth_token))", SCPN_PHASE_STREAM_TOKEN=value
    )
    assert shown.stdout.strip() == token, shown.stderr


def test_a_missing_websockets_package_is_named() -> None:
    """Without the package the server says what to install."""
    ended = python(
        "sys.modules['websockets'] = None\nasyncio.run(PhaseStreamServer(monitor=monitor).serve())"
    )
    assert ended.returncode == 1
    assert ended.stderr.strip().endswith("ImportError: pip install 'websockets>=13'")


def certificate(folder: Path) -> tuple[Path, Path]:
    """Create a certificate for ``localhost`` that signs itself, and its key."""
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"]
        + ["-nodes", "-days", "1", "-subj", "/CN=localhost"]
        + ["-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
        timeout=PATIENCE,
    )
    return cert, key


def test_the_command_line_serves_what_it_is_told(tmp_path: Path) -> None:
    """Every option reaches the monitor, the server or the TLS context."""
    cert, key = certificate(tmp_path)
    port = free_port()
    options = f"--host localhost --port {port} --layers 3 --n-per 4 --zeta 0.7 --psi 0.2"
    options += " --tick-interval 0.02 --auth-token-env SCPN_NO_SUCH_TOKEN --max-command-rate 5"
    options += f" --tls-cert {cert} --tls-key {key}"
    trusting = ssl.create_default_context(cafile=str(cert))
    expected = RealtimeMonitor.from_paper27(L=3, N_per=4, zeta_uniform=0.7, psi_driver=0.2).tick()

    def client(context: ssl.SSLContext) -> connect:
        return connect(f"wss://localhost:{port}", ssl=context)

    def limited(ciphers: str) -> ssl.SSLContext:
        context = ssl.create_default_context(cafile=str(cert))
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        context.set_ciphers(ciphers)
        return context

    async def steps() -> None:
        await listening("localhost", port, lambda: not thread.is_alive())
        started = time.monotonic()
        async with client(trusting) as limited_client:
            opening = await frame(limited_client)
            for name in ("tick", "R_layer", "Psi_global"):
                assert opening[name] == expected[name]
            while (await frame(limited_client))["tick"] < 6:
                pass
            assert time.monotonic() - started >= 5 * 0.02
            for _ in range(6):
                await command(limited_client, action="unknown")
            assert await close_code(limited_client) == 1008
        with pytest.raises((ssl.SSLError, ConnectionResetError)):  # a suite in CBC mode
            await client(limited("ECDHE-ECDSA-AES128-SHA256"))
        async with client(limited("ECDHE-ECDSA-AES128-GCM-SHA256")) as last:
            await command(last, action="stop")
            await last.wait_closed()

    thread = threading.Thread(target=ws_phase_stream.main, args=(options.split(),), daemon=True)
    thread.start()
    run(steps)
    thread.join(PATIENCE)
    assert not thread.is_alive()


def test_the_command_line_serves_plain_text_on_loopback_by_default() -> None:
    """Without TLS options and a host the stream is plain and on 127.0.0.1."""
    port = free_port()
    options = ["--port", str(port), "--auth-token-env", "SCPN_NO_SUCH_TOKEN"]

    async def steps() -> None:
        await listening("127.0.0.1", port, lambda: not thread.is_alive())
        async with connect(f"ws://127.0.0.1:{port}", max_queue=None) as client:
            assert len((await frame(client))["R_layer"]) == 16
            await command(client, action="stop")
            await client.wait_closed()

    thread = threading.Thread(target=ws_phase_stream.main, args=(options,), daemon=True)
    thread.start()
    run(steps)
    thread.join(PATIENCE)
    assert not thread.is_alive()


@pytest.mark.parametrize(
    ("options", "named"),
    [
        (["--tls-cert", "cert.pem"], "Both --tls-cert and --tls-key"),
        (["--tls-key", "key.pem"], "Both --tls-cert and --tls-key"),
        (["--tls-cert", "no.pem", "--tls-key", "no.key"], "must exist"),
    ],
)
def test_the_command_line_refuses_half_a_tls_setting(options: list[str], named: str) -> None:
    """A certificate without its key, or without a file, never means plain text."""
    with pytest.raises(ValueError, match=named):
        ws_phase_stream.main(options)

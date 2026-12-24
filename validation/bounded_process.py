# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — program runs with a time limit
"""Run a program with a time limit that also ends what the program started."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

GRACE_S = 5.0
"""Seconds in which a program may end its own helpers after the limit."""


class TimeLimitReached(Exception):
    """The time limit ended a program.

    Attributes
    ----------
    timeout
        Limit in seconds.
    output, errors
        What the program had written until then; empty when a process that left the
        session still holds the pipes.
    """

    def __init__(self, timeout: float, output: str, errors: str) -> None:
        super().__init__(f"the program was ended after {timeout} s")
        self.timeout = timeout
        self.output = output
        self.errors = errors


def _running(session: int) -> list[int]:
    """Return the processes of a session that still run."""
    found = []
    for entry in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            state, _parent, _group, own = entry.read_bytes().rpartition(b")")[2].split()[:4]
            if int(own) == session and state != b"Z":
                found.append(int(entry.parent.name))
    return found


def _end(program: subprocess.Popen[str]) -> None:
    """Ask a program to end, then kill what is left of its session."""
    program.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + GRACE_S
    while (left := _running(program.pid)) and time.monotonic() < deadline:
        time.sleep(0.05)
    for pid in left:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    program.kill()


def run_bounded(
    command: Sequence[str],
    *,
    timeout: float,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a program and leave no process of it behind when the limit ends it.

    ``subprocess.run`` ends only the program itself. An MPI launcher ended that way
    leaves its ranks running, each in a process group of its own. Here the program
    leads a session: it is asked to end first, and what is left of the session after
    ``GRACE_S`` seconds is killed. Without ``/proc`` only the program itself is ended.

    Parameters
    ----------
    command
        Program and arguments.
    timeout
        Limit in seconds.
    cwd
        Working directory of the program; by default that of this process.
    env
        Environment of the program; by default that of this process.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit status and output.

    Raises
    ------
    TimeLimitReached
        When the limit ended the program.
    """
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as program:
        try:
            output, errors = program.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _end(program)
            output = errors = ""
            with contextlib.suppress(subprocess.TimeoutExpired):
                output, errors = program.communicate(timeout=GRACE_S)
            raise TimeLimitReached(timeout, output, errors) from None
        except BaseException:
            _end(program)
            raise
    return subprocess.CompletedProcess(command, program.returncode, output, errors)

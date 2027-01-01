# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — program runs with a time limit, tests
"""A program that reaches its time limit takes everything it started with it."""

from __future__ import annotations

import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from validation.benchmark_production_decomposition_contract import MPI_LAUNCHER_ENVIRONMENT
from validation.bounded_process import TimeLimitReached, run_bounded

pytestmark = pytest.mark.skipif(not Path("/proc/self").exists(), reason="needs /proc")

HELPER = """
import os, pathlib, sys, time
pathlib.Path(sys.argv[1], str(os.getpid())).touch()
time.sleep(600)
"""
STARTS_HELPERS = """
import subprocess, sys, time
print("begun", flush=True)
print("warned", file=sys.stderr, flush=True)
for _ in range(3):
    subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]], process_group=0)
time.sleep(600)
"""
LETS_ONE_LEAVE = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]], start_new_session=True)
time.sleep(600)
"""
ENDS_ITSELF = """
import pathlib, signal, sys, time
def end(number, frame):
    pathlib.Path(sys.argv[1], "ended").touch()
    raise SystemExit(3)
signal.signal(signal.SIGTERM, end)
pathlib.Path(sys.argv[1], "ready").touch()
time.sleep(600)
"""


def numbers(folder: Path, count: int) -> list[int]:
    """Return the process numbers that the helpers wrote down."""
    found = sorted(int(entry.name) for entry in folder.iterdir())
    assert len(found) == count, "the helpers had not started when the limit came"
    return found


def gone(pids: list[int]) -> bool:
    """Wait until none of the processes runs any more."""
    deadline = time.monotonic() + 600
    while any(Path(f"/proc/{pid}").exists() for pid in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_a_program_within_the_limit_returns_its_result(tmp_path: Path) -> None:
    """Status, outputs, environment and working directory are those asked for."""
    code = "import os, sys; print(os.environ['WORD']); print(os.getcwd(), file=sys.stderr); sys.exit(4)"
    command = [sys.executable, "-c", code]
    ended = run_bounded(command, timeout=600, cwd=tmp_path, env={**os.environ, "WORD": "yes"})
    assert (ended.args, ended.returncode) == (command, 4)
    assert (ended.stdout, ended.stderr) == ("yes\n", f"{tmp_path.resolve()}\n")


def test_the_limit_ends_helpers_in_groups_of_their_own(tmp_path: Path) -> None:
    """Helpers that the program abandons are killed after the time of grace."""
    with pytest.raises(TimeLimitReached) as ended:
        run_bounded([sys.executable, "-c", STARTS_HELPERS, HELPER, str(tmp_path)], timeout=10)
    assert ended.value.timeout == 10
    assert (ended.value.output, ended.value.errors) == ("begun\n", "warned\n")
    assert gone(numbers(tmp_path, 3))


def test_an_interrupted_run_leaves_nothing_behind(tmp_path: Path) -> None:
    """Ctrl+C does not reach a program in another session, so the run ends it.

    A shell without job control starts a background command with this signal ignored,
    and Python keeps that; the test takes the handler of an interactive start.
    """

    def interrupt() -> None:
        while len(list(tmp_path.iterdir())) < 3:
            time.sleep(0.05)
        signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)

    inherited = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Thread(target=interrupt, daemon=True).start()
        with pytest.raises(KeyboardInterrupt):
            run_bounded([sys.executable, "-c", STARTS_HELPERS, HELPER, str(tmp_path)], timeout=600)
    finally:
        signal.signal(signal.SIGINT, inherited)
    assert gone(numbers(tmp_path, 3))


def test_a_process_that_left_does_not_hold_the_caller(tmp_path: Path) -> None:
    """A helper in a session of its own is beyond reach, but the limit still counts."""
    with pytest.raises(TimeLimitReached) as ended:
        run_bounded([sys.executable, "-c", LETS_ONE_LEAVE, HELPER, str(tmp_path)], timeout=10)
    (left,) = numbers(tmp_path, 1)
    os.kill(left, signal.SIGKILL)
    assert (ended.value.timeout, ended.value.output) == (10, "")
    assert gone([left])


def test_a_program_may_end_in_order(tmp_path: Path) -> None:
    """The program is asked first and can still write what it has to."""
    with pytest.raises(TimeLimitReached):
        run_bounded([sys.executable, "-c", ENDS_ITSELF, str(tmp_path)], timeout=10)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["ended", "ready"]


@pytest.mark.skipif(shutil.which("mpiexec") is None, reason="no MPI launcher is installed")
def test_the_limit_leaves_no_rank_behind(tmp_path: Path) -> None:
    """The ranks of a real launcher end with it, also where it has fewer places than ranks."""
    # Open MPI up to version 4 reads the first name, version 5 the second one.
    places = {"OMPI_MCA_orte_set_default_slots": "2", "PRTE_MCA_prte_set_default_slots": "2"}
    environment = {**os.environ, **places, **MPI_LAUNCHER_ENVIRONMENT}
    command = ["mpiexec", "-n", "4", sys.executable, "-c", HELPER, str(tmp_path)]
    with pytest.raises(TimeLimitReached):
        run_bounded(command, timeout=15, env=environment)
    assert gone(numbers(tmp_path, 4))

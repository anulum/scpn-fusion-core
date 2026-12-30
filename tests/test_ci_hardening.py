# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — CI supply-chain hardening contract tests
"""The hosted workflows keep their supply-chain hardening.

Every job that runs on a runner starts with the pinned egress-hardening step.
The supply-chain scan checks every dependency lock against the OSV database and
runs the repository's own Semgrep rules in a container pinned by digest and
without network. Each OSV exception mirrors an exception that cargo-audit or
every pip-audit command accepts, and expires on a fixed date. Pull requests get a
dependency review. A workflow that drops any of these fails here before it reaches
CI.
"""

from __future__ import annotations

import datetime
import posixpath
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
HARDEN = re.compile(r"^step-security/harden-runner@[0-9a-f]{40}$")
DEPENDENCY_REVIEW = re.compile(r"^actions/dependency-review-action@[0-9a-f]{40}$")
SEMGREP_IMAGE = re.compile(r"docker\.io/semgrep/semgrep:[0-9.]+@sha256:[0-9a-f]{64}")
CARGO_LOCKS = (
    "scpn-fusion-rs/Cargo.lock",
    "scpn-fusion-rs/fuzz/Cargo.lock",
    "validation/reference_data/rustbca.Cargo.lock",
)
PIP_AUDIT = re.compile(r"^(?:python -m pip_audit|pip-audit) .+$", re.MULTILINE)
IGNORED_ADVISORY = re.compile(r"--ignore-vuln[ =](\S+)")
OSV_SCANNER_MIN_GO = (1, 27, 3)
"""osv-scanner v2.8.1 refuses older Go, and setup-go pins GOTOOLCHAIN=local."""


def load(path: Path) -> dict[str, Any]:
    """Return one workflow as a mapping.

    Parameters
    ----------
    path
        Workflow file.

    Returns
    -------
    dict[str, Any]
        The parsed workflow.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), path.name
    return data


def runner_jobs() -> list[tuple[str, str, list[dict[str, Any]]]]:
    """Return every job that runs steps on a runner.

    Returns
    -------
    list[tuple[str, str, list[dict[str, Any]]]]
        Workflow file name, job id and the job's steps.
    """
    jobs = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in load(path)["jobs"].items():
            if "steps" in job:
                jobs.append((path.name, job_id, job["steps"]))
    return jobs


def scan_steps() -> list[dict[str, Any]]:
    """Return the steps of the supply-chain scan job.

    Returns
    -------
    list[dict[str, Any]]
        Steps of ``supply-chain-scan`` in the security audit.
    """
    steps = load(WORKFLOWS / "security-audit.yml")["jobs"]["supply-chain-scan"]["steps"]
    assert isinstance(steps, list)
    return steps


def scan_runs() -> str:
    """Return the run scripts of the supply-chain scan job, joined.

    Returns
    -------
    str
        Every ``run`` of the job.
    """
    return " ".join(str(step.get("run", "")) for step in scan_steps())


@pytest.mark.parametrize(("workflow", "job", "steps"), runner_jobs())
def test_every_job_starts_with_pinned_egress_hardening(
    workflow: str, job: str, steps: list[dict[str, Any]]
) -> None:
    """The first step of every runner job is the SHA-pinned harden-runner."""
    first = steps[0]
    assert HARDEN.match(first.get("uses", "")), f"{workflow}:{job}"
    assert first["with"]["egress-policy"] in {"audit", "block"}


def test_every_job_installs_the_rust_release_that_cargo_takes() -> None:
    """The checkout names the release; two jobs need another one and say so at each call.

    Cargo follows ``rust-toolchain.toml`` in every directory of the checkout. A job
    that installs another release would leave it unused and fetch the named one.
    """
    pin = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]
    installed = {
        (workflow, job): step.get("with", {}).get("toolchain", "stable")
        for workflow, job, steps in runner_jobs()
        for step in steps
        if step.get("uses", "").startswith("dtolnay/rust-toolchain@")
    }
    others = {place: name for place, name in installed.items() if name != pin["channel"]}
    assert len(installed) > len(others)
    assert others == {
        ("ci-rust-fuzz.yml", "rust-fuzz"): "nightly",
        ("rustbca.yml", "reference-runtime"): "1.98.1",
    }
    called = {
        workflow: [
            line
            for step in steps
            for line in str(step.get("run", "")).splitlines()
            if re.search(r"\bcargo |rustup which", line)
            and step.get("env", {}).get("RUSTUP_TOOLCHAIN") != others[workflow, job]
        ]
        for workflow, job, steps in runner_jobs()
        if (workflow, job) in others
    }
    assert called["ci-rust-fuzz.yml"]
    assert all("cargo +nightly " in line for line in called["ci-rust-fuzz.yml"])
    assert called["rustbca.yml"]
    assert all("rustup which --toolchain 1.98.1 " in line for line in called["rustbca.yml"])


def test_the_oldest_rust_release_is_named_once_and_compiled() -> None:
    """Every crate takes the oldest release from the workspace, and a job compiles with it."""
    workspace = tomllib.loads((ROOT / "scpn-fusion-rs" / "Cargo.toml").read_text(encoding="utf-8"))[
        "workspace"
    ]
    oldest = workspace["package"]["rust-version"]
    for member in workspace["members"]:
        manifest = ROOT / "scpn-fusion-rs" / member / "Cargo.toml"
        crate = tomllib.loads(manifest.read_text(encoding="utf-8"))
        assert crate["package"]["rust-version"] == {"workspace": True}, member
    steps = next(steps for name, _, steps in runner_jobs() if name == "ci-rust-tests.yml")
    lines = [line for step in steps for line in str(step.get("run", "")).splitlines()]
    assert f"rustup toolchain install {oldest}.0 --profile minimal" in lines
    check = f"cargo +{oldest}.0 check --workspace --all-targets --all-features --locked"
    assert check in lines
    for text in ("README.md", "CONTRIBUTING.md"):
        assert oldest in (ROOT / text).read_text(encoding="utf-8"), text


def test_osv_scan_covers_every_lock() -> None:
    """The OSV scan names every requirements lock and every lock of another language."""
    runs = scan_runs()
    assert "osv-scanner" in runs
    assert "--config osv-scanner.toml" in runs
    requirements = sorted(
        path.relative_to(ROOT).as_posix() for path in (ROOT / "requirements").glob("*.txt")
    )
    assert requirements
    for lock in requirements:
        assert f"-L requirements.txt:{lock} " in runs + " ", lock
    for lock in CARGO_LOCKS:
        assert (ROOT / lock).is_file(), lock
        assert f"-L Cargo.lock:{lock} " in runs + " ", lock
    tracked = subprocess.run(
        ["git", "ls-files", "*Cargo.lock", "*go.mod", "*package-lock.json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    named = re.findall(r"-L (?:Cargo\.lock|go\.mod|package-lock\.json):(\S+)", runs)
    assert sorted(named) == sorted(tracked)


def test_osv_and_cargo_audit_scan_the_same_cargo_locks() -> None:
    """The OSV scan and the required cargo-audit matrix cover the same Cargo locks."""
    policy = load(WORKFLOWS / "ci-dependency-policy.yml")
    matrix = policy["jobs"]["rust-audit"]["strategy"]["matrix"]["lock"]
    audited = sorted(posixpath.normpath(posixpath.join("scpn-fusion-rs", lock)) for lock in matrix)
    assert audited == sorted(CARGO_LOCKS)


def pip_audit_commands() -> list[str]:
    """Return every pip-audit command of the workflows.

    Returns
    -------
    list[str]
        One command line for each call.
    """
    return [
        command
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job in load(path)["jobs"].values()
        for step in job.get("steps", [])
        for command in PIP_AUDIT.findall(step.get("run", ""))
    ]


def test_osv_exceptions_mirror_the_other_audits_and_expire() -> None:
    """Every OSV ignore is one of cargo-audit or pip-audit, with a reason and an expiry."""
    osv = tomllib.loads((ROOT / "osv-scanner.toml").read_text(encoding="utf-8"))
    audit = tomllib.loads((ROOT / "scpn-fusion-rs/.cargo/audit.toml").read_text(encoding="utf-8"))
    commands = pip_audit_commands()
    assert len(commands) == 2
    python = [set(IGNORED_ADVISORY.findall(command)) for command in commands]
    assert all(accepted == python[0] for accepted in python)
    ignores = osv.get("IgnoredVulns", [])
    assert {entry["id"] for entry in ignores} == set(audit["advisories"]["ignore"]) | python[0]
    for entry in ignores:
        assert entry["reason"].strip(), entry["id"]
        assert isinstance(entry["ignoreUntil"], datetime.datetime), entry["id"]
    assert len({entry["id"] for entry in ignores}) == len(ignores)


def test_scan_job_go_meets_osv_scanner_minimum() -> None:
    """The scan job installs a Go new enough to build the pinned osv-scanner."""
    go = [
        step for step in scan_steps() if str(step.get("uses", "")).startswith("actions/setup-go@")
    ]
    assert len(go) == 1
    version = tuple(int(part) for part in str(go[0]["with"]["go-version"]).split("."))
    assert version >= OSV_SCANNER_MIN_GO


def test_semgrep_runs_local_rules_without_network() -> None:
    """Semgrep runs the local rules in a digest-pinned container with no network."""
    runs = scan_runs()
    assert SEMGREP_IMAGE.search(runs)
    assert "--network none" in runs
    assert "--config .semgrep.yml" in runs
    rules = yaml.safe_load((ROOT / ".semgrep.yml").read_text(encoding="utf-8"))["rules"]
    assert rules
    assert all(rule["severity"] == "ERROR" for rule in rules)


def test_pull_requests_get_a_dependency_review() -> None:
    """A standalone workflow reviews the dependency changes of pull requests."""
    workflow = load(WORKFLOWS / "dependency-review.yml")
    # YAML 1.1 reads the bare key ``on`` as the boolean true.
    triggers = {str(key): value for key, value in workflow.items()}.get("True", workflow.get("on"))
    assert triggers is not None
    assert "pull_request" in triggers
    steps = workflow["jobs"]["review"]["steps"]
    assert any(DEPENDENCY_REVIEW.match(str(step.get("uses", ""))) for step in steps)


def test_a_job_without_hardening_is_detected() -> None:
    """A job whose first step is not the hardening step fails the check."""
    steps = [{"uses": "actions/checkout@" + "0" * 40}]
    assert not HARDEN.match(steps[0].get("uses", ""))

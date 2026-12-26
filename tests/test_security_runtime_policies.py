# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Runtime security policy guards for deserialization and subprocess usage."""

from __future__ import annotations

import ast
import json
import resource
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tools.sanitize_scorecard_sarif import (
    PLACEHOLDER_URI,
    REPOSITORY_ANCHORS,
    ScorecardSarifError,
    main,
    sanitize_file,
    sanitize_scorecard_sarif,
)


ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "validation", "tools")


def _iter_python_files() -> list[Path]:
    """Enumerate maintained Python sources covered by the runtime security policies."""
    files: list[Path] = []
    for rel in SCAN_DIRS:
        base = ROOT / rel
        if not base.exists():
            continue
        files.extend(sorted(base.rglob("*.py")))
    return files


def test_numpy_load_always_disables_pickle() -> None:
    """Reject NumPy deserialization calls that permit or omit pickle loading."""
    violations: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "load":
                continue
            receiver = node.func.value
            is_numpy_call = (
                isinstance(receiver, ast.Name)
                and receiver.id == "np"
                or isinstance(receiver, ast.Name)
                and receiver.id == "numpy"
            )
            if not is_numpy_call:
                continue
            allow_kw = next((kw for kw in node.keywords if kw.arg == "allow_pickle"), None)
            if allow_kw is None:
                violations.append(f"{path}:{node.lineno} missing allow_pickle=False")
                continue
            if not isinstance(allow_kw.value, ast.Constant) or allow_kw.value.value is not False:
                violations.append(f"{path}:{node.lineno} allow_pickle must be False")
    assert not violations, "\n".join(violations)


def test_subprocess_calls_do_not_enable_shell_mode() -> None:
    """Reject shell-enabled subprocess execution in maintained Python sources."""
    violations: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {"run", "Popen"}:
                continue
            if not isinstance(node.func.value, ast.Name) or node.func.value.id != "subprocess":
                continue
            shell_kw = next((kw for kw in node.keywords if kw.arg == "shell"), None)
            if shell_kw is None:
                continue
            if isinstance(shell_kw.value, ast.Constant) and shell_kw.value.value is True:
                violations.append(f"{path}:{node.lineno} subprocess.{node.func.attr}(shell=True)")
    assert not violations, "\n".join(violations)


def test_security_and_sbom_workflows_are_warning_clean() -> None:
    """Scheduled security workflows configure Git and validate every SBOM."""
    security = (ROOT / ".github/workflows/security-audit.yml").read_text(encoding="utf-8")
    sbom = (ROOT / ".github/workflows/sbom.yml").read_text(encoding="utf-8")

    for workflow in (security, sbom):
        assert 'GIT_CONFIG_COUNT: "1"' in workflow
        assert "GIT_CONFIG_KEY_0: init.defaultBranch" in workflow
        assert "GIT_CONFIG_VALUE_0: main" in workflow
    assert "--no-validate" not in sbom
    assert "python tools/validate_cyclonedx_sbom.py" in sbom
    assert "python -m pytest -q tests/test_cyclonedx_sbom_validator.py" in sbom
    assert "artifacts/sbom-python.cdx.json" in sbom
    assert "artifacts/sbom-rust/*.cdx.json" in sbom


def test_every_checkout_workflow_configures_default_branch() -> None:
    """Every checkout is protected from Git's runner-local branch-name hint."""
    workflow_dir = ROOT / ".github/workflows"
    violations: list[str] = []
    for path in sorted(workflow_dir.glob("*.yml")):
        workflow = path.read_text(encoding="utf-8")
        if "uses: actions/checkout@" not in workflow:
            continue
        document = yaml.load(workflow, Loader=yaml.BaseLoader)
        for job_name, job in document["jobs"].items():
            for step in job.get("steps", []):
                if not step.get("uses", "").startswith("actions/checkout@"):
                    continue
                environment = document.get("env", {}) | job.get("env", {}) | step.get("env", {})
                for key, expected in {
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": "init.defaultBranch",
                    "GIT_CONFIG_VALUE_0": "main",
                }.items():
                    if environment.get(key) != expected:
                        violations.append(f"{path.name}/{job_name}: expected {key}={expected!r}")
    assert not violations, "\n".join(violations)


def _first_result(payload: dict[str, object]) -> dict[str, Any]:
    """Return the first SARIF result of the first run."""
    runs = cast(list[dict[str, Any]], payload["runs"])
    return cast(dict[str, Any], runs[0]["results"][0])


def _scorecard_sarif(rule_id: str, *locations: object) -> dict[str, object]:
    """Build a minimal SARIF document containing the requested rule and locations."""
    return {
        "version": "2.1.0",
        "runs": [{"results": [{"ruleId": rule_id, "locations": list(locations)}]}],
    }


def test_scorecard_sarif_maps_placeholder_and_preserves_real_location() -> None:
    """Repository findings gain a real anchor without changing real locations."""
    real_location = {"physicalLocation": {"artifactLocation": {"uri": "src/scpn_fusion/core.py"}}}
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    payload = _scorecard_sarif("VulnerabilitiesID", placeholder, real_location)

    assert sanitize_scorecard_sarif(payload) == 1
    result = _first_result(payload)
    locations = result["locations"]
    assert locations[0]["physicalLocation"]["artifactLocation"]["uri"] == "SECURITY.md"
    assert locations[1] == real_location
    assert result["properties"] == {
        "scpn.repositoryLevelAnchor": "SECURITY.md",
        "scpn.originalArtifactLocationUri": PLACEHOLDER_URI,
    }


@pytest.mark.parametrize(
    ("rule_id", "anchor"),
    [
        ("BranchProtectionID", "CONTRIBUTING.md"),
        ("CIIBestPracticesID", "README.md"),
        ("CITestsID", ".github/workflows/ci.yml"),
        ("CodeReviewID", "CONTRIBUTING.md"),
        ("DependencyUpdateToolID", ".github/dependabot.yml"),
        ("FuzzingID", "scpn-fusion-rs/fuzz/Cargo.toml"),
        ("LicenseID", "LICENSE"),
        ("MaintainedID", "CHANGELOG.md"),
        ("PackagingID", ".github/workflows/publish.yml"),
        ("SASTID", ".github/workflows/codeql.yml"),
        ("SecurityPolicyID", "SECURITY.md"),
        ("VulnerabilitiesID", "SECURITY.md"),
    ],
)
def test_scorecard_sarif_maps_each_check_without_a_file(rule_id: str, anchor: str) -> None:
    """A finding on the whole repository points to the existing file that its check is about."""
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    payload = _scorecard_sarif(rule_id, placeholder)

    assert sanitize_scorecard_sarif(payload) == 1
    result = _first_result(payload)
    assert result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == anchor
    assert (ROOT / anchor).is_file()


@pytest.mark.parametrize(
    "rule_id",
    [
        "BinaryArtifactsID",
        "DangerousWorkflowID",
        "PinnedDependenciesID",
        "TokenPermissionsID",
        "UnknownRuleID",
    ],
)
def test_scorecard_sarif_rejects_an_unexpected_finding_without_a_file(rule_id: str) -> None:
    """Checks that always name a file, and rules nobody has mapped, stop the upload."""
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    payload = _scorecard_sarif(rule_id, placeholder)

    with pytest.raises(ScorecardSarifError, match="unmapped repository-level"):
        sanitize_scorecard_sarif(payload)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"version": "2.0.0", "runs": []},
        {"version": "2.1.0", "runs": {}},
        {"version": "2.1.0", "runs": [{"results": {}}]},
        {
            "version": "2.1.0",
            "runs": [
                {
                    "results": [
                        {
                            "ruleId": "CodeReviewID",
                            "properties": [],
                            "locations": [
                                {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
                            ],
                        }
                    ]
                }
            ],
        },
    ],
)
def test_scorecard_sarif_rejects_invalid_structure(payload: object) -> None:
    """Malformed or unexpected SARIF fails closed before mutation."""
    with pytest.raises(ScorecardSarifError):
        sanitize_scorecard_sarif(payload)


def test_scorecard_sarif_leaves_results_without_a_physical_location() -> None:
    """A result without locations, or with a logical one only, stays as it is."""
    payload = _scorecard_sarif("CodeReviewID", {"logicalLocations": [{"name": "main"}]})
    runs = cast(list[dict[str, Any]], payload["runs"])
    runs[0]["results"].append({"ruleId": "CodeReviewID"})
    before = json.dumps(payload)

    assert sanitize_scorecard_sarif(payload) == 0
    assert json.dumps(payload) == before


def test_scorecard_sarif_keeps_the_properties_of_a_result() -> None:
    """The anchor joins the properties that a result already has."""
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    payload = _scorecard_sarif("SASTID", placeholder)
    _first_result(payload)["properties"] = {"precision": "high"}

    assert sanitize_scorecard_sarif(payload) == 1
    assert _first_result(payload)["properties"] == {
        "precision": "high",
        "scpn.repositoryLevelAnchor": ".github/workflows/codeql.yml",
        "scpn.originalArtifactLocationUri": PLACEHOLDER_URI,
    }


def _anchored_sarif(folder: Path, name: str) -> Path:
    """Write every anchor and a result file on branch protection into a folder."""
    for anchor in REPOSITORY_ANCHORS.values():
        (folder / anchor).parent.mkdir(parents=True, exist_ok=True)
        (folder / anchor).write_text("policy\n", encoding="utf-8")
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    path = folder / name
    path.write_text(json.dumps(_scorecard_sarif("BranchProtectionID", placeholder)), "utf-8")
    return path


def test_scorecard_sarif_command_reports_the_replacements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command of the workflow rewrites the file and says how many places it changed."""
    path = _anchored_sarif(tmp_path, "results.sarif")

    assert main([str(path)]) == 0
    assert capsys.readouterr().out == f"sanitized {path}: replaced 1 placeholder location(s)\n"
    result = _first_result(json.loads(path.read_text(encoding="utf-8")))
    location = result["locations"][0]["physicalLocation"]["artifactLocation"]
    assert location == {"uri": "CONTRIBUTING.md"}


@pytest.mark.parametrize("content", [b"{", b"\xff"])
def test_scorecard_sarif_file_rejects_unreadable_content(tmp_path: Path, content: bytes) -> None:
    """A file that is no JSON or no UTF-8 stops the upload and stays as it is."""
    path = tmp_path / "results.sarif"
    path.write_bytes(content)

    with pytest.raises(ScorecardSarifError, match="cannot read valid UTF-8 JSON"):
        sanitize_file(path)
    assert path.read_bytes() == content


def test_scorecard_sarif_file_survives_a_failed_write(tmp_path: Path) -> None:
    """When the disk takes no more bytes, the old file stays and no partial file is left."""
    path = _anchored_sarif(tmp_path, "results.sarif")
    original = path.read_bytes()
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (16, hard))
    try:
        with pytest.raises(ScorecardSarifError, match="cannot atomically replace SARIF"):
            sanitize_file(path)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".results.sarif.*"))


def test_scorecard_sarif_file_needs_room_for_the_partial_name(tmp_path: Path) -> None:
    """A name that leaves no room for the partial file is refused and the file stays."""
    path = _anchored_sarif(tmp_path, "r" * 250)
    original = path.read_bytes()

    with pytest.raises(ScorecardSarifError, match="cannot atomically replace SARIF"):
        sanitize_file(path)
    assert path.read_bytes() == original


def test_scorecard_sarif_file_replacement_is_deterministic(tmp_path: Path) -> None:
    """The CLI-facing file operation emits stable UTF-8 JSON."""
    path = _anchored_sarif(tmp_path, "results.sarif")

    assert sanitize_file(path) == 1
    first = path.read_text(encoding="utf-8")
    assert sanitize_file(path) == 0
    assert path.read_text(encoding="utf-8") == first


def test_scorecard_sarif_file_requires_tracked_policy_anchors(tmp_path: Path) -> None:
    """The CLI fails before writing when a configured anchor is absent."""
    placeholder = {"physicalLocation": {"artifactLocation": {"uri": PLACEHOLDER_URI}}}
    path = tmp_path / "results.sarif"
    original = json.dumps(_scorecard_sarif("VulnerabilitiesID", placeholder))
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ScorecardSarifError, match="repository anchor is missing"):
        sanitize_file(path)
    assert path.read_text(encoding="utf-8") == original


def test_scorecard_workflow_is_publishable_and_sanitizes_code_scanning_upload() -> None:
    """Keep the attested producer uses-only and sanitize its downstream SARIF."""
    workflow = (ROOT / ".github/workflows/scorecard.yml").read_text(encoding="utf-8")
    analysis_at = workflow.index("  analysis:")
    scorecard_at = workflow.index("uses: ossf/scorecard-action@")
    raw_artifact_at = workflow.index("name: scorecard-raw-results")
    upload_job_at = workflow.index("  upload-sarif:")
    sanitize_at = workflow.index("python tools/sanitize_scorecard_sarif.py results.sarif")
    sanitized_artifact_at = workflow.index("name: scorecard-results\n", sanitize_at)
    sarif_at = workflow.index("uses: github/codeql-action/upload-sarif@")

    analysis_job = workflow[analysis_at:upload_job_at]
    assert "run:" not in analysis_job
    assert scorecard_at < raw_artifact_at < upload_job_at
    assert upload_job_at < sanitize_at < sanitized_artifact_at < sarif_at


def test_gpu_deploy_shell_is_syntactically_valid() -> None:
    """Require Bash to parse the shipped deployment entry point."""
    script = ROOT / "tools" / "gpu_deploy.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_gpu_deploy_bootstrap_is_hash_locked() -> None:
    """Bind bootstrap installation to the maintained hashed requirement file."""
    script = (ROOT / "tools" / "gpu_deploy.sh").read_text(encoding="utf-8")
    lock = (ROOT / "requirements" / "gpu-bootstrap.txt").read_text(encoding="utf-8")

    assert (
        "python -m pip install --upgrade --require-hashes -r requirements/gpu-bootstrap.txt -q"
    ) in script
    # Joined with `&&`, a failed installation of the project would not end the script.
    assert "\npython -m pip install --no-deps -e . -q\n" in script
    assert 'pip install --upgrade "' not in script
    assert lock.count("--hash=sha256:") == 8
    assert "packaging==26.4" in lock
    assert "pip==26.3.1" in lock
    assert "setuptools==84.2.1" in lock
    assert "wheel==0.48.0" in lock

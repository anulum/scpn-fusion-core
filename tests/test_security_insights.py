# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Security Insights and maintainers tests
"""SECURITY-INSIGHTS.yml and MAINTAINERS.md state this repository's own facts.

The Security Insights document follows schema 2.2.0 of the OpenSSF
specification. These tests bind every fact it states to the repository: its
URL, licence, reporting route, linked documents and the security tools its
workflows actually run.
"""

from __future__ import annotations

import datetime as dt
import re
import tomllib
from pathlib import Path
from typing import Any, cast

import yaml

REPO = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/anulum/scpn-fusion-core"
RAW = "https://raw.githubusercontent.com/anulum/scpn-fusion-core/main/SECURITY-INSIGHTS.yml"
BLOB = REPOSITORY + "/blob/main/"
TOOL_EVIDENCE = {
    "CodeQL": ("github/codeql-action/analyze@",),
    "Gitleaks": ("gitleaks",),
    "pip-audit": ("pip-audit", "pip_audit"),
    "OSV-Scanner": ("osv-scanner",),
    "cargo-audit": ("cargo audit", "cargo-audit"),
    "OpenSSF Scorecard": ("scorecard-action@",),
}


def _insights() -> dict[str, Any]:
    """Load the Security Insights document."""
    text = (REPO / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return cast(dict[str, Any], document)


def _workflows() -> str:
    """Concatenate every workflow definition."""
    paths = sorted((REPO / ".github/workflows").glob("*.yml"))
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def test_header_names_schema_and_canonical_location() -> None:
    """The header names schema 2.2.0, the raw URL on main and valid review dates."""
    header = _insights()["header"]
    assert header["schema-version"] == "2.2.0"
    assert header["url"] == RAW
    updated = dt.date.fromisoformat(header["last-updated"])
    reviewed = dt.date.fromisoformat(header["last-reviewed"])
    assert updated <= reviewed


def test_project_and_repository_point_at_this_repository() -> None:
    """Every repository URL is this repository's."""
    document = _insights()
    project, repository = document["project"], document["repository"]
    assert project["homepage"] == REPOSITORY
    assert [entry["url"] for entry in project["repositories"]] == [REPOSITORY]
    assert repository["url"] == REPOSITORY
    assert repository["status"] == "active"


def _declared_licence() -> str:
    """Return the package licence, or the file-header licence of a foundation."""
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(pyproject).get("project")
    if isinstance(project, dict):
        licence = project["license"]
        return licence if isinstance(licence, str) else str(licence["text"])
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    # REUSE-IgnoreStart
    header = re.search(r"SPDX-License-Identifier: (\S+)", readme)
    # REUSE-IgnoreEnd
    assert header is not None
    return header.group(1)


def test_licence_matches_the_declared_licence() -> None:
    """The licence expression is the repository's own, with the text of each licence."""
    expression = _declared_licence()
    for identifier in expression.split(" AND "):
        assert (REPO / "LICENSES" / f"{identifier}.txt").is_file(), identifier
    repository = _insights()["repository"]
    assert repository["license"]["expression"] == expression
    assert repository["license"]["url"] == BLOB + "LICENSE"


def test_reporting_route_matches_the_security_policy() -> None:
    """The contact and the policy link are the ones SECURITY.md gives."""
    policy = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    reporting = _insights()["project"]["vulnerability-reporting"]
    assert reporting["reports-accepted"] is True
    assert reporting["bug-bounty-available"] is False
    assert reporting["contact"]["email"] in policy
    assert reporting["policy"] == BLOB + "SECURITY.md"


def test_core_team_is_the_maintainers_file() -> None:
    """Every core-team member and administrator is named in MAINTAINERS.md."""
    maintainers = (REPO / "MAINTAINERS.md").read_text(encoding="utf-8")
    document = _insights()
    people = document["repository"]["core-team"] + document["project"]["administrators"]
    for person in people:
        assert person["name"] in maintainers
        assert person["email"] in maintainers
    assert re.search(r"bus factor of this repository is one", maintainers)


def test_every_linked_document_is_tracked() -> None:
    """Each link into this repository names a file that exists."""
    text = (REPO / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    linked = re.findall(re.escape(BLOB) + r"([^\s#\"]+)", text)
    assert linked
    for relative in linked:
        assert (REPO / relative).is_file(), relative


def test_listed_tools_run_in_the_workflows() -> None:
    """Every listed security tool appears in a workflow and runs in CI."""
    workflows = _workflows()
    tools = _insights()["repository"]["security"].get("tools", [])
    assert tools
    for entry in tools:
        needles = TOOL_EVIDENCE[entry["name"]]
        assert any(needle in workflows for needle in needles), entry["name"]
        assert entry["integration"]["ci"] is True

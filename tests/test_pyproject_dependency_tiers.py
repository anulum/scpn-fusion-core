# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Packaging guardrails for dependency tiering."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
MAKEFILE = ROOT / "Makefile"
DOCS_WORKFLOW = ROOT / ".github" / "workflows" / "docs.yml"
FULL_REQUIREMENTS_IN = ROOT / "requirements" / "full.in"
MINIMAL_REQUIREMENTS_IN = ROOT / "requirements" / "minimal.in"
SMOKE_WORKFLOW = ROOT / ".github" / "workflows" / "ci-smoke-install.yml"


def _extract_array_block(content: str, key: str) -> list[str]:
    marker = f"{key} = ["
    start = content.find(marker)
    if start < 0:
        return []
    i = start + len(marker)
    end = content.find("]", i)
    if end < 0:
        return []
    block = content[i:end]
    return [line.strip().strip('",') for line in block.splitlines() if line.strip()]


def test_core_dependencies_do_not_include_heavy_optional_stacks() -> None:
    content = PYPROJECT.read_text(encoding="utf-8")
    deps = _extract_array_block(content, "dependencies")
    joined = "\n".join(deps)
    assert "streamlit" not in joined
    assert "jax" not in joined
    assert "jaxlib" not in joined
    assert "gymnasium" not in joined


def test_optional_dependency_groups_expose_ui_ml_rl_and_full() -> None:
    content = PYPROJECT.read_text(encoding="utf-8")
    assert "ui = [" in content
    assert "ml = [" in content
    assert "rl = [" in content
    assert "full = [" in content
    assert '"streamlit>=1.66.1,<2"' in content
    assert '"jax>=0.7.1,<0.8"' in content
    assert '"jaxlib>=0.7.1,<0.8"' in content
    assert '"gymnasium>=1.0.0,<2"' in content


def test_every_published_dependency_has_an_upper_bound() -> None:
    """Every base and optional requirement in the release metadata caps its version.

    An unbounded specifier lets a future major release of a dependency reach
    users of an already published version; exact pins and compatible-release
    clauses count as bounded.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    declared = [("dependencies", spec) for spec in project["dependencies"]]
    for extra, specs in project["optional-dependencies"].items():
        declared += [(extra, spec) for spec in specs]
    assert declared

    unbounded = []
    for group, spec in declared:
        operators = {clause.operator for clause in Requirement(spec).specifier}
        if not operators & {"<", "<=", "==", "===", "~="}:
            unbounded.append(f"{group}: {spec}")
    assert unbounded == []


def test_full_lock_source_covers_declared_heavy_extras() -> None:
    pyproject = PYPROJECT.read_text(encoding="utf-8")
    full_requirements = FULL_REQUIREMENTS_IN.read_text(encoding="utf-8")

    for dependency in (
        "streamlit",
        "freegs>=0.6",
        "omas>=0.70",
        "maturin>=1.14.1,<2.0",
    ):
        assert dependency in pyproject
        assert dependency in full_requirements


def test_minimal_profile_covers_every_runtime_dependency() -> None:
    """The minimal profile names each dependency and allows no version that the package refuses.

    A profile is installed first and the package after it without dependencies, so
    nothing else brings one that the profile leaves out.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    declared = [Requirement(spec) for spec in project["dependencies"]]
    lines = MINIMAL_REQUIREMENTS_IN.read_text(encoding="utf-8").splitlines()
    profile = {
        requirement.name: requirement.specifier
        for requirement in (Requirement(line) for line in lines if line and line[0] != "#")
    }
    assert declared
    assert {requirement.name for requirement in declared} - profile.keys() == set()
    # A range that repeats every declared clause cannot be wider than the declared one.
    assert [
        f"{requirement.name}{profile[requirement.name]} is wider than {requirement}"
        for requirement in declared
        if not set(requirement.specifier) <= set(profile[requirement.name])
    ] == []


def test_smoke_install_compares_every_profile_with_the_package_metadata() -> None:
    """After any profile and the package are installed, pip reports a missing dependency."""
    workflow = yaml.safe_load(SMOKE_WORKFLOW.read_text(encoding="utf-8"))
    install = next(
        step["run"]
        for step in workflow["jobs"]["smoke-install"]["steps"]
        if step.get("name") == "Install selected dependency profile"
    )
    script = install.split("<<'PY'\n", 1)[1].rsplit("PY\n", 1)[0]
    # Statements at the top level run for every profile; a branch would leave one out.
    calls = [
        [part.value for part in statement.value.args[0].elts if isinstance(part, ast.Constant)]
        for statement in ast.parse(script).body
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.args[0], ast.List)
    ]
    assert calls == [
        ["-m", "pip", "install", "--require-hashes", "-r"],
        ["-m", "pip", "install", "--no-deps", "-e", "."],
        ["-m", "pip", "check"],
    ]


def test_docs_workflow_rebuilds_when_the_lock_it_installs_changes() -> None:
    """Every requirements file the docs jobs install is in the push path filter.

    A lock that a path-filtered workflow installs but does not watch can change
    on main without that workflow ever building against it.
    """
    text = DOCS_WORKFLOW.read_text(encoding="utf-8")
    document = yaml.load(text, Loader=yaml.BaseLoader)
    watched = set(document["on"]["push"]["paths"])
    installed = set(re.findall(r"-r (requirements/[A-Za-z0-9_.-]+\.txt)", text))
    assert installed == {"requirements/docs.txt"}
    for lock in installed:
        assert lock in watched
        assert lock.removesuffix(".txt") + ".in" in watched


def test_docs_jobs_run_on_the_python_their_lock_was_computed_for() -> None:
    """Every job that installs the documentation lock uses the lock's interpreter."""
    lock = (ROOT / "requirements" / "docs.txt").read_text(encoding="utf-8")
    computed = re.search(r"uv pip compile .* --python-version (\S+) ", lock)
    assert computed is not None
    jobs = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    versions = [
        step["with"]["python-version"]
        for job in jobs.values()
        if any("-r requirements/docs.txt" in step.get("run", "") for step in job["steps"])
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    ]
    assert versions == [computed.group(1)] * 2


def test_read_the_docs_builds_from_the_same_lock_and_interpreter() -> None:
    """Read the Docs installs the documentation lock on the interpreter it was computed for."""
    lock = (ROOT / "requirements" / "docs.txt").read_text(encoding="utf-8")
    computed = re.search(r"uv pip compile .* --python-version (\S+) ", lock)
    assert computed is not None
    settings = yaml.safe_load((ROOT / ".readthedocs.yaml").read_text(encoding="utf-8"))
    assert settings["build"]["tools"]["python"] == computed.group(1)
    assert [
        entry["requirements"] for entry in settings["python"]["install"] if "requirements" in entry
    ] == ["requirements/docs.txt"]


@pytest.mark.parametrize(("name", "label"), [("numpy", "NumPy"), ("scipy", "SciPy")])
def test_installation_page_states_the_declared_range(name: str, label: str) -> None:
    """The installation page names the range that the package metadata declares."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    declared = next(
        requirement
        for requirement in map(Requirement, project["dependencies"])
        if requirement.name == name
    )
    page = (ROOT / "docs" / "sphinx" / "installation.rst").read_text(encoding="utf-8")
    stated = re.search(rf"^- {label} (.+)$", page, flags=re.MULTILINE)
    assert stated is not None
    assert SpecifierSet(stated.group(1)) == declared.specifier


def test_root_docs_targets_match_native_docs_ci_contract() -> None:
    makefile = MAKEFILE.read_text(encoding="utf-8")
    workflow = DOCS_WORKFLOW.read_text(encoding="utf-8")

    assert "mkdocs" not in makefile.lower()
    assert "docs-build:" in makefile
    assert "PYTHONPATH=src $(SPHINXBUILD) -W -b html $(DOCS_SOURCE) $(DOCS_BUILD)" in makefile
    assert "python tools/run_native_docs.py --language python" in workflow

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — repository scope and interface checks

"""Validate the public repository boundary against its own sources."""

from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = {
    "$schema": "./repository-domain.schema.json",
    "schema": "scpn.repository-domain.v1",
    "owner_group": "SCPN-REACTOR-SYSTEMS",
    "repository_name": "SCPN-FUSION-CORE",
    "category": "solver_library",
}
SOURCES = {
    "boundary": "README.md",
    "scope_limit": "docs/IEC_61508_ROADMAP.md",
    "architecture": "ARCHITECTURE.md",
    "dependencies": "pyproject.toml",
    "inventory": "docs/_generated/capability_manifest.json",
    "validation": "VALIDATION.md",
}
ENTRY_POINTS = {
    "scpn-fusion": "src/scpn_fusion/cli.py:main",
    "scpn-dashboard": "src/scpn_fusion/ui/dashboard_launcher.py:main",
    "scpn-emit-studio-manifest": "src/scpn_fusion/studio/federation.py:main",
}


def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate fields at any depth in a boundary document."""
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Repeated JSON field in the repository boundary")
    return result


def test_repository_domain() -> None:
    """Bind the versioned record and its closed schema to this repository."""
    record = json.loads(
        (ROOT / "repository-domain.json").read_text(encoding="utf-8"), object_pairs_hook=unique
    )
    schema = json.loads(
        (ROOT / "repository-domain.schema.json").read_text(encoding="utf-8"),
        object_pairs_hook=unique,
    )
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$id"] == "urn:scpn:reactor-systems:scpn-fusion-core:repository-domain:v1"
    assert set(schema) == {
        "$schema",
        "$id",
        "title",
        "description",
        "type",
        "additionalProperties",
        "required",
        "properties",
    }
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    fixed = {**IDENTITY, "sources": SOURCES, "entry_points": ENTRY_POINTS}
    keys = set(fixed) | {"boundary", "scope_limit"}
    assert set(record) == keys
    assert schema["required"] == sorted(keys)
    assert set(schema["properties"]) == keys
    for name, value in fixed.items():
        assert record[name] == value
        rule = schema["properties"][name]
        if isinstance(value, dict):
            assert set(rule) == {"type", "additionalProperties", "required", "properties"}
            assert rule["type"] == "object"
            assert rule["additionalProperties"] is False
            assert rule["required"] == sorted(value)
            assert rule["properties"] == {k: {"const": v} for k, v in value.items()}
        else:
            assert rule == {"const": value}
    for name in ("boundary", "scope_limit"):
        assert schema["properties"][name] == {"type": "string", "minLength": 1, "pattern": r"\S"}


def test_responsibilities_and_limits() -> None:
    """Keep each statement tied to the selected passage of the owning document."""
    record = json.loads(
        (ROOT / "repository-domain.json").read_text(encoding="utf-8"), object_pairs_hook=unique
    )
    for path in SOURCES.values():
        location = ROOT / path
        assert location.is_file()
        assert location.resolve() == location
        assert location.stat().st_size > 0
    for name, first, last in (
        ("boundary", "Neuro-symbolic plasma-control loops, native", "benchmark artefacts."),
        ("scope_limit", "The roadmap does not certify", "surrogate lanes."),
    ):
        source = (ROOT / SOURCES[name]).read_text(encoding="utf-8")
        prose = " ".join(source.replace("`", "").split())
        assert prose.count(first) == 1
        start = prose.index(first)
        stop = prose.index(last, start) + len(last)
        assert record[name] == prose[start:stop]


def test_public_entry_points() -> None:
    """Resolve the declared callables and compare the repository metadata."""
    record = json.loads(
        (ROOT / "repository-domain.json").read_text(encoding="utf-8"), object_pairs_hook=unique
    )
    assert record["entry_points"] == ENTRY_POINTS
    for target in record["entry_points"].values():
        relative, symbol = target.split(":")
        path = ROOT / relative
        assert path.resolve() == path
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert symbol in functions
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["name"] == "scpn-fusion"
    commands = {
        name: target.removeprefix("src/").replace(".py:", ":").replace("/", ".")
        for name, target in ENTRY_POINTS.items()
        if name.startswith("scpn-")
    }
    assert project["scripts"] == commands
    inventory = json.loads((ROOT / SOURCES["inventory"]).read_text(encoding="utf-8"))
    assert inventory["project"]["name"] == project["name"]
    assert inventory["project"]["requires_python"] == project["requires-python"]
    assert inventory["project"]["version"] == project["version"]
    assert inventory["counts"]["test_files"] == len(inventory["quality_gates"]["test_files"])
    assert Path(__file__).relative_to(ROOT).as_posix() in inventory["quality_gates"]["test_files"]

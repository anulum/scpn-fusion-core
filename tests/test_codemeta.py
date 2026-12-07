# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — CodeMeta record contract tests
"""codemeta.json says what CITATION.cff, .zenodo.json and the package say.

The CodeMeta record is a third copy of the citation metadata, for harvesters
that read CodeMeta. Each field it shares with another record must agree with
it, and the version is kept in step by ``tools/sync_metadata.py``.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_json(name: str) -> dict[str, Any]:
    """Return one JSON document from the repository root.

    Parameters
    ----------
    name
        File name relative to the repository root.

    Returns
    -------
    dict[str, Any]
        The parsed document.
    """
    data = json.loads((ROOT / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_codemeta_is_a_codemeta_2_software_record() -> None:
    """The record declares the CodeMeta 2.0 context and the software type."""
    meta = load_json("codemeta.json")
    assert meta["@context"] == "https://doi.org/10.5063/schema/codemeta-2.0"
    assert meta["@type"] == "SoftwareSourceCode"


def test_codemeta_agrees_with_the_citation_file() -> None:
    """Name, version, licence, repository, homepage and author match CITATION.cff."""
    meta = load_json("codemeta.json")
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert meta["name"] == cff["title"]
    assert meta["version"] == cff["version"]
    assert meta["license"] == f"https://spdx.org/licenses/{cff['license']}"
    assert meta["codeRepository"] == cff["repository-code"]
    assert meta["url"] == cff["url"]
    author = cff["authors"][0]
    assert meta["author"] == [
        {
            "@id": author["orcid"],
            "@type": "Person",
            "familyName": author["family-names"],
            "givenName": author["given-names"],
        }
    ]


def test_codemeta_agrees_with_the_archive_record_and_the_package() -> None:
    """Description and keywords match .zenodo.json; version and Python floor match the package."""
    meta = load_json("codemeta.json")
    zenodo = load_json(".zenodo.json")
    assert meta["description"] == zenodo["description"]
    assert meta["keywords"] == zenodo["keywords"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["version"] == project["version"] == zenodo["version"]
    assert meta["softwareRequirements"] == [f"Python {project['requires-python']}"]


def test_codemeta_doi_is_the_one_the_readme_cites() -> None:
    """The identifier is a DOI URL and the README names the same DOI."""
    identifier = load_json("codemeta.json")["identifier"]
    assert identifier.startswith("https://doi.org/10.5281/zenodo.")
    assert identifier.removeprefix("https://doi.org/") in (ROOT / "README.md").read_text(
        encoding="utf-8"
    )

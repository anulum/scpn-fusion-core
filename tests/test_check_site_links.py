# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the link check of the assembled documentation site
"""The link check follows what a browser would follow, in real files."""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.check_site_links import dead_links, main

ROOT = Path(__file__).resolve().parents[1]


def _site(folder: Path, pages: dict[str, str]) -> Path:
    """Write pages below a folder and return it."""
    for name, text in pages.items():
        page = folder / name
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text, encoding="utf-8")
    return folder


def test_a_complete_site_has_no_dead_link(tmp_path: Path) -> None:
    site = _site(
        tmp_path,
        {
            "index.html": (
                '<a href="python/">a</a><a href="python/deep%20page.html?x=1#part">b</a>'
                '<a href="#top">c</a><a href="mailto:someone@example.org">d</a>'
                '<a href="https://example.org/nowhere">e</a><a href="//example.org/x">f</a>'
                '<img src="data:image/png;base64,AAAA"><a href="">g</a><a name="h">h</a>'
            ),
            "python/index.html": '<link href="style.css"><a href="../index.html">up</a>',
            "python/style.css": "",
            "python/deep page.html": '<a href="./">index</a>',
        },
    )
    assert dead_links(site) == []
    assert main([str(site)]) == 0


@pytest.mark.parametrize(
    "target",
    ["missing.html", "rust/", "../outside.html", "/absolute.html", "python/missing.png"],
)
def test_a_target_without_a_file_is_dead(target: str, tmp_path: Path) -> None:
    _site(tmp_path, {"outside.html": "", "absolute.html": ""})
    site = _site(
        tmp_path / "site",
        {
            "index.html": f'<a href="{target}">x</a><img src="{target}">',
            "python/index.html": "",
            "rust/crate/index.html": "",
        },
    )
    assert dead_links(site) == [f"index.html: {target}"]


def test_pages_of_other_tools_are_targets_but_not_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = _site(
        tmp_path,
        {
            "index.html": '<a href="rust/crate/index.html">x</a><a href="rust/gone.html">y</a>',
            "rust/crate/index.html": '<a href="not-ours.html">z</a>',
        },
    )
    assert dead_links(site, ["rust"]) == ["index.html: rust/gone.html"]
    assert main([str(site), "--generated", "rust"]) == 1
    assert capsys.readouterr().out == (
        "site links: dead: index.html: rust/gone.html\nsite links: 1 dead\n"
    )


def test_a_site_without_pages_is_not_a_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    message = f"site links: no page to check in {tmp_path}\n"
    assert main([str(tmp_path)]) == 2
    assert capsys.readouterr().out == message
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_site_links.py"), str(tmp_path)],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 2
    assert result.stdout == message


def test_the_landing_page_names_folders_that_the_workflow_fills() -> None:
    page = ROOT / "docs/pages/index.html"
    workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    text = page.read_text(encoding="utf-8")
    for folder in ("python", "rust", "notebooks"):
        assert f'href="{folder}/' in text
        assert f"path: site/{folder}/" in workflow
    assert "python tools/check_site_links.py site --generated rust julia cpp lean" in workflow


def test_the_site_is_published_only_after_both_page_checks() -> None:
    """Dead links and pages that miss WCAG 2.2 AA stop the site before it is uploaded."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8"))
    (steps,) = (
        job["steps"]
        for job in workflow["jobs"].values()
        if any("upload-pages-artifact" in step.get("uses", "") for step in job.get("steps", []))
    )
    runs = [step.get("run", "") for step in steps]
    upload = next(
        i for i, step in enumerate(steps) if "upload-pages-artifact" in step.get("uses", "")
    )
    links = next(i for i, run in enumerate(runs) if "tools/check_site_links.py site" in run)
    access = runs.index("make accessibility SITE=site")
    assert max(links, access) < upload
    assert not {"if", "continue-on-error"} & (steps[links].keys() | steps[access].keys())


def test_the_accessibility_check_is_locked() -> None:
    """Every package of the check has an integrity digest and the version its manifest names."""
    root = ROOT / ".github/web-checks"
    manifest = json.loads((root / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "package-lock.json").read_text(encoding="utf-8"))
    packages = {name: item for name, item in lock["packages"].items() if name}
    assert packages
    assert all(item["integrity"].startswith("sha512-") for item in packages.values())
    for name, version in manifest["devDependencies"].items():
        assert packages[f"node_modules/{name}"]["version"] == version


def test_the_notebook_pages_use_the_accessible_template() -> None:
    """A changed notebook is converted again, with the template that this repository keeps."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8"))
    # YAML 1.1 reads the key ``on`` as true.
    assert "examples/*.ipynb" in workflow[True]["push"]["paths"]
    (command,) = (
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "nbconvert" in step.get("run", "")
    )
    words = command.split()
    name = words[words.index("--template") + 1]
    option = "--TemplateExporter.extra_template_basedirs="
    (folder,) = (word.removeprefix(option) for word in words if word.startswith(option))
    template = ROOT / folder / name
    assert json.loads((template / "conf.json").read_text(encoding="utf-8")) == {
        "base_template": "classic"
    }
    page = (template / "index.html.j2").read_text(encoding="utf-8")
    assert "{%- extends 'classic/index.html.j2' -%}" in page


def test_the_notebooks_link_to_nothing_that_the_site_lacks(tmp_path: Path) -> None:
    """A link that works beside the notebook in the repository can be dead on the site."""
    notebooks = sorted((ROOT / "examples").glob("*.ipynb"))
    assert notebooks
    pages = {}
    for notebook in notebooks:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        text = "\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"
        )
        targets = re.findall(r"\]\(([^)\s]+)\)", text)
        pages[f"notebooks/{notebook.stem}.html"] = "".join(
            f'<a href="{html.escape(target)}">link</a>' for target in targets
        )
    assert any("https://" in page for page in pages.values())
    assert dead_links(_site(tmp_path, pages)) == []

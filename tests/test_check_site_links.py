# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the link check of the assembled documentation site
"""The link check follows what a browser would follow, in real files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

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


def test_a_site_without_pages_is_not_a_pass(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_site_links.py"), str(tmp_path)],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 2
    assert result.stdout == f"site links: no page to check in {tmp_path}\n"


def test_the_landing_page_names_folders_that_the_workflow_fills() -> None:
    page = ROOT / "docs/pages/index.html"
    workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    text = page.read_text(encoding="utf-8")
    for folder in ("python", "rust", "notebooks"):
        assert f'href="{folder}/' in text
        assert f"path: site/{folder}/" in workflow
    assert "python tools/check_site_links.py site --generated rust julia cpp lean" in workflow

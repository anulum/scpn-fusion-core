# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — link check of the assembled documentation site
"""Refuse an assembled site whose own pages link to files that are not in it."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK_ATTRIBUTES = frozenset({"href", "src"})


class _LinkParser(HTMLParser):
    """Collect the targets of links, images, scripts and style sheets of a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Remember the address that an element points to."""
        del tag
        self.targets += [value for name, value in attrs if name in LINK_ATTRIBUTES and value]


def _dead_target(site: Path, page: Path, target: str) -> bool:
    """Tell whether a relative address of a page has no file in the site."""
    address = urlsplit(target)
    if address.scheme or address.netloc or not address.path:
        return False
    # An absolute path would leave the project's folder on the shared host.
    if address.path.startswith("/"):
        return True
    wanted = (page.parent / unquote(address.path)).resolve()
    if not wanted.is_relative_to(site):
        return True
    return not (wanted / "index.html" if wanted.is_dir() else wanted).is_file()


def dead_links(site: Path, generated: Sequence[str] = ()) -> list[str]:
    """List every dead relative link of a site.

    Parameters
    ----------
    site
        Folder that is published as it is.
    generated
        Top-level folders whose pages another tool wrote and checks. Links into
        them are still followed.

    Returns
    -------
    list of str
        One ``page: address`` entry for each address without a file, sorted.

    Raises
    ------
    ValueError
        If the site holds no page to check.
    """
    root = site.resolve()
    pages = [
        page
        for page in sorted(root.rglob("*.html"))
        if page.relative_to(root).parts[0] not in generated
    ]
    if not pages:
        raise ValueError(f"no page to check in {site}")
    dead: set[str] = set()
    for page in pages:
        parser = _LinkParser()
        parser.feed(page.read_text(encoding="utf-8"))
        parser.close()
        dead.update(
            f"{page.relative_to(root).as_posix()}: {target}"
            for target in parser.targets
            if _dead_target(root, page, target)
        )
    return sorted(dead)


def main(argv: Sequence[str] | None = None) -> int:
    """Check the site named on the command line and print what is dead."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--generated", nargs="*", default=[], metavar="FOLDER")
    arguments = parser.parse_args(argv)
    try:
        dead = dead_links(arguments.site, arguments.generated)
    except ValueError as error:
        print(f"site links: {error}")
        return 2
    for entry in dead:
        print(f"site links: dead: {entry}")
    print(f"site links: {len(dead)} dead")
    return 1 if dead else 0


if __name__ == "__main__":
    raise SystemExit(main())

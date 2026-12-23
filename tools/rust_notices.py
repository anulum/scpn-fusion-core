# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — licence notices of the Rust crates in the native wheel
"""Write the licence notices of the Rust crates that the native wheel contains.

The compiled library holds the code of its dependencies, and their licences ask
for the copyright notice in every copy. Cargo names the crates that each
published platform links, and the notice text comes from the crate itself. A
crate without a licence text stops the run.

Run ``python tools/rust_notices.py`` after a change of ``Cargo.lock``; the hosted
Rust job runs it with ``--check``.
"""

from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "scpn-fusion-rs" / "crates" / "fusion-python"
NOTICES = CRATE / "licenses" / "THIRD-PARTY-RUST.txt"
# The platforms that .github/workflows/wheels.yml builds.
PLATFORMS = ("aarch64-apple-darwin", "x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")
TEXT_NAMES = ("COPYING", "COPYRIGHT", "LICENCE", "LICENSE", "NOTICE", "UNLICENSE")
HEADER = """\
Licence notices of the Rust crates in the native library of {name}

The library contains compiled code of the crates below. Their copyright belongs
to their authors. Where a crate offers a choice of licences, every text that it
ships is included. The library also contains parts of the Rust standard library
(copyright The Rust Project contributors, MIT OR Apache-2.0).

Written by tools/rust_notices.py from Cargo.lock for {platforms}.
"""


@functools.cache
def metadata(crate: Path, platform: str) -> dict[str, Any]:
    """Return what Cargo resolves for one platform from the lock, asked once in a run.

    Parameters
    ----------
    crate
        Directory of the crate that becomes the native library.
    platform
        Target triple.

    Returns
    -------
    dict[str, Any]
        The document of ``cargo metadata``.
    """
    command = ["cargo", "metadata", "--locked", "--format-version", "1"]
    command += ["--filter-platform", platform, "--manifest-path", str(crate / "Cargo.toml")]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, timeout=600)
    document = json.loads(result.stdout)
    assert isinstance(document, dict)
    return document


def linked(document: dict[str, Any], crate: Path) -> list[dict[str, Any]]:
    """Return the packages from a registry that the crate links.

    Dependencies of tests and of build scripts are not part of the library.

    Parameters
    ----------
    document
        The document of ``cargo metadata``.
    crate
        Directory of the crate that becomes the native library.

    Returns
    -------
    list[dict[str, Any]]
        Package records.
    """
    packages = {package["id"]: package for package in document["packages"]}
    nodes = {node["id"]: node for node in document["resolve"]["nodes"]}
    manifest = str((crate / "Cargo.toml").resolve())
    waiting = [key for key, package in packages.items() if package["manifest_path"] == manifest]
    found: set[str] = set()
    while waiting:
        key = waiting.pop()
        if key not in found:
            found.add(key)
            waiting += [
                dependency["pkg"]
                for dependency in nodes[key]["deps"]
                if any(kind["kind"] is None for kind in dependency["dep_kinds"])
            ]
    return [packages[key] for key in found if packages[key]["source"] is not None]


def texts(package: dict[str, Any]) -> list[str]:
    """Return the licence and notice texts that a crate ships.

    Parameters
    ----------
    package
        Package record of ``cargo metadata``.

    Returns
    -------
    list[str]
        The texts in the order of their file names, without trailing blanks.

    Raises
    ------
    ValueError
        The crate ships no text.
    """
    directory = Path(package["manifest_path"]).parent
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.upper().startswith(TEXT_NAMES)
    )
    if not files:
        raise ValueError(f"{package['name']} {package['version']} ships no licence text")
    return [
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()).strip()
        for path in files
    ]


def render(name: str, packages: Iterable[dict[str, Any]], platforms: Sequence[str]) -> str:
    """Return the notices document.

    Parameters
    ----------
    name
        Name of the native package.
    packages
        Package records; a crate may occur once for each platform.
    platforms
        Target triples that the document covers.

    Returns
    -------
    str
        A list of the crates, then every text once with the crates that ship it.
    """
    crates = {(item["name"], item["version"]): item for item in packages}
    lines = [HEADER.format(name=name, platforms=", ".join(platforms))]
    users: dict[str, list[str]] = {}
    for (crate, version), package in sorted(crates.items()):
        lines.append(f"{crate} {version}: {package['license']}")
        lines.append(f"    https://crates.io/crates/{crate}/{version}")
        for text in dict.fromkeys(texts(package)):
            users.setdefault(text, []).append(f"{crate} {version}")
    for text, owners in users.items():
        lines += ["", "=" * 78, "Text of: " + ", ".join(owners), "", text]
    return "\n".join(lines) + "\n"


def main(arguments: Sequence[str] | None = None) -> int:
    """Write or check the notices document.

    Parameters
    ----------
    arguments
        Command line without the program name; ``None`` takes the real one.

    Returns
    -------
    int
        0 when the document is current or was written, otherwise 1.
    """
    parser = argparse.ArgumentParser(description="Licence notices of the linked Rust crates.")
    parser.add_argument("--check", action="store_true", help="compare the file, write nothing")
    parser.add_argument("--output", type=Path, default=NOTICES, help="the notices document")
    options = parser.parse_args(arguments)
    packages = [
        package for platform in PLATFORMS for package in linked(metadata(CRATE, platform), CRATE)
    ]
    document = render("scpn-fusion-rs", packages, PLATFORMS)
    if not options.check:
        options.output.write_text(document, encoding="utf-8")
        return 0
    if options.output.is_file() and options.output.read_text(encoding="utf-8") == document:
        return 0
    print(
        f"{options.output.name} is not current: run python tools/rust_notices.py", file=sys.stderr
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

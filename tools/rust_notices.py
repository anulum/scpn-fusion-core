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
crate without a licence text stops the run. The Rust standard library is linked
too and brings crates of other authors; the component ``rust-src`` of the pinned
compiler names them.

Run ``python tools/rust_notices.py`` after a change of ``Cargo.lock`` or of
``rust-toolchain.toml``; the hosted Rust job runs it with ``--check``.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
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
ships is included.

Written by tools/rust_notices.py from Cargo.lock for {platforms}.
"""
STANDARD_LIBRARY = """\
Standard library of {compiler}

The library also contains parts of the Rust standard library, copyright The Rust
Project contributors, MIT OR Apache-2.0, with tables of Unicode, Inc. under
Unicode-3.0 and ported functions with notices of their own. It links the crates
below.
"""
# The features with which the Rust project builds the standard library.
STANDARD_FEATURES = "backtrace,panic-unwind"


@functools.cache
def metadata(crate: Path, platform: str, features: str = "") -> dict[str, Any]:
    """Return what Cargo resolves for one platform from the lock, asked once in a run.

    Parameters
    ----------
    crate
        Directory of the crate that becomes the native library.
    platform
        Target triple.
    features
        Features to switch on, with commas between them.

    Returns
    -------
    dict[str, Any]
        The document of ``cargo metadata``.
    """
    command = ["cargo", "metadata", "--locked", "--format-version", "1"]
    command += ["--filter-platform", platform, "--manifest-path", str(crate / "Cargo.toml")]
    command += ["--features", features] if features else []
    # The manifests of the standard library use fields that a released Cargo reads only so.
    environment = {**os.environ, "RUSTC_BOOTSTRAP": "1"}
    # The directory selects the pinned Cargo, wherever the tool was started.
    result = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, timeout=600, env=environment, cwd=CRATE
    )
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


def compiler() -> tuple[str, Path]:
    """Return the pinned compiler and the sources of its standard library.

    Returns
    -------
    tuple[str, Path]
        Name with version, and the directory that holds the crates.
    """
    answers = [
        subprocess.run(
            ["rustc", *question],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=600,
            cwd=CRATE,
        )
        for question in (["--version"], ["--print", "sysroot"])
    ]
    version, root = (answer.stdout.strip() for answer in answers)
    return " ".join(version.split()[:2]), sources_below(Path(root))


def sources_below(root: Path) -> Path:
    """Return the directory with the crates of the standard library.

    Parameters
    ----------
    root
        Directory of an installed compiler.

    Returns
    -------
    Path
        The directory ``library`` of the component ``rust-src``.

    Raises
    ------
    FileNotFoundError
        The component is not installed.
    """
    sources = root / "lib" / "rustlib" / "src" / "rust" / "library"
    if not sources.is_dir():
        raise FileNotFoundError(f"{sources} is missing: run rustup component add rust-src")
    return sources


def own_texts(sources: Path) -> dict[str, str]:
    """Return the licence texts of the standard library's own code.

    Parameters
    ----------
    sources
        Directory that holds the crates of the standard library.

    Returns
    -------
    dict[str, str]
        Place and text; copies of other projects below ``vendor`` do not count.
    """
    documents = sources.parents[4] / "share" / "doc" / "rust" / "licenses"
    found = {"Unicode tables": text_of(documents / "Unicode-3.0.txt")}
    for path in sorted(sources.rglob("*")):
        place = path.relative_to(sources)
        if (
            place.parts[0] != "vendor"
            and path.is_file()
            and path.name.upper().startswith(TEXT_NAMES)
        ):
            found[f"library/{place.as_posix()}"] = text_of(path)
    return found


def text_of(path: Path) -> str:
    """Return a text without trailing blanks.

    Parameters
    ----------
    path
        File in UTF-8.

    Returns
    -------
    str
        The lines, without empty ones at both ends.
    """
    return "\n".join(
        line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
    ).strip()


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
    return [text_of(path) for path in files]


def listing(packages: Iterable[dict[str, Any]], users: dict[str, list[str]]) -> list[str]:
    """Return the lines that name crates and note which text belongs to which.

    Parameters
    ----------
    packages
        Package records; a crate may occur once for each platform.
    users
        Owners of every text; the crates are added.

    Returns
    -------
    list[str]
        Two lines for each crate, in the order of the names.
    """
    lines = []
    crates = {(item["name"], item["version"]): item for item in packages}
    for (crate, version), package in sorted(crates.items()):
        lines.append(f"{crate} {version}: {package['license']}")
        lines.append(f"    https://crates.io/crates/{crate}/{version}")
        for text in dict.fromkeys(texts(package)):
            owners = users.setdefault(text, [])
            if f"{crate} {version}" not in owners:
                owners.append(f"{crate} {version}")
    return lines


def render(name: str, platforms: Sequence[str]) -> str:
    """Return the notices document.

    Parameters
    ----------
    name
        Name of the native package.
    platforms
        Target triples that the document covers.

    Returns
    -------
    str
        The linked crates, the crates of the standard library, then every text
        once with the names of all that ship it.
    """
    release, sources = compiler()
    standard = sources / "std"
    users: dict[str, list[str]] = {}
    direct = [
        package for platform in platforms for package in linked(metadata(CRATE, platform), CRATE)
    ]
    behind = [
        package
        for platform in platforms
        for package in linked(metadata(standard, platform, STANDARD_FEATURES), standard)
    ]
    lines = [HEADER.format(name=name, platforms=", ".join(platforms)), *listing(direct, users)]
    lines += ["", STANDARD_LIBRARY.format(compiler=release), *listing(behind, users)]
    for place, text in own_texts(sources).items():
        users.setdefault(text, []).append(f"standard library ({place})")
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
    document = render("scpn-fusion-rs", PLATFORMS)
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

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — licence notices of the native wheel
"""The native wheel carries the licence notice of every crate inside it."""

from __future__ import annotations

import contextlib
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tools import rust_notices

ROOT = Path(__file__).resolve().parents[1]
BEHIND_THE_STANDARD_LIBRARY = {"addr2line", "gimli", "hashbrown", "miniz_oxide", "rustc-demangle"}
with_cargo = pytest.mark.skipif(shutil.which("cargo") is None, reason="needs Cargo")


def listed(*, standard: bool = False) -> set[tuple[str, str]]:
    """Return the crates that the published document names.

    Parameters
    ----------
    standard
        The crates that the Rust standard library brings instead of the direct ones.

    Returns
    -------
    set[tuple[str, str]]
        Name and version of each crate.
    """
    crates = rust_notices.NOTICES.read_text(encoding="utf-8").split("\n====", 1)[0]
    part = crates.split("\nStandard library of ")[int(standard)]
    return set(re.findall(r"(?m)^([\w-]+) (\d+\.\d+\.\d+\S*): ", part))


def pinned() -> dict[str, Any]:
    """Return the compiler that the checkout names.

    Returns
    -------
    dict[str, Any]
        The table ``toolchain`` of ``rust-toolchain.toml``.
    """
    table = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]
    assert isinstance(table, dict)
    return table


def test_every_named_crate_is_the_locked_one() -> None:
    """A changed lock makes the document stale even where Cargo is missing."""
    lock = tomllib.loads((ROOT / "scpn-fusion-rs" / "Cargo.lock").read_text(encoding="utf-8"))
    locked = {(item["name"], item["version"]) for item in lock["package"] if "source" in item}
    assert len(listed()) > 50
    assert listed() - locked == set()
    assert {"pyo3", "numpy", "ndarray", "rayon"} <= {name for name, _version in listed()}


def test_the_crates_of_the_standard_library_belong_to_the_pinned_compiler() -> None:
    """A new compiler makes the document stale; every crate comes with its text."""
    document = rust_notices.NOTICES.read_text(encoding="utf-8")
    assert f"\nStandard library of rustc {pinned()['channel']}\n" in document
    names = {name for name, _version in listed(standard=True)}
    assert names >= BEHIND_THE_STANDARD_LIBRARY
    owners = ", ".join(re.findall(r"(?m)^Text of: (.+)$", document)).split(", ")
    crates = listed(standard=True) | listed()
    assert {f"{name} {version}" for name, version in crates} <= set(owners)


def test_the_own_texts_of_the_standard_library_leave_out_vendored_copies(tmp_path: Path) -> None:
    """Places are named below ``library``; the texts of vendored crates come with those crates."""
    sources = tmp_path / "lib" / "rustlib" / "src" / "rust" / "library"
    unicode = tmp_path / "share" / "doc" / "rust" / "licenses" / "Unicode-3.0.txt"
    texts = {
        sources / "backtrace" / "LICENSE-MIT": "terms of backtrace\n",
        sources / "vendor" / "gimli-0.32.3" / "LICENSE-MIT": "terms of gimli\n",
        unicode: "terms of Unicode  \n",
    }
    for path, text in texts.items():
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    (sources / "backtrace" / "README.md").write_text("no terms\n", encoding="utf-8")
    assert rust_notices.sources_below(tmp_path) == sources
    assert rust_notices.own_texts(sources) == {
        "Unicode tables": "terms of Unicode",
        "library/backtrace/LICENSE-MIT": "terms of backtrace",
    }


def test_a_compiler_without_its_sources_stops_the_run(tmp_path: Path) -> None:
    """The message names the command that installs the missing component."""
    with pytest.raises(FileNotFoundError, match="rustup component add rust-src"):
        rust_notices.sources_below(tmp_path)


def test_the_native_package_ships_the_document() -> None:
    """The metadata select the document, and the notice of the repository names it."""
    metadata = tomllib.loads((rust_notices.CRATE / "pyproject.toml").read_text(encoding="utf-8"))
    name = rust_notices.NOTICES.relative_to(rust_notices.CRATE).as_posix()
    assert name in metadata["project"]["license-files"]
    published = rust_notices.NOTICES.relative_to(ROOT).as_posix()
    assert published in (ROOT / "NOTICE.md").read_text(encoding="utf-8")


def test_the_hosted_rust_job_checks_the_document() -> None:
    """The job that has the crates compares the document with them."""
    workflow = (ROOT / ".github/workflows/ci-rust-tests.yml").read_text(encoding="utf-8")
    assert "run: python3 ../tools/rust_notices.py --check" in workflow
    assert "rust-src" in pinned()["components"]
    assert f"components: {', '.join(pinned()['components'])}" in workflow


def test_the_platforms_are_the_ones_of_the_wheel_workflow() -> None:
    """Each runner of the wheel workflow has its target triple."""
    workflow = (ROOT / ".github/workflows/wheels.yml").read_text(encoding="utf-8")
    systems = re.search(r"(?m)^ +os: \[(.*)\]$", workflow)
    assert systems is not None
    assert systems[1].split(", ") == ["ubuntu-latest", "macos-latest", "windows-latest"]
    assert [platform.split("-")[2] for platform in rust_notices.PLATFORMS] == [
        "darwin",
        "windows",
        "linux",
    ]


def test_a_crate_without_a_text_stops_the_run(tmp_path: Path) -> None:
    """A missing licence text is an error, not a shorter document."""
    record = {"name": "bare", "version": "1.0.0", "manifest_path": str(tmp_path / "Cargo.toml")}
    (tmp_path / "README.md").write_text("no terms\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bare 1\.0\.0 ships no licence text"):
        rust_notices.texts(record)


def test_the_texts_keep_their_words_and_lose_trailing_blanks(tmp_path: Path) -> None:
    """Every licence and notice file counts, in the order of the names."""
    (tmp_path / "NOTICE").write_text("a notice", encoding="utf-8")
    (tmp_path / "license-mit").write_bytes(b"\nCopyright (c) A  \r\n\r\n  Permission\r\n")
    (tmp_path / "licenses").mkdir()
    record = {"manifest_path": str(tmp_path / "Cargo.toml")}
    assert rust_notices.texts(record) == ["a notice", "Copyright (c) A\n\n  Permission"]


@with_cargo
def test_only_linked_crates_count() -> None:
    """Crates of tests and build scripts are resolved, but not part of the library."""
    document = rust_notices.metadata(rust_notices.CRATE, "x86_64-unknown-linux-gnu")
    resolved = {package["name"] for package in document["packages"]}
    linked = {item["name"] for item in rust_notices.linked(document, rust_notices.CRATE)}
    assert {"criterion", "proptest", "pyo3-build-config"} <= resolved
    assert not linked & {"criterion", "proptest", "pyo3-build-config", "fusion-core"}


@with_cargo
def test_the_standard_library_links_crates_of_other_authors(tmp_path: Path) -> None:
    """The sources belong to the pinned compiler, and the features of its build count."""
    # Outside the checkout rustup would take another compiler.
    with contextlib.chdir(tmp_path):
        release, sources = rust_notices.compiler()
    assert release == f"rustc {pinned()['channel']}"
    standard = sources / "std"
    platform = "x86_64-unknown-linux-gnu"
    with_features = rust_notices.metadata(standard, platform, rust_notices.STANDARD_FEATURES)
    built = {item["name"] for item in rust_notices.linked(with_features, standard)}
    bare = rust_notices.linked(rust_notices.metadata(standard, platform), standard)
    assert built >= BEHIND_THE_STANDARD_LIBRARY
    assert not {"std", "core", "alloc", "rand"} & built
    # Backtraces bring the readers of debug information.
    assert not {"addr2line", "gimli"} & {item["name"] for item in bare}


@with_cargo
def test_the_document_is_current_and_a_change_is_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tool writes the published document again and refuses any other."""
    output = tmp_path / "notices.txt"
    assert rust_notices.main(["--check", "--output", str(output)]) == 1
    assert "notices.txt is not current" in capsys.readouterr().err
    assert not output.exists()
    assert rust_notices.main(["--output", str(output)]) == 0
    assert output.read_bytes() == rust_notices.NOTICES.read_bytes()
    assert rust_notices.main(["--check", "--output", str(output)]) == 0
    output.write_text(output.read_text(encoding="utf-8") + "more\n", encoding="utf-8")
    assert rust_notices.main(["--check", "--output", str(output)]) == 1

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — owner-supplied brand mark custody tests

"""Owner-supplied brand marks stay byte-identical to the owner's brand kit.

The marks are fixed files supplied by the owner. This module holds each one to an
exact SHA-256, so a mark can neither grow nor change silently, and it holds the
logo block of the README to those files.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BRAND = REPO / "docs" / "assets" / "brand"

MARKS: dict[str, str] = {
    "docs/assets/protoscience_logo.png": (
        "2d6a47a48250952212f9502d1f74801f3911547650b0091826b9ae24b97b5550"
    ),
    "docs/assets/anulum_logo.png": (
        "fe4b3b24226e87045d4aac09284f30ee8a83bd95f9af0509272a063e284067d3"
    ),
    "docs/assets/fortis_studio_logo.jpg": (
        "2ca030309b1c4a8dafcf0cf9de57d2b44fa6ff7725aa915ddb1bdd4718dc9b06"
    ),
    "docs/assets/brand/PROTOSCIENCE.svg": (
        "4e9ce3e8daad06abfd40adaacf6cc1eb0fb9d5de54ce870f6811716f6cba4763"
    ),
    "docs/assets/brand/PROTOSCIENCE_transparent.png": (
        "fecb8c1947c3a766bd444aea120eef3fd86e28d9244943f843d935b727df1e79"
    ),
    "docs/assets/brand/anulum_aaa.svg": (
        "350b0de8ade43bc49fcc36a3970f9fc6bbcc0e4f263f379d660f88e31cb30115"
    ),
    "docs/assets/brand/anulum_aaa_transparent.png": (
        "2efb1126ed18f5999da8efc4863fd1acc56fe5cdebf809d398887066e7ad39fd"
    ),
    "docs/assets/brand/SCPN-RS_emblem_color.svg": (
        "32a720d690d983f2d62cb99d881201fed15fbfabbeba3b6f7062ca1089b09f0b"
    ),
    "docs/assets/brand/SCPN-RS_emblem_color_2048.png": (
        "94a1ea7c3dc364de65b3adc24906515cf3e85379b684cc49e5e1e252a20acae9"
    ),
    "docs/assets/brand/SCPN-RS_emblem_white.svg": (
        "a90502c2332fa5fa1e0e792195ed73c711b2f9c1177880ffdb89912dfa4a88aa"
    ),
    "docs/assets/brand/SCPN-RS_emblem_white_2048.png": (
        "7154c7611b6dc4a5b47a47dbb4f57e98b59a64e6a143f603de5b8c347b743f9d"
    ),
    "docs/assets/brand/SCPN-RS_logo_color.svg": (
        "52852b37dc8269b6d987ed092b9af20cf8760da7a7d16c07d9172b7fed1bea10"
    ),
    "docs/assets/brand/SCPN-RS_logo_color_2048.png": (
        "8fb527ccf2687acfdf2247e4e034e2aa5ab0229325ae8372c17c537cf093c994"
    ),
    "docs/assets/brand/SCPN-RS_logo_white.svg": (
        "12f42e23df1495e6f9cedd4d72ea38646609b57e105dd98c1699d39fbdba1118"
    ),
    "docs/assets/brand/SCPN-RS_logo_white_2048.png": (
        "1a7ade1c4139343c9e48cac8760534e07ebe5ef6aa41272e935991fda63943b1"
    ),
}


def digest(path: Path) -> str:
    """Return the SHA-256 hex digest of one file.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    str
        Lower-case hexadecimal SHA-256 of the file bytes.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(("relative", "expected"), sorted(MARKS.items()))
def test_mark_is_byte_identical_to_the_owner_kit(relative: str, expected: str) -> None:
    """Every pinned mark exists and carries exactly the owner's bytes."""
    assert digest(REPO / relative) == expected


def test_brand_directory_holds_exactly_the_pinned_marks() -> None:
    """No unpinned file can enter the brand directory unnoticed."""
    present = {f"docs/assets/brand/{path.name}" for path in BRAND.iterdir()}
    pinned = {path for path in MARKS if path.startswith("docs/assets/brand/")}
    assert present == pinned


def test_the_readme_shows_the_three_logos_at_a_fixed_height() -> None:
    """The logo block names the owner's files and never their natural size."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    shown = re.findall(
        r'<img src="(docs/assets/[^"/]+_logo\.[a-z]+)" height="(\d+)" alt="([^"]+)">',
        readme,
    )
    assert shown == [
        ("docs/assets/protoscience_logo.png", "44", "PROTOSCIENCE"),
        ("docs/assets/anulum_logo.png", "70", "ANULUM"),
        ("docs/assets/fortis_studio_logo.jpg", "70", "Fortis Studio"),
    ]
    assert {name for name, _, _ in shown} <= set(MARKS)


def test_a_changed_mark_byte_is_detected(tmp_path: Path) -> None:
    """A single changed byte gives a different digest than the pinned one."""
    original = REPO / "docs/assets/brand/PROTOSCIENCE.svg"
    copy = tmp_path / "PROTOSCIENCE.svg"
    data = bytearray(original.read_bytes())
    data[-2] ^= 0x01
    copy.write_bytes(bytes(data))
    assert digest(copy) != MARKS["docs/assets/brand/PROTOSCIENCE.svg"]

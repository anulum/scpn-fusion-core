# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — what the shot downloader says without the MDSplus module
"""The downloader names the origin of a module that no registry of packages holds."""

from __future__ import annotations

from pathlib import Path

from tools.download_diiid_data import download_shot_data


def test_a_shot_without_module_and_reference_says_where_the_module_comes_from(
    tmp_path: Path,
) -> None:
    """The module comes with its own distribution, and nobody holds its name on PyPI."""
    result = download_shot_data("DIII-D", 1, ["Ip", "q95"], cache_dir=tmp_path)
    assert result.source == "missing"
    assert result.signals == {}
    assert set(result.errors) == {"Ip", "q95"}
    for message in result.errors.values():
        assert "https://github.com/MDSplus/mdsplus" in message
        assert "pip install" not in message
    assert list(tmp_path.iterdir()) == []

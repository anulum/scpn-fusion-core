# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — benchmark figures from recorded results
"""The figure tool draws what was recorded or run, and says when it cannot."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from tools.generate_benchmark_plots import main

LATENCY = "controller_latency_comparison"
SUPPRESSION = "turbulence_suppression"
PRESENT = {
    f"{name}_control_policy_latency_us": value
    for name, value in (("p50", 10.5), ("p95", 20.5), ("p99", 30.5))
}


def write_report(path: Path, controllers: object) -> Path:
    """Write a campaign report with the given controllers."""
    path.write_text(json.dumps({"controllers": controllers}), encoding="utf-8")
    return path


def draw(directory: Path, report: Path, year: int) -> int:
    """Run the tool as a user does, on the first day of a year."""
    arguments = ["--quick", "--output-dir", str(directory), "--report", str(report)]
    return main(arguments, today=date(year, 1, 1))


def metadata(path: Path) -> dict[str, str]:
    """Return the text entries of a PNG file."""
    with Image.open(path) as image:
        assert isinstance(image, PngImagePlugin.PngImageFile)
        return dict(image.text)


def test_a_figure_keeps_its_year_until_its_drawing_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Draw both figures, repeat them in the next year, then change one measurement."""
    controllers: dict[str, dict[str, float | None]] = {
        "measured": {"n_episodes": 3, **PRESENT},
        "without a model": {"n_episodes": 0, **dict.fromkeys(PRESENT)},
        "not a number": {"n_episodes": 1, **PRESENT, "p95_control_policy_latency_us": True},
    }
    report = write_report(tmp_path / "report.json", controllers)
    recorded = report.read_bytes()
    figures = tmp_path / "figures"
    assert draw(figures, report, 2026) == 0
    assert report.read_bytes() == recorded
    assert {path.stem for path in figures.iterdir()} == {LATENCY, SUPPRESSION}
    first = metadata(figures / f"{LATENCY}.png")
    assert set(first) == {"Title", "Author", "Description", "Copyright", "Comment"}
    assert first["Copyright"].startswith("1996-2026 Miroslav Šotek")
    capsys.readouterr()

    assert draw(figures, report, 2027) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{LATENCY}: unchanged",
        f"{SUPPRESSION}: unchanged",
    ]
    assert metadata(figures / f"{LATENCY}.png") == first

    controllers["measured"]["p99_control_policy_latency_us"] = 40.5
    write_report(report, controllers)
    assert draw(figures, report, 2027) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{LATENCY}: written",
        f"{SUPPRESSION}: unchanged",
    ]
    copyright_line = metadata(figures / f"{LATENCY}.png")["Copyright"]
    assert "1996-2027 Miroslav" in copyright_line and "2020-2027 Miroslav" in copyright_line


@pytest.mark.parametrize(
    ("controllers", "reason"),
    [
        (None, "no campaign report"),
        ([], "has no controllers"),
        ({"without a model": dict.fromkeys(PRESENT)}, "has no measured latency"),
    ],
)
def test_a_figure_without_data_is_refused_and_the_other_is_drawn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], controllers: object, reason: str
) -> None:
    """No figure takes the place of one whose data are missing."""
    report = tmp_path / "report.json"
    if controllers is not None:
        write_report(report, controllers)
    assert draw(tmp_path / "figures", report, 2026) == 1
    assert f"{LATENCY}: not drawn" in (message := capsys.readouterr().err)
    assert reason in message
    assert [path.stem for path in (tmp_path / "figures").iterdir()] == [SUPPRESSION]

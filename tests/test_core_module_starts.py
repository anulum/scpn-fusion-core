# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — starts of the core modules
"""Core modules that a user starts with ``python -m`` find their data anywhere."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from scpn_fusion._data_paths import data_root
from scpn_fusion.core.stability_analyzer import StabilityAnalyzer

REFERENCE = data_root() / "validation"


def start(module: str, directory: Path) -> str:
    """Run a core module from a directory and return what it writes to the terminal.

    Parameters
    ----------
    module
        Name of the module below ``scpn_fusion.core``.
    directory
        Working directory; generated files go to its folder ``artifacts``.

    Returns
    -------
    str
        Standard output and standard error of a run that ended without an error.
    """
    completed = subprocess.run(
        [sys.executable, "-m", f"scpn_fusion.core.{module}"],
        cwd=directory,
        env={
            **os.environ,
            "PYTHONPATH": str(data_root() / "src"),
            "MPLBACKEND": "Agg",
            "SCPN_ARTIFACT_DIR": str(directory / "artifacts"),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    return completed.stdout


def is_picture(path: Path) -> bool:
    """Say whether a file holds a PNG picture."""
    return path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_the_stability_analysis_starts_with_the_analytic_configuration(tmp_path: Path) -> None:
    """The start reports the force in the bundled reactor and leaves its picture where it runs."""
    analyzer = StabilityAnalyzer(str(REFERENCE / "iter_analytic_config.json"))
    current = analyzer.kernel.cfg["physics"]["plasma_current_target"]
    radial_force, _, _ = analyzer.calculate_forces(6.2, 0.0, current)

    report = start("stability_analyzer", tmp_path)

    assert f"Radial Force:   {radial_force / 1e6:.2f} MN" in report
    assert is_picture(tmp_path / "Stability_Eigenanalysis.png")


def test_the_heating_example_starts_with_the_validated_configuration(tmp_path: Path) -> None:
    """The start traces its rays through the bundled reactor and draws them."""
    assert "Saved: RF_Heating_Rays.png" in start("rf_heating", tmp_path)
    assert is_picture(tmp_path / "RF_Heating_Rays.png")


def test_the_force_balance_starts_and_leaves_the_reference_alone(tmp_path: Path) -> None:
    """The balanced coils of the bundled reactor go to the artifact folder of the user."""
    reference = REFERENCE / "iter_force_balanced.json"
    before = reference.read_bytes()

    start("force_balance", tmp_path)

    written = tmp_path / "artifacts" / "iter_force_balanced.json"
    balanced = json.loads(written.read_text(encoding="utf-8"))
    given = json.loads((REFERENCE / "iter_validated_config.json").read_text(encoding="utf-8"))
    assert balanced["reactor_name"] == given["reactor_name"]
    # The solver moves the third and the fourth coil together and no other one.
    changed = [
        index
        for index, (new, old) in enumerate(zip(balanced["coils"], given["coils"], strict=True))
        if new["current"] != old["current"]
    ]
    assert changed == [2, 3]
    assert balanced["coils"][2]["current"] == balanced["coils"][3]["current"]
    assert reference.read_bytes() == before


def test_the_whole_device_model_starts_with_the_validated_configuration(tmp_path: Path) -> None:
    """The start runs its short discharge in the bundled reactor and draws it."""
    start("wdm_engine", tmp_path)
    assert is_picture(tmp_path / "WDM_Simulation_Result.png")

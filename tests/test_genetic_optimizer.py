# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the calibration by differential evolution
"""Tests of the solver call that the genetic calibration repeats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from calibration.genetic_optimizer import solve_quietly
from scpn_fusion.core.fusion_kernel import FusionKernel


@pytest.fixture
def kernel(tmp_path: Path) -> FusionKernel:
    """Return a small real solver with one coil."""
    config = {
        "reactor_name": "small",
        "grid_resolution": [17, 17],
        "dimensions": {"R_min": 2.0, "R_max": 10.0, "Z_min": -6.0, "Z_max": 6.0},
        "physics": {"plasma_current_target": 15.0, "vacuum_permeability": 1.0},
        "coils": [{"name": "CS", "r": 1.7, "z": 0.0, "current": 1.0}],
        "solver": {"max_iterations": 3, "convergence_threshold": 1e-3, "relaxation_factor": 0.1},
    }
    path = tmp_path / "small.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return FusionKernel(str(path))


def test_a_solved_case_prints_nothing(
    kernel: FusionKernel, capsys: pytest.CaptureFixture[str]
) -> None:
    """The progress of the solver stays out of the output of the calibration."""
    capsys.readouterr()
    assert solve_quietly(kernel)
    assert capsys.readouterr().out == ""


def test_a_failed_solve_is_told_and_the_output_comes_back(kernel: FusionKernel) -> None:
    """Currents without an equilibrium are reported, not passed over."""
    kernel.cfg["solver"]["relaxation_factor"] = "fast"
    before = sys.stdout
    assert not solve_quietly(kernel)
    assert sys.stdout is before

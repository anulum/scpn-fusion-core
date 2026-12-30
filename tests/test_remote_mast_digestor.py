# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — MAST digest tool tests
"""Tests of the MAST digest: ten equilibria on the flat top of one shot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_fusion.core.frc_rigid_rotor import RigidRotorFRCInputs, solve_frc_equilibrium
from tools.remote_mast_digestor import digest_shot_summary, process_shot_comparison


def _trapezoid(peak_a: float) -> NDArray[np.float64]:
    """A current that rises for 0.1 s, stays for 0.2 s and falls for 0.1 s."""
    time = np.linspace(0.0, 0.4, 41)
    return peak_a * np.clip(np.minimum(time, 0.4 - time) / 0.1, 0.0, 1.0)


def test_a_constant_flat_top_gives_the_residual_of_its_one_equilibrium() -> None:
    """Samples outside the constant part differ, so the flat top is asked for alone."""
    current = np.where(_trapezoid(6.0e5) < 6.0e5, 0.0, 6.0e5)
    result = digest_shot_summary(30419, {"ip": current, "density": np.full(41, 3.0e19)})
    state = solve_frc_equilibrium(
        RigidRotorFRCInputs(3.0e19, 1500.0, 800.0, 0.0, 0.6, 6.0e5 * 2e-7 / 0.6, 0.03),
        np.linspace(0.0, 0.72, 128),
    )
    assert result is not None
    assert result["mean_force_balance_residual_linf"] == pytest.approx(
        state.force_balance_residual_linf, rel=1e-12
    )
    assert (result["shot_id"], result["samples"]) == (30419, 10)
    assert result["max_ip_ma"] == pytest.approx(0.6)


def test_a_missing_density_uses_the_lowest_density_of_the_tool() -> None:
    """Density zero stands for no measurement; the solver gets 1e18 per cubic metre."""
    current = _trapezoid(6.0e5)
    absent = digest_shot_summary(1, {"ip": current, "density": np.zeros(41)})
    lowest = digest_shot_summary(1, {"ip": current, "density": np.full(41, 1.0e18)})
    assert absent is not None
    assert absent == lowest


def test_a_shot_without_current_has_no_flat_top(caplog: pytest.LogCaptureFixture) -> None:
    """No result is given, and the reason is logged."""
    assert digest_shot_summary(7, {"ip": np.zeros(5), "density": np.ones(5)}) is None
    assert "Shot 7: No stable flattop found." in caplog.text


def test_a_shot_that_cannot_be_read_gives_no_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A cache folder that is a file stops the reading before any connection."""
    occupied = tmp_path / "cache"
    occupied.write_text("", encoding="utf-8")
    assert process_shot_comparison(30419, occupied) is None
    assert "Error processing Shot 30419" in caplog.text

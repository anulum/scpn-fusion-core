# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scpn_fusion.core.fno_turbulence_suppressor import (
    SpectralTurbulenceGenerator,
    run_fno_simulation,
)


class TestSpectralTurbulenceGeneratorInit:
    def test_default(self) -> None:
        gen = SpectralTurbulenceGenerator(size=16, seed=42)
        assert gen.size == 16
        assert gen.field.shape == (16, 16)
        assert gen.zonal_flow == 0.0

    def test_seed_rng_exclusive(self) -> None:
        with pytest.raises(ValueError, match="seed or rng"):
            SpectralTurbulenceGenerator(seed=1, rng=np.random.default_rng(1))


class TestStep:
    def test_returns_field(self) -> None:
        gen = SpectralTurbulenceGenerator(size=16, seed=42)
        field = gen.step(dt=0.01)
        assert field.shape == (16, 16)
        assert np.all(np.isfinite(field))

    def test_zonal_flow_grows(self) -> None:
        gen = SpectralTurbulenceGenerator(size=16, seed=42)
        for _ in range(20):
            gen.step(dt=0.01)
        assert gen.zonal_flow >= 0.0

    def test_damping_reduces_energy(self) -> None:
        gen1 = SpectralTurbulenceGenerator(size=16, seed=42)
        gen2 = SpectralTurbulenceGenerator(size=16, seed=42)
        for _ in range(20):
            gen1.step(dt=0.01, damping=0.0)
            gen2.step(dt=0.01, damping=0.9)
        e1 = np.mean(gen1.field**2)
        e2 = np.mean(gen2.field**2)
        assert e2 <= e1

    def test_deterministic_with_seed(self) -> None:
        g1 = SpectralTurbulenceGenerator(size=16, seed=42)
        g2 = SpectralTurbulenceGenerator(size=16, seed=42)
        for _ in range(10):
            f1 = g1.step(dt=0.01)
            f2 = g2.step(dt=0.01)
        np.testing.assert_array_equal(f1, f2)

    def test_multiple_steps_stable(self) -> None:
        gen = SpectralTurbulenceGenerator(size=16, seed=42)
        for _ in range(100):
            field = gen.step(dt=0.01)
        assert np.all(np.isfinite(field))


def test_the_run_tells_its_course_and_saves_its_picture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print every twentieth step and write the picture to the named file."""
    picture = tmp_path / "run.png"
    summary = run_fno_simulation(21, seed=3, output_path=str(picture))
    lines = capsys.readouterr().out.splitlines()
    assert summary["plot_saved"] is True
    assert summary["plot_error"] is None
    assert picture.read_bytes().startswith(b"\x89PNG")
    assert "Using backend=compat_reduced_order (legacy_enabled=False)." in lines
    assert "Running 21 steps of Gyro-Fluid dynamics..." in lines
    assert [line.split(":")[0] for line in lines if line.startswith("Step")] == [
        "Step 0",
        "Step 20",
    ]
    assert lines[-1] == f"Analysis saved: {picture}"


def test_a_picture_that_cannot_be_written_leaves_the_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report the reason and return the same energies as a run without a picture."""
    summary = run_fno_simulation(21, seed=3, output_path=str(tmp_path / "absent" / "run.png"))
    assert summary["plot_saved"] is False
    assert "absent" in summary["plot_error"]
    assert "Simulation completed without plot artifact: " in capsys.readouterr().out
    plain = run_fno_simulation(21, seed=3, save_plot=False, verbose=False)
    assert summary["final_energy"] == plain["final_energy"]

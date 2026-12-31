# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — G-EQDSK Parser Tests
"""Tests for the G-EQDSK reader/writer round-trip and SPARC data parsing."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from scpn_fusion.core.eqdsk import GEqdsk, read_geqdsk, write_geqdsk

SPARC_DIR = Path(__file__).resolve().parent.parent / "validation" / "reference_data" / "sparc"


# ── Helpers ────────────────────────────────────────────────────────────


def _make_synthetic(nw: int = 17, nh: int = 17) -> GEqdsk:
    """Build a small synthetic equilibrium for round-trip testing."""
    R = np.linspace(1.0, 3.0, nw)
    Z = np.linspace(-1.5, 1.5, nh)
    RR, ZZ = np.meshgrid(R, Z)
    psi = np.sin(np.pi * (RR - 1.0) / 2.0) * np.cos(np.pi * ZZ / 3.0)

    return GEqdsk(
        description="synthetic test equilibrium",
        nw=nw,
        nh=nh,
        rdim=2.0,
        zdim=3.0,
        rcentr=2.0,
        rleft=1.0,
        zmid=0.0,
        rmaxis=2.0,
        zmaxis=0.0,
        simag=0.0,
        sibry=1.0,
        bcentr=5.3,
        current=15e6,
        fpol=np.linspace(10.0, 9.5, nw),
        pres=np.linspace(1e5, 0, nw),
        ffprime=np.linspace(-0.5, 0.0, nw),
        pprime=np.linspace(-1e4, 0, nw),
        qpsi=np.linspace(1.0, 5.0, nw),
        psirz=psi,
        rbdry=np.array([1.5, 2.5, 2.5, 1.5]),
        zbdry=np.array([0.0, 0.5, -0.5, 0.0]),
        rlim=np.array([1.0, 3.0, 3.0, 1.0]),
        zlim=np.array([-1.5, -1.5, 1.5, 1.5]),
    )


def _write_scaled_sparc_fixture(path: Path) -> tuple[GEqdsk, GEqdsk]:
    """Create a synthetic SPARC-named GEQDSK fixture with scaled profiles."""
    base = _make_synthetic()
    scaled = _make_synthetic()
    scale = 1.0 / (2.0 * np.pi)
    scaled.ffprime = base.ffprime * scale
    scaled.pprime = base.pprime * scale
    scaled.description = "sparc style synthetic fixture"
    write_geqdsk(scaled, path)
    return base, scaled


# ── Round-trip tests ──────────────────────────────────────────────────


class TestEqdskRoundTrip:
    """Write then read synthetic GEQDSK; values must survive the trip."""

    def test_scalars(self):
        eq = _make_synthetic()
        with tempfile.NamedTemporaryFile(suffix=".geqdsk", delete=False) as f:
            path = Path(f.name)
        write_geqdsk(eq, path)
        eq2 = read_geqdsk(path)
        path.unlink()

        assert eq2.nw == eq.nw
        assert eq2.nh == eq.nh
        assert abs(eq2.rdim - eq.rdim) < 1e-6
        assert abs(eq2.rmaxis - eq.rmaxis) < 1e-6
        assert abs(eq2.bcentr - eq.bcentr) < 1e-6
        assert abs(eq2.current - eq.current) < 1.0  # 1 A tolerance

    def test_profiles(self):
        eq = _make_synthetic()
        with tempfile.NamedTemporaryFile(suffix=".geqdsk", delete=False) as f:
            path = Path(f.name)
        write_geqdsk(eq, path)
        eq2 = read_geqdsk(path)
        path.unlink()

        np.testing.assert_allclose(eq2.fpol, eq.fpol, atol=1e-6)
        np.testing.assert_allclose(eq2.pres, eq.pres, rtol=1e-5)
        np.testing.assert_allclose(eq2.qpsi, eq.qpsi, atol=1e-6)

    def test_flux_map(self):
        eq = _make_synthetic()
        with tempfile.NamedTemporaryFile(suffix=".geqdsk", delete=False) as f:
            path = Path(f.name)
        write_geqdsk(eq, path)
        eq2 = read_geqdsk(path)
        path.unlink()

        np.testing.assert_allclose(eq2.psirz, eq.psirz, atol=1e-6)

    def test_boundary_limiter(self):
        eq = _make_synthetic()
        with tempfile.NamedTemporaryFile(suffix=".geqdsk", delete=False) as f:
            path = Path(f.name)
        write_geqdsk(eq, path)
        eq2 = read_geqdsk(path)
        path.unlink()

        np.testing.assert_allclose(eq2.rbdry, eq.rbdry, atol=1e-6)
        np.testing.assert_allclose(eq2.zbdry, eq.zbdry, atol=1e-6)
        np.testing.assert_allclose(eq2.rlim, eq.rlim, atol=1e-6)


# ── SPARC data tests ─────────────────────────────────────────────────


@pytest.mark.skipif(
    not SPARC_DIR.exists(),
    reason="SPARC reference data not available",
)
class TestSparcData:
    """Validate SPARC GEQDSK files parse with correct physical values."""

    def test_lmode_vv_dimensions(self):
        eq = read_geqdsk(SPARC_DIR / "lmode_vv.geqdsk")
        assert eq.nw == 129
        assert eq.nh == 129
        assert eq.psirz.shape == (129, 129)

    def test_lmode_vv_physics(self):
        eq = read_geqdsk(SPARC_DIR / "lmode_vv.geqdsk")
        assert abs(eq.bcentr) == pytest.approx(12.16, abs=0.5)
        assert abs(eq.current / 1e6) == pytest.approx(8.5, abs=0.5)
        assert eq.rmaxis == pytest.approx(1.85, abs=0.05)

    def test_sparc_1310_full_current(self):
        eq = read_geqdsk(SPARC_DIR / "sparc_1310.eqdsk")
        assert abs(eq.current / 1e6) == pytest.approx(8.7, abs=0.2)
        assert eq.nw == 61
        assert len(eq.fpol) == 61

    def test_all_files_parse(self):
        """Every GEQDSK/EQDSK file in the directory must parse."""
        files = list(SPARC_DIR.glob("*.geqdsk")) + list(SPARC_DIR.glob("*.eqdsk"))
        assert len(files) >= 5, "Expected at least 5 equilibrium files"
        for f in files:
            eq = read_geqdsk(f)
            assert eq.nw > 0
            assert eq.nh > 0
            assert eq.psirz.shape == (eq.nh, eq.nw)

    def test_q_profile_physical(self):
        eq = read_geqdsk(SPARC_DIR / "lmode_vv.geqdsk")
        q = np.abs(eq.qpsi)
        # q should be order ~1 at axis, ~3-5 at edge for standard tokamak
        assert q[0] > 0.5
        assert q[-1] < 50

    def test_boundary_closed(self):
        eq = read_geqdsk(SPARC_DIR / "lmode_vv.geqdsk")
        assert len(eq.rbdry) > 10
        # Boundary should roughly close (first ~ last point)
        assert abs(eq.rbdry[0] - eq.rbdry[-1]) < 0.1
        assert abs(eq.zbdry[0] - eq.zbdry[-1]) < 0.1


# ── Derived properties ────────────────────────────────────────────────


class TestGEqdskProperties:
    """Test derived grid and normalisation methods."""

    def test_r_grid(self):
        eq = _make_synthetic()
        r = eq.r
        assert len(r) == eq.nw
        assert r[0] == pytest.approx(eq.rleft)
        assert r[-1] == pytest.approx(eq.rleft + eq.rdim)

    def test_z_grid(self):
        eq = _make_synthetic()
        z = eq.z
        assert len(z) == eq.nh
        assert z[0] == pytest.approx(eq.zmid - eq.zdim / 2)

    def test_psi_norm(self):
        eq = _make_synthetic()
        pn = eq.psi_norm
        assert pn[0] == pytest.approx(0.0)
        assert pn[-1] == pytest.approx(1.0)

    def test_to_config(self):
        eq = _make_synthetic()
        cfg = eq.to_config("test-reactor")
        assert cfg["reactor_name"] == "test-reactor"
        assert cfg["grid_resolution"] == [eq.nw, eq.nh]
        assert cfg["physics"]["plasma_current_target"] == pytest.approx(15.0, abs=0.1)
        fb = cfg["free_boundary"]
        np.testing.assert_allclose(
            fb["target_flux_points"],
            np.column_stack([eq.rbdry, eq.zbdry]),
            atol=0.0,
        )
        np.testing.assert_allclose(
            fb["target_flux_values"],
            np.full(eq.rbdry.shape[0], eq.sibry),
            atol=0.0,
        )
        np.testing.assert_allclose(fb["limiter_points"], np.column_stack([eq.rlim, eq.zlim]))
        assert fb["magnetic_axis"] == [pytest.approx(eq.rmaxis), pytest.approx(eq.zmaxis)]
        assert fb["psi_axis"] == pytest.approx(eq.simag)
        assert fb["psi_boundary"] == pytest.approx(eq.sibry)
        assert fb["boundary_source"] == "geqdsk_rbdry_zbdry"

    def test_to_config_rejects_invalid_boundary_metadata(self):
        eq = _make_synthetic()
        eq.zbdry = eq.zbdry[:-1]
        with pytest.raises(ValueError, match="boundary R/Z arrays"):
            eq.to_config()

        eq = _make_synthetic()
        eq.rlim = eq.rlim.copy()
        eq.rlim[0] = np.nan
        with pytest.raises(ValueError, match="limiter contour"):
            eq.to_config()


class TestGEqdskParserHardening:
    """Malformed GEQDSK inputs must fail before large allocation."""

    def test_read_geqdsk_rejects_oversized_file_before_read(self, tmp_path: Path) -> None:
        path = tmp_path / "huge.geqdsk"
        with path.open("wb") as handle:
            handle.truncate(11 * 1024 * 1024)

        with pytest.raises(ValueError, match="GEQDSK file too large"):
            read_geqdsk(path)

    def test_read_geqdsk_rejects_absurd_grid_dimensions(self, tmp_path: Path) -> None:
        path = tmp_path / "absurd.geqdsk"
        path.write_text("absurd 0 1000000 1000000\n", encoding="utf-8")

        with pytest.raises(ValueError, match="grid dimensions"):
            read_geqdsk(path)


class TestEqdskSourceConvention:
    """Source-convention controls for known public SPARC cases."""

    def test_default_read_is_strict_raw_canonical(self, tmp_path: Path) -> None:
        base, _scaled = _write_scaled_sparc_fixture(tmp_path / "sparc_1310.eqdsk")
        eq = read_geqdsk(tmp_path / "sparc_1310.eqdsk")

        assert eq.source_convention == "raw_canonical"
        assert eq.source_convention_adapter == "not_applied"
        assert not eq.source_convention_adapter_pass
        np.testing.assert_allclose(eq.ffprime, base.ffprime * (1.0 / (2.0 * np.pi)), rtol=0, atol=0)
        np.testing.assert_allclose(eq.pprime, base.pprime * (1.0 / (2.0 * np.pi)), rtol=0, atol=0)

    def test_named_public_adapter_applies_scale_on_request(self, tmp_path: Path) -> None:
        base, _scaled = _write_scaled_sparc_fixture(tmp_path / "sparc_1310.eqdsk")
        eq = read_geqdsk(
            tmp_path / "sparc_1310.eqdsk",
            source_convention_mode="public_sparc_named_adapter",
        )

        assert eq.source_convention == "canonical"
        assert eq.source_convention_adapter == "scaled_by_2pi"
        assert eq.source_convention_adapter_pass
        assert eq.source_convention_metadata["provenance"] == "public_sparc_named_adapter"
        np.testing.assert_allclose(eq.ffprime, base.ffprime, rtol=0, atol=0)
        np.testing.assert_allclose(eq.pprime, base.pprime, rtol=0, atol=0)

    def test_named_adapter_only_applies_to_known_cases(self, tmp_path: Path) -> None:
        _, scaled = _write_scaled_sparc_fixture(tmp_path / "other_sparc_style_case.eqdsk")
        eq = read_geqdsk(
            tmp_path / "other_sparc_style_case.eqdsk",
            source_convention_mode="public_sparc_named_adapter",
        )

        assert eq.source_convention == "raw_canonical"
        assert eq.source_convention_adapter == "no_named_adapter"
        assert not eq.source_convention_adapter_pass
        assert eq.source_convention_metadata["provenance"] == "public_sparc_named_adapter_no_match"
        np.testing.assert_allclose(eq.ffprime, scaled.ffprime, rtol=0, atol=0)
        np.testing.assert_allclose(eq.pprime, scaled.pprime, rtol=0, atol=0)


class TestSizesOfAWrittenFile:
    """A file announces its sizes once, so every array has to keep them."""

    @pytest.mark.parametrize("name", ["fpol", "pres", "ffprime", "pprime", "qpsi"])
    def test_a_short_profile_is_refused(self, tmp_path: Path, name: str) -> None:
        """The reader would take the next values for the missing ones."""
        eq = _make_synthetic()
        setattr(eq, name, getattr(eq, name)[1:])
        path = tmp_path / "short.geqdsk"
        with pytest.raises(ValueError, match=f"{name} has 16 values, a grid of 17"):
            write_geqdsk(eq, path)
        assert not path.exists()

    def test_a_turned_map_is_refused(self, tmp_path: Path) -> None:
        """Rows are heights in this format."""
        eq = _make_synthetic(nw=17, nh=21)
        eq.psirz = eq.psirz.T
        with pytest.raises(ValueError, match="psirz must have the shape"):
            write_geqdsk(eq, tmp_path / "turned.geqdsk")

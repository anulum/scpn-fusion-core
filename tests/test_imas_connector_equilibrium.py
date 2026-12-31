# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Tests: IMAS equilibrium payload validation branches

from __future__ import annotations

import copy
from dataclasses import replace
from math import pi
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from scpn_fusion.core.eqdsk import GEqdsk, read_geqdsk
from scpn_fusion.io.imas_connector_equilibrium import (
    IMAS_DD_VERSION,
    geqdsk_to_imas_equilibrium,
    imas_equilibrium_layout,
    imas_equilibrium_to_geqdsk,
    legacy_imas_equilibrium_to_geqdsk,
    validate_imas_equilibrium_payload,
)

SPARC = Path(__file__).resolve().parents[1] / "validation/reference_data/sparc/sparc_1310.eqdsk"
#: What scpn-fusion 4.1.0 wrote for a map of three heights and two radii.
LEGACY: dict[str, Any] = {
    "ids_properties": {
        "homogeneous_time": 1,
        "comment": "SCPN Fusion Core IMAS export (shot=0, run=0)",
    },
    "time": [0.0],
    "time_slice": [
        {
            "time": 0.0,
            "global_quantities": {
                "ip": 1000000.0,
                "magnetic_axis": {"r": 1.7, "z": 0.1},
                "psi_axis": -0.5,
                "psi_boundary": -0.1,
                "vacuum_toroidal_field": {"r0": 1.6, "b0": 2.0},
            },
            "profiles_1d": {
                "psi": [3.0, 4.0],
                "q": [1.0, 4.0],
                "pressure": [30000.0, 0.0],
                "f": [3.2, 3.1],
                "psi_norm": [0.0, 1.0],
            },
            "profiles_2d": [
                {
                    "psi": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                    "grid": {"dim1": [1.0, 2.0], "dim2": [-1.0, 0.0, 1.0]},
                    "grid_type": {"index": 1, "name": "rectangular"},
                }
            ],
            "boundary": {"outline": {"r": [1.2, 1.8], "z": [-0.5, 0.5]}},
        }
    ],
    "code": {"name": "SCPN-Fusion-Core", "version": "2.0.0"},
}


def _sample_geqdsk(nw: int = 4, nh: int = 4) -> GEqdsk:
    """Minimal valid GEqdsk with a strictly-increasing rectangular grid."""
    return GEqdsk(
        description="test equilibrium",
        nw=nw,
        nh=nh,
        rdim=2.0,
        zdim=3.0,
        rcentr=1.7,
        rleft=1.0,
        zmid=0.0,
        rmaxis=1.65,
        zmaxis=0.02,
        simag=-1.5,
        sibry=-0.2,
        bcentr=5.3,
        current=15e6,
        fpol=np.linspace(4.0, 5.0, nw),
        pres=np.linspace(3e4, 0.0, nw),
        ffprime=np.linspace(4.0, 5.0, nw) * (5.0 - 4.0) / (-0.2 + 1.5),
        pprime=np.full(nw, -3e4 / (-0.2 + 1.5)),
        qpsi=np.linspace(1.0, 6.0, nw),
        psirz=np.random.default_rng(42).standard_normal((nh, nw)),
        rbdry=np.array([1.2, 1.8, 2.5, 1.2], dtype=np.float64),
        zbdry=np.array([-1.0, -1.2, 0.5, 1.0], dtype=np.float64),
        rlim=np.array([], dtype=np.float64),
        zlim=np.array([], dtype=np.float64),
    )


def _valid_payload() -> dict[str, Any]:
    """A schema-valid IMAS equilibrium IDS to be mutated per invalid case."""
    return geqdsk_to_imas_equilibrium(_sample_geqdsk(), source_cocos=1)


def _first_profile(payload: dict[str, Any]) -> dict[str, Any]:
    return cast("dict[str, Any]", payload["time_slice"][0]["profiles_2d"][0])


class TestValidatePayloadRejectsMalformedSchema:
    """validate_imas_equilibrium_payload rejects each malformed field independently."""

    def test_missing_required_keys(self) -> None:
        payload = _valid_payload()
        del payload["time"]
        with pytest.raises(ValueError, match="missing keys"):
            validate_imas_equilibrium_payload(payload)

    def test_time_slice_not_sequence(self) -> None:
        payload = _valid_payload()
        payload["time_slice"] = "not-a-sequence"
        with pytest.raises(ValueError, match="time_slice must be a non-empty sequence"):
            validate_imas_equilibrium_payload(payload)

    def test_time_slice_empty(self) -> None:
        payload = _valid_payload()
        payload["time_slice"] = []
        with pytest.raises(ValueError, match="at least one time_slice"):
            validate_imas_equilibrium_payload(payload)

    def test_time_slice_exceeds_safety_limit(self) -> None:
        payload = _valid_payload()
        slice0 = payload["time_slice"][0]
        payload["time_slice"] = [slice0] * 1025
        with pytest.raises(ValueError, match="exceeds safety limit 1024"):
            validate_imas_equilibrium_payload(payload)

    def test_time_slice_first_entry_not_mapping(self) -> None:
        payload = _valid_payload()
        payload["time_slice"] = [42]
        with pytest.raises(ValueError, match="time_slice\\[0\\] must be a mapping"):
            validate_imas_equilibrium_payload(payload)

    def test_profiles_2d_not_sequence(self) -> None:
        payload = _valid_payload()
        payload["time_slice"][0]["profiles_2d"] = "not-a-sequence"
        with pytest.raises(ValueError, match="profiles_2d must be a sequence"):
            validate_imas_equilibrium_payload(payload)

    def test_profiles_2d_empty(self) -> None:
        payload = _valid_payload()
        payload["time_slice"][0]["profiles_2d"] = []
        with pytest.raises(ValueError, match="at least one profiles_2d entry"):
            validate_imas_equilibrium_payload(payload)

    def test_profiles_2d_exceeds_safety_limit(self) -> None:
        payload = _valid_payload()
        profile0 = _first_profile(payload)
        payload["time_slice"][0]["profiles_2d"] = [profile0] * 65
        with pytest.raises(ValueError, match="exceeds safety limit 64"):
            validate_imas_equilibrium_payload(payload)

    def test_profiles_2d_first_entry_not_mapping(self) -> None:
        payload = _valid_payload()
        payload["time_slice"][0]["profiles_2d"] = [42]
        with pytest.raises(ValueError, match="profiles_2d\\[0\\] must be a mapping"):
            validate_imas_equilibrium_payload(payload)

    def test_grid_not_mapping(self) -> None:
        payload = _valid_payload()
        _first_profile(payload)["grid"] = "not-a-mapping"
        with pytest.raises(ValueError, match="grid must be a mapping"):
            validate_imas_equilibrium_payload(payload)

    def test_psi_not_sequence(self) -> None:
        payload = _valid_payload()
        _first_profile(payload)["psi"] = "not-a-sequence"
        with pytest.raises(ValueError, match="psi must be a 2-D sequence"):
            validate_imas_equilibrium_payload(payload)

    def test_psi_row_count_mismatch(self) -> None:
        payload = _valid_payload()
        profile = _first_profile(payload)
        nh = len(profile["grid"]["dim2"])
        profile["psi"] = [[0.0] * nh]  # one row, but grid dim1 has several
        with pytest.raises(ValueError, match="psi row count must match grid dim1"):
            validate_imas_equilibrium_payload(payload)

    def test_psi_column_count_mismatch(self) -> None:
        payload = _valid_payload()
        profile = _first_profile(payload)
        nw = len(profile["grid"]["dim1"])
        nh = len(profile["grid"]["dim2"])
        profile["psi"] = [[0.0] * (nh + 1) for _ in range(nw)]
        with pytest.raises(ValueError, match="psi column count must match grid dim2"):
            validate_imas_equilibrium_payload(payload)


class TestGeqdskToImasGuards:
    """geqdsk_to_imas_equilibrium rejects a degenerate flux map."""

    def test_empty_psirz_is_rejected(self) -> None:
        eq = GEqdsk(nw=2, nh=2)
        assert eq.psirz.size == 0
        with pytest.raises(ValueError, match="psirz must be non-empty"):
            geqdsk_to_imas_equilibrium(eq, source_cocos=1)


class TestRoundTripUnaffected:
    """The deep-copy mutation helpers do not perturb the shared valid payload."""

    def test_valid_payload_still_validates(self) -> None:
        payload = _valid_payload()
        mutated = copy.deepcopy(payload)
        del mutated["time"]
        # Original remains schema-valid after an independent mutation of a copy.
        validate_imas_equilibrium_payload(payload)


@pytest.fixture(scope="module")
def sparc() -> GEqdsk:
    """Return a published SPARC equilibrium: 61 radii, 129 heights, flux per radian.

    The file holds p' and F F' per Wb; the reader's adapter for it brings them to
    the flux of the file.
    """
    return read_geqdsk(SPARC, source_convention_mode="public_sparc_named_adapter")


class TestDataDictionaryUnitsAndLayout:
    """The export follows the paths, units and signs of Data Dictionary 3."""

    def test_the_map_is_radius_by_height_in_webers(self, sparc: GEqdsk) -> None:
        """Each point keeps its place, and the flux per radian becomes the whole one."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3)
        profile = _first_profile(ids)
        psi = np.asarray(profile["psi"])
        assert psi.shape == (61, 129)
        assert (len(profile["grid"]["dim1"]), len(profile["grid"]["dim2"])) == (61, 129)
        assert psi[7, 100] == pytest.approx(-2.0 * pi * sparc.psirz[100, 7], rel=1e-14)
        assert psi[50, 3] == pytest.approx(-2.0 * pi * sparc.psirz[3, 50], rel=1e-14)

    def test_the_profiles_stand_on_the_flux_from_axis_to_boundary(self, sparc: GEqdsk) -> None:
        """The grid of the profiles is no cut through the map."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3)
        piece = ids["time_slice"][0]
        flux = np.asarray(piece["profiles_1d"]["psi"])
        assert flux[0] == pytest.approx(-2.0 * pi * sparc.simag, rel=1e-14)
        assert flux[-1] == pytest.approx(-2.0 * pi * sparc.sibry, rel=1e-14)
        assert flux[0] == piece["global_quantities"]["psi_axis"]
        np.testing.assert_allclose(np.diff(flux), (flux[-1] - flux[0]) / 60, rtol=1e-9)
        pressure = np.asarray(piece["profiles_1d"]["pressure"])
        slope = np.asarray(piece["profiles_1d"]["dpressure_dpsi"])
        middle = slice(10, 50)
        np.testing.assert_allclose(np.gradient(pressure, flux)[middle], slope[middle], rtol=0.05)

    def test_the_vacuum_field_stands_beside_the_time_slices(self, sparc: GEqdsk) -> None:
        """The dictionary has one reference radius and one field for each time."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3, time_s=1.5)
        assert ids["vacuum_toroidal_field"] == {"r0": sparc.rcentr, "b0": [sparc.bcentr]}
        assert "vacuum_toroidal_field" not in ids["time_slice"][0]["global_quantities"]
        assert ids["ids_properties"]["version_put"]["data_dictionary"] == IMAS_DD_VERSION
        assert imas_equilibrium_layout(ids) == "dd3"

    @pytest.mark.parametrize("cocos", [3, 4])
    def test_every_value_comes_back(self, sparc: GEqdsk, cocos: int) -> None:
        """The derivatives and the off-centre grid survive the way there and back."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=cocos)
        found = imas_equilibrium_to_geqdsk(ids, target_cocos=cocos)
        for name in ("psirz", "fpol", "pres", "ffprime", "pprime", "qpsi", "rbdry", "zbdry"):
            np.testing.assert_allclose(getattr(found, name), getattr(sparc, name), rtol=1e-13)
        for name in ("current", "bcentr", "rcentr", "simag", "sibry", "rmaxis", "zmaxis"):
            assert getattr(found, name) == pytest.approx(getattr(sparc, name), rel=1e-13)
        np.testing.assert_allclose(found.r, sparc.r, rtol=1e-13)
        np.testing.assert_allclose(found.z, sparc.z, atol=1e-13)

    def test_another_convention_is_given_on_request(self, sparc: GEqdsk) -> None:
        """The same field in COCOS 17 has the flux in Wb and a positive q sign rule."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3)
        found = imas_equilibrium_to_geqdsk(ids, target_cocos=17)
        np.testing.assert_allclose(found.psirz, 2.0 * pi * sparc.psirz, rtol=1e-13)
        np.testing.assert_allclose(found.qpsi, -sparc.qpsi, rtol=1e-13)
        again = geqdsk_to_imas_equilibrium(found, source_cocos=17)
        np.testing.assert_allclose(
            _first_profile(again)["psi"], _first_profile(ids)["psi"], rtol=1e-13
        )


class TestAContradictedConventionIsRefused:
    """The field itself says when the caller names the wrong convention."""

    def test_the_direction_of_the_flux(self, sparc: GEqdsk) -> None:
        """In COCOS 1 the flux would grow outwards along the current."""
        with pytest.raises(ValueError, match="wrong sign for COCOS 1 and this plasma current"):
            geqdsk_to_imas_equilibrium(sparc, source_cocos=1)

    def test_the_sign_of_q(self, sparc: GEqdsk) -> None:
        """COCOS 7 has the direction of the flux but the other sign of q."""
        with pytest.raises(ValueError, match="q has the wrong sign for COCOS 7"):
            geqdsk_to_imas_equilibrium(sparc, source_cocos=7)

    def test_the_unit_of_the_flux(self, sparc: GEqdsk) -> None:
        """Flux per radian read as whole flux carries 2 pi times too little current."""
        with pytest.raises(ValueError, match="carries 0.157 times the stated plasma current"):
            geqdsk_to_imas_equilibrium(sparc, source_cocos=13)
        whole = replace(
            sparc,
            psirz=2.0 * pi * sparc.psirz,
            simag=2.0 * pi * sparc.simag,
            sibry=2.0 * pi * sparc.sibry,
            pprime=sparc.pprime / (2.0 * pi),
            ffprime=sparc.ffprime / (2.0 * pi),
        )
        with pytest.raises(ValueError, match="carries 6.22 times the stated plasma current"):
            geqdsk_to_imas_equilibrium(whole, source_cocos=3)
        assert geqdsk_to_imas_equilibrium(whole, source_cocos=13)

    def test_an_outline_beyond_the_grid_is_not_judged(self, sparc: GEqdsk) -> None:
        """Without a line integral the signs alone decide."""
        beyond = replace(sparc, zbdry=sparc.zbdry + 10.0)
        assert geqdsk_to_imas_equilibrium(beyond, source_cocos=13)

    def test_a_case_without_current_has_no_sign_to_compare(self, sparc: GEqdsk) -> None:
        """A vacuum field fits every convention."""
        assert geqdsk_to_imas_equilibrium(replace(sparc, current=0.0), source_cocos=1)


class TestSizesOfTheSource:
    """A map or a profile of the wrong size is refused before the export."""

    def test_the_map(self, sparc: GEqdsk) -> None:
        """A turned map would exchange radius and height."""
        with pytest.raises(ValueError, match="psirz must have the shape"):
            geqdsk_to_imas_equilibrium(replace(sparc, psirz=sparc.psirz.T), source_cocos=3)

    def test_a_profile(self, sparc: GEqdsk) -> None:
        """A profile of another length has no flux to stand on."""
        with pytest.raises(ValueError, match="GEqdsk pres has 60 values"):
            geqdsk_to_imas_equilibrium(replace(sparc, pres=sparc.pres[1:]), source_cocos=3)

    @pytest.mark.parametrize(("factor", "ratio"), [(1.0 / (2.0 * pi), "0.159"), (-1.0, "-1")])
    @pytest.mark.parametrize("name", ["pprime", "ffprime"])
    def test_a_derivative_in_another_unit(
        self, sparc: GEqdsk, name: str, factor: float, ratio: str
    ) -> None:
        """The published file itself holds both derivatives per Wb beside flux per radian."""
        other = replace(sparc, **{name: factor * getattr(sparc, name)})
        with pytest.raises(ValueError, match=f"{name} integrates to {ratio} times"):
            geqdsk_to_imas_equilibrium(other, source_cocos=3)
        with pytest.raises(ValueError, match="pprime integrates to 0.159 times"):
            geqdsk_to_imas_equilibrium(read_geqdsk(SPARC), source_cocos=3)

    def test_a_flat_profile_has_no_derivative_to_compare(self, sparc: GEqdsk) -> None:
        """A constant F belongs to F F' = 0."""
        flat = replace(sparc, fpol=np.full(61, -22.5), ffprime=np.zeros(61))
        assert geqdsk_to_imas_equilibrium(flat, source_cocos=3)

    def test_an_absent_profile_stays_absent(self, sparc: GEqdsk) -> None:
        """Nothing is written for it, and nothing is invented when it is read."""
        ids = geqdsk_to_imas_equilibrium(replace(sparc, pprime=np.array([])), source_cocos=3)
        assert "dpressure_dpsi" not in ids["time_slice"][0]["profiles_1d"]
        assert imas_equilibrium_to_geqdsk(ids, target_cocos=3).pprime.size == 0


class TestImportOfOtherGrids:
    """A G-EQDSK holds even grids only."""

    @pytest.fixture
    def ids(self, sparc: GEqdsk) -> dict[str, Any]:
        """Return a payload that each case changes."""
        return geqdsk_to_imas_equilibrium(sparc, source_cocos=3)

    @pytest.mark.parametrize("axis", ["dim1", "dim2"])
    def test_an_uneven_grid_is_refused(self, ids: dict[str, Any], axis: str) -> None:
        """Its points would move, because the file keeps the two ends only."""
        _first_profile(ids)["grid"][axis][1] += 0.004
        with pytest.raises(ValueError, match=f"{axis} is not evenly spaced"):
            imas_equilibrium_to_geqdsk(ids, target_cocos=3)

    def test_profiles_on_another_flux_grid_are_interpolated(self, ids: dict[str, Any]) -> None:
        """A profile that is linear in the flux keeps its values."""
        piece = ids["time_slice"][0]
        axis = piece["global_quantities"]["psi_axis"]
        span = piece["global_quantities"]["psi_boundary"] - axis
        flux = np.linspace(0.0, 1.0, 30) ** 2
        piece["profiles_1d"] = {
            "psi": (axis + span * flux).tolist(),
            "pressure": (1.0e5 * (1.0 - flux)).tolist(),
        }
        found = imas_equilibrium_to_geqdsk(ids, target_cocos=3)
        np.testing.assert_allclose(found.pres, 1.0e5 * np.linspace(1.0, 0.0, 61), atol=1e-6)
        assert found.qpsi.size == 0

    def test_a_profile_beside_its_grid_is_refused(self, ids: dict[str, Any]) -> None:
        """One value too few leaves no place for the others."""
        ids["time_slice"][0]["profiles_1d"]["q"].pop()
        with pytest.raises(ValueError, match="profiles_1d.q does not stand on the grid"):
            imas_equilibrium_to_geqdsk(ids, target_cocos=3)

    def test_profiles_that_end_before_the_boundary_are_refused(self, ids: dict[str, Any]) -> None:
        """The missing part would be invented."""
        profiles = ids["time_slice"][0]["profiles_1d"]
        for name in profiles:
            profiles[name] = profiles[name][:-1]
        with pytest.raises(ValueError, match="from the magnetic axis to the boundary"):
            imas_equilibrium_to_geqdsk(ids, target_cocos=3)

    def test_equal_flux_at_axis_and_boundary_is_refused(self, ids: dict[str, Any]) -> None:
        """Then the profiles have no normalised flux."""
        quantities = ids["time_slice"][0]["global_quantities"]
        quantities["psi_boundary"] = quantities["psi_axis"]
        with pytest.raises(ValueError, match="from the magnetic axis to the boundary"):
            imas_equilibrium_to_geqdsk(ids, target_cocos=3)


class TestPayloadsOfFormerVersions:
    """A payload without the release of the dictionary is read only on request."""

    def test_the_usual_reader_names_the_other_one(self) -> None:
        """The former layout cannot slip through as the present one."""
        assert imas_equilibrium_layout(LEGACY) == "legacy"
        with pytest.raises(ValueError, match="legacy_imas_equilibrium_to_geqdsk"):
            imas_equilibrium_to_geqdsk(LEGACY, target_cocos=1)

    def test_the_former_layout_on_request(self) -> None:
        """Rows are heights, the values stay as they are, the origin is named."""
        found = legacy_imas_equilibrium_to_geqdsk(LEGACY)
        assert (found.nh, found.nw) == (3, 2)
        assert found.psirz.tolist() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        assert (found.rcentr, found.bcentr, found.current) == (1.6, 2.0, 1.0e6)
        assert (found.simag, found.sibry) == (-0.5, -0.1)
        assert found.qpsi.tolist() == [1.0, 4.0]
        assert found.pprime.size == found.ffprime.size == 0
        assert found.source_convention_metadata == {
            "imas_layout": "legacy",
            "written_by": "2.0.0",
            "cocos": "not named by the payload",
        }

    def test_a_present_payload_is_no_former_one(self, sparc: GEqdsk) -> None:
        """The request does not turn a map that is stored the right way."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3)
        with pytest.raises(ValueError, match="not written by scpn-fusion 4.1.0 or older"):
            legacy_imas_equilibrium_to_geqdsk(ids)

    @pytest.mark.parametrize("release", [None, "4.1.1", 3])
    def test_a_payload_of_unknown_rules_is_refused(self, sparc: GEqdsk, release: object) -> None:
        """Another writer, another major version or no version at all."""
        ids = geqdsk_to_imas_equilibrium(sparc, source_cocos=3)
        ids["code"]["name"] = "another code"
        ids["ids_properties"]["version_put"] = {"data_dictionary": release} if release else None
        assert imas_equilibrium_layout(ids) == "unstated"
        with pytest.raises(ValueError, match="names no release of Data Dictionary 3"):
            imas_equilibrium_to_geqdsk(ids, target_cocos=3)

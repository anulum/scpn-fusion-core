# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — tests of the COCOS conventions
"""Tests of the conventions against the published table and against OMAS."""

from __future__ import annotations

from importlib import import_module
from math import pi

import pytest

from scpn_fusion.io.cocos import cocos_convention, cocos_factors

#: Table I of Sauter and Medvedev, Comput. Phys. Commun. 184 (2013) 293: number,
#: exponent of 2 pi, sigma_Bp, sigma_RphiZ, sigma_rhothetaphi, sign of q and of
#: dp/dpsi for a positive plasma current and toroidal field.
TABLE = (
    (1, 0, 1, 1, 1, 1, -1),
    (2, 0, 1, -1, 1, 1, -1),
    (3, 0, -1, 1, -1, -1, 1),
    (4, 0, -1, -1, -1, -1, 1),
    (5, 0, 1, 1, -1, -1, -1),
    (6, 0, 1, -1, -1, -1, -1),
    (7, 0, -1, 1, 1, 1, 1),
    (8, 0, -1, -1, 1, 1, 1),
)
NUMBERS = (*range(1, 9), *range(11, 19))


@pytest.mark.parametrize("row", TABLE, ids=lambda row: str(row[0]))
def test_the_signs_are_those_of_the_published_table(row: tuple[int, ...]) -> None:
    """The last two columns follow from the first ones and check them."""
    number, exponent, bp, rphiz, rhothetaphi, q, slope = row
    for index in (number, number + 10):
        found = cocos_convention(index)
        assert (found.sigma_bp, found.sigma_rphiz, found.sigma_rhothetaphi) == (
            bp,
            rphiz,
            rhothetaphi,
        )
        assert found.flux_scale == (2.0 * pi) ** (exponent + (index > 10))
        assert found.sigma_rhothetaphi == q
        assert -found.sigma_bp == slope


def test_efit_flux_becomes_that_of_the_data_dictionary() -> None:
    """COCOS 3 to 11: the flux changes its sign and unit, the current stays."""
    factors = cocos_factors(3, 11)
    assert factors.psi == pytest.approx(-2.0 * pi, rel=1e-15)
    assert factors.per_psi == pytest.approx(-1.0 / (2.0 * pi), rel=1e-15)
    assert (factors.toroidal, factors.safety_factor) == (1.0, -1.0)


def test_the_other_direction_of_the_torus_turns_the_current() -> None:
    """COCOS 2 to 11: the toroidal angle turns round, and so do flux and current."""
    factors = cocos_factors(2, 11)
    assert factors.psi == pytest.approx(-2.0 * pi, rel=1e-15)
    assert (factors.toroidal, factors.safety_factor) == (-1.0, 1.0)


def test_there_and_back_changes_nothing() -> None:
    """Every pair of conventions cancels itself."""
    for source in NUMBERS:
        for target in NUMBERS:
            there, back = cocos_factors(source, target), cocos_factors(target, source)
            assert there.psi * back.psi == pytest.approx(1.0, rel=1e-15)
            assert there.per_psi * there.psi == pytest.approx(1.0, rel=1e-15)
            assert there.toroidal * back.toroidal == 1.0
            assert there.safety_factor * back.safety_factor == 1.0


def test_omas_gives_the_same_factors() -> None:
    """All 256 pairs agree with an implementation that is not ours."""
    pytest.importorskip("omas", reason="the full profile brings OMAS")
    transform = import_module("omas.omas_physics").cocos_transform
    for source in NUMBERS:
        for target in NUMBERS:
            theirs, ours = transform(source, target), cocos_factors(source, target)
            assert ours.psi == pytest.approx(theirs["PSI"], rel=1e-14)
            assert ours.per_psi == pytest.approx(theirs["PPRIME"], rel=1e-14)
            assert ours.per_psi == pytest.approx(theirs["F_FPRIME"], rel=1e-14)
            assert (ours.toroidal, ours.toroidal) == (theirs["IP"], theirs["F"])
            assert ours.safety_factor == theirs["Q"]


@pytest.mark.parametrize("index", [0, 9, 10, 19, 21, -1, True, 1.5])
def test_a_number_outside_the_table_is_refused(index: int) -> None:
    """There is no convention to guess for it."""
    with pytest.raises(ValueError, match="COCOS must be 1 to 8 or 11 to 18"):
        cocos_convention(index)

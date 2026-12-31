# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — COCOS conventions
"""COCOS conventions of tokamak coordinates and the factors between them.

A poloidal flux means little without its convention: codes differ in the sign of
the flux, in the direction of the toroidal angle, in the direction of the safety
factor, and in whether the flux is the whole one or the one per radian. O. Sauter
and S. Yu. Medvedev number the sixteen combinations in Table I of "Tokamak
coordinate conventions: COCOS", Comput. Phys. Commun. 184 (2013) 293,
doi:10.1016/j.cpc.2012.09.010. Data Dictionary 3 of IMAS uses number 11.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: sigma_Bp, sigma_RphiZ and sigma_rhothetaphi of the numbers 1 to 8. The numbers
#: 11 to 18 have the same signs and count the whole flux instead of that per radian.
_SIGNS: dict[int, tuple[int, int, int]] = {
    1: (1, 1, 1),
    2: (1, -1, 1),
    3: (-1, 1, -1),
    4: (-1, -1, -1),
    5: (1, 1, -1),
    6: (1, -1, -1),
    7: (-1, 1, 1),
    8: (-1, -1, 1),
}


@dataclass(frozen=True)
class CocosConvention:
    """One row of the table of conventions.

    Attributes
    ----------
    index
        Number of the convention, 1 to 8 or 11 to 18.
    sigma_bp
        Sign that relates the flux to the poloidal field: the flux grows outwards
        for a positive plasma current when it is +1.
    sigma_rphiz
        +1 when (R, phi, Z) is right-handed, -1 when (R, Z, phi) is.
    sigma_rhothetaphi
        +1 when (rho, theta, phi) is right-handed, -1 when (rho, phi, theta) is.
    flux_scale
        2 pi when the flux is the whole one in Wb, 1 when it is that per radian.
    """

    index: int
    sigma_bp: int
    sigma_rphiz: int
    sigma_rhothetaphi: int
    flux_scale: float


@dataclass(frozen=True)
class CocosFactors:
    """Factors that carry the quantities of an equilibrium into another convention.

    Attributes
    ----------
    psi
        Factor of the poloidal flux.
    per_psi
        Factor of a derivative with respect to the flux, such as p' and F F'.
    toroidal
        Factor of toroidal quantities: plasma current, toroidal field and F = R B_phi.
    safety_factor
        Factor of q.
    """

    psi: float
    per_psi: float
    toroidal: float
    safety_factor: float


def cocos_convention(index: int) -> CocosConvention:
    """Return the convention with a number.

    Parameters
    ----------
    index
        Number of the convention, 1 to 8 or 11 to 18.

    Returns
    -------
    CocosConvention
        Its signs and the scale of its flux.

    Raises
    ------
    ValueError
        No convention has this number.
    """
    if isinstance(index, bool) or index not in {*_SIGNS, *(number + 10 for number in _SIGNS)}:
        raise ValueError(f"COCOS must be 1 to 8 or 11 to 18, got {index!r}.")
    return CocosConvention(index, *_SIGNS[index % 10], 2.0 * np.pi if index > 10 else 1.0)


def cocos_factors(source: int, target: int) -> CocosFactors:
    """Return the factors from one convention to another.

    The physical field stays the same, so the sign of the plasma current and of the
    toroidal field changes only with the direction of the toroidal angle.

    Parameters
    ----------
    source
        Number of the convention that the values are in.
    target
        Number of the convention that they are wanted in.

    Returns
    -------
    CocosFactors
        Factors to multiply the values with.
    """
    old, new = cocos_convention(source), cocos_convention(target)
    toroidal = float(old.sigma_rphiz * new.sigma_rphiz)
    sign = toroidal * old.sigma_bp * new.sigma_bp
    scale = new.flux_scale / old.flux_scale
    return CocosFactors(
        psi=sign * scale,
        per_psi=sign / scale,
        toroidal=toroidal,
        safety_factor=float(old.sigma_rhothetaphi * new.sigma_rhothetaphi),
    )


__all__ = ["CocosConvention", "CocosFactors", "cocos_convention", "cocos_factors"]

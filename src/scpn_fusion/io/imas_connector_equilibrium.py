# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — IMAS Connector Equilibrium
"""Converters between G-EQDSK and the ``equilibrium`` IDS of IMAS Data Dictionary 3.

Data Dictionary 3 fixes what a G-EQDSK file leaves open. The poloidal flux is the
whole one in Wb with the signs of COCOS 11, the flux map is stored as
``[dim1, dim2] = [R, Z]``, and every profile stands on the grid of
``profiles_1d.psi``. A G-EQDSK file does not say in which convention it was
written, so the caller states it, and the converter compares the statement with
the field before it writes anything.

An exported payload names the dictionary in ``ids_properties.version_put``. Up to
version 4.1.0 this package wrote payloads without that entry: with the flux map as
``[Z, R]``, the flux in the units and signs of its source, a horizontal cut of the
map as ``profiles_1d.psi``, and the vacuum field at a place that the dictionary
does not have. They are read only by :func:`legacy_imas_equilibrium_to_geqdsk`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator

from scpn_fusion import __version__
from scpn_fusion.core.eqdsk import GEqdsk
from scpn_fusion.io.cocos import cocos_convention, cocos_factors
from scpn_fusion.io.imas_connector_common import (
    _coerce_finite_real_sequence,
    _missing_required_keys,
)

IMAS_DD_VERSION = "3.42.2"
"""Release of the data dictionary whose paths and units an export follows."""

IMAS_DD_COCOS = 11
"""Convention of the flux and the signs in Data Dictionary 3."""

_CODE_NAME = "SCPN-Fusion-Core"
_MU_0 = 1.25663706127e-6  # H/m, CODATA 2022
_CONTOUR_POINTS = 8  # a boundary with fewer points gives no usable line integral
_UNIT_MARGIN = (2.0 * np.pi) ** 0.5  # half way, as a factor, between the two flux units

IMAS_DD_EQUILIBRIUM_KEYS = (
    "ids_properties",
    "time",
    "time_slice",
)


def imas_equilibrium_layout(ids: Mapping[str, Any]) -> Literal["dd3", "legacy", "unstated"]:
    """Tell by which rules an equilibrium payload was written.

    Parameters
    ----------
    ids
        Equilibrium payload.

    Returns
    -------
    {"dd3", "legacy", "unstated"}
        ``dd3`` when the payload names a release of Data Dictionary 3, ``legacy``
        when this package wrote it without naming one, ``unstated`` for any other.
    """
    properties, code = ids.get("ids_properties"), ids.get("code")
    put = properties.get("version_put") if isinstance(properties, Mapping) else None
    stated = put.get("data_dictionary") if isinstance(put, Mapping) else None
    if isinstance(stated, str) and stated.startswith("3."):
        return "dd3"
    ours = isinstance(code, Mapping) and code.get("name") == _CODE_NAME
    return "legacy" if ours and stated is None else "unstated"


def validate_imas_equilibrium_payload(ids: Mapping[str, Any]) -> None:
    """Validate the bounded IMAS equilibrium schema used by this adapter.

    The flux map has one row for each value of ``dim1`` (R), as the data dictionary
    has it. Only a payload that this package wrote before it named the dictionary
    has one row for each value of ``dim2`` (Z).

    Parameters
    ----------
    ids
        Equilibrium payload.

    Raises
    ------
    ValueError
        A required part is missing, too large, not finite or of the wrong shape.
    """
    missing = _missing_required_keys(ids, IMAS_DD_EQUILIBRIUM_KEYS)
    if missing:
        raise ValueError(f"IMAS equilibrium IDS missing keys: {missing}")

    time_slices = ids["time_slice"]
    if isinstance(time_slices, (str, bytes, bytearray)) or not isinstance(time_slices, Sequence):
        raise ValueError("IMAS equilibrium time_slice must be a non-empty sequence.")
    if len(time_slices) == 0:
        raise ValueError("IMAS equilibrium must have at least one time_slice.")
    if len(time_slices) > 1024:
        raise ValueError("IMAS equilibrium time_slice exceeds safety limit 1024.")
    first_slice = time_slices[0]
    if not isinstance(first_slice, Mapping):
        raise ValueError("IMAS equilibrium time_slice[0] must be a mapping.")

    p2d_list = first_slice.get("profiles_2d", [])
    if isinstance(p2d_list, (str, bytes, bytearray)) or not isinstance(p2d_list, Sequence):
        raise ValueError("IMAS equilibrium profiles_2d must be a sequence.")
    if len(p2d_list) == 0:
        raise ValueError("IMAS equilibrium must have at least one profiles_2d entry.")
    if len(p2d_list) > 64:
        raise ValueError("IMAS equilibrium profiles_2d exceeds safety limit 64.")
    first_profile = p2d_list[0]
    if not isinstance(first_profile, Mapping):
        raise ValueError("IMAS equilibrium profiles_2d[0] must be a mapping.")
    grid = first_profile.get("grid", {})
    if not isinstance(grid, Mapping):
        raise ValueError("IMAS equilibrium profiles_2d[0].grid must be a mapping.")

    r_grid = _coerce_finite_real_sequence(
        "IMAS profiles_2d[0].grid.dim1",
        grid.get("dim1", []),
        minimum_len=2,
        strictly_increasing=True,
    )
    z_grid = _coerce_finite_real_sequence(
        "IMAS profiles_2d[0].grid.dim2",
        grid.get("dim2", []),
        minimum_len=2,
        strictly_increasing=True,
    )
    psi_rows = first_profile.get("psi", [])
    if isinstance(psi_rows, (str, bytes, bytearray)) or not isinstance(psi_rows, Sequence):
        raise ValueError("IMAS profiles_2d[0].psi must be a 2-D sequence.")
    legacy = imas_equilibrium_layout(ids) == "legacy"
    first, second = ("dim2", "dim1") if legacy else ("dim1", "dim2")
    size = {"dim1": len(r_grid), "dim2": len(z_grid)}
    if len(psi_rows) != size[first]:
        raise ValueError(f"IMAS profiles_2d[0].psi row count must match grid {first}.")
    for row_idx, row in enumerate(psi_rows):
        parsed = _coerce_finite_real_sequence(
            f"IMAS profiles_2d[0].psi[{row_idx}]",
            row,
            minimum_len=2,
        )
        if len(parsed) != size[second]:
            raise ValueError(f"IMAS profiles_2d[0].psi column count must match grid {second}.")


def _current_from_flux(eq: GEqdsk, flux_scale: float) -> float | None:
    """Return the plasma current [A] that the flux map carries, by Ampere's law.

    The boundary is a surface of constant flux, so the poloidal field runs along it
    and its line integral is that of ``|grad psi| / R``. None when the boundary has
    too few points or leaves the grid.
    """
    if eq.rbdry.size < _CONTOUR_POINTS or eq.rbdry.shape != eq.zbdry.shape:
        return None
    r = np.append(eq.rbdry, eq.rbdry[0])
    z = np.append(eq.zbdry, eq.zbdry[0])
    middle = np.column_stack([(z[1:] + z[:-1]) / 2.0, (r[1:] + r[:-1]) / 2.0])
    grid = (eq.z, eq.r)
    if not all(
        axis[0] <= points.min() and points.max() <= axis[-1]
        for axis, points in zip(grid, middle.T, strict=True)
    ):
        return None
    slope_z, slope_r = np.gradient(eq.psirz, *grid)
    along_r = RegularGridInterpolator(grid, slope_r)(middle)
    along_z = RegularGridInterpolator(grid, slope_z)(middle)
    field = np.hypot(along_r, along_z) / (middle[:, 1] * flux_scale)
    return float(np.sum(field * np.hypot(np.diff(r), np.diff(z))) / _MU_0)


def _check_convention(eq: GEqdsk, source_cocos: int) -> None:
    """Refuse a stated convention that the equilibrium itself contradicts.

    Raises
    ------
    ValueError
        The flux grows in the wrong direction, q has the wrong sign, or the flux
        carries a current that is nearer to the one of the other flux unit.
    """
    convention = cocos_convention(source_cocos)
    current, field = np.sign(eq.current), np.sign(eq.bcentr)
    if current and np.sign(eq.sibry - eq.simag) != current * convention.sigma_bp:
        raise ValueError(
            f"The flux from the axis to the boundary has the wrong sign for COCOS {source_cocos} "
            "and this plasma current."
        )
    wanted = current * field * convention.sigma_rhothetaphi
    if wanted and eq.qpsi.size and np.any(np.sign(eq.qpsi) == -wanted):
        raise ValueError(
            f"q has the wrong sign for COCOS {source_cocos} with this plasma current and toroidal "
            "field. Many files hold its magnitude only; give it its sign first."
        )
    carried = _current_from_flux(eq, convention.flux_scale)
    if current and carried is not None:
        ratio = carried / abs(eq.current)
        if not 1.0 / _UNIT_MARGIN < ratio < _UNIT_MARGIN:
            raise ValueError(
                f"With the flux unit of COCOS {source_cocos} the flux map carries {ratio:.3g} times "
                "the stated plasma current. The conventions 1 to 8 count the flux per radian, 11 to "
                "18 the whole flux in Wb."
            )


def _check_derivative(
    name: str, slope: NDArray[np.float64], values: NDArray[np.float64], span: float
) -> None:
    """Refuse a derivative that does not lead from one end of its profile to the other.

    Some published files hold p' and F F' per Wb beside a flux per radian, or with the
    other sign. The integral over the flux tells them apart from the right ones.
    """
    if slope.size == 0 or values.size == 0:
        return
    change = float(values[-1] - values[0])
    if abs(change) <= 1e-9 * float(np.max(np.abs(values))):
        return
    ratio = float(np.trapezoid(slope, dx=span / (slope.size - 1))) / change
    if not 1.0 / _UNIT_MARGIN < ratio < _UNIT_MARGIN:
        raise ValueError(
            f"GEqdsk {name} integrates to {ratio:.3g} times the change of its profile, so it is in "
            "another unit or has another sign than the flux of this file."
        )


def _profile(name: str, values: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Return a profile that is empty or stands on the grid of the flux."""
    if values.size not in {0, size}:
        raise ValueError(f"GEqdsk {name} has {values.size} values, the flux grid has {size}.")
    return values


def geqdsk_to_imas_equilibrium(
    eq: GEqdsk,
    *,
    source_cocos: int,
    time_s: float = 0.0,
    shot: int = 0,
    run: int = 0,
) -> dict[str, Any]:
    """Convert a G-EQDSK equilibrium to an ``equilibrium`` IDS of Data Dictionary 3.

    The limiter of a G-EQDSK file belongs to the ``wall`` IDS and is not part of the
    result.

    Parameters
    ----------
    eq
        Equilibrium as the file holds it.
    source_cocos
        Convention of the file, 1 to 8 or 11 to 18. A G-EQDSK file does not name it;
        most codes write the flux per radian, which is 1 to 8.
    time_s
        Time of the equilibrium [s].
    shot, run
        Numbers of the discharge and of the analysis, for the comment.

    Returns
    -------
    dict[str, Any]
        Payload with the flux in Wb and the signs of COCOS 11.

    Raises
    ------
    ValueError
        The grid or a profile has the wrong size, the field contradicts the stated
        convention, or a derivative does not belong to its profile.
    """
    if eq.nw < 2 or eq.nh < 2:
        raise ValueError("GEqdsk must have nw >= 2 and nh >= 2 for IMAS conversion.")
    if eq.psirz.size == 0:
        raise ValueError("GEqdsk psirz must be non-empty for IMAS conversion.")
    if eq.psirz.shape != (eq.nh, eq.nw):
        raise ValueError(f"GEqdsk psirz must have the shape ({eq.nh}, {eq.nw}) of (nh, nw).")
    _check_convention(eq, source_cocos)

    to_ids = cocos_factors(source_cocos, IMAS_DD_COCOS)
    time_val = float(time_s)
    psi_axis, psi_boundary = to_ids.psi * eq.simag, to_ids.psi * eq.sibry
    profiles = {
        "q": to_ids.safety_factor * _profile("qpsi", eq.qpsi, eq.nw),
        "pressure": _profile("pres", eq.pres, eq.nw),
        "f": to_ids.toroidal * _profile("fpol", eq.fpol, eq.nw),
        "dpressure_dpsi": to_ids.per_psi * _profile("pprime", eq.pprime, eq.nw),
        "f_df_dpsi": to_ids.per_psi * _profile("ffprime", eq.ffprime, eq.nw),
    }
    _check_derivative("pprime", eq.pprime, eq.pres, eq.sibry - eq.simag)
    _check_derivative("ffprime", eq.ffprime, eq.fpol**2 / 2.0, eq.sibry - eq.simag)

    return {
        "ids_properties": {
            "homogeneous_time": 1,
            "comment": f"SCPN Fusion Core IMAS export (shot={shot}, run={run})",
            "version_put": {"data_dictionary": IMAS_DD_VERSION},
        },
        "time": [time_val],
        "vacuum_toroidal_field": {
            "r0": float(eq.rcentr),
            "b0": [float(to_ids.toroidal * eq.bcentr)],
        },
        "time_slice": [
            {
                "time": time_val,
                "global_quantities": {
                    "ip": float(to_ids.toroidal * eq.current),
                    "magnetic_axis": {
                        "r": float(eq.rmaxis),
                        "z": float(eq.zmaxis),
                    },
                    "psi_axis": float(psi_axis),
                    "psi_boundary": float(psi_boundary),
                },
                "profiles_1d": {
                    "psi": (psi_axis + eq.psi_norm * (psi_boundary - psi_axis)).tolist(),
                    "psi_norm": eq.psi_norm.tolist(),
                    **{name: values.tolist() for name, values in profiles.items() if values.size},
                },
                "profiles_2d": [
                    {
                        "psi": (to_ids.psi * eq.psirz.T).tolist(),
                        "grid": {
                            "dim1": eq.r.tolist(),
                            "dim2": eq.z.tolist(),
                        },
                        "grid_type": {"index": 1, "name": "rectangular"},
                    }
                ],
                "boundary": {
                    "outline": {
                        "r": eq.rbdry.tolist(),
                        "z": eq.zbdry.tolist(),
                    }
                },
            }
        ],
        "code": {
            "name": _CODE_NAME,
            "version": __version__,
        },
    }


def _even_axis(name: str, axis: NDArray[np.float64]) -> None:
    """Refuse a coordinate that a G-EQDSK file cannot hold: it stores two ends only."""
    even = np.linspace(axis[0], axis[-1], axis.size)
    if not np.allclose(axis, even, rtol=0.0, atol=1e-6 * float(axis[-1] - axis[0])):
        raise ValueError(f"IMAS {name} is not evenly spaced, as a G-EQDSK grid has to be.")


def _on_even_flux(
    profiles: Mapping[str, Any], name: str, flux: NDArray[np.float64], size: int
) -> NDArray[np.float64]:
    """Return one profile on evenly spaced flux from the axis to the boundary.

    ``flux`` is the normalised flux of the profiles. A profile on such a grid is
    returned as it is; any other is interpolated linearly. An absent profile stays
    absent and is not replaced by zeros.
    """
    values = np.asarray(profiles.get(name, []), dtype=np.float64)
    if values.size == 0:
        return values
    if values.shape != flux.shape:
        raise ValueError(f"IMAS profiles_1d.{name} does not stand on the grid of profiles_1d.psi.")
    rises = bool(np.all(np.diff(flux) > 0.0))
    if not (rises and abs(flux[0]) <= 1e-6 and abs(flux[-1] - 1.0) <= 1e-6):
        raise ValueError("IMAS profiles_1d.psi must run from the magnetic axis to the boundary.")
    even = np.linspace(0.0, 1.0, size)
    if flux.size == size and np.allclose(flux, even, rtol=0.0, atol=1e-9):
        return values
    return np.asarray(np.interp(even, flux, values), dtype=np.float64)


def imas_equilibrium_to_geqdsk(ids: Mapping[str, Any], *, target_cocos: int) -> GEqdsk:
    """Convert the first time slice of an ``equilibrium`` IDS back to a G-EQDSK.

    Parameters
    ----------
    ids
        Payload that names a release of Data Dictionary 3 in
        ``ids_properties.version_put.data_dictionary``.
    target_cocos
        Convention wanted for the result, 1 to 8 or 11 to 18.

    Returns
    -------
    GEqdsk
        Equilibrium in that convention. Profiles that the payload does not hold stay
        empty.

    Raises
    ------
    ValueError
        The payload does not say by which rules it was written, or a G-EQDSK cannot
        hold its grid.
    """
    validate_imas_equilibrium_payload(ids)
    layout = imas_equilibrium_layout(ids)
    if layout == "legacy":
        raise ValueError(
            "This payload was written by scpn-fusion 4.1.0 or older, with the flux map as [Z, R] "
            "and the flux in the convention of its source. Read it with "
            "legacy_imas_equilibrium_to_geqdsk."
        )
    if layout == "unstated":
        raise ValueError(
            "The payload names no release of Data Dictionary 3 in "
            "ids_properties.version_put.data_dictionary, so its flux and signs are unknown."
        )
    from_ids = cocos_factors(IMAS_DD_COCOS, target_cocos)
    piece = ids["time_slice"][0]
    quantities = piece.get("global_quantities", {})
    axis = quantities.get("magnetic_axis", {})
    vacuum = ids.get("vacuum_toroidal_field", {})
    outline = piece.get("boundary", {}).get("outline", {})
    profiles = piece.get("profiles_1d", {})
    map_2d = piece["profiles_2d"][0]
    r = np.asarray(map_2d["grid"]["dim1"], dtype=np.float64)
    z = np.asarray(map_2d["grid"]["dim2"], dtype=np.float64)
    _even_axis("profiles_2d[0].grid.dim1", r)
    _even_axis("profiles_2d[0].grid.dim2", z)
    psi_axis = float(quantities.get("psi_axis", 0.0))
    psi_boundary = float(quantities.get("psi_boundary", 0.0))
    psi_1d = np.asarray(profiles.get("psi", []), dtype=np.float64)
    span = psi_boundary - psi_axis
    flux = (psi_1d - psi_axis) / span if span else np.full_like(psi_1d, np.nan)

    def profile(name: str, factor: float = 1.0) -> NDArray[np.float64]:
        return factor * _on_even_flux(profiles, name, flux, r.size)

    return GEqdsk(
        description="IMAS import",
        nw=r.size,
        nh=z.size,
        rdim=float(r[-1] - r[0]),
        zdim=float(z[-1] - z[0]),
        rcentr=float(vacuum.get("r0", 0.0)),
        rleft=float(r[0]),
        zmid=float(0.5 * (z[0] + z[-1])),
        rmaxis=float(axis.get("r", 0.0)),
        zmaxis=float(axis.get("z", 0.0)),
        simag=from_ids.psi * psi_axis,
        sibry=from_ids.psi * psi_boundary,
        bcentr=from_ids.toroidal * float(next(iter(vacuum.get("b0", [])), 0.0)),
        current=from_ids.toroidal * float(quantities.get("ip", 0.0)),
        fpol=profile("f", from_ids.toroidal),
        pres=profile("pressure"),
        ffprime=profile("f_df_dpsi", from_ids.per_psi),
        pprime=profile("dpressure_dpsi", from_ids.per_psi),
        qpsi=profile("q", from_ids.safety_factor),
        psirz=from_ids.psi * np.asarray(map_2d["psi"], dtype=np.float64).T,
        rbdry=np.asarray(outline.get("r", []), dtype=np.float64),
        zbdry=np.asarray(outline.get("z", []), dtype=np.float64),
    )


def legacy_imas_equilibrium_to_geqdsk(ids: Mapping[str, Any]) -> GEqdsk:
    """Read an equilibrium payload that scpn-fusion 4.1.0 or older wrote.

    Such a payload holds the values of its G-EQDSK source unchanged, so the result is
    in the convention of that source, which the payload does not name. The
    derivatives p' and F F' were not written and stay empty.

    Parameters
    ----------
    ids
        Payload of this package without a release of the data dictionary.

    Returns
    -------
    GEqdsk
        Equilibrium of the source; ``source_convention_metadata`` names its origin.

    Raises
    ------
    ValueError
        The payload was not written by an old version of this package.
    """
    validate_imas_equilibrium_payload(ids)
    if imas_equilibrium_layout(ids) != "legacy":
        raise ValueError("The payload was not written by scpn-fusion 4.1.0 or older.")
    piece = ids["time_slice"][0]
    quantities = piece.get("global_quantities", {})
    axis = quantities.get("magnetic_axis", {})
    vacuum = quantities.get("vacuum_toroidal_field", {})
    outline = piece.get("boundary", {}).get("outline", {})
    profiles = piece.get("profiles_1d", {})
    map_2d = piece["profiles_2d"][0]
    r = np.asarray(map_2d["grid"]["dim1"], dtype=np.float64)
    z = np.asarray(map_2d["grid"]["dim2"], dtype=np.float64)
    return GEqdsk(
        description="IMAS import, former layout",
        nw=r.size,
        nh=z.size,
        rdim=float(r[-1] - r[0]),
        zdim=float(z[-1] - z[0]),
        rcentr=float(vacuum.get("r0", 0.0)),
        rleft=float(r[0]),
        zmid=float(0.5 * (z[0] + z[-1])),
        rmaxis=float(axis.get("r", 0.0)),
        zmaxis=float(axis.get("z", 0.0)),
        simag=float(quantities.get("psi_axis", 0.0)),
        sibry=float(quantities.get("psi_boundary", 0.0)),
        bcentr=float(vacuum.get("b0", 0.0)),
        current=float(quantities.get("ip", 0.0)),
        fpol=np.asarray(profiles.get("f", []), dtype=np.float64),
        pres=np.asarray(profiles.get("pressure", []), dtype=np.float64),
        qpsi=np.asarray(profiles.get("q", []), dtype=np.float64),
        psirz=np.asarray(map_2d["psi"], dtype=np.float64),
        rbdry=np.asarray(outline.get("r", []), dtype=np.float64),
        zbdry=np.asarray(outline.get("z", []), dtype=np.float64),
        source_convention_metadata={
            "imas_layout": "legacy",
            "written_by": str(ids["code"].get("version", "")),
            "cocos": "not named by the payload",
        },
    )


__all__ = [
    "IMAS_DD_COCOS",
    "IMAS_DD_EQUILIBRIUM_KEYS",
    "IMAS_DD_VERSION",
    "geqdsk_to_imas_equilibrium",
    "imas_equilibrium_layout",
    "imas_equilibrium_to_geqdsk",
    "legacy_imas_equilibrium_to_geqdsk",
    "validate_imas_equilibrium_payload",
]

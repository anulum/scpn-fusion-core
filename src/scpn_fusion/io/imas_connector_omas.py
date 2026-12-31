# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — IMAS Connector OMAS Bridge
"""OMAS compatibility layer for supported IDS payloads."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from scpn_fusion.io.imas_connector_equilibrium import IMAS_DD_COCOS, imas_equilibrium_layout

try:
    import omas

    HAS_OMAS = True
except ImportError:
    omas = None
    HAS_OMAS = False


_FLUX_PROFILES = ("psi", "psi_norm", "q", "pressure", "f", "dpressure_dpsi", "f_df_dpsi")
"""Profiles of ``profiles_1d`` that both forms hold."""


def ids_to_omas_equilibrium(ids_dict: Mapping[str, Any]) -> Any:
    """Convert an ``equilibrium`` IDS of Data Dictionary 3 to an OMAS ODS.

    An ODS keeps the paths, the units and the convention of the data dictionary, so
    the values pass unchanged.

    Parameters
    ----------
    ids_dict
        Payload that names a release of Data Dictionary 3.

    Returns
    -------
    omas.ODS
        The same equilibrium.

    Raises
    ------
    ImportError
        OMAS is not installed.
    ValueError
        The payload does not name a release of Data Dictionary 3.
    """
    if not HAS_OMAS or omas is None:
        raise ImportError(
            "The 'omas' package is required for OMAS conversion. Install with: pip install omas"
        )
    if imas_equilibrium_layout(ids_dict) != "dd3":
        raise ValueError(
            "The payload names no release of Data Dictionary 3 in "
            "ids_properties.version_put.data_dictionary, so its flux and signs are unknown."
        )

    ods = omas.ODS()

    props = ids_dict["ids_properties"]
    ods["equilibrium.ids_properties.homogeneous_time"] = props.get("homogeneous_time", 1)
    ods["equilibrium.ids_properties.comment"] = props.get("comment", "")
    ods["equilibrium.ids_properties.version_put.data_dictionary"] = props["version_put"][
        "data_dictionary"
    ]
    ods["equilibrium.time"] = np.asarray(ids_dict.get("time", [0.0]), dtype=np.float64)
    vacuum = ids_dict.get("vacuum_toroidal_field", {})
    if vacuum:
        ods["equilibrium.vacuum_toroidal_field.r0"] = vacuum["r0"]
        ods["equilibrium.vacuum_toroidal_field.b0"] = np.asarray(vacuum["b0"], dtype=np.float64)

    for i, ts in enumerate(ids_dict.get("time_slice", [])):
        prefix = f"equilibrium.time_slice.{i}"
        ods[f"{prefix}.time"] = ts.get("time", 0.0)

        gq = ts.get("global_quantities", {})
        ods[f"{prefix}.global_quantities.ip"] = gq.get("ip", 0.0)
        axis = gq.get("magnetic_axis", {})
        ods[f"{prefix}.global_quantities.magnetic_axis.r"] = axis.get("r", 0.0)
        ods[f"{prefix}.global_quantities.magnetic_axis.z"] = axis.get("z", 0.0)
        ods[f"{prefix}.global_quantities.psi_axis"] = gq.get("psi_axis", 0.0)
        ods[f"{prefix}.global_quantities.psi_boundary"] = gq.get("psi_boundary", 0.0)

        p1d = ts.get("profiles_1d", {})
        for name in _FLUX_PROFILES:
            if p1d.get(name):
                ods[f"{prefix}.profiles_1d.{name}"] = np.asarray(p1d[name], dtype=np.float64)

        for k, p2d in enumerate(ts.get("profiles_2d", [])):
            path = f"{prefix}.profiles_2d.{k}"
            ods[f"{path}.grid_type.index"] = p2d["grid_type"]["index"]
            ods[f"{path}.grid.dim1"] = np.asarray(p2d["grid"]["dim1"], dtype=np.float64)
            ods[f"{path}.grid.dim2"] = np.asarray(p2d["grid"]["dim2"], dtype=np.float64)
            ods[f"{path}.psi"] = np.asarray(p2d["psi"], dtype=np.float64)

        bdry = ts.get("boundary", {})
        outline = bdry.get("outline", {})
        if outline:
            ods[f"{prefix}.boundary.outline.r"] = np.asarray(outline.get("r", []), dtype=np.float64)
            ods[f"{prefix}.boundary.outline.z"] = np.asarray(outline.get("z", []), dtype=np.float64)

    return ods


def omas_equilibrium_to_ids(ods: Any) -> dict[str, Any]:
    """Convert OMAS ODS equilibrium data back to an IDS dict.

    Parameters
    ----------
    ods
        ODS that keeps its values in COCOS 11, as OMAS does unless told otherwise.

    Returns
    -------
    dict[str, Any]
        Payload that names the release of the data dictionary of the ODS.

    Raises
    ------
    ImportError
        OMAS is not installed.
    ValueError
        The ODS keeps its values in another convention, or follows no release of
        Data Dictionary 3.
    """
    if not HAS_OMAS:
        raise ImportError("The 'omas' package is required for OMAS conversion.")
    if getattr(ods, "cocos", None) != IMAS_DD_COCOS:
        raise ValueError(f"The ODS must keep its values in COCOS {IMAS_DD_COCOS}.")
    release = str(getattr(ods, "imas_version", ""))
    if not release.startswith("3."):
        raise ValueError("The ODS follows no release of Data Dictionary 3.")

    ids_dict: dict[str, Any] = {}
    ids_dict["ids_properties"] = {
        "homogeneous_time": int(ods.get("equilibrium.ids_properties.homogeneous_time", 1)),
        "comment": str(ods.get("equilibrium.ids_properties.comment", "")),
        "version_put": {"data_dictionary": release},
    }

    time_val = ods.get("equilibrium.time", np.array([0.0]))
    if hasattr(time_val, "tolist"):
        ids_dict["time"] = time_val.tolist()
    else:
        ids_dict["time"] = [float(time_val)]
    r0 = ods.get("equilibrium.vacuum_toroidal_field.r0", None)
    b0 = ods.get("equilibrium.vacuum_toroidal_field.b0", None)
    if r0 is not None and b0 is not None:
        ids_dict["vacuum_toroidal_field"] = {"r0": float(r0), "b0": np.atleast_1d(b0).tolist()}

    time_slices = []
    i = 0
    while True:
        prefix = f"equilibrium.time_slice.{i}"
        try:
            t = float(ods[f"{prefix}.time"])
        except (KeyError, IndexError, TypeError, ValueError):
            break

        ts: dict[str, Any] = {"time": t}
        gq: dict[str, Any] = {
            "ip": float(ods.get(f"{prefix}.global_quantities.ip", 0.0)),
            "magnetic_axis": {
                "r": float(ods.get(f"{prefix}.global_quantities.magnetic_axis.r", 0.0)),
                "z": float(ods.get(f"{prefix}.global_quantities.magnetic_axis.z", 0.0)),
            },
            "psi_axis": float(ods.get(f"{prefix}.global_quantities.psi_axis", 0.0)),
            "psi_boundary": float(ods.get(f"{prefix}.global_quantities.psi_boundary", 0.0)),
        }
        ts["global_quantities"] = gq

        p1d: dict[str, Any] = {}
        for key in _FLUX_PROFILES:
            val = ods.get(f"{prefix}.profiles_1d.{key}", None)
            if val is not None:
                p1d[key] = np.asarray(val, dtype=np.float64).tolist()
        if p1d:
            ts["profiles_1d"] = p1d

        maps: list[dict[str, Any]] = []
        while (psi := ods.get(f"{prefix}.profiles_2d.{len(maps)}.psi", None)) is not None:
            path = f"{prefix}.profiles_2d.{len(maps)}"
            maps.append(
                {
                    "psi": np.asarray(psi, dtype=np.float64).tolist(),
                    "grid": {
                        name: np.asarray(ods[f"{path}.grid.{name}"], dtype=np.float64).tolist()
                        for name in ("dim1", "dim2")
                    },
                    "grid_type": {"index": int(ods[f"{path}.grid_type.index"])},
                }
            )
        if maps:
            ts["profiles_2d"] = maps

        bdry_r = ods.get(f"{prefix}.boundary.outline.r", None)
        bdry_z = ods.get(f"{prefix}.boundary.outline.z", None)
        if bdry_r is not None and bdry_z is not None:
            ts["boundary"] = {
                "outline": {
                    "r": np.asarray(bdry_r, dtype=np.float64).tolist(),
                    "z": np.asarray(bdry_z, dtype=np.float64).tolist(),
                }
            }

        time_slices.append(ts)
        i += 1

    ids_dict["time_slice"] = time_slices
    return ids_dict


def ids_to_omas_core_profiles(ids_dict: Mapping[str, Any]) -> Any:
    """Convert an IMAS ``core_profiles`` IDS dict to an OMAS ODS."""
    if not HAS_OMAS or omas is None:
        raise ImportError(
            "The 'omas' package is required for OMAS conversion. Install with: pip install omas"
        )

    ods = omas.ODS()
    return _populate_omas_core_profiles(ods, ids_dict)


def _populate_omas_core_profiles(ods: Any, ids_dict: Mapping[str, Any]) -> Any:
    """Populate an ODS-like mapping with ``core_profiles`` data."""
    props = ids_dict.get("ids_properties", {})
    if isinstance(props, Mapping):
        ods["core_profiles.ids_properties.homogeneous_time"] = props.get("homogeneous_time", 1)
        ods["core_profiles.ids_properties.comment"] = props.get("comment", "")
    else:
        ods["core_profiles.ids_properties.homogeneous_time"] = 1
        ods["core_profiles.ids_properties.comment"] = ""

    time_arr = ids_dict.get("time", [0.0])
    ods["core_profiles.time"] = np.asarray(time_arr, dtype=np.float64)

    profiles = ids_dict.get("profiles_1d", [])
    if not isinstance(profiles, list):
        raise ValueError("core_profiles IDS profiles_1d must be a list.")
    for i, profile in enumerate(profiles):
        if not isinstance(profile, Mapping):
            raise ValueError("core_profiles profiles_1d entries must be mappings.")
        prefix = f"core_profiles.profiles_1d.{i}"
        ods[f"{prefix}.time"] = float(profile.get("time", 0.0))
        grid = profile.get("grid", {})
        if isinstance(grid, Mapping):
            ods[f"{prefix}.grid.rho_tor_norm"] = np.asarray(
                grid.get("rho_tor_norm", []), dtype=np.float64
            )
        electrons = profile.get("electrons", {})
        if isinstance(electrons, Mapping):
            ods[f"{prefix}.electrons.temperature"] = np.asarray(
                electrons.get("temperature", []), dtype=np.float64
            )
            ods[f"{prefix}.electrons.density"] = np.asarray(
                electrons.get("density", []), dtype=np.float64
            )
    return ods


def omas_core_profiles_to_ids(ods: Any) -> dict[str, Any]:
    """Convert OMAS ODS ``core_profiles`` data back to an IDS dict."""
    if not HAS_OMAS:
        raise ImportError("The 'omas' package is required for OMAS conversion.")
    return _omas_core_profiles_to_ids_unchecked(ods)


def _omas_core_profiles_to_ids_unchecked(ods: Any) -> dict[str, Any]:
    """Convert an ODS-like mapping to a ``core_profiles`` IDS dict."""
    ids_dict: dict[str, Any] = {
        "ids_properties": {
            "homogeneous_time": int(ods.get("core_profiles.ids_properties.homogeneous_time", 1)),
            "comment": str(ods.get("core_profiles.ids_properties.comment", "")),
        }
    }

    time_val = ods.get("core_profiles.time", np.array([0.0]))
    ids_dict["time"] = time_val.tolist() if hasattr(time_val, "tolist") else [float(time_val)]

    profiles_1d: list[dict[str, Any]] = []
    i = 0
    while True:
        prefix = f"core_profiles.profiles_1d.{i}"
        rho = ods.get(f"{prefix}.grid.rho_tor_norm", None)
        if rho is None:
            break
        temperature = ods.get(f"{prefix}.electrons.temperature", None)
        density = ods.get(f"{prefix}.electrons.density", None)
        profile = {
            "time": float(ods.get(f"{prefix}.time", 0.0)),
            "grid": {
                "rho_tor_norm": np.asarray(rho, dtype=np.float64).tolist(),
            },
            "electrons": {
                "temperature": (
                    np.asarray(temperature, dtype=np.float64).tolist()
                    if temperature is not None
                    else []
                ),
                "density": (
                    np.asarray(density, dtype=np.float64).tolist() if density is not None else []
                ),
            },
        }
        profiles_1d.append(profile)
        i += 1

    ids_dict["profiles_1d"] = profiles_1d
    return ids_dict


__all__ = [
    "HAS_OMAS",
    "ids_to_omas_equilibrium",
    "ids_to_omas_core_profiles",
    "omas_equilibrium_to_ids",
    "omas_core_profiles_to_ids",
]

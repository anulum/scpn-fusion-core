# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Integrated Transport Solver Model Mixins
"""Model/configuration mixins extracted from integrated transport monolith."""

from __future__ import annotations

from typing import Any

import numpy as np

from scpn_fusion.core._integrated_transport_solver_base import BoolArray, FloatArray
from scpn_fusion.fallback_telemetry import record_fallback_event

from scpn_fusion.core._integrated_transport_solver_model_backend import (
    TransportSolverBackendMixin,
)
from scpn_fusion.core._integrated_transport_solver_model_common import _solver_module
from scpn_fusion.core._integrated_transport_solver_model_pedestal import (
    TransportSolverPedestalMixin,
)


class TransportSolverModelMixin(TransportSolverBackendMixin, TransportSolverPedestalMixin):
    """Model-assembly mixin for transport closure and source contracts.

    This layer resolves closure inputs, selects transport regimes (e.g. neural
    surrogate vs. deterministic fallback), and updates auxiliary transport state
    with bounded numeric recovery counters and explicit validation.
    """

    neoclassical_params: dict[str, Any] | None
    D_n: FloatArray
    chi_e: FloatArray
    chi_i: FloatArray
    n_impurity: FloatArray
    _neural_transport_model: Any

    def _get_neural_transport_model(self) -> Any:
        """Resolve the cached neural transport surrogate lazily."""
        from scpn_fusion.core.neural_transport import NeuralTransportModel

        weights_path = getattr(self, "neural_transport_weights_path", None)
        cached = getattr(self, "_neural_transport_model", None)
        cached_weights_path = getattr(self, "_neural_transport_model_weights_path", None)
        if cached is None or cached_weights_path != weights_path:
            cached = NeuralTransportModel(weights_path=weights_path)
            self._neural_transport_model = cached
            self._neural_transport_model_weights_path = weights_path
        return cached

    def _summarize_coarse_transport_channels(
        self,
        chi_e_profile: FloatArray,
        chi_i_profile: FloatArray,
    ) -> tuple[str, dict[str, int], dict[str, float]]:
        """Build an honest coarse channel summary from aggregate transport profiles."""
        chi_e_profile = np.asarray(chi_e_profile, dtype=np.float64)
        chi_i_profile = np.asarray(chi_i_profile, dtype=np.float64)
        stable_mask = (chi_e_profile <= 1e-6) & (chi_i_profile <= 1e-6)
        itg_mask = (~stable_mask) & (chi_i_profile >= chi_e_profile)
        electron_dominant_mask = (~stable_mask) & (~itg_mask)
        channel_counts = {
            "ITG": int(np.count_nonzero(itg_mask)),
            "TEM": int(np.count_nonzero(electron_dominant_mask)),
            "ETG": 0,
            "stable": int(np.count_nonzero(stable_mask)),
        }
        channel_energy = {
            "ITG": float(np.sum(chi_i_profile[itg_mask] + chi_e_profile[itg_mask])),
            "TEM": float(np.sum(chi_e_profile[electron_dominant_mask])),
            "ETG": 0.0,
        }
        dominant_channel = max(channel_energy.items(), key=lambda item: item[1])[0]
        if channel_energy[dominant_channel] <= 0.0:
            dominant_channel = "stable"
        return dominant_channel, channel_counts, channel_energy

    def _select_neural_ood_indices(
        self,
        max_abs_z_profile: FloatArray,
        *,
        sigma_threshold: float,
        max_points: int,
    ) -> tuple[BoolArray, list[int]]:
        """Pick the highest-severity interior OOD points for TGLF escalation."""
        sigma = float(sigma_threshold)
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("neural_transport_tglf_ood_sigma must be finite and > 0.")
        if isinstance(max_points, bool) or int(max_points) <= 0:
            raise ValueError("neural_transport_tglf_max_points must be a positive integer.")

        z_profile = np.asarray(max_abs_z_profile, dtype=np.float64)
        if z_profile.shape != self.rho.shape:
            raise ValueError("Neural OOD profile shape must match transport rho grid.")

        ood_mask = z_profile > sigma
        interior_indices = np.nonzero(
            ood_mask
            & (np.arange(self.rho.size) > 0)
            & (np.arange(self.rho.size) < self.rho.size - 1)
        )[0]
        if interior_indices.size == 0:
            return ood_mask, []

        ranked = interior_indices[np.argsort(z_profile[interior_indices])[::-1]]
        selected = sorted(int(idx) for idx in ranked[: int(max_points)])
        return ood_mask, selected

    def _resolve_transport_closure_inputs(
        self,
    ) -> tuple[FloatArray, FloatArray, float, float, float, str]:
        """Resolve geometry and magnetic profiles for the reduced transport closure."""
        if self.neoclassical_params is not None:
            q_profile = np.asarray(
                self.neoclassical_params.get("q_profile", 1.0 + 2.0 * self.rho**2),
                dtype=np.float64,
            )
            q_profile_source = "neoclassical_params"
        else:
            q_profile = 1.0 + 2.0 * self.rho**2
            q_profile_source = "default_parabolic"

        if (
            q_profile.shape != self.rho.shape
            or (not np.all(np.isfinite(q_profile)))
            or np.any(q_profile <= 0.0)
        ):
            q_profile = 1.0 + 2.0 * self.rho**2
            q_profile_source = "fallback_parabolic"

        dims = self.cfg["dimensions"]
        default_r_major = 0.5 * (dims["R_min"] + dims["R_max"])
        default_a_minor = 0.5 * (dims["R_max"] - dims["R_min"])
        default_b0 = float(self.cfg.get("physics", {}).get("B0", self.cfg.get("B0", 5.3)))

        params = self.neoclassical_params or {}
        r_major = float(params.get("R0", default_r_major))
        a_minor = float(params.get("a", default_a_minor))
        b_toroidal = float(params.get("B0", default_b0))

        dq_drho = np.gradient(q_profile, self.rho)
        s_hat_profile = self.rho * dq_drho / np.maximum(q_profile, 0.2)
        s_hat_profile = np.clip(
            np.nan_to_num(s_hat_profile, nan=0.0, posinf=10.0, neginf=0.0),
            0.0,
            10.0,
        )
        return q_profile, s_hat_profile, r_major, a_minor, b_toroidal, q_profile_source

    def set_numerical_recovery_limit(self, max_recoveries: int | None) -> None:
        """Set optional per-step numerical-recovery cap."""
        if max_recoveries is None:
            self.max_numerical_recoveries_per_step = None
            return
        if isinstance(max_recoveries, bool) or int(max_recoveries) < 0:
            raise ValueError("max_recoveries must be a non-negative integer or None.")
        self.max_numerical_recoveries_per_step = int(max_recoveries)

    def _record_recovery(self, label: str, count: int) -> None:
        """Track recoveries by category for per-step diagnostics."""
        if count <= 0:
            return
        self._last_numerical_recovery_breakdown[label] = (
            self._last_numerical_recovery_breakdown.get(label, 0) + int(count)
        )

    def _resolve_recovery_limit(self, override: int | None) -> int | None:
        """Resolve and validate an optional per-step recovery cap override."""
        if override is None:
            return self.max_numerical_recoveries_per_step
        if isinstance(override, bool) or int(override) < 0:
            raise ValueError("max_numerical_recoveries must be a non-negative integer or None.")
        return int(override)

    def _enforce_recovery_budget(
        self,
        *,
        enforce_numerical_recovery: bool,
        max_numerical_recoveries: int | None,
    ) -> None:
        """Fail fast when recovery volume exceeds configured hardening budget."""
        solver_mod = _solver_module()
        limit = self._resolve_recovery_limit(max_numerical_recoveries)
        self._last_numerical_recovery_limit = limit
        if not enforce_numerical_recovery or limit is None:
            return
        if self._last_numerical_recovery_count <= limit:
            return

        details = (
            ", ".join(
                f"{name}={count}"
                for name, count in sorted(self._last_numerical_recovery_breakdown.items())
            )
            or "no breakdown"
        )
        raise solver_mod.PhysicsError(
            "Numerical recovery budget exceeded: "
            f"{self._last_numerical_recovery_count} > {limit}. "
            f"Breakdown: {details}"
        )

    def set_neoclassical(
        self,
        R0: float,
        a: float,
        B0: float,
        A_ion: float = 2.0,
        Z_eff: float = 1.5,
        q0: float = 1.0,
        q_edge: float = 3.0,
    ) -> None:
        """Configure Chang-Hinton neoclassical transport model."""
        solver_mod = _solver_module()
        r0 = solver_mod._require_positive_finite_scalar("R0", R0)
        a_minor = solver_mod._require_positive_finite_scalar("a", a)
        b0 = solver_mod._require_positive_finite_scalar("B0", B0)
        a_ion = solver_mod._require_positive_finite_scalar("A_ion", A_ion)
        z_eff = solver_mod._require_positive_finite_scalar("Z_eff", Z_eff)
        q0_f = solver_mod._require_positive_finite_scalar("q0", q0)
        q_edge_f = solver_mod._require_positive_finite_scalar("q_edge", q_edge)

        q_profile = q0_f + (q_edge_f - q0_f) * self.rho**2
        if (not np.all(np.isfinite(q_profile))) or np.any(q_profile <= 0.0):
            raise ValueError("Generated q_profile contains invalid values")
        self.neoclassical_params = {
            "R0": r0,
            "a": a_minor,
            "B0": b0,
            "A_ion": a_ion,
            "Z_eff": z_eff,
            "q_profile": q_profile,
        }

    def chang_hinton_chi_profile(self) -> FloatArray:
        """Backward-compatible Chang-Hinton profile helper."""
        solver_mod = _solver_module()
        rho = np.asarray(self.rho, dtype=np.float64)

        t_i_raw = getattr(self, "t_i", None)
        if t_i_raw is None:
            t_i_raw = self.Ti
        t_i = np.asarray(t_i_raw, dtype=np.float64)

        n_e_raw = getattr(self, "n_e", None)
        if n_e_raw is None:
            n_e_raw = self.ne
        n_e = np.asarray(n_e_raw, dtype=np.float64)
        q_profile = np.asarray(
            getattr(self, "q_profile", np.linspace(1.0, 3.0, len(rho))),
            dtype=np.float64,
        )

        params = getattr(self, "neoclassical_params", None)
        if not isinstance(params, dict):
            params = {}
        R0 = float(params.get("R0", 6.2))
        a = float(params.get("a", 2.0))
        B0 = float(params.get("B0", 5.3))
        A_ion = float(params.get("A_ion", 2.0))
        Z_eff = float(params.get("Z_eff", 1.5))

        if q_profile.shape != rho.shape:
            q_profile = np.linspace(1.0, 3.0, len(rho), dtype=np.float64)

        return np.asarray(
            solver_mod.chang_hinton_chi_profile(
                rho, t_i, n_e, q_profile, R0, a, B0, A_ion=A_ion, Z_eff=Z_eff
            ),
            dtype=np.float64,
        )

    def inject_impurities(self, flux_from_wall_per_sec: float, dt: float) -> None:
        """Model PWI impurity influx with the shared cylindrical CN operator."""
        d_n_edge = (flux_from_wall_per_sec * dt) / 20.0 * 1e-18
        self.n_impurity[-1] += d_n_edge

        d_imp = np.ones_like(self.n_impurity)
        explicit = self._explicit_diffusion_rhs(self.n_impurity, d_imp)
        rhs = self.n_impurity + 0.5 * dt * explicit
        a, b, c = self._build_cn_tridiag(d_imp, dt)
        edge_value = float(self.n_impurity[-1])
        b[-1] = 1.0
        a[-1] = 0.0
        rhs[-1] = edge_value
        new_impurity = self._thomas_solve(a, b, c, rhs)
        new_impurity[-1] = edge_value
        self.n_impurity = np.maximum(0.0, np.asarray(new_impurity, dtype=np.float64))

    def _evolve_impurity(self, dt: float) -> None:
        """Autonomous impurity evolution: edge source, implicit diffusion, loss.

        The continuity model is ``dn/dt = (1/rho) d/drho(rho D dn/drho)
        + S_edge - n/tau_imp``. The diffusion step is Crank-Nicolson on the
        shared cylindrical operator (the same tridiagonal machinery as the
        temperature solve) and the residence-time loss is backward-Euler on
        the diagonal, so the update is unconditionally stable and positive
        at transport time steps and its fixed point is independent of dt.

        Two defects of the previous form are removed: (a) explicit-Euler
        diffusion violated its CFL limit (``dt <= drho^2/(2 D) ~ 2e-4 s``)
        by orders of magnitude at transport steps of 0.1-1 s and used a
        non-conservative divergence with a bare ``1/rho`` axis
        amplification, blowing the profile into the sanitiser ceiling and
        driving the radiative limit cycle documented by the real-TORAX
        comparison lane; (b) the model had no impurity sink at all, so the
        content grew without bound and every trajectory ended in radiative
        collapse regardless of the numerics.
        """
        edge_source_rate = 0.01
        self.n_impurity[-1] += edge_source_rate * dt

        tau_imp = float(getattr(self, "impurity_confinement_time_s", 2.0))
        d_imp = np.ones_like(self.n_impurity)
        lh_explicit = self._explicit_diffusion_rhs(self.n_impurity, d_imp)
        rhs = self.n_impurity + 0.5 * dt * lh_explicit
        a, b, c = self._build_cn_tridiag(d_imp, dt)
        b_loss = b + dt / max(tau_imp, 1e-3)
        # The shared CN matrix already contains the conservative cylindrical
        # half-control-volume axis row.  Fold only the source-loaded edge into
        # the system so the fixed point is dt-independent.
        edge_value = float(self.n_impurity[-1]) / (1.0 + dt / max(tau_imp, 1e-3))
        b_loss[-1] = 1.0
        a[-1] = 0.0
        rhs[-1] = edge_value
        new_impurity = self._thomas_solve(a, b_loss, c, rhs)

        new_impurity[-1] = edge_value
        self.n_impurity = np.maximum(0.0, np.asarray(new_impurity, dtype=np.float64))

        z_imp = 6.0
        ne_safe = np.maximum(self.ne, 0.1) * 1e19
        n_imp_m3 = self.n_impurity * 1e19
        sum_nz2 = ne_safe + n_imp_m3 * z_imp**2
        sum_nz = ne_safe + n_imp_m3 * z_imp
        self._Z_eff = float(np.clip(np.mean(sum_nz2 / np.maximum(sum_nz, 1e10)), 1.0, 10.0))

    def calculate_bootstrap_current_simple(self, R0: float, B_pol: FloatArray) -> FloatArray:
        """Calibrated-heuristic Sauter bootstrap current density [A/m^2]."""
        a = (self.cfg["dimensions"]["R_max"] - self.cfg["dimensions"]["R_min"]) / 2.0
        r = self.rho * a
        epsilon = r / R0

        f_trapped = 1.46 * np.sqrt(epsilon)
        e_charge = 1.602e-16
        n_e = self.ne * 1e19
        dn_dr = np.gradient(n_e, self.drho * a)
        dte_dr = np.gradient(self.Te * e_charge, self.drho * a)
        dti_dr = np.gradient(self.Ti * e_charge, self.drho * a)

        b_pol = np.maximum(B_pol, 0.1)
        l31 = f_trapped / (1.0 + 0.3 * np.sqrt(epsilon))
        l32 = 0.5 * l31
        zeff_eff = float(np.clip(getattr(self, "_Z_eff", 1.5), 1.0, 5.0))
        l34 = -0.1 * l31 * (1.0 + 0.08 * (zeff_eff - 1.0))

        j_bs = -(1.0 / b_pol) * (
            l31 * (self.Te + self.Ti) * e_charge * dn_dr + l32 * n_e * dte_dr + l34 * n_e * dti_dr
        )
        j_bs *= 1.4
        j_bs[0] = 0
        j_bs[-1] = 0
        return np.asarray(j_bs, dtype=np.float64)

    def calculate_bootstrap_current(self, R0: float, B_pol: FloatArray) -> FloatArray:
        """Calculate bootstrap current with the full Sauter kernel."""
        solver_mod = _solver_module()
        params = self.neoclassical_params if self.neoclassical_params is not None else {}
        q_profile = np.asarray(params.get("q_profile", 1.0 + 2.0 * self.rho**2), dtype=np.float64)
        if q_profile.shape != self.rho.shape:
            q_profile = 1.0 + 2.0 * self.rho**2
        a_default = (self.cfg["dimensions"]["R_max"] - self.cfg["dimensions"]["R_min"]) / 2.0
        return np.asarray(
            solver_mod.calculate_sauter_bootstrap_current_full(
                self.rho,
                self.Te,
                self.Ti,
                self.ne,
                q_profile,
                R0,
                params.get("a", a_default),
                params.get("B0", 5.3),
                params.get("Z_eff", getattr(self, "_Z_eff", 1.5)),
            ),
            dtype=np.float64,
        )

    def _gyro_bohm_chi(self) -> FloatArray:
        """Gyro-Bohm anomalous transport diffusivity [m^2/s]."""
        solver_mod = _solver_module()
        if self.neoclassical_params is None:
            self._last_gyro_bohm_contract = {
                "used": False,
                "source": "neoclassical_disabled",
                "path": str(solver_mod._GYRO_BOHM_COEFF_PATH),
                "c_gB": float(solver_mod._GYRO_BOHM_DEFAULT),
                "fallback_used": True,
                "error": "neoclassical_params_missing",
            }
            return np.full_like(self.rho, 0.5)

        p = self.neoclassical_params
        R0 = p["R0"]
        a = p["a"]
        B0 = p["B0"]
        A_ion = p.get("A_ion", 2.0)
        q = p["q_profile"]

        if "c_gB" in p:
            try:
                c_gB = float(p["c_gB"])
                if (not np.isfinite(c_gB)) or c_gB <= 0.0:
                    raise ValueError(f"Invalid c_gB={p['c_gB']!r}")
                self._last_gyro_bohm_contract = {
                    "used": True,
                    "source": "neoclassical_params",
                    "path": None,
                    "c_gB": float(c_gB),
                    "fallback_used": False,
                    "error": None,
                }
            except (TypeError, ValueError) as exc:
                c_gB, fallback_contract = (
                    solver_mod._load_gyro_bohm_coefficient_cached_with_contract()
                )
                self._last_gyro_bohm_contract = {
                    "used": True,
                    "source": "neoclassical_params_invalid_fallback",
                    "path": fallback_contract.get("path"),
                    "c_gB": float(c_gB),
                    "fallback_used": True,
                    "error": f"{exc.__class__.__name__}:{exc}",
                    "requested_c_gB": p.get("c_gB"),
                    "fallback_source": fallback_contract.get("source"),
                }
                record_fallback_event(
                    "integrated_transport_solver",
                    "gyro_bohm_invalid_param_fallback",
                    context={
                        "source": self._last_gyro_bohm_contract["source"],
                        "fallback_source": self._last_gyro_bohm_contract.get("fallback_source"),
                    },
                )
        else:
            c_gB, loader_contract = solver_mod._load_gyro_bohm_coefficient_cached_with_contract()
            self._last_gyro_bohm_contract = {
                "used": True,
                "source": loader_contract.get("source", "json_file"),
                "path": loader_contract.get("path"),
                "c_gB": float(c_gB),
                "fallback_used": bool(loader_contract.get("fallback_used", False)),
                "error": loader_contract.get("error"),
            }
            if self._last_gyro_bohm_contract["fallback_used"]:
                record_fallback_event(
                    "integrated_transport_solver",
                    "gyro_bohm_loader_fallback",
                    context={
                        "source": self._last_gyro_bohm_contract["source"],
                        "path": self._last_gyro_bohm_contract.get("path"),
                    },
                )

        e_charge = 1.602176634e-19
        m_i = A_ion * 1.672621924e-27

        ti_kev = np.maximum(self.Ti, 0.01)
        te_kev = np.maximum(self.Te, 0.01)
        qi = np.maximum(q, 0.5)

        t_i_j = ti_kev * 1e3 * e_charge
        t_e_j = te_kev * 1e3 * e_charge

        rho_s = np.sqrt(t_i_j * m_i) / (e_charge * B0)
        c_s = np.sqrt(t_e_j / m_i)

        denom = np.maximum(a * qi * R0, 1e-6)
        chi_gb = c_gB * rho_s**2 * c_s / denom
        chi_gb = np.where(np.isfinite(chi_gb), np.maximum(chi_gb, 0.01), 0.01)

        return np.asarray(chi_gb, dtype=np.float64)

    def _evaluate_transport_coefficients(
        self, P_aux: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Evaluate transport coefficients for the profiles currently on the solver.

        The calculation is intentionally separate from assignment so the runtime
        can evaluate the nonlinear closure on a predicted thermal state without
        accepting that trial state or applying inter-step coefficient relaxation.
        The ``fixed_coefficients`` backend preserves explicitly assigned profiles
        for deterministic operator verification and fails closed on invalid data.
        """
        solver_mod = _solver_module()
        transport_backend = str(getattr(self, "transport_backend", "reduced_multichannel"))
        if transport_backend.strip().lower() == "fixed_coefficients":
            chi_e = np.asarray(self.chi_e, dtype=np.float64)
            chi_i = np.asarray(self.chi_i, dtype=np.float64)
            d_n = np.asarray(self.D_n, dtype=np.float64)
            for name, profile, strictly_positive in (
                ("chi_e", chi_e, True),
                ("chi_i", chi_i, True),
                ("D_n", d_n, False),
            ):
                if profile.shape != self.rho.shape or not np.all(np.isfinite(profile)):
                    raise ValueError(
                        f"fixed_coefficients {name} must be finite and match the rho grid."
                    )
                if (strictly_positive and np.any(profile <= 0.0)) or (
                    not strictly_positive and np.any(profile < 0.0)
                ):
                    bound = "> 0" if strictly_positive else ">= 0"
                    raise ValueError(f"fixed_coefficients {name} must be {bound}.")
            self._last_transport_closure_contract = {
                "used": True,
                "model": "fixed_coefficients",
                "requested_backend": transport_backend,
                "fallback_used": False,
                "base_source": "caller_fixed",
                "q_profile_source": "not_applicable",
                "dominant_channel": "not_applicable",
                "channel_counts": {"ITG": 0, "TEM": 0, "ETG": 0, "stable": 0},
                "channel_energy": {"ITG": 0.0, "TEM": 0.0, "ETG": 0.0},
                "gradient_clip_counts": {"grad_te": 0, "grad_ti": 0, "grad_ne": 0},
                "profile_contract": {
                    "n_points": int(self.rho.size),
                    "rho_min": float(self.rho[0]),
                    "rho_max": float(self.rho[-1]),
                },
                "chi_e_mean": float(np.mean(chi_e)),
                "chi_i_mean": float(np.mean(chi_i)),
                "d_n_mean": float(np.mean(d_n)),
                "weights_loaded": False,
                "weights_path": None,
                "weights_checksum": None,
                "classification_mode": "fixed_coefficients",
                "ood_fraction_3sigma": 0.0,
                "ood_fraction_5sigma": 0.0,
                "ood_point_count": 0,
                "max_abs_z": 0.0,
                "tglf_sample_count": 0,
                "tglf_sample_indices": [],
                "error": None,
            }
            return chi_e.copy(), chi_i.copy(), d_n.copy()

        q_profile, s_hat_profile, r_major, a_minor, b_toroidal, q_profile_source = (
            self._resolve_transport_closure_inputs()
        )
        self.q_profile = q_profile

        if self.neoclassical_params is not None:
            p = self.neoclassical_params
            chi_nc = solver_mod.chang_hinton_chi_profile(
                self.rho,
                self.Ti,
                self.ne,
                p["q_profile"],
                p["R0"],
                p["a"],
                p["B0"],
                p["A_ion"],
                p["Z_eff"],
            )
            chi_gb_reference = self._gyro_bohm_chi()
            chi_base = chi_nc
            chi_base_source = "chang_hinton"
        else:
            chi_base = np.full_like(self.rho, 0.5)
            chi_gb_reference = None
            chi_base_source = "constant_fallback"

        chi_turb_e, chi_turb_i, d_turb = self._compute_transport_backend_closure(
            transport_backend=transport_backend,
            chi_base=chi_base,
            chi_base_source=chi_base_source,
            chi_gb_reference=chi_gb_reference,
            q_profile=q_profile,
            s_hat_profile=s_hat_profile,
            r_major=r_major,
            a_minor=a_minor,
            b_toroidal=b_toroidal,
            q_profile_source=q_profile_source,
        )
        chi_turb_e, chi_turb_i, d_turb = self._apply_transport_pedestal_modifier(
            P_aux=P_aux,
            chi_turb_e=chi_turb_e,
            chi_turb_i=chi_turb_i,
            d_turb=d_turb,
        )
        return (
            np.maximum(chi_base + chi_turb_e, 1e-6),
            np.maximum(chi_base + chi_turb_i, 1e-6),
            np.maximum(d_turb, 0.1 * chi_base),
        )

    def update_transport_model(self, P_aux: float) -> None:
        """Evaluate and accept transport coefficients for the current profiles."""
        self.chi_e, self.chi_i, self.D_n = self._evaluate_transport_coefficients(P_aux)

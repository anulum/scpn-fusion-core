# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — FNO Turbulence Suppressor
"""Legacy turbulence suppression compatibility module.

Default execution uses a deterministic reduced-order compatibility backend.
The historical JAX-FNO backend is available only via explicit opt-in:
``allow_legacy=True`` or ``SCPN_ENABLE_LEGACY_FNO=1``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scpn_fusion.io.safe_loaders import checked_np_load

FloatArray = NDArray[np.float64]

logger = logging.getLogger(__name__)

try:
    import jax
    import jax.numpy as jnp

    from .fno_jax_training import fno_layer, model_forward

    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False

DEFAULT_JAX_WEIGHTS = Path("weights/fno_turbulence_jax.npz")
LEGACY_ENABLE_ENV = "SCPN_ENABLE_LEGACY_FNO"
MAX_FNO_WEIGHT_BYTES = 32 * 1024 * 1024


MODES = 12
WIDTH = 32
GRID_SIZE = 64
TIME_STEPS = 200
CONTROL_START = 51


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _compat_suppression_from_field(field: FloatArray) -> float:
    """Deterministic reduced-order suppression estimate from field statistics."""
    finite = np.nan_to_num(np.asarray(field, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rms = float(np.sqrt(np.mean(finite**2)))
    grad_r = np.gradient(finite, axis=0)
    grad_z = np.gradient(finite, axis=1)
    grad_rms = float(np.sqrt(np.mean(grad_r**2 + grad_z**2)))
    signal = 0.9 * rms + 0.35 * grad_rms
    return float(np.clip(np.tanh(1.6 * signal), 0.0, 0.98))


class SpectralTurbulenceGenerator:
    """Generate synthetic ITG turbulence with Fourier-space drift-wave dynamics."""

    def __init__(
        self,
        size: int = GRID_SIZE,
        *,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if seed is not None and rng is not None:
            raise ValueError("Provide either seed or rng, not both.")
        self.size = size
        self._rng = (
            rng
            if rng is not None
            else (np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng())
        )
        self.field = self._rng.standard_normal((size, size)) * 0.1
        self.field_k = np.fft.fft2(self.field)
        self.zonal_flow = 0.0  # Predator state

    def step(self, dt: float = 0.01, damping: float = 0.0) -> FloatArray:
        """Advance one deterministic spectral turbulence step and return the field."""
        kx = np.fft.fftfreq(self.size) * self.size
        ky = np.fft.fftfreq(self.size) * self.size
        kx_grid, ky_grid = np.meshgrid(kx, ky)
        k2 = kx_grid**2 + ky_grid**2
        k2[0, 0] = 1.0

        # Zonal Flow (ZF) Coupling (Predator-Prey)
        # 1. Update ZF based on turbulence intensity (Reynolds stress proxy)
        turb_intensity = np.mean(self.field**2)
        dzf_dt = 5.0 * turb_intensity - 0.5 * self.zonal_flow
        self.zonal_flow = float(self.zonal_flow + dzf_dt * dt)
        self.zonal_flow = max(0.0, self.zonal_flow)

        # 2. Add ZF shearing to damping
        total_damping = damping + 0.2 * self.zonal_flow

        omega = ky_grid / (1.0 + k2)
        phase_shift = np.exp(-1j * omega * dt)

        forcing = self._rng.standard_normal(
            (self.size, self.size)
        ) + 1j * self._rng.standard_normal((self.size, self.size))
        forcing_k = np.fft.fft2(forcing)
        forcing_k *= (k2 < 25.0) * 5.0

        self.field_k = (self.field_k * phase_shift) + (forcing_k * dt)
        self.field_k *= np.exp(-0.001 * k2 * dt)
        self.field_k *= 1.0 - np.clip(total_damping, 0.0, 1.0)

        self.field = np.fft.ifft2(self.field_k).real
        return self.field


class FNO_Controller:
    """
    Predict turbulence suppression with explicit legacy opt-in semantics.

    Default backend is deterministic compatibility mode. Legacy JAX-FNO can be
    enabled with ``allow_legacy=True`` or ``SCPN_ENABLE_LEGACY_FNO=1``.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        *,
        allow_legacy: bool = False,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_JAX_WEIGHTS
        self.params: dict[str, Any] = {}
        self.loaded_weights = False
        self.legacy_enabled = bool(allow_legacy) or _env_enabled(LEGACY_ENABLE_ENV)
        self.backend = "compat_reduced_order"

        if self.legacy_enabled and _HAS_JAX and self.weights_path.exists():
            self.load_weights(str(self.weights_path))
            self.backend = "legacy_jax_fno"
        elif self.legacy_enabled and not _HAS_JAX:
            logger.warning(
                "Legacy FNO requested but JAX is unavailable; using compatibility backend."
            )
        elif self.legacy_enabled and not self.weights_path.exists():
            logger.warning(
                "Legacy FNO requested but weights not found at %s; using compatibility backend.",
                self.weights_path,
            )
        elif not self.legacy_enabled:
            logger.info(
                "Legacy FNO disabled by default; using compatibility backend. "
                "Set %s=1 or allow_legacy=True to enable historical lane.",
                LEGACY_ENABLE_ENV,
            )

    def load_weights(self, path: str) -> None:
        """Load explicitly enabled legacy JAX-FNO weights from an ``.npz`` file."""
        if not _HAS_JAX:
            raise RuntimeError("JAX backend not available; cannot load legacy FNO weights.")
        with checked_np_load(
            path,
            max_bytes=MAX_FNO_WEIGHT_BYTES,
            max_member_bytes=MAX_FNO_WEIGHT_BYTES,
            max_total_bytes=MAX_FNO_WEIGHT_BYTES,
        ) as data:
            self.params = {k: jnp.array(data[k]) for k in data.files}
        self.loaded_weights = True

    @staticmethod
    def _postprocess_prediction(field: FloatArray, suppression: float) -> FloatArray:
        pred_field = np.asarray(field, dtype=np.float64) * (
            1.0 - float(np.clip(suppression, 0.0, 0.98))
        )
        field_k = np.fft.fft2(pred_field)
        field_k[0, 0] = 0.0  # remove non-physical DC drift
        out = np.fft.ifft2(field_k).real
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_and_suppress(self, field: FloatArray) -> Tuple[float, FloatArray]:
        """Predict a bounded suppression command and postprocessed field response."""
        field_np = np.asarray(field, dtype=np.float64)
        if field_np.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(
                f"field must have shape {(GRID_SIZE, GRID_SIZE)}, got {field_np.shape}."
            )

        # Compatibility mode is the safe default lane.
        if not (self.legacy_enabled and _HAS_JAX and self.loaded_weights):
            suppression = _compat_suppression_from_field(field_np)
            return suppression, self._postprocess_prediction(field_np, suppression)

        x_jax = jnp.asarray(field_np).reshape(GRID_SIZE, GRID_SIZE, 1)
        prediction_val = model_forward(self.params, x_jax)
        suppression = float(np.clip(jnp.tanh(prediction_val * 2.0), 0.0, 0.98))
        return suppression, self._postprocess_prediction(field_np, suppression)


@dataclass(frozen=True)
class SuppressionRun:
    """Course of one seeded turbulence run with the suppression loop."""

    seed: int
    field: FloatArray
    energy: FloatArray
    final_suppression: float
    backend: str
    legacy_enabled: bool
    loaded_weights: bool


def simulate_suppression(
    time_steps: int = TIME_STEPS,
    weights_path: Optional[str] = None,
    *,
    seed: int = 42,
    allow_legacy: bool = False,
    verbose: bool = False,
) -> SuppressionRun:
    """Run the seeded loop; the controller acts from step ``CONTROL_START`` on."""
    sim = SpectralTurbulenceGenerator(seed=int(seed))
    ai = FNO_Controller(weights_path=weights_path, allow_legacy=allow_legacy)

    if verbose:
        if ai.backend == "legacy_jax_fno":
            print(f"Loaded trained FNO weights: {ai.weights_path}")
        else:
            print(f"Using backend={ai.backend} (legacy_enabled={ai.legacy_enabled}).")
        print(f"Running {time_steps} steps of Gyro-Fluid dynamics...")

    energy = np.zeros(max(int(time_steps), 0), dtype=np.float64)
    control = 0.0
    for t in range(energy.size):
        prediction = np.zeros_like(sim.field)
        if t >= CONTROL_START:
            control, prediction = ai.predict_and_suppress(sim.field)
        energy[t] = np.mean(sim.step(damping=control) ** 2)
        if verbose and t % 20 == 0:
            print(
                f"Step {t}: Energy={energy[t]:.4f} | "
                f"PredE={float(np.mean(prediction**2)):.4f} | Suppression={control:.2f}"
            )
    return SuppressionRun(
        seed=int(seed),
        field=np.asarray(sim.field, dtype=np.float64),
        energy=energy,
        final_suppression=float(control),
        backend=ai.backend,
        legacy_enabled=ai.legacy_enabled,
        loaded_weights=ai.loaded_weights,
    )


def run_fno_simulation(
    time_steps: int = TIME_STEPS,
    weights_path: Optional[str] = None,
    *,
    seed: int = 42,
    allow_legacy: bool = False,
    save_plot: bool = True,
    output_path: str = "FNO_Turbulence_Result.png",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the seeded turbulence suppression loop and return deterministic metrics."""
    if verbose:
        print("--- SCPN FNO Compatibility: Spectral Turbulence Suppression ---")
    run = simulate_suppression(
        time_steps, weights_path, seed=seed, allow_legacy=allow_legacy, verbose=verbose
    )

    plot_saved = False
    plot_error: Optional[str] = None
    if save_plot:
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
            ax1.imshow(run.field, cmap="RdBu", vmin=-0.5, vmax=0.5)
            ax1.set_title(f"Turbulence Density (t={time_steps})")

            ax2.plot(run.energy, "k-", label="Turbulence Energy")
            ax2.axvline(CONTROL_START, color="r", linestyle="--", label="AI ON")
            ax2.set_title("Suppression Performance")
            ax2.set_xlabel("Time Step")
            ax2.legend()

            plt.tight_layout()
            plt.savefig(output_path)
            plt.close(fig)
            plot_saved = True
            if verbose:
                print(f"Analysis saved: {output_path}")
        except Exception as exc:
            plot_error = str(exc)
            if verbose:
                print(f"Simulation completed without plot artifact: {exc}")

    hist = run.energy
    return {
        "seed": run.seed,
        "steps": int(time_steps),
        "loaded_weights": run.loaded_weights,
        "backend": run.backend,
        "legacy_enabled": run.legacy_enabled,
        "final_energy": float(hist[-1]) if hist.size else 0.0,
        "mean_energy_last_20": float(np.mean(hist[-20:])) if hist.size else 0.0,
        "max_energy": float(np.max(hist)) if hist.size else 0.0,
        "final_suppression": run.final_suppression,
        "plot_saved": bool(plot_saved),
        "plot_error": plot_error,
        "output_path": str(output_path) if plot_saved else None,
    }


if __name__ == "__main__":
    run_fno_simulation()

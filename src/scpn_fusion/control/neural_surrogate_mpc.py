# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Neural-Surrogate MPC
"""Surrogate-assisted model predictive control for tokamak trajectory tracking."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional, Protocol, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from scpn_fusion._data_paths import default_iter_config_path

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

FusionKernel: type[Any]
try:
    from scpn_fusion.core._rust_compat import FusionKernel
except ImportError:
    from scpn_fusion.core.fusion_kernel import FusionKernel

PREDICTION_HORIZON = 10
SHOT_LENGTH = 100


class MpcController(Protocol):
    """Planner protocol shared by the NumPy and Rust surrogate-MPC backends."""

    def plan(self, state: FloatArray) -> FloatArray:
        """Return the first optimal coil-current action for ``state``."""
        ...


def create_mpc_controller(b_matrix: FloatArray, target: FloatArray) -> MpcController:
    """Return the fastest available canonical-configuration surrogate MPC.

    Dispatches Rust -> NumPy through the class-kernel registry. Both tiers run
    the identical gradient-descent planner over the linear surrogate
    ``x_{t+1} = x_t + B u_t`` at the canonical configuration (prediction
    horizon 10, learning rate 0.5, 20 iterations, action limit 2.0,
    regularisation 0.1), so ``plan`` agrees to floating-point round-off. Use
    :class:`ModelPredictiveController` directly for a non-default configuration.

    Parameters
    ----------
    b_matrix : FloatArray
        Control-impact matrix ``B`` of shape ``(n_state, n_coils)``.
    target : FloatArray
        Target state of length ``n_state``.

    Returns
    -------
    MpcController
        The fastest available backend instance.
    """
    from scpn_fusion.core._multi_compat import dispatch_kernel_class

    controller_cls = dispatch_kernel_class("neural_surrogate_mpc")
    return cast(MpcController, controller_cls(b_matrix, target))


def _normalize_bounds(bounds: Tuple[float, float], name: str) -> Tuple[float, float]:
    lo = float(bounds[0])
    hi = float(bounds[1])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError(f"{name} must be finite with lower < upper.")
    return lo, hi


class NeuralSurrogate:
    """Linearised surrogate model around the current operating point."""

    def __init__(self, n_coils: int, n_state: int, verbose: bool = True) -> None:
        """Initialise the identity state matrix and zero coil-response matrix."""
        self.verbose = bool(verbose)
        self.A = np.eye(int(n_state), dtype=np.float64)
        self.B = np.zeros((int(n_state), int(n_coils)), dtype=np.float64)

    def _log(self, message: str) -> None:
        if self.verbose:
            logger.info(message)

    def train_on_kernel(self, kernel: Any, perturbation: float = 1.0) -> None:
        """Estimate the linear coil-response matrix by perturbing the supplied kernel."""
        self._log("[MPC] Training Neural Surrogate on Physics Kernel...")
        kernel.solve_equilibrium()
        base_state = self.get_state(kernel)
        p = float(perturbation)
        if not np.isfinite(p) or p <= 0.0:
            raise ValueError("perturbation must be finite and > 0.")

        for i in range(len(kernel.cfg["coils"])):
            old_i = float(kernel.cfg["coils"][i].get("current", 0.0))
            kernel.cfg["coils"][i]["current"] = old_i + p
            kernel.solve_equilibrium()
            new_state = self.get_state(kernel)
            self.B[:, i] = (new_state - base_state) / p
            kernel.cfg["coils"][i]["current"] = old_i

        kernel.solve_equilibrium()
        self._log("[MPC] Surrogate Training Complete.")

    def get_state(self, kernel: Any) -> FloatArray:
        """Extract magnetic-axis and X-point state coordinates from a kernel snapshot."""
        idx_max = int(np.argmax(kernel.Psi))
        iz, ir = np.unravel_index(idx_max, kernel.Psi.shape)
        r_ax = float(kernel.R[ir])
        z_ax = float(kernel.Z[iz])
        xp_pos, _ = kernel.find_x_point(kernel.Psi)
        return np.array([r_ax, z_ax, float(xp_pos[0]), float(xp_pos[1])], dtype=np.float64)

    def predict(self, current_state: FloatArray, action_delta: FloatArray) -> FloatArray:
        """Predict the next surrogate state after one coil-current delta vector."""
        predicted: FloatArray = np.asarray(current_state, dtype=np.float64) + (
            self.B @ np.asarray(action_delta, dtype=np.float64)
        )
        return predicted


class ModelPredictiveController:
    """Gradient-based MPC planner over surrogate dynamics."""

    def __init__(
        self,
        surrogate: NeuralSurrogate,
        target_state: FloatArray,
        *,
        prediction_horizon: int = PREDICTION_HORIZON,
        learning_rate: float = 0.5,
        iterations: int = 20,
        action_limit: float = 2.0,
        action_regularization: float = 0.1,
    ) -> None:
        """Validate horizon/rate/limit knobs and store the target state."""
        self.model = surrogate
        self.target = np.asarray(target_state, dtype=np.float64).reshape(-1)
        horizon = int(prediction_horizon)
        if horizon < 1:
            raise ValueError("prediction_horizon must be >= 1.")
        learning_rate = float(learning_rate)
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0.")
        iterations = int(iterations)
        if iterations < 1:
            raise ValueError("iterations must be >= 1.")
        action_limit = float(action_limit)
        if not np.isfinite(action_limit) or action_limit <= 0.0:
            raise ValueError("action_limit must be finite and > 0.")
        action_regularization = float(action_regularization)
        if not np.isfinite(action_regularization) or action_regularization < 0.0:
            raise ValueError("action_regularization must be finite and >= 0.")
        self.horizon = horizon
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.action_limit = action_limit
        self.action_regularization = action_regularization

    def plan_trajectory(self, current_state: FloatArray) -> FloatArray:
        """Optimize the finite-horizon action sequence and return the first action."""
        n_coils = int(self.model.B.shape[1])
        planned_actions: FloatArray = np.zeros((self.horizon, n_coils), dtype=np.float64)
        state0 = np.asarray(current_state, dtype=np.float64).reshape(-1)

        for _ in range(self.iterations):
            temp_state: FloatArray = state0.copy()
            grads = np.zeros_like(planned_actions)
            for t in range(self.horizon):
                next_state = self.model.predict(temp_state, planned_actions[t])
                error = next_state - self.target
                grad_step: FloatArray = self.model.B.T @ error
                grad_step += self.action_regularization * planned_actions[t]
                grads[t] = grad_step
                temp_state = next_state
            planned_actions -= self.learning_rate * grads
            planned_actions = np.clip(planned_actions, -self.action_limit, self.action_limit)

        return np.asarray(planned_actions[0], dtype=np.float64)


class MpcKernel:
    """NumPy-tier canonical-configuration surrogate MPC with the dispatch contract.

    Wraps :class:`ModelPredictiveController` over a :class:`NeuralSurrogate`
    built from the control-impact matrix ``B``, presenting the ``(b_matrix,
    target)`` construction and ``plan(state) -> action`` contract the Rust
    ``PyMpcController`` binding exposes natively. Obtain the fastest available
    tier through :func:`create_mpc_controller`.
    """

    def __init__(self, b_matrix: FloatArray, target: FloatArray) -> None:
        """Build the canonical-configuration controller from ``B`` and target."""
        b = np.asarray(b_matrix, dtype=np.float64)
        if b.ndim != 2 or b.shape[0] == 0 or b.shape[1] == 0:
            raise ValueError("b_matrix must be a non-empty 2D (n_state, n_coils) array.")
        if not np.all(np.isfinite(b)):
            raise ValueError("b_matrix must contain only finite values.")
        target_vec = np.asarray(target, dtype=np.float64).reshape(-1)
        if target_vec.shape[0] != b.shape[0]:
            raise ValueError(
                f"target length {target_vec.shape[0]} must equal n_state {b.shape[0]}."
            )
        if not np.all(np.isfinite(target_vec)):
            raise ValueError("target must contain only finite values.")
        n_state, n_coils = int(b.shape[0]), int(b.shape[1])
        surrogate = NeuralSurrogate(n_coils, n_state, verbose=False)
        surrogate.B = b
        self._controller = ModelPredictiveController(surrogate, target_vec)

    def plan(self, state: FloatArray) -> FloatArray:
        """Return the first optimal coil-current action for ``state``."""
        state_vec = np.asarray(state, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(state_vec)):
            raise ValueError("state must contain only finite values.")
        return np.asarray(self._controller.plan_trajectory(state_vec), dtype=np.float64)


def _plot_telemetry(
    h_r: FloatArray,
    h_z: FloatArray,
    h_xr: FloatArray,
    h_xz: FloatArray,
    target_vec: FloatArray,
    output_path: str,
) -> Tuple[bool, Optional[str]]:
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax1.set_title("MPC Axis Tracking")
        ax1.plot(h_r, label="R Axis")
        ax1.plot(h_z, label="Z Axis")
        ax1.axhline(target_vec[0], color="blue", linestyle="--", alpha=0.5, label="Target R")
        ax1.axhline(target_vec[1], color="orange", linestyle="--", alpha=0.5, label="Target Z")
        ax1.legend()
        ax1.grid(True)

        ax2.set_title("MPC Divertor (X-Point) Stabilization")
        ax2.plot(h_xr, label="X-Point R")
        ax2.plot(h_xz, label="X-Point Z")
        ax2.axhline(target_vec[2], color="blue", linestyle="--", alpha=0.5, label="Target XR")
        ax2.axhline(target_vec[3], color="orange", linestyle="--", alpha=0.5, label="Target XZ")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(output_path)
        plt.close(fig)
        return True, None
    except Exception as exc:
        return False, str(exc)


def run_mpc_simulation(
    config_file: Optional[str] = None,
    shot_length: int = SHOT_LENGTH,
    prediction_horizon: int = PREDICTION_HORIZON,
    target_vector: Optional[FloatArray] = None,
    disturbance_start_step: int = 20,
    disturbance_per_step_ma: float = 0.1,
    current_target_bounds: Tuple[float, float] = (5.0, 16.0),
    action_limit: float = 2.0,
    coil_current_limits: Tuple[float, float] = (-40.0, 40.0),
    save_plot: bool = True,
    output_path: str = "Neural_MPC_Results.png",
    verbose: bool = True,
    kernel_factory: Callable[[str], Any] = FusionKernel,
) -> Dict[str, Any]:
    """Run the surrogate MPC simulation and return bounded telemetry metrics."""
    if config_file is None:
        config_file = str(default_iter_config_path())

    lo_ip, hi_ip = _normalize_bounds(current_target_bounds, "current_target_bounds")
    lo_i, hi_i = _normalize_bounds(coil_current_limits, "coil_current_limits")
    steps = int(shot_length)
    if steps < 1:
        raise ValueError("shot_length must be >= 1.")
    drift_start = int(disturbance_start_step)
    if drift_start < 0:
        raise ValueError("disturbance_start_step must be >= 0.")
    drift_per = float(disturbance_per_step_ma)
    if target_vector is None:
        target_vec = np.array([6.0, 0.0, 5.0, -3.5], dtype=np.float64)
    else:
        target_vec = np.asarray(target_vector, dtype=np.float64).reshape(4)

    if verbose:
        logger.info("--- SCPN FUSION: Neural-MPC Hybrid Control ---")

    kernel = kernel_factory(str(config_file))
    surrogate = NeuralSurrogate(
        n_coils=len(kernel.cfg["coils"]),
        n_state=4,
        verbose=verbose,
    )
    surrogate.train_on_kernel(kernel)

    mpc = ModelPredictiveController(
        surrogate,
        target_vec,
        prediction_horizon=prediction_horizon,
        action_limit=action_limit,
    )

    h_r: list[float] = []
    h_z: list[float] = []
    h_xr: list[float] = []
    h_xz: list[float] = []
    h_error: list[float] = []
    h_action: list[float] = []
    h_coil_abs: list[float] = []

    physics_cfg = kernel.cfg.setdefault("physics", {})
    target_ip_ma = float(np.clip(physics_cfg.get("plasma_current_target", lo_ip), lo_ip, hi_ip))
    physics_cfg["plasma_current_target"] = target_ip_ma

    if verbose:
        logger.info("Starting %d step simulation with MPC Horizon=%d...", steps, prediction_horizon)
    start_time = time.time()
    for t in range(steps):
        curr_state = surrogate.get_state(kernel)
        best_action = mpc.plan_trajectory(curr_state)
        h_action.append(float(np.max(np.abs(best_action))) if best_action.size else 0.0)

        for i, delta in enumerate(best_action):
            old_i = float(kernel.cfg["coils"][i].get("current", 0.0))
            kernel.cfg["coils"][i]["current"] = float(np.clip(old_i + float(delta), lo_i, hi_i))

        if t >= drift_start:
            target_ip_ma = float(np.clip(target_ip_ma + drift_per, lo_ip, hi_ip))
            physics_cfg["plasma_current_target"] = target_ip_ma

        kernel.solve_equilibrium()
        h_coil_abs.append(
            float(
                np.max(
                    np.abs(
                        np.asarray(
                            [float(c.get("current", 0.0)) for c in kernel.cfg["coils"]],
                            dtype=np.float64,
                        )
                    )
                )
            )
        )

        h_r.append(float(curr_state[0]))
        h_z.append(float(curr_state[1]))
        h_xr.append(float(curr_state[2]))
        h_xz.append(float(curr_state[3]))
        err = float(np.linalg.norm(curr_state - target_vec))
        h_error.append(err)

        if verbose and t % 10 == 0:
            logger.info(
                "Step %d: R=%.2f, Z=%.2f | X-Point=(%.2f,%.2f) | Err=%.3f",
                t,
                curr_state[0],
                curr_state[1],
                curr_state[2],
                curr_state[3],
                err,
            )

    runtime_s = float(time.time() - start_time)
    if verbose:
        logger.info("Simulation finished in %.2fs", runtime_s)

    plot_saved = False
    plot_error: Optional[str] = None
    if save_plot:
        plot_saved, plot_error = _plot_telemetry(
            np.asarray(h_r, dtype=np.float64),
            np.asarray(h_z, dtype=np.float64),
            np.asarray(h_xr, dtype=np.float64),
            np.asarray(h_xz, dtype=np.float64),
            target_vec,
            output_path,
        )
        if verbose and plot_saved:
            logger.info("Neural-MPC analysis saved: %s", output_path)

    return {
        "config_path": str(config_file),
        "steps": int(steps),
        "prediction_horizon": int(prediction_horizon),
        "runtime_seconds": runtime_s,
        "final_target_ip_ma": float(target_ip_ma),
        "final_r_axis": float(h_r[-1]) if h_r else 0.0,
        "final_z_axis": float(h_z[-1]) if h_z else 0.0,
        "final_xpoint_r": float(h_xr[-1]) if h_xr else 0.0,
        "final_xpoint_z": float(h_xz[-1]) if h_xz else 0.0,
        "mean_tracking_error": (
            float(np.mean(np.asarray(h_error, dtype=np.float64))) if h_error else 0.0
        ),
        "max_abs_action": (
            float(np.max(np.asarray(h_action, dtype=np.float64))) if h_action else 0.0
        ),
        "max_abs_coil_current": (
            float(np.max(np.asarray(h_coil_abs, dtype=np.float64))) if h_coil_abs else 0.0
        ),
        "plot_saved": bool(plot_saved),
        "plot_error": plot_error,
    }


if __name__ == "__main__":
    run_mpc_simulation()

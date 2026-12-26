# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Controller Backend Runtime Mixins
"""Runtime backend helpers extracted from controller monolith."""

from __future__ import annotations

from typing import Any, Literal, Protocol, Tuple, cast

import numpy as np
from numpy.typing import NDArray

from .contracts import _seed64
from scpn_fusion.fallback_telemetry import record_fallback_event

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _controller_module() -> Any:
    import scpn_fusion.scpn.controller as controller_mod

    return controller_mod


class _BackendControllerState(Protocol):
    _runtime_backend: Literal["numpy", "rust"] | str
    _W_in: FloatArray
    _W_out: FloatArray
    _W_in_t: FloatArray
    _tmp_activations: FloatArray
    _tmp_consumption: FloatArray
    _tmp_production: FloatArray
    _tmp_marking_oracle: FloatArray
    _tmp_marking_sc: FloatArray
    _firing_mode: str
    _margins: FloatArray
    _thresholds: FloatArray
    _oracle_pending: FloatArray
    _oracle_cursor: int
    _sc_pending: FloatArray
    _sc_cursor: int
    _sc_binary_margin: float
    _sc_n_passes: int
    _sc_antithetic: bool
    _sc_bitflip_rate: float
    seed_base: int
    _tmp_sc_counts: IntArray
    _nT: int
    _sc_antithetic_chunk_size: int
    _max_delay_ticks: int
    _delay_immediate_idx: IntArray
    _delay_delayed_idx: IntArray
    _delay_delayed_offsets: IntArray
    _tmp_delay_slots: IntArray

    def _apply_bit_flip_faults(
        self, values: FloatArray, rng: np.random.Generator
    ) -> FloatArray: ...

    def _dense_activations(self, marking: FloatArray) -> FloatArray: ...

    def _marking_update(
        self, marking: FloatArray, firing: FloatArray, out: FloatArray
    ) -> FloatArray: ...

    def _apply_transition_timing(
        self, desired_firing: FloatArray, pending: FloatArray, cursor: int
    ) -> Tuple[FloatArray, int]: ...


class NeuroSymbolicControllerBackendMixin:
    """Backend dispatch mixin for controller numeric kernels."""

    def _dense_activations(self: _BackendControllerState, marking: FloatArray) -> FloatArray:
        controller_mod = _controller_module()
        if self._runtime_backend == "rust" and controller_mod._HAS_RUST_SCPN_RUNTIME:
            try:
                rust_dense_activations = controller_mod._rust_dense_activations
                # RE-DEADGUARD: the probe reports the runtime only together with every
                # kernel, so this check never fires; it narrows the type and stays for
                # a probe that would report a runtime without one.
                if rust_dense_activations is None:  # pragma: no cover
                    raise RuntimeError("Rust runtime reports availability without dense kernel.")
                out = rust_dense_activations(self._W_in, marking)
                return cast(FloatArray, np.asarray(out, dtype=np.float64))
            except Exception as exc:  # pragma: no cover - depends on Rust runtime failures
                record_fallback_event(
                    "scpn_controller",
                    "rust_dense_activation_failed",
                    context={"error": exc.__class__.__name__},
                )
                self._runtime_backend = "numpy"
        self._tmp_activations[:] = self._W_in @ marking
        return self._tmp_activations

    def _marking_update(
        self: _BackendControllerState,
        marking: FloatArray,
        firing: FloatArray,
        out: FloatArray,
    ) -> FloatArray:
        controller_mod = _controller_module()
        if self._runtime_backend == "rust" and controller_mod._HAS_RUST_SCPN_RUNTIME:
            try:
                rust_marking_update = controller_mod._rust_marking_update
                # RE-DEADGUARD: as for the dense kernel above; the probe reports the
                # runtime only together with every kernel.
                if rust_marking_update is None:  # pragma: no cover
                    raise RuntimeError("Rust runtime reports availability without marking kernel.")
                rust_out = rust_marking_update(marking, self._W_in, self._W_out, firing)
                np.copyto(out, np.asarray(rust_out, dtype=np.float64))
                return out
            except Exception as exc:  # pragma: no cover - depends on Rust runtime failures
                record_fallback_event(
                    "scpn_controller",
                    "rust_marking_update_failed",
                    context={"error": exc.__class__.__name__},
                )
                self._runtime_backend = "numpy"
        self._tmp_consumption[:] = self._W_in_t @ firing
        self._tmp_production[:] = self._W_out @ firing
        out[:] = marking
        out -= self._tmp_consumption
        out += self._tmp_production
        np.clip(out, 0.0, 1.0, out=out)
        return out

    def _oracle_step(
        self: _BackendControllerState, marking: FloatArray
    ) -> Tuple[FloatArray, FloatArray]:
        """Float-path Petri step."""
        a = self._dense_activations(marking)
        if self._firing_mode == "fractional":
            margins = np.maximum(self._margins, 1e-12)
            f = np.clip((a - self._thresholds) / margins, 0.0, 1.0)
        else:
            f = (a >= self._thresholds).astype(np.float64)

        f_timed, self._oracle_cursor = self._apply_transition_timing(
            f, self._oracle_pending, self._oracle_cursor
        )
        m2 = self._marking_update(marking, f_timed, self._tmp_marking_oracle)
        return f_timed, m2

    def _sc_step(
        self: _BackendControllerState, marking: FloatArray, k: int
    ) -> Tuple[FloatArray, FloatArray]:
        """Deterministic stochastic path with optional bit-flip fault injection."""
        a = self._dense_activations(marking)

        if self._firing_mode == "fractional":
            margins = np.maximum(self._margins, 1e-12)
            p_fire = np.clip((a - self._thresholds) / margins, 0.0, 1.0)
        else:
            if self._sc_binary_margin > 0.0:
                p_fire = np.clip(
                    0.5 + 0.5 * ((a - self._thresholds) / self._sc_binary_margin),
                    0.0,
                    1.0,
                )
            else:
                p_fire = (a >= self._thresholds).astype(np.float64)

        if self._sc_n_passes <= 1 or (
            self._firing_mode == "binary" and self._sc_binary_margin <= 0.0
        ):
            f = p_fire
            rng = None
        else:
            sample_seed = _seed64(self.seed_base, f"sc_step:{int(k)}")
            controller_mod = _controller_module()
            use_rust_sampler = (
                self._runtime_backend == "rust"
                and controller_mod._HAS_RUST_SCPN_RUNTIME
                and controller_mod._rust_sample_firing is not None
            )
            if use_rust_sampler:
                try:
                    sampler = controller_mod._rust_sample_firing
                    # RE-DEADGUARD: `use_rust_sampler` above already required
                    # `_rust_sample_firing is not None`, so this re-check only
                    # guards a TOCTOU that cannot occur single-threaded — the
                    # branch is defensively unreachable in practice.
                    if sampler is None:  # pragma: no cover
                        raise RuntimeError("rust sampler unavailable")
                    sampled = sampler(
                        p_fire,
                        int(self._sc_n_passes),
                        int(sample_seed),
                        bool(self._sc_antithetic),
                    )
                    f = np.asarray(sampled, dtype=np.float64)
                    if self._sc_bitflip_rate > 0.0:
                        rng = np.random.default_rng(_seed64(self.seed_base, f"sc_flip:{int(k)}"))
                    else:
                        rng = None
                except Exception as exc:  # pragma: no cover - depends on Rust runtime failures
                    record_fallback_event(
                        "scpn_controller",
                        "rust_sample_firing_failed",
                        context={"error": exc.__class__.__name__},
                    )
                    use_rust_sampler = False

            if not use_rust_sampler:
                rng = np.random.default_rng(sample_seed)
                counts = self._tmp_sc_counts
                if self._sc_antithetic and self._sc_n_passes >= 2:
                    n_pairs = (self._sc_n_passes + 1) // 2
                    counts.fill(0)
                    if self._nT <= self._sc_antithetic_chunk_size:
                        base = rng.random((n_pairs, self._nT))
                        low_hits = np.sum(base < p_fire[None, :], axis=0, dtype=np.int64)
                        if self._sc_n_passes % 2 == 0:
                            high_hits = np.sum(
                                base > (1.0 - p_fire)[None, :], axis=0, dtype=np.int64
                            )
                        else:
                            high_hits = np.sum(
                                base[:-1, :] > (1.0 - p_fire)[None, :],
                                axis=0,
                                dtype=np.int64,
                            )
                        counts[:] = np.asarray(low_hits + high_hits, dtype=np.int64)
                    else:
                        for start in range(0, self._nT, self._sc_antithetic_chunk_size):
                            end = min(start + self._sc_antithetic_chunk_size, self._nT)
                            p_chunk = p_fire[start:end]
                            base = rng.random((n_pairs, end - start))
                            low_hits = np.sum(
                                base < p_chunk[None, :],
                                axis=0,
                                dtype=np.int64,
                            )
                            if self._sc_n_passes % 2 == 0:
                                high_hits = np.sum(
                                    base > (1.0 - p_chunk)[None, :],
                                    axis=0,
                                    dtype=np.int64,
                                )
                            else:
                                high_hits = np.sum(
                                    base[:-1, :] > (1.0 - p_chunk)[None, :],
                                    axis=0,
                                    dtype=np.int64,
                                )
                            counts[start:end] = np.asarray(low_hits + high_hits, dtype=np.int64)
                else:
                    np.copyto(
                        counts,
                        np.asarray(
                            rng.binomial(self._sc_n_passes, p_fire, size=self._nT),
                            dtype=np.int64,
                        ),
                    )
                f = counts.astype(np.float64) / float(self._sc_n_passes)

        if self._sc_bitflip_rate > 0.0:
            if rng is None:
                rng = np.random.default_rng(_seed64(self.seed_base, f"sc_flip:{int(k)}"))
            f = self._apply_bit_flip_faults(f, rng)

        f_timed, self._sc_cursor = self._apply_transition_timing(
            f, self._sc_pending, self._sc_cursor
        )
        m2 = self._marking_update(marking, f_timed, self._tmp_marking_sc)
        if self._sc_bitflip_rate > 0.0:
            # RE-DEADGUARD: the firing-stage bit-flip block above shares this
            # exact `_sc_bitflip_rate > 0.0` condition and always leaves `rng`
            # initialised, so the marking-stage re-initialisation below is
            # defensively unreachable.
            if rng is None:  # pragma: no cover
                rng = np.random.default_rng(_seed64(self.seed_base, f"sc_flip:{int(k)}"))
            m2 = self._apply_bit_flip_faults(m2, rng)

        return f_timed, m2

    def _apply_transition_timing(
        self: _BackendControllerState,
        desired_firing: FloatArray,
        pending: FloatArray,
        cursor: int,
    ) -> Tuple[FloatArray, int]:
        desired = np.asarray(np.clip(desired_firing, 0.0, 1.0), dtype=np.float64)
        if self._max_delay_ticks <= 0:
            return desired, cursor

        fired_now = np.asarray(pending[cursor], dtype=np.float64).copy()
        pending[cursor, :] = 0.0

        if self._delay_immediate_idx.size:
            idx = self._delay_immediate_idx
            fired_now[idx] = np.clip(fired_now[idx] + desired[idx], 0.0, 1.0)

        if self._delay_delayed_idx.size:
            np.add(cursor, self._delay_delayed_offsets, out=self._tmp_delay_slots)
            self._tmp_delay_slots %= pending.shape[0]
            idx = self._delay_delayed_idx
            pending[self._tmp_delay_slots, idx] = np.clip(
                pending[self._tmp_delay_slots, idx] + desired[idx], 0.0, 1.0
            )

        next_cursor = (cursor + 1) % pending.shape[0]
        return fired_now, next_cursor

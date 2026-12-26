# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Tests for the numeric kernels behind one step of the neuro-symbolic controller.

A compiled four-channel net runs in the controller itself. Each channel carries
one feature from its input place through one transition to its output place, so
the firing and the next marking of a step follow by hand from the observation,
the thresholds and the margins. The tests hold both runtime backends to those
values: activations, marking update, the float path, the stochastic path with
each of its samplers, fault injection and delayed transitions.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

import scpn_fusion.scpn.controller as controller_mod
from scpn_fusion.scpn.artifact import Artifact
from scpn_fusion.scpn.compiler import FusionCompiler
from scpn_fusion.scpn.contracts import ControlScales, ControlTargets
from scpn_fusion.scpn.controller import NeuroSymbolicController
from scpn_fusion.scpn.structure import StochasticPetriNet

_CHANNELS = ("R_pos", "R_neg", "Z_pos", "Z_neg")
_THRESHOLD = 0.1
_MARGIN = 0.5
_OBSERVATION = {"R_axis_m": 6.05, "Z_axis_m": -0.2}
_ACTIVATION = np.array([0.3, 0.0, 0.4, 0.0])
"""Features of the observation: 0.15 m and 0.2 m below the targets, over 0.5 m."""
_PROBABILITY = np.array([0.4, 0.0, 0.6, 0.0])
"""Fractional firing: (activation - threshold) / margin, bounded to [0, 1]."""


def _artifact(firing_mode: str, delays: tuple[int, int, int, int]) -> Artifact:
    """Compile the four-channel net with one delay per transition."""
    net = StochasticPetriNet()
    for channel in _CHANNELS:
        net.add_place(f"x_{channel}", initial_tokens=0.0)
    for channel in _CHANNELS:
        net.add_place(f"a_{channel}", initial_tokens=0.0)
    for channel, delay in zip(_CHANNELS, delays):
        net.add_transition(f"T_{channel}", threshold=_THRESHOLD, delay_ticks=delay)
        net.add_arc(f"x_{channel}", f"T_{channel}", weight=1.0)
        net.add_arc(f"T_{channel}", f"a_{channel}", weight=1.0)
    net.compile()
    compiled = FusionCompiler(bitstream_length=1024, seed=42).compile(
        net, firing_mode=firing_mode, firing_margin=_MARGIN
    )
    artifact: Artifact = compiled.export_artifact(
        name="backend-kernels",
        dt_control_s=0.001,
        readout_config={
            "actions": [
                {"name": "dI_PF3_A", "pos_place": 4, "neg_place": 5},
                {"name": "dI_PF_topbot_A", "pos_place": 6, "neg_place": 7},
            ],
            "gains": [1000.0, 1000.0],
            "abs_max": [5000.0, 5000.0],
            "slew_per_s": [1e6, 1e6],
        },
        injection_config=[
            {
                "place_id": place,
                "source": f"x_{channel}",
                "scale": 1.0,
                "offset": 0.0,
                "clamp_0_1": True,
            }
            for place, channel in enumerate(_CHANNELS)
        ],
    )
    return artifact


def _controller(
    *,
    backend: str = "numpy",
    firing_mode: str = "fractional",
    delays: tuple[int, int, int, int] = (0, 0, 0, 0),
    passes: int = 1,
    antithetic: bool = False,
    chunk: int = 2048,
    bitflip_rate: float = 0.0,
    binary_margin: float = 0.0,
) -> NeuroSymbolicController:
    """Build the controller of the four-channel net on the requested backend."""
    return NeuroSymbolicController(
        artifact=_artifact(firing_mode, delays),
        seed_base=12345,
        targets=ControlTargets(R_target_m=6.2, Z_target_m=0.0),
        scales=ControlScales(R_scale_m=0.5, Z_scale_m=0.5),
        sc_n_passes=passes,
        sc_bitflip_rate=bitflip_rate,
        sc_binary_margin=binary_margin,
        runtime_backend=backend,
        sc_antithetic=antithetic,
        sc_antithetic_chunk_size=chunk,
    )


def _next_marking(firing: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the marking after one step from empty places, bounded to [0, 1]."""
    marking: NDArray[np.float64] = np.clip(np.concatenate((_ACTIVATION - firing, firing)), 0.0, 1.0)
    return marking


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_fractional_step_moves_the_fired_share_of_each_channel(backend: str) -> None:
    """Both backends fire by the margin and move that share to the output places."""
    controller = _controller(backend=backend)
    controller.step(_OBSERVATION, 0)
    np.testing.assert_allclose(controller.last_oracle_firing, _PROBABILITY, atol=1e-12)
    np.testing.assert_allclose(controller.last_sc_firing, _PROBABILITY, atol=1e-12)
    expected = _next_marking(_PROBABILITY)
    np.testing.assert_allclose(controller.last_oracle_marking, expected, atol=1e-12)
    np.testing.assert_allclose(controller.marking, expected, atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_binary_step_without_margin_fires_whole_transitions(backend: str) -> None:
    """At or above its threshold a transition fires whole, below it not at all."""
    controller = _controller(backend=backend, firing_mode="binary", passes=8)
    controller.step(_OBSERVATION, 0)
    assert controller.last_oracle_firing == [1.0, 0.0, 1.0, 0.0]
    assert controller.last_sc_firing == [1.0, 0.0, 1.0, 0.0]
    np.testing.assert_allclose(controller.marking, [0, 0, 0, 0, 1, 0, 1, 0], atol=1e-12)


def test_binary_margin_grades_the_firing_around_the_threshold() -> None:
    """The margin turns the distance from the threshold into a probability."""
    controller = _controller(firing_mode="binary", binary_margin=0.5)
    controller.step(_OBSERVATION, 0)
    np.testing.assert_allclose(controller.last_sc_firing, [0.7, 0.4, 0.8, 0.4], atol=1e-12)


@pytest.mark.parametrize(
    ("backend", "antithetic", "chunk", "passes"),
    [
        ("numpy", False, 2048, 4000),
        ("numpy", True, 2048, 4000),
        ("numpy", True, 2048, 4001),
        ("numpy", True, 3, 4000),
        ("numpy", True, 3, 4001),
        ("rust", False, 2048, 4000),
        ("rust", True, 2048, 4001),
    ],
)
def test_each_sampler_counts_passes_at_the_firing_probability(
    backend: str, antithetic: bool, chunk: int, passes: int
) -> None:
    """Sampled firing is a count over the passes, near the probability, and repeatable."""
    firings = []
    for _ in range(2):
        controller = _controller(backend=backend, passes=passes, antithetic=antithetic, chunk=chunk)
        controller.step(_OBSERVATION, 3)
        firings.append(np.asarray(controller.last_sc_firing))
    firing = firings[0]
    np.testing.assert_array_equal(firing, firings[1])
    np.testing.assert_allclose(firing * passes, np.rint(firing * passes), atol=1e-8)
    # Five standard deviations of independent passes; a zero probability never fires.
    spread = 5.0 * np.sqrt(_PROBABILITY * (1.0 - _PROBABILITY) / passes)
    assert np.all(np.abs(firing - _PROBABILITY) <= spread)
    np.testing.assert_allclose(controller.last_oracle_firing, _PROBABILITY, atol=1e-12)


@pytest.mark.parametrize(("backend", "passes"), [("numpy", 1), ("numpy", 8), ("rust", 8)])
def test_bit_flips_change_the_stochastic_path_only(backend: str, passes: int) -> None:
    """Injected faults are repeatable, bounded, and leave the float path as it was."""
    sound = _controller(backend=backend, passes=passes)
    faulty = [_controller(backend=backend, passes=passes, bitflip_rate=1.0) for _ in range(2)]
    for controller in (sound, *faulty):
        controller.step(_OBSERVATION, 9)
    assert faulty[0].marking == faulty[1].marking
    assert faulty[0].marking != sound.marking
    marking = np.asarray(faulty[0].marking)
    assert np.all((marking >= 0.0) & (marking <= 1.0))
    assert faulty[0].last_oracle_marking == sound.last_oracle_marking


@pytest.mark.parametrize("delays", [(0, 0, 2, 1), (1, 1, 3, 1)])
def test_delayed_transitions_fire_after_their_ticks(delays: tuple[int, int, int, int]) -> None:
    """A delay of n ticks releases the firing of tick k at tick k + n."""
    controller = _controller(delays=delays)
    fired = []
    for tick in range(5):
        controller.step(_OBSERVATION, tick)
        fired.append(controller.last_sc_firing)
    released = np.arange(5)[:, None] >= np.asarray(delays)
    np.testing.assert_allclose(fired, np.where(released, _PROBABILITY, 0.0), atol=1e-12)


@pytest.mark.parametrize("kernel", ["_rust_dense_activations", "_rust_marking_update"])
def test_missing_compiled_kernel_moves_the_controller_to_numpy(
    kernel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runtime reported without one of its kernels gives the same step on NumPy."""
    monkeypatch.setattr(controller_mod, "_HAS_RUST_SCPN_RUNTIME", True)
    monkeypatch.setattr(controller_mod, kernel, None)
    controller = _controller(backend="rust")
    assert controller.runtime_backend_name == "rust"
    controller.step(_OBSERVATION, 0)
    assert controller.runtime_backend_name == "numpy"
    np.testing.assert_allclose(controller.last_sc_firing, _PROBABILITY, atol=1e-12)
    np.testing.assert_allclose(controller.marking, _next_marking(_PROBABILITY), atol=1e-12)

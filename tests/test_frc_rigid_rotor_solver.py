# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — FRC Rigid-Rotor Equilibrium Solver tests
"""Unit tests for the FRC rigid-rotor solver and its input guards.

The suite is JAX-independent: it drives the NumPy solver path, the rotating
centrifugal closure, and every guard branch directly. The differentiable
``frc_no_rotation_jax_observables`` body itself requires the optional JAX import,
which crashes under the coverage tracer (documented jax×coverage-tracer bug), so
it is exercised by the behavioural (no-``--cov``) suite in
``test_frc_rigid_rotor.py`` rather than here. Its NumPy input guards
(``_validate_normalized_grid``, ``_normalised_separatrix_grid``,
``_validate_positive_concrete``, ``_validate_nonzero_concrete``) are covered here
by direct calls so that only the JAX-import-dependent body remains coverage-blocked.
"""

from __future__ import annotations

import _heapq
from dataclasses import fields
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_fusion.core.frc_rigid_rotor_contracts import FRCEquilibriumState, RigidRotorFRCInputs
from scpn_fusion.core.frc_rigid_rotor_solver import (
    _fill_equilibrium_state,
    _normalised_separatrix_grid,
    _rotating_pressure_from_density_closure,
    _validate_grid,
    _validate_inputs,
    _validate_nonzero_concrete,
    _validate_normalized_grid,
    _validate_positive_concrete,
    ion_gyroradius_m,
    native_frc_solver,
    solve_frc_equilibrium,
)
from scpn_fusion.core.frc_rigid_rotor_validation import validate_equilibrium


def _inputs(*, theta_dot: float = 0.0) -> RigidRotorFRCInputs:
    return RigidRotorFRCInputs(
        n0=1.0e19,
        T_i_eV=200.0,
        T_e_eV=180.0,
        theta_dot=theta_dot,
        R_s=0.3,
        B_ext=0.5,
    )


def _grid() -> NDArray[np.float64]:
    return np.linspace(0.0, 0.45, 64, dtype=np.float64)


class TestIonGyroradius:
    def test_returns_positive_radius(self) -> None:
        assert ion_gyroradius_m(200.0, 0.5) > 0.0

    def test_rejects_nonpositive_temperature(self) -> None:
        with pytest.raises(ValueError, match="T_i_eV must be positive"):
            ion_gyroradius_m(0.0, 0.5)

    def test_rejects_zero_field(self) -> None:
        with pytest.raises(ValueError, match="B_T must be non-zero"):
            ion_gyroradius_m(200.0, 0.0)


class TestSolveNoRotation:
    def test_solves_and_reverses_field(self) -> None:
        state = solve_frc_equilibrium(_inputs(), _grid())
        assert state.converged
        assert state.theta_dot == 0.0
        assert state.field_reversal_passed
        assert state.model == "steinhauer_2011_no_rotation_analytical"

    def test_explicit_delta_bypasses_gyroradius(self) -> None:
        inputs = RigidRotorFRCInputs(
            n0=1.0e19,
            T_i_eV=200.0,
            T_e_eV=180.0,
            theta_dot=0.0,
            R_s=0.3,
            B_ext=0.5,
            delta=0.02,
        )
        state = solve_frc_equilibrium(inputs, _grid())
        assert state.delta == 0.02


class TestChoiceOfTheSolver:
    def test_the_state_says_that_it_is_a_closed_form(self) -> None:
        """The old flag stays true whatever the validation says; the new field explains it."""
        coarse = solve_frc_equilibrium(_inputs(), _grid())
        assert coarse.solution_kind == "closed_form"
        assert not validate_equilibrium(coarse).passed
        assert (coarse.converged, coarse.residual) == (True, 0.0)
        assert (
            solve_frc_equilibrium(_inputs(theta_dot=2.0e5), _grid()).solution_kind == "closed_form"
        )

    def test_a_result_that_does_not_say_how_it_was_found_is_refused(self) -> None:
        """An extension from before the field returns such a result."""
        values = vars(solve_frc_equilibrium(_inputs(), _grid())).copy()
        assert FRCEquilibriumState(**values).solution_kind == "closed_form"
        with pytest.raises(ValueError, match="solution_kind must be 'closed_form', not 'iterated'"):
            FRCEquilibriumState(**{**values, "solution_kind": "iterated"})
        del values["solution_kind"]
        with pytest.raises(TypeError, match="solution_kind"):
            FRCEquilibriumState(**values)

    def test_the_former_positional_arguments_are_refused_and_never_shifted(self) -> None:
        """Every length that the earlier constructor took ends in the same error."""
        state = solve_frc_equilibrium(_inputs(theta_dot=2.0e5), _grid())
        names = [one.name for one in fields(FRCEquilibriumState) if not one.kw_only]
        former = [getattr(state, name) for name in names]
        required = names.index("theta_dot")
        former_call = cast(Any, FRCEquilibriumState)  # the old call is wrong by its type as well
        for length in range(required, len(former) + 1):
            with pytest.raises(TypeError, match="solution_kind"):
                former_call(*former[:length])
            again = FRCEquilibriumState(*former[:length], solution_kind="closed_form")
            assert again.model == state.model
            assert again.theta_dot == (state.theta_dot if length > required else 0.0)

    def test_an_unknown_solver_is_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly 'numpy' or 'rust'"):
            solve_frc_equilibrium(_inputs(), _grid(), solver=cast(Any, "fortran"))

    def test_a_count_of_iterations_is_deprecated_and_changes_nothing(self) -> None:
        with pytest.warns(DeprecationWarning, match="max_iter has no effect") as caught:
            state = solve_frc_equilibrium(_inputs(), _grid(), max_iter=1)
        assert [Path(one.filename).name for one in caught] == [Path(__file__).name]
        np.testing.assert_array_equal(state.B_z, solve_frc_equilibrium(_inputs(), _grid()).B_z)

    @pytest.mark.parametrize(
        ("installed", "message"),
        [
            (False, "RuntimeError: solver='rust' requires the compiled scpn_fusion_rs extension"),
            (True, "RuntimeError: the installed scpn_fusion_rs extension lacks"),
        ],
    )
    def test_the_native_solver_is_never_replaced_silently(
        self, tmp_path: Path, installed: bool, message: str
    ) -> None:
        """An interpreter without the extension, or with an empty one, gives an error."""
        block = "" if installed else "sys.modules['scpn_fusion_rs'] = None\n"
        (tmp_path / "scpn_fusion_rs.py").write_text("", encoding="utf-8")
        program = (
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n{block}"
            "import numpy as np\n"
            "from scpn_fusion.core.frc_rigid_rotor import RigidRotorFRCInputs, solve_frc_equilibrium\n"
            "inputs = RigidRotorFRCInputs(1.0e19, 200.0, 180.0, 0.0, 0.3, 0.5)\n"
            "solve_frc_equilibrium(inputs, np.linspace(0.0, 0.45, 64), solver='rust')\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, timeout=600
        )
        assert done.returncode == 1
        assert message in done.stderr

    def test_a_compiled_module_without_the_solver_is_named(self) -> None:
        """Any other compiled module of Python stands without the function."""
        with pytest.raises(RuntimeError, match="the installed _heapq extension lacks"):
            native_frc_solver(_heapq)


class TestSolveRotating:
    def test_rotating_branch_uses_centrifugal_closure(self) -> None:
        state = solve_frc_equilibrium(_inputs(theta_dot=2.0e5), _grid())
        assert state.theta_dot == 2.0e5
        assert state.model == "rostoker_qerushi_2002_rotating_rigid_rotor"
        # Non-negative pressure profile under the centrifugal density modulation.
        assert np.all(state.p >= 0.0)


class TestRotatingPressureClosure:
    def test_reduces_to_static_at_zero_rotation_scale(self) -> None:
        rho = _grid()
        static = np.ones_like(rho)
        rotated = _rotating_pressure_from_density_closure(rho, static, 1.0e3, 380.0)
        # Small drive keeps the factor close to unity and non-negative.
        assert np.all(rotated >= static - 1e-9)

    def test_rejects_supersonic_overflow(self) -> None:
        rho = np.linspace(0.0, 5.0, 8, dtype=np.float64)
        static = np.ones_like(rho)
        with pytest.raises(ValueError, match="rotating-closure validity cap"):
            _rotating_pressure_from_density_closure(rho, static, 5.0e7, 1.0)


class TestFillEquilibriumStateGuard:
    def test_rejects_degenerate_flux_span(self) -> None:
        rho = np.array([0.0, 0.1, 0.2, 0.4], dtype=np.float64)
        flat_psi = np.zeros_like(rho)
        b_z = np.array([0.4, 0.1, -0.1, -0.4], dtype=np.float64)
        j_theta = np.ones_like(rho)
        p = np.array([1.0, 2.0, 1.0, 0.5], dtype=np.float64)
        with pytest.raises(ValueError, match="psi separatrix span must be non-zero"):
            _fill_equilibrium_state(
                _inputs(),
                rho,
                flat_psi,
                b_z,
                j_theta,
                p,
                1e-10,
                0.0,
                0.02,
                np.zeros_like(rho),
            )


class TestValidateInputs:
    def test_accepts_valid_inputs(self) -> None:
        _validate_inputs(_inputs(), 1e-10)

    def test_rejects_nonpositive_density(self) -> None:
        with pytest.raises(ValueError, match="n0 must be positive"):
            _validate_inputs(RigidRotorFRCInputs(0.0, 200.0, 180.0, 0.0, 0.3, 0.5), 1e-10)

    def test_rejects_nonpositive_temperatures(self) -> None:
        with pytest.raises(ValueError, match="temperatures must be positive"):
            _validate_inputs(RigidRotorFRCInputs(1.0e19, 0.0, 180.0, 0.0, 0.3, 0.5), 1e-10)

    def test_rejects_nonpositive_radius(self) -> None:
        with pytest.raises(ValueError, match="R_s must be positive"):
            _validate_inputs(RigidRotorFRCInputs(1.0e19, 200.0, 180.0, 0.0, 0.0, 0.5), 1e-10)

    def test_rejects_zero_field(self) -> None:
        with pytest.raises(ValueError, match="B_ext must be non-zero"):
            _validate_inputs(RigidRotorFRCInputs(1.0e19, 200.0, 180.0, 0.0, 0.3, 0.0), 1e-10)

    def test_rejects_nonpositive_delta(self) -> None:
        with pytest.raises(ValueError, match="delta must be positive"):
            _validate_inputs(
                RigidRotorFRCInputs(1.0e19, 200.0, 180.0, 0.0, 0.3, 0.5, delta=-0.01), 1e-10
            )


class TestValidateGrid:
    def test_accepts_valid_grid(self) -> None:
        rho = _validate_grid(_grid(), 0.3)
        assert rho.ndim == 1

    def test_rejects_non_1d(self) -> None:
        with pytest.raises(ValueError, match="one-dimensional"):
            _validate_grid(np.zeros((2, 2), dtype=np.float64), 0.3)

    def test_rejects_too_few_points(self) -> None:
        with pytest.raises(ValueError, match="at least four points"):
            _validate_grid(np.array([0.0, 0.1, 0.4], dtype=np.float64), 0.3)

    def test_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError, match="finite values"):
            _validate_grid(np.array([0.0, 0.1, np.inf, 0.4], dtype=np.float64), 0.3)

    def test_rejects_nonzero_origin(self) -> None:
        with pytest.raises(ValueError, match="start at the magnetic axis"):
            _validate_grid(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64), 0.3)

    def test_rejects_non_increasing(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            _validate_grid(np.array([0.0, 0.2, 0.2, 0.4], dtype=np.float64), 0.3)

    def test_rejects_grid_inside_separatrix(self) -> None:
        with pytest.raises(ValueError, match="outside the separatrix radius"):
            _validate_grid(np.array([0.0, 0.1, 0.2, 0.25], dtype=np.float64), 0.3)


class TestValidateNormalizedGrid:
    def test_accepts_valid_grid(self) -> None:
        x = _validate_normalized_grid(np.array([0.0, 0.4, 0.8, 1.2], dtype=np.float64))
        assert x[0] == 0.0

    def test_rejects_non_1d(self) -> None:
        with pytest.raises(ValueError, match="one-dimensional"):
            _validate_normalized_grid(np.zeros((2, 2), dtype=np.float64))

    def test_rejects_too_few_points(self) -> None:
        with pytest.raises(ValueError, match="at least four points"):
            _validate_normalized_grid(np.array([0.0, 0.5, 1.2], dtype=np.float64))

    def test_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError, match="finite values"):
            _validate_normalized_grid(np.array([0.0, 0.4, np.nan, 1.2], dtype=np.float64))

    def test_rejects_nonzero_origin(self) -> None:
        with pytest.raises(ValueError, match="must start at 0"):
            _validate_normalized_grid(np.array([0.1, 0.4, 0.8, 1.2], dtype=np.float64))

    def test_rejects_non_increasing(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            _validate_normalized_grid(np.array([0.0, 0.4, 0.4, 1.2], dtype=np.float64))

    def test_rejects_grid_inside_separatrix(self) -> None:
        with pytest.raises(ValueError, match="outside the separatrix x=1"):
            _validate_normalized_grid(np.array([0.0, 0.3, 0.6, 0.9], dtype=np.float64))


class TestNormalisedSeparatrixGrid:
    def test_appends_separatrix_endpoint(self) -> None:
        x = _normalised_separatrix_grid(np.array([0.0, 0.4, 0.8, 1.2], dtype=np.float64))
        assert float(x[-1]) == 1.0

    def test_keeps_exact_separatrix_endpoint(self) -> None:
        x = _normalised_separatrix_grid(np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64))
        assert float(x[-1]) == 1.0
        assert x.size == 3

    def test_rejects_grid_without_interior_points(self) -> None:
        with pytest.raises(ValueError, match="points below x=1"):
            _normalised_separatrix_grid(np.array([1.5, 2.0, 2.5], dtype=np.float64))


class TestConcreteGuards:
    def test_positive_concrete_ignores_non_numeric(self) -> None:
        # Non-numeric (e.g. a traced value) is passed through unchecked.
        _validate_positive_concrete("traced", "x")

    def test_positive_concrete_accepts_positive(self) -> None:
        _validate_positive_concrete(1.5, "x")

    def test_positive_concrete_rejects_nonpositive(self) -> None:
        with pytest.raises(ValueError, match="x must be positive"):
            _validate_positive_concrete(-1.0, "x")

    def test_positive_concrete_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError, match="x must be positive"):
            _validate_positive_concrete(np.inf, "x")

    def test_nonzero_concrete_ignores_non_numeric(self) -> None:
        _validate_nonzero_concrete("traced", "b")

    def test_nonzero_concrete_accepts_nonzero(self) -> None:
        _validate_nonzero_concrete(0.5, "b")

    def test_nonzero_concrete_rejects_zero(self) -> None:
        with pytest.raises(ValueError, match="b must be non-zero"):
            _validate_nonzero_concrete(0.0, "b")

    def test_nonzero_concrete_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError, match="b must be non-zero"):
            _validate_nonzero_concrete(np.nan, "b")

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — quantised FRC Jacobian tests
"""Tests of the fixed-point Jacobian against the solver it is taken from."""

from __future__ import annotations

import numpy as np
import pytest

from scpn_fusion.core.frc_rigid_rotor import RigidRotorFRCInputs, solve_frc_equilibrium
from tools.train_frc_quantized_surrogate import compute_quantized_jacobian

NOMINAL = np.array([3.0, 10.0, 5.0, 0.0, 0.2, 5.0, 0.02])


@pytest.mark.parametrize("bits", [8, 16])
def test_the_fixed_point_values_return_the_jacobian_within_half_a_step(bits: int) -> None:
    """Both arrays fill the range of their type and come back within half a step."""
    field, jacobian, field_q, jacobian_q, field_scale, jacobian_scale = compute_quantized_jacobian(
        NOMINAL, 64, bits=bits
    )
    limit = 2 ** (bits - 1) - 1
    for exact, whole, scale in (
        (field, field_q, field_scale),
        (jacobian, jacobian_q, jacobian_scale),
    ):
        assert whole.dtype == np.dtype(f"int{bits}")
        assert np.max(np.abs(whole.astype(np.int64))) == limit
        assert np.max(np.abs(whole / scale - exact)) <= 0.5 / scale * (1.0 + 1e-9)


def test_the_jacobian_is_the_change_of_the_solved_field() -> None:
    """The field is proportional to the external one, and rotation is left out."""
    field, jacobian, *_ = compute_quantized_jacobian(NOMINAL, 64)
    solved = solve_frc_equilibrium(
        RigidRotorFRCInputs(3.0e20, 1.0e4, 5.0e3, 0.0, 0.2, 5.0, 0.02),
        np.linspace(0.0, 0.5, 64),
        tolerance=1e-10,
    )
    np.testing.assert_array_equal(field, solved.B_z)
    np.testing.assert_allclose(jacobian[:, 5] * NOMINAL[5], field, rtol=1e-9, atol=1e-9)
    assert not jacobian[:, 3].any()

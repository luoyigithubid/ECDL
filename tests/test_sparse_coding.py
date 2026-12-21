from types import SimpleNamespace

import numpy as np
import pytest

from ecdl.sparse_coding import CorrelationCBPDNBase, EquivariantConvSparseCoding


def representation(size, irreducible):
    return SimpleNamespace(size=size, irreducible=irreducible)


def bare_solver(representations, weights):
    """Construct only the state needed by regulariser helper methods."""

    solver = EquivariantConvSparseCoding.__new__(EquivariantConvSparseCoding)
    solver.code_type = SimpleNamespace(representations=representations)
    solver.cri = SimpleNamespace(
        shpX=(1, 1, 1, 1, sum(r.size for r in representations))
    )
    solver.wl1 = np.asarray(weights, dtype=np.float64).reshape(1, 1, 1, 1, -1)
    return solver


def test_vector_soft_threshold_is_zero_safe():
    values = np.array([[[[[0.0, 0.0], [3.0, 4.0]]]]])
    threshold = np.array([[[[[2.0]]]]])
    result = EquivariantConvSparseCoding._vector_soft_threshold(values, threshold)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[..., 0, :], 0.0)
    np.testing.assert_allclose(result[0, 0, 0, 1, :], [1.8, 2.4])


def test_regulariser_uses_l21_on_irreducible_vector_fields():
    solver = bare_solver(
        [representation(2, True), representation(1, True)],
        [2.0, 2.0, 3.0],
    )
    coefficients = np.array([[[[[3.0, 4.0, -2.0]]]]])
    # 2 * ||(3, 4)||_2 + 3 * |-2| = 16.
    assert solver.regulariser_value(coefficients) == pytest.approx(16.0)


def test_vector_field_rejects_component_dependent_weights():
    solver = bare_solver([representation(2, True)], [1.0, 2.0])
    with pytest.raises(ValueError, match="identical"):
        solver._validate_regularisation_weights()


def test_correlation_phase_round_trip_uses_negative_half_support():
    solver = CorrelationCBPDNBase.__new__(CorrelationCBPDNBase)
    solver.Y = np.zeros((12, 12, 1, 1, 1), dtype=np.float32)
    solver.Y[2, 5, 0, 0, 0] = 1.0
    solver.X = np.zeros_like(solver.Y)
    solver.opt = {"ReturnX": False}
    solver.phase_shift = -3
    solver.cri = SimpleNamespace(axisN=(0, 1))
    centered = solver.get_centered_coef()
    assert centered[11, 2, 0, 0, 0] == 1.0
    np.testing.assert_array_equal(solver.restore_internal_phase(centered), solver.Y)

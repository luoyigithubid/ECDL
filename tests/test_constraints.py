import numpy as np
import pytest

from ecdl.constraints import (
    AtomConstraint,
    complete_atom_norms,
    initialise_atoms_on_boundary,
    project_complete_atoms,
)


def constraint(indices, gram):
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(gram, dtype=np.float64))
    return AtomConstraint(
        field_index=0,
        field_name="test",
        fibre_dimension=1,
        block_keys=((0, 0),),
        indices=np.asarray(indices, dtype=np.int64),
        gram=np.asarray(gram, dtype=np.float64),
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
    )


def test_feasible_point_is_unchanged():
    item = constraint([0, 1], np.eye(2))
    weights = np.array([0.3, -0.4], dtype=np.float32)
    projected = project_complete_atoms(weights, [item])
    np.testing.assert_array_equal(projected, weights)


def test_identity_gram_matches_unit_ball_projection():
    item = constraint([0, 1], np.eye(2))
    weights = np.array([3.0, 4.0])
    projected = project_complete_atoms(weights, [item])
    np.testing.assert_allclose(projected, np.array([0.6, 0.8]), atol=1e-10)
    np.testing.assert_allclose(complete_atom_norms(projected, [item]), [1.0])


def test_projection_handles_noncontiguous_atom_groups():
    first = constraint([0, 2], np.diag([1.0, 4.0]))
    second = AtomConstraint(
        field_index=1,
        field_name="second",
        fibre_dimension=1,
        block_keys=((0, 1),),
        indices=np.array([1, 3]),
        gram=np.eye(2),
        eigenvalues=np.ones(2),
        eigenvectors=np.eye(2),
    )
    weights = np.array([2.0, 3.0, 1.0, 4.0])
    projected = project_complete_atoms(weights, [first, second])
    assert np.all(complete_atom_norms(projected, [first, second]) <= 1.0 + 1e-9)
    np.testing.assert_allclose(
        project_complete_atoms(projected, [first, second]), projected, atol=1e-10
    )


def test_boundary_initialisation_preserves_zero_atoms():
    item = constraint([0, 1], np.eye(2))
    zero = np.zeros(2, dtype=np.float32)
    np.testing.assert_array_equal(initialise_atoms_on_boundary(zero, [item]), zero)
    nonzero = initialise_atoms_on_boundary(np.array([3.0, 4.0]), [item])
    np.testing.assert_allclose(complete_atom_norms(nonzero, [item]), [1.0])


def test_constraints_must_partition_the_weight_vector():
    item = constraint([0], np.eye(1))
    with pytest.raises(ValueError, match="partition"):
        project_complete_atoms(np.array([1.0, 2.0]), [item])


def test_nonorthogonal_gram_projection_matches_independent_optimizer():
    from scipy.optimize import minimize

    gram = np.array([[2.0, 0.7], [0.7, 1.0]])
    item = constraint([0, 1], gram)
    v = np.array([2.0, -1.0])
    actual = project_complete_atoms(v, [item])
    result = minimize(
        lambda x: 0.5 * np.sum((x - v) ** 2),
        np.zeros(2),
        jac=lambda x: x - v,
        constraints={
            "type": "ineq",
            "fun": lambda x: 1 - x @ gram @ x,
            "jac": lambda x: -2 * gram @ x,
        },
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 100},
    )
    assert result.success
    np.testing.assert_allclose(actual, result.x, atol=2e-7)

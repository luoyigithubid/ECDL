"""Complete-atom norm constraints for equivariant convolution kernels.

The learnable parameters of an :class:`e2cnn.nn.R2Conv` layer are expansion
coefficients, not sampled pixels.  Since the sampled equivariant basis is not
generally orthonormal, a Euclidean norm on the expansion coefficients is not
the physical Frobenius norm of the resulting filter.  This module constructs
the sampled-basis Gram matrices and implements the exact Euclidean projection
of the coefficients onto the corresponding ellipsoidal norm balls.

The constraint is applied to a *complete atom* indexed by an input/code field
``j``.  It groups every kernel block mapping that field to all output fields::

    D_j = col(D_1j, ..., D_Ij)

and imposes

    ||D_j||_atom^2 = (1 / c_j) * sum_i ||D_ij||_F^2 <= 1,

where ``c_j`` is the fibre dimension of the input representation.  Kernel
basis construction remains blockwise in ``(i, j)``, while the scale ambiguity
between a dictionary atom and its coefficient field is resolved per ``j``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class AtomConstraint:
    """Precomputed ellipsoidal constraint for one complete atom.

    Parameters
    ----------
    field_index:
        Index ``j`` of the input/code field.
    field_name:
        Human-readable E2CNN representation name.
    fibre_dimension:
        Representation dimension ``c_j`` used in the normalisation.
    block_keys:
        ``(output_field, input_field)`` blocks included in this atom.
    indices:
        Expansion-coefficient indices belonging to the atom.  They need not
        be contiguous because E2CNN orders coefficients by representation
        block.
    gram:
        Positive-semidefinite matrix ``G_j`` such that the squared atom norm
        is ``w_j.T @ G_j @ w_j``.
    eigenvalues, eigenvectors:
        Cached eigendecomposition of ``gram`` used by every ADMM projection.
    """

    field_index: int
    field_name: str
    fibre_dimension: int
    block_keys: tuple[tuple[int, int], ...]
    indices: NDArray[np.int64]
    gram: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]


def coefficient_block_ranges(in_type, out_type, basis_expansion) -> dict:
    """Map each ``(output field, input field)`` block to weight indices.

    E2CNN shares one block-expansion object between repeated representation
    types.  Its private ``_weights_ranges`` table therefore gives the range of
    the complete repeated block, not the range of one field pair.  This helper
    consumes that range one single-block dimension at a time and returns the
    precise coefficient interval for every field pair.

    Notes
    -----
    E2CNN 0.2.3 does not expose this mapping through a public API.  Access to
    ``_weights_ranges`` and ``block_expansion_*`` is intentionally isolated in
    this function, so a future backend migration has one well-defined repair
    point.
    """

    remaining = dict(basis_expansion._weights_ranges)
    ranges: dict[tuple[int, int], tuple[int, int]] = {}

    for output_index, output_repr in enumerate(out_type.representations):
        for input_index, input_repr in enumerate(in_type.representations):
            type_key = (input_repr.name, output_repr.name)
            block = getattr(basis_expansion, f"block_expansion_{type_key}", None)
            if block is None:
                ranges[(output_index, input_index)] = (0, 0)
                continue
            dimension = int(block.dimension())
            lower, upper = (int(value) for value in remaining[type_key])
            if upper - lower < dimension:
                raise ValueError(
                    f"E2CNN weight range {type_key!r} is shorter than its "
                    f"single-block dimension ({upper - lower} < {dimension})."
                )
            ranges[(output_index, input_index)] = (lower, lower + dimension)
            remaining[type_key] = (lower + dimension, upper)

    return ranges


def _sampled_basis_array(sampled_basis) -> NDArray[np.generic]:
    """Convert an E2CNN sampled-basis tensor to a CPU NumPy array."""

    if hasattr(sampled_basis, "detach"):
        sampled_basis = sampled_basis.detach()
    if hasattr(sampled_basis, "cpu"):
        sampled_basis = sampled_basis.cpu()
    if hasattr(sampled_basis, "numpy"):
        sampled_basis = sampled_basis.numpy()
    result = np.asarray(sampled_basis)
    if result.ndim < 2:
        raise ValueError("A sampled basis must have basis and sample axes.")
    return result


def build_atom_constraints(
    equivariant_conv,
    block_ranges: Mapping[tuple[int, int], tuple[int, int]],
    *,
    psd_tolerance: float = 1e-10,
) -> tuple[AtomConstraint, ...]:
    """Build one complete-atom constraint for every input/code field.

    The rows of a sampled basis matrix ``B`` are vectorised kernel basis
    elements.  Hence ``||sum_r w_r B_r||_F^2 = w.T @ (B B.T) @ w``.  The
    matrices of all ``D_ij`` blocks belonging to one input field are assembled
    into a block-diagonal Gram matrix and divided by the field dimension.

    Parameters
    ----------
    equivariant_conv:
        Constructed :class:`e2cnn.nn.R2Conv` layer.
    block_ranges:
        Mapping returned by :func:`coefficient_block_ranges`.
    psd_tolerance:
        Relative tolerance used when validating numerical
        positive-semidefiniteness.
    """

    if not np.isfinite(psd_tolerance) or psd_tolerance < 0.0:
        raise ValueError("psd_tolerance must be finite and non-negative.")

    basis_expansion = equivariant_conv.basisexpansion
    input_reprs = tuple(equivariant_conv.in_type.representations)
    output_reprs = tuple(equivariant_conv.out_type.representations)
    constraints: list[AtomConstraint] = []
    covered_indices: list[NDArray[np.int64]] = []

    for input_index, input_repr in enumerate(input_reprs):
        fibre_dimension = int(input_repr.size)
        if fibre_dimension <= 0:
            raise ValueError("Every code-field representation must be nonempty.")

        index_blocks: list[NDArray[np.int64]] = []
        gram_blocks: list[NDArray[np.float64]] = []
        block_keys: list[tuple[int, int]] = []

        for output_index, output_repr in enumerate(output_reprs):
            key = (output_index, input_index)
            if key not in block_ranges:
                raise KeyError(f"Missing expansion-coefficient range for {key}.")
            lower, upper = (int(value) for value in block_ranges[key])
            if not 0 <= lower <= upper:
                raise ValueError(f"Invalid coefficient range {(lower, upper)}.")

            if lower == upper:
                continue
            type_key = (input_repr.name, output_repr.name)
            block = getattr(basis_expansion, f"block_expansion_{type_key}")
            sampled = _sampled_basis_array(block.sampled_basis)
            sampled = sampled.reshape(sampled.shape[0], -1)
            if sampled.shape[0] != upper - lower:
                raise ValueError(
                    f"Basis dimension and coefficient range disagree for "
                    f"block {key}: {sampled.shape[0]} != {upper - lower}."
                )

            basis64 = sampled.astype(np.float64, copy=False)
            gram_blocks.append((basis64 @ basis64.T) / fibre_dimension)
            index_blocks.append(np.arange(lower, upper, dtype=np.int64))
            block_keys.append(key)

        if not index_blocks:
            raise ValueError(
                f"Code field {input_index} ({input_repr.name}) has no sampled kernel basis; choose a larger kernel or another field."
            )
        indices = np.concatenate(index_blocks)
        gram_dimension = sum(block.shape[0] for block in gram_blocks)
        gram = np.zeros((gram_dimension, gram_dimension), dtype=np.float64)
        offset = 0
        for block in gram_blocks:
            stop = offset + block.shape[0]
            gram[offset:stop, offset:stop] = block
            offset = stop

        gram = 0.5 * (gram + gram.T)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        scale = max(1.0, float(np.max(np.abs(eigenvalues), initial=0.0)))
        if eigenvalues.size and eigenvalues[0] < -psd_tolerance * scale:
            raise ValueError(
                f"Atom {input_index} has a non-PSD sampled-basis Gram matrix "
                f"(minimum eigenvalue {eigenvalues[0]:.3e})."
            )
        eigenvalues = np.maximum(eigenvalues, 0.0)

        constraints.append(
            AtomConstraint(
                field_index=input_index,
                field_name=str(input_repr.name),
                fibre_dimension=fibre_dimension,
                block_keys=tuple(block_keys),
                indices=indices,
                gram=gram,
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors,
            )
        )
        covered_indices.append(indices)

    expansion_dimension = int(basis_expansion.dimension())
    covered = (
        np.concatenate(covered_indices)
        if covered_indices
        else np.empty(0, dtype=np.int64)
    )
    expected = np.arange(expansion_dimension, dtype=np.int64)
    if covered.size != expansion_dimension or not np.array_equal(
        np.sort(covered), expected
    ):
        raise ValueError(
            "The field-pair coefficient ranges do not form a non-overlapping "
            f"partition of all {expansion_dimension} expansion coefficients."
        )

    return tuple(constraints)


def _project_one_atom(
    vector: NDArray[np.float64],
    constraint: AtomConstraint,
    *,
    tolerance: float,
    max_iterations: int,
) -> NDArray[np.float64]:
    """Project a coefficient vector onto ``{x: x.T G x <= 1}``."""

    eigenvalues = constraint.eigenvalues
    eigenvectors = constraint.eigenvectors
    coordinates = eigenvectors.T @ vector
    norm_squared = float(np.dot(eigenvalues, coordinates * coordinates))
    if norm_squared <= 1.0 + tolerance:
        return vector.copy()
    if not np.any(eigenvalues > 0.0):
        raise RuntimeError("A zero Gram matrix cannot define an infeasible point.")

    def boundary_value(multiplier: float) -> float:
        denominator = 1.0 + multiplier * eigenvalues
        return float(np.dot(eigenvalues, (coordinates / denominator) ** 2)) - 1.0

    lower = 0.0
    upper = 1.0
    while boundary_value(upper) > 0.0:
        upper *= 2.0
        if not np.isfinite(upper):
            raise FloatingPointError("Could not bracket the projection root.")

    for _ in range(int(max_iterations)):
        midpoint = 0.5 * (lower + upper)
        if boundary_value(midpoint) > 0.0:
            lower = midpoint
        else:
            upper = midpoint

    # Use the feasible side of the final bracket to avoid a small positive
    # violation caused by finite bisection precision.
    return eigenvectors @ (coordinates / (1.0 + upper * eigenvalues))


def _validate_constraint_partition(
    flat_size: int, constraints: Sequence[AtomConstraint]
) -> None:
    """Check that atom constraints partition the supplied weight vector."""

    index_blocks = [np.asarray(item.indices, dtype=np.int64) for item in constraints]
    covered = (
        np.concatenate(index_blocks) if index_blocks else np.empty(0, dtype=np.int64)
    )
    expected = np.arange(flat_size, dtype=np.int64)
    if covered.size != flat_size or not np.array_equal(np.sort(covered), expected):
        raise ValueError(
            "Atom constraints must form a non-overlapping partition of all "
            f"{flat_size} supplied expansion coefficients."
        )


def project_complete_atoms(
    weights: ArrayLike,
    constraints: Sequence[AtomConstraint],
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 80,
) -> NDArray[np.generic]:
    """Project all complete atoms onto their normalised unit balls.

    Projection is Euclidean in expansion-coefficient space.  Feasible points
    are returned unchanged, as required for the proximal operator of the
    inequality constraint.  Input shape and floating dtype are preserved.
    """

    array = np.asarray(weights)
    if not np.all(np.isfinite(array)):
        raise ValueError("Dictionary weights contain NaN or infinity.")
    if (
        not np.isfinite(tolerance)
        or tolerance < 0.0
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("Projection tolerance and iteration count are invalid.")

    output_dtype = (
        array.dtype if np.issubdtype(array.dtype, np.floating) else np.float64
    )
    projected = array.reshape(-1).astype(np.float64, copy=True)
    _validate_constraint_partition(projected.size, constraints)
    for constraint in constraints:
        indices = constraint.indices
        projected[indices] = _project_one_atom(
            projected[indices],
            constraint,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
    return projected.reshape(array.shape).astype(output_dtype, copy=False)


def complete_atom_norms(
    weights: ArrayLike, constraints: Sequence[AtomConstraint]
) -> NDArray[np.float64]:
    """Return the normalised sampled Hilbert--Schmidt norm of each atom."""

    flat = np.asarray(weights).reshape(-1).astype(np.float64, copy=False)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Dictionary weights contain NaN or infinity.")
    _validate_constraint_partition(flat.size, constraints)
    norms: list[float] = []
    for constraint in constraints:
        atom_weights = flat[constraint.indices]
        coordinates = constraint.eigenvectors.T @ atom_weights
        norm_squared = float(np.dot(constraint.eigenvalues, coordinates * coordinates))
        norms.append(np.sqrt(max(norm_squared, 0.0)))
    return np.asarray(norms, dtype=np.float64)


def initialise_atoms_on_boundary(
    weights: ArrayLike,
    constraints: Sequence[AtomConstraint],
    *,
    zero_tolerance: float = 1e-12,
) -> NDArray[np.generic]:
    """Radially place each nonzero initial atom on its unit boundary.

    This is an initialisation helper, not the ADMM proximal operator.  During
    optimisation, :func:`project_complete_atoms` must be used so that feasible
    interior points remain unchanged.
    """

    array = np.asarray(weights)
    if not np.all(np.isfinite(array)):
        raise ValueError("Dictionary weights contain NaN or infinity.")
    if not np.isfinite(zero_tolerance) or zero_tolerance < 0.0:
        raise ValueError("zero_tolerance must be finite and non-negative.")
    output_dtype = (
        array.dtype if np.issubdtype(array.dtype, np.floating) else np.float64
    )
    result = array.reshape(-1).astype(np.float64, copy=True)
    _validate_constraint_partition(result.size, constraints)
    for constraint in constraints:
        indices = constraint.indices
        atom_weights = result[indices]
        coordinates = constraint.eigenvectors.T @ atom_weights
        norm = np.sqrt(
            max(
                float(np.dot(constraint.eigenvalues, coordinates * coordinates)),
                0.0,
            )
        )
        if norm > zero_tolerance:
            result[indices] = atom_weights / norm
    return result.reshape(array.shape).astype(output_dtype, copy=False)

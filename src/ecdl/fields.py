"""Ordered field types and spatial actions shared by all experiments.

Public arrays have shape (N, C, H, W). Cartesian vectors use (x, y), with
y pointing up; image row indices point down. Reflection axis is the x axis.
"""

import numpy as np
import torch
from e2cnn import gspaces
from e2cnn.nn import FieldType, GeometricTensor

from ._e2cnn import build_r2conv
from .full_basis import build_full_basis


def make_space(group, maximum_frequency=6):
    """Construct Dn (2n elements) or O2 with a fixed reflection axis."""
    name = str(group).upper()
    if name == "O2":
        return gspaces.FlipRot2dOnR2(
            N=-1, maximum_frequency=maximum_frequency, axis=0.0
        )
    if name.startswith("D") and name[1:].isdigit() and int(name[1:]) >= 2:
        return gspaces.FlipRot2dOnR2(N=int(name[1:]), axis=0.0)
    raise ValueError("Use D4, D8, another Dn (n >= 2), or O2.")


def make_field_type(space, fields):
    """Build fields in the exact order recorded in JSON.

    Each item contains representation=trivial/regular/irrep, count, and a
    complete irrep id such as [1, 1]. A physical vector is irrep [1, 1].
    """
    representations = []
    for field in fields:
        count = field.get("count", 1)
        if type(count) is not int or count < 1:
            raise ValueError("Field count must be a positive integer.")
        kind = field["representation"]
        if kind == "trivial":
            representation = space.trivial_repr
        elif kind == "regular":
            if space.fibergroup.order() < 0:
                raise ValueError(
                    "O2 has no finite-dimensional regular field; use explicit irreps."
                )
            representation = space.regular_repr
        elif kind == "irrep":
            ids = field["id"]
            representation = space.irrep(*(ids if isinstance(ids, list) else [ids]))
        else:
            raise ValueError(f"Unknown field representation: {kind}")
        representations.extend([representation] * count)
    if not representations:
        raise ValueError("At least one field is required.")
    return FieldType(space, representations)


def model_fields(config):
    """Return signal and ORIGINAL training code types for a saved ECDL model."""
    space = make_space(config["symmetry_group"], config.get("maximum_frequency", 6))
    return (
        make_field_type(space, config["signal_fields"]),
        make_field_type(space, config["code_fields"]),
    )


def radial_profile(kernel_size, basis=None):
    """Resolve and record the sampled radial/frequency construction rules."""
    basis = dict(basis or {})
    if kernel_size < 3 or kernel_size % 2 != 1:
        raise ValueError("Equivariant kernel size must be odd and >= 3.")
    if ("rings" in basis) != ("sigma" in basis):
        raise ValueError("Provide both rings and sigma, or neither.")
    if "rings" not in basis:
        basis["rings"] = list(range(kernel_size // 2 + 1))
        basis["sigma"] = [0.6] * len(basis["rings"])
        basis["sigma"][0], basis["sigma"][-1] = 0.005, 0.4
    basis.setdefault("frequencies_cutoff", None)
    return basis


def make_basis(config):
    """Build a bias-free code-to-signal kernel with recorded sampling rules."""
    signal_type, code_type = model_fields(config)
    size = config["dictionary_size"][0]
    if config.get("basis_mode", "compact") == "full":
        return build_full_basis(code_type, signal_type, size)
    basis = radial_profile(size, config.get("basis"))
    return build_r2conv(code_type, signal_type, size, bias=False, **basis)


def transform_fields(batch, field_type, element):
    """Apply rho(g) f(g^-1 x) to NCHW data, preserving channel order.

    E2CNN selects exact rot90/flip operations for grid-preserving rotations;
    off-grid rotations use its interpolation convention.
    """
    batch = np.asarray(batch)
    if batch.ndim != 4 or batch.shape[1] != field_type.size:
        raise ValueError(f"Expected (N,{field_type.size},H,W), got {batch.shape}.")
    tensor = torch.from_numpy(np.ascontiguousarray(batch))
    with torch.no_grad():
        result = GeometricTensor(tensor, field_type).transform(element)
    return result.tensor.cpu().numpy().astype(batch.dtype, copy=False)


def test_actions(training_space, test_group="D4"):
    """Return (test element, embedded training element), excluding identity.

    The embedding acts on the original representations. No restricted
    FieldType is passed to ECSC, so its regularizer remains unchanged.
    """
    target = make_space(test_group)
    n = target.fibergroup.rotation_order
    source = training_space.fibergroup
    if source.order() < 0:
        subgroup_id = (0.0, n)
    else:
        if source.rotation_order % n:
            raise ValueError(f"{test_group} is not a subgroup of the model group.")
        subgroup_id = (0, n)
    subgroup, inclusion, _ = training_space.restrict(subgroup_id)
    return [
        (g, inclusion(g))
        for g in subgroup.fibergroup.elements
        if g != subgroup.fibergroup.identity
    ]


def regularizer_units(code, code_type=None):
    """Yield magnitudes for sparsity counting and the unweighted penalty.

    Code shape is (N, Cz, ...). Each 2D irrep contributes one Euclidean norm;
    regular and 1D fields contribute one absolute value per scalar channel.
    """
    if code_type is None:
        yield np.abs(code)
        return
    offset = 0
    for representation in code_type.representations:
        stop = offset + representation.size
        block = code[:, offset:stop]
        if representation.irreducible and representation.size == 2:
            yield np.linalg.norm(block, axis=1, keepdims=True)
        else:
            yield np.abs(block)
        offset = stop
    if offset != code.shape[1]:
        raise ValueError("Code channels and field type disagree.")


def code_density(code, code_type=None, threshold=1e-6):
    """Return active regularizer units / all units for each sample."""
    if threshold < 0:
        raise ValueError("Density threshold must be nonnegative.")
    units = np.concatenate(
        [u.reshape(len(code), -1) for u in regularizer_units(code, code_type)], axis=1
    )
    return np.mean(units > threshold, axis=1)

"""Full sampled mother-atom bases for a regular code representation."""

from collections import Counter
from functools import lru_cache
from math import sqrt
from types import SimpleNamespace

import numpy as np
import torch
from e2cnn.nn import FieldType
from scipy.linalg import qr

from ._e2cnn import build_r2conv


@lru_cache(maxsize=8)
def _sampled_basis(code_type, signal_type, size):
    half = size // 2
    counts = Counter(i * i + j * j for i in range(-half, half + 1)
                     for j in range(-half, half + 1))
    cutoffs = {sqrt(radius): counts[radius] // 2 for radius in sorted(counts)}
    radial_widths = [0.005 if radius == 0 else 0.04 for radius in cutoffs]
    layer = build_r2conv(
        code_type, signal_type, size, rings=list(cutoffs), sigma=radial_widths,
        frequencies_cutoff=cutoffs.__getitem__, bias=False, initialize=False,
    )
    key = (code_type.representations[0].name, signal_type.representations[0].name)
    block = getattr(layer.basisexpansion, f"block_expansion_{key}")
    candidates = block.sampled_basis.detach().cpu().numpy().astype(np.float64)
    group = code_type.gspace.fibergroup
    identity = group.elements.index(group.identity)
    mother = candidates[:, :, identity, :].reshape(len(candidates), -1)
    target = signal_type.size * size**2
    _, _, pivots = qr(mother.T, mode="economic", pivoting=True)
    selected = candidates[pivots[:target]]
    if len(selected) != target or np.linalg.matrix_rank(mother[pivots[:target]]) != target:
        raise ValueError(f"Could not span all {target} sampled mother-atom directions.")

    # Orthonormalize in the complete-atom norm used by the dictionary update.
    rows, _ = np.linalg.qr(selected.reshape(target, -1).T, mode="reduced")
    basis = (sqrt(group.order()) * rows.T).reshape(selected.shape).astype(np.float32)
    identity_view = basis[:, :, identity, :].reshape(target, target).astype(np.float64)
    singular = np.linalg.svd(identity_view, compute_uv=False)
    rank = int(np.count_nonzero(singular > 1e-7 * singular[0]))
    if rank != target:
        raise ValueError(f"Float32 sampled mother-atom rank is {rank}, expected {target}.")
    audit = {
        "rank_scope": "sampled_identity_view",
        "group_order": group.order(),
        "candidate_count": len(candidates),
        "final_rank": rank,
        "mother_condition": float(singular[0] / singular[-1]),
        "rings": list(cutoffs),
        "sigma": radial_widths,
        "angular_cutoffs": list(cutoffs.values()),
        "selected_columns": pivots[:target].tolist(),
    }
    return torch.from_numpy(basis), audit


class RegularBasisExpansion:
    """Repeat one sampled equivariant block for each regular input field."""

    def __init__(self, code_type, signal_type, size):
        space = code_type.gspace
        regular = space.regular_repr
        if (len(signal_type.representations) != 1
                or any(representation != regular for representation in code_type.representations)):
            raise ValueError("A full basis requires regular code fields and one signal field.")
        single = FieldType(space, [regular])
        self.samples, self.audit = _sampled_basis(single, signal_type, size)
        self.groups = len(code_type.representations)
        key = (regular.name, signal_type.representations[0].name)
        setattr(self, f"block_expansion_{key}", SampledBlock(self.samples))
        self._weights_ranges = {key: (0, self.dimension())}

    def dimension(self):
        return self.groups * len(self.samples)

    def __call__(self, weights):
        rank, outputs, order, pixels = self.samples.shape
        combined = weights.reshape(self.groups, rank) @ self.samples.flatten(1).to(weights)
        return (combined.reshape(self.groups, outputs, order, pixels)
                .permute(1, 0, 2, 3).reshape(outputs, self.groups * order, pixels))


class SampledBlock:
    """Expose the same sampled-block interface as E2CNN."""

    def __init__(self, samples):
        self.sampled_basis = samples

    def dimension(self):
        return len(self.sampled_basis)


def build_full_basis(code_type, signal_type, size, initialize=True):
    """Return the sampled layer interface used by the ECDL solver."""
    expansion = RegularBasisExpansion(code_type, signal_type, size)
    weights = torch.empty(expansion.dimension(), dtype=torch.float32)
    if initialize:
        weights.normal_()
    return SimpleNamespace(
        in_type=code_type, out_type=signal_type, kernel_size=size,
        basisexpansion=expansion, weights=weights,
    )

"""Sampled complete-atom Gram norms and decoder phase conventions."""

import numpy as np
import torch
import pytest
from sporco.admm.cbpdn import ConvBPDN

from ecdl.fields import make_basis
from ecdl.constraints import (
    coefficient_block_ranges,
    build_atom_constraints,
    complete_atom_norms,
)
from ecdl.baselines import FrozenDictionary, to_sporco
from ecdl.sparse_coding import EquivariantConvSparseCoding
from ecdl.training import resolve_config


def test_sampled_atom_norm_equals_gram_for_mixed_fields():
    config = {
        "symmetry_group": "D4",
        "dictionary_size": [3, 3, 2],
        "signal_fields": [{"representation": "trivial", "count": 2}],
        "code_fields": [
            {"representation": "regular", "count": 1},
            {"representation": "irrep", "id": [1, 1], "count": 2},
        ],
    }
    layer = make_basis(config)
    ranges = coefficient_block_ranges(
        layer.in_type, layer.out_type, layer.basisexpansion
    )
    constraints = build_atom_constraints(layer, ranges)
    w = (
        np.random.default_rng(3)
        .normal(size=layer.basisexpansion.dimension())
        .astype(np.float32)
    )
    sampled = layer.basisexpansion(torch.from_numpy(w)).detach().numpy()
    expected = []
    offset = 0
    for representation in layer.in_type.representations:
        size = representation.size
        expected.append(
            np.linalg.norm(sampled[:, offset : offset + size].astype(np.float64))
            / np.sqrt(size)
        )
        offset += size
    np.testing.assert_allclose(complete_atom_norms(w, constraints), expected, rtol=2e-6)


@pytest.mark.parametrize("method", ["CDL", "ECDL"])
@pytest.mark.parametrize("channels", [1, 2])
def test_public_decoder_matches_solver_synthesis(method, channels):
    rng = np.random.default_rng(4)
    config = {
        "dataset": "X",
        "dictionary_size": [3, 3, channels],
        "code_channels": 3,
        "seed": 0,
        "lambda": 0.1,
        "signal_fields": [{"representation": "trivial", "count": channels}],
        "symmetry_group": "D4",
        "code_fields": [{"representation": "regular", "count": 1}],
    }
    if method == "ECDL":
        layer = make_basis(config)
        D = (
            layer.basisexpansion(layer.weights)
            .detach()
            .numpy()
            .reshape(channels, 8, 3, 3)
            .transpose(2, 3, 0, 1)
        )
    else:
        D = rng.normal(size=(3, 3, channels, 3)).astype(np.float32)
    config["code_channels"] = D.shape[-1]
    model = {"D": D, "info": {"method": method, "config": config}}
    coder = FrozenDictionary(model)
    s = rng.normal(size=(2, channels, 6, 6)).astype(np.float32)
    if method == "CDL":
        solver = ConvBPDN(D, to_sporco(s), 0.1, dimK=1, dimN=2)
        half = 1
    else:
        solver = EquivariantConvSparseCoding(
            D, to_sporco(s), coder.code_type, 0.1, dimK=1
        )
        half = -1
    internal = rng.normal(size=solver.cri.shpX).astype(np.float32)
    z = np.roll(
        internal[:, :, 0, :, :].transpose(2, 3, 0, 1), (half, half), axis=(-2, -1)
    )
    expected = (
        solver.reconstruct(internal)
        .reshape(solver.cri.shpS)[:, :, :, :, 0]
        .transpose(3, 2, 0, 1)
    )
    np.testing.assert_allclose(coder.decode(z), expected, atol=3e-6, rtol=2e-6)


def test_parameter_budget_counts_actual_coefficients():
    config = {
        "dataset": "X",
        "dictionary_size": [5, 5, 1],
        "lambda": 0.1,
        "seed": 0,
        "signal_fields": [{"representation": "trivial", "count": 1}],
        "symmetry_group": "D4",
        "parameter_budget": 90,
        "code_fields": [
            {"representation": "trivial"},
            {"representation": "irrep", "id": [1, 1]},
        ],
    }
    result = resolve_config("ECDL", config)
    assert result["learnable_parameters"] <= 90
    assert (
        result["learnable_parameters"] == make_basis(result).basisexpansion.dimension()
    )
    parameters = []
    for field in result["code_fields"]:
        single = dict(result, code_fields=[dict(field, count=1)])
        one = make_basis(single).basisexpansion.dimension()
        parameters.append(one * field["count"])
        assert parameters[-1] <= 45 and 45 - parameters[-1] < one


def test_empty_field_pairs_preserve_update_channel_offsets(tmp_path):
    from ecdl.training import train_dictionary
    from ecdl.evaluation import DictionaryEvaluator

    fields = [
        {"representation": "trivial", "count": 1},
        {"representation": "irrep", "id": [1, 0], "count": 1},
    ]
    config = {
        "dataset": "X",
        "dictionary_size": [3, 3, 2],
        "lambda": 0.1,
        "seed": 0,
        "signal_fields": fields,
        "symmetry_group": "D4",
        "code_fields": fields,
        "training": {"iterations": 2},
    }
    layer = make_basis(config)
    ranges = coefficient_block_ranges(
        layer.in_type, layer.out_type, layer.basisexpansion
    )
    assert ranges[(0, 1)] == (0, 0) and ranges[(1, 0)] == (0, 0)
    signals = np.random.default_rng(5).normal(size=(1, 2, 6, 6)).astype(np.float32)
    path = train_dictionary("ECDL", signals, config, tmp_path)
    evaluator = DictionaryEvaluator(path, options={"MaxMainIter": 10})
    assert max(row["dee"] for row in evaluator.equivariance(signals)) < 2e-6


def test_compatibility_context_restores_torch_after_exception(monkeypatch):
    import ecdl._e2cnn as compatibility

    tensor, zeros_like = torch.tensor, torch.zeros_like

    def fail(*args, **kwargs):
        raise RuntimeError("intentional construction failure")

    monkeypatch.setattr(compatibility, "R2Conv", fail)
    with pytest.raises(RuntimeError, match="intentional"):
        compatibility.build_r2conv()
    assert torch.tensor is tensor and torch.zeros_like is zeros_like

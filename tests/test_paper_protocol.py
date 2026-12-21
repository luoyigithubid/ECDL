"""Check full-basis and random-pose paths used in the paper experiment."""

import numpy as np
import pytest
import torch

from ecdl.baselines import FrozenDictionary, to_sporco
from ecdl.dictionary_learning import EquivariantConvDictionaryLearning
from ecdl.fields import make_basis, model_fields, test_actions as group_actions, transform_fields
from ecdl.frozen_fft import FourierFrozenDictionary
from experiments.generate_flow_fields import make_grid, make_sample, parse_args


@pytest.mark.parametrize("family", ["vortex", "mixed", "spiral", "source_sink"])
def test_svf_rotates_components_and_reflects_circulation(family):
    settings = parse_args(["--mode", "mixed"])
    grid = make_grid(settings.size)
    original, _ = make_sample(family, np.random.default_rng(13), settings, *grid)
    moved, _ = make_sample(family, np.random.default_rng(13), settings, *grid, pose=(90.0, True))
    spatial = np.rot90(original[:, ::-1, :], axes=(-2, -1))
    np.testing.assert_allclose(moved, spatial[[1, 0]], rtol=1e-11, atol=1e-11)
    off_grid, _ = make_sample(family, np.random.default_rng(13), settings, *grid, pose=(45.0, True))
    assert np.all(np.linalg.norm(off_grid[:, (0, -1), (0, -1)], axis=0) > 0)


@pytest.mark.parametrize("group, order", [("D4", 8), ("D8", 16)])
@pytest.mark.parametrize("size, channels", [(7, 1), (11, 2)])
def test_full_sampled_mother_basis_and_d4_compatibility(group, order, size, channels):
    signal = ({"representation": "trivial"} if channels == 1
              else {"representation": "irrep", "id": [1, 1]})
    config = {
        "dictionary_size": [size, size, channels], "code_channels": order,
        "signal_fields": [signal], "code_fields": [{"representation": "regular", "count": 1}],
        "symmetry_group": group, "basis_mode": "full", "lambda": 0.05,
    }
    expansion = make_basis(config).basisexpansion
    assert expansion.audit["final_rank"] == size**2 * channels
    flattened = expansion.samples.flatten(1).numpy().astype(np.float64)
    np.testing.assert_allclose(flattened @ flattened.T / order, np.eye(len(flattened)), atol=1e-6)
    rng = np.random.default_rng(37)
    dictionary = expansion(torch.from_numpy(rng.normal(size=len(flattened)).astype(np.float32)))
    model = {
        "D": dictionary.permute(2, 0, 1).numpy().reshape(size, size, channels, order),
        "info": {"method": "ECDL", "config": config},
    }
    coder = FrozenDictionary(model)
    signal_type, code_type = model_fields(config)
    code = rng.normal(size=(1, order, 16, 16)).astype(np.float32)
    decoded = coder.decode(code)
    for _, motion in group_actions(signal_type.gspace):
        left = coder.decode(transform_fields(code, code_type, motion))
        right = transform_fields(decoded, signal_type, motion)
        np.testing.assert_allclose(left, right, rtol=5e-5, atol=4e-5)


@pytest.mark.parametrize("method, channels", [("CDL", 1), ("ECDL", 2)])
def test_fourier_frozen_reconstruction_agrees_with_native_solver(method, channels):
    count = 3 if method == "CDL" else 8
    shape = (3, 3, channels, count)
    rng = np.random.default_rng(9)
    dictionary = rng.normal(size=shape).astype(np.float32)
    dictionary /= np.linalg.norm(dictionary.reshape(-1, count), axis=0)
    config = {
        "dictionary_size": list(shape[:3]), "lambda": 0.2, "symmetry_group": "D4",
        "code_fields": [{"representation": "regular", "count": 1}],
        "signal_fields": ([{"representation": "trivial"}] if channels == 1 else
                          [{"representation": "irrep", "id": [1, 1]}]),
    }
    model = {"D": dictionary, "info": {"method": method, "config": config}}
    options = {"MaxMainIter": 5000, "RelStopTol": 5e-7, "rho": 1.0,
               "AutoRho": {"Enabled": False}}
    original = FrozenDictionary(model, options=options)
    shared = FourierFrozenDictionary(model, None, options, device="cpu", rho=1.0, relative_gap=2e-5)
    source = rng.normal(size=(1, channels, 7, 8)).astype(np.float32)
    expected = original.decode(original.encode(source))
    actual = shared.decode(shared.encode(source))
    assert shared.last_stats["gap_target_met"]
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)


def test_block_qr_matches_direct_least_squares():
    config = {
        "symmetry_group": "D4", "signal_fields": [{"representation": "irrep", "id": [1, 1]}],
        "code_fields": [{"representation": "regular", "count": 2}],
    }
    signal_type, code_type = model_fields(config)
    options = EquivariantConvDictionaryLearning.Options({
        "EquivarianceSetting": {
            "kernel_size": 3, "signal_fieldtype": signal_type, "feature_fieldtype": code_type,
            "basis_mode": "full",
        },
        "wCMOD": {"Device": "cpu", "BatchSize": 1},
    })
    rng = np.random.default_rng(31)
    shape = (6, 7)
    signals = rng.normal(size=(9, 2, *shape)).astype(np.float32)
    learner = EquivariantConvDictionaryLearning(to_sporco(signals), lmbda=0.05, options=options)
    update = learner.dstep
    codes = rng.normal(size=update.cri.shpX).astype(np.float32)
    update.setcoef(codes)
    update.xstep()
    coefficients = codes[:, :, 0].transpose(2, 3, 0, 1)
    code_fft = np.fft.rfft2(coefficients)
    columns = []
    for weights in torch.eye(update.dimension):
        kernel = update.basis_expansion(weights).numpy().reshape(2, 16, 3, 3)
        synthesis = np.fft.rfft2(kernel, s=shape).conj()
        prediction = np.fft.irfft2(np.einsum("cmhw,nmhw->nchw", synthesis, code_fft), s=shape)
        columns.append(prediction.transpose(2, 3, 1, 0).reshape(-1))
    regularizer = np.sqrt(float(update.rho))
    matrix = np.vstack((np.column_stack(columns), regularizer * np.eye(update.dimension)))
    target = np.r_[to_sporco(signals).reshape(-1), regularizer * (update.Y - update.U).ravel()]
    expected = np.linalg.lstsq(matrix, target, rcond=None)[0]
    np.testing.assert_allclose(update.X.ravel(), expected, rtol=1e-5, atol=2e-6)

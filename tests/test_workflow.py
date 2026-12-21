"""Actual training, saved-model recovery, phase and group-action checks."""

import copy
import numpy as np
import pytest

from ecdl.baselines import FrozenDictionary, split_patches, assemble_patches
from ecdl.dictionary_io import (
    load_dictionary,
    save_dictionary,
    list_dictionaries,
    build_folder_name,
)
from ecdl.evaluation import DictionaryEvaluator
from ecdl.fields import (
    make_space,
    make_field_type,
    transform_fields,
    test_actions as group_actions,
    code_density,
)
from ecdl.reporting import save_evaluation, summarize_evaluations
from ecdl.training import train_dictionary


def config(vector=False, group="D4"):
    return {
        "dataset": "CHECK",
        "dictionary_size": [3, 3, 2 if vector else 1],
        "code_channels": 4,
        "signal_fields": (
            [{"representation": "irrep", "id": [1, 1], "count": 1}]
            if vector
            else [{"representation": "trivial", "count": 1}]
        ),
        "lambda": 0.05,
        "seed": 0,
        "training": {"iterations": 2},
        "symmetry_group": group,
        "code_fields": [
            {"representation": "trivial", "count": 1},
            {"representation": "irrep", "id": [1, 1], "count": 1},
        ],
    }


@pytest.mark.parametrize("method", ["DL", "CDL", "ECDL"])
@pytest.mark.parametrize("vector", [False, True])
def test_train_save_reload_and_evaluate(tmp_path, method, vector):
    cfg = config(vector)
    if method != "ECDL":
        cfg.pop("symmetry_group")
        cfg.pop("code_fields")
    s = (
        np.random.default_rng(0)
        .normal(size=(2, 2 if vector else 1, 6, 6))
        .astype(np.float32)
    )
    path = train_dictionary(method, s, cfg, tmp_path)
    model = load_dictionary(path)
    saved_D = model["D"].copy()
    coder = FrozenDictionary(model, options={"MaxMainIter": 15})
    x = split_patches(s, 3) if method == "DL" else s
    z = coder.encode(x)
    np.testing.assert_array_equal(load_dictionary(path)["D"], saved_D)
    assert np.isfinite(coder.decode(z)).all()
    evaluator = DictionaryEvaluator(model, options={"MaxMainIter": 15})
    rows = evaluator.reconstruction(s, vector=vector)
    assert len(rows) == 2 and ("epe" if vector else "psnr") in rows[0]
    ee = evaluator.equivariance(s[:1], objective_gap=True)
    assert len(ee) == (4 if method == "DL" else 1) * 7
    if method == "ECDL":
        assert max(r["dee"] for r in ee) < 2e-6
        assert max(model["info"]["config"]["atom_norms"]) < 1 + 2e-6
        assert len(model["weights"]) == model["info"]["config"]["learnable_parameters"]
    else:
        assert max(r["dee"] for r in ee) > 0.01


def test_patch_assembly_preserves_multichannel_pixels():
    s = np.arange(2 * 2 * 6 * 9, dtype=np.float32).reshape(2, 2, 6, 9)
    patches = split_patches(s, 3)
    np.testing.assert_array_equal(assemble_patches(patches, s.shape), s)
    np.testing.assert_array_equal(patches[1], s[0, :, 0:3, 3:6])
    padded = split_patches(s, 4)
    np.testing.assert_array_equal(assemble_patches(padded, s.shape), s)
    np.testing.assert_array_equal(padded[5, :, 2:, :], 0)


def test_vector_spatial_and_fibre_actions_are_both_applied():
    field_type = make_field_type(
        make_space("D4"), [{"representation": "irrep", "id": [1, 1]}]
    )
    s = np.zeros((1, 2, 5, 5), dtype=np.float32)
    s[0, 0, 2, 3] = 1
    moved = transform_fields(s, field_type, (0, 1))
    assert moved[0, 1, 1, 2] == pytest.approx(1.0)
    assert np.linalg.norm(moved[0, 0]) < 1e-6
    reflected = transform_fields(s, field_type, (1, 0))
    np.testing.assert_allclose(reflected, s, atol=1e-6)


def test_d8_subgroup_retains_original_two_dimensional_regularizer(tmp_path):
    cfg = config(group="D8")
    cfg["code_fields"] = [{"representation": "irrep", "id": [1, 2], "count": 1}]
    s = np.random.default_rng(2).normal(size=(1, 1, 6, 6)).astype(np.float32)
    path = train_dictionary("ECDL", s, cfg, tmp_path)
    evaluator = DictionaryEvaluator(path, options={"MaxMainIter": 10})
    original_type = evaluator.coder.code_type
    assert original_type.representations[0].irreducible
    restricted = original_type.restrict((0, 4))
    assert not restricted.representations[0].irreducible
    actions = group_actions(original_type.gspace)
    assert actions[0] == ((0, 1), (0, 2))
    errors = evaluator.equivariance(s)
    assert evaluator.coder.code_type is original_type
    assert max(r["dee"] for r in errors) < 2e-6
    z = np.array([[3.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(code_density(z, original_type, threshold=4.5), [1.0])
    with pytest.raises(ValueError, match="subgroup"):
        group_actions(make_space("D4"), "D8")


def test_regular_density_counts_components_and_irrep_counts_fields():
    ft = make_field_type(
        make_space("D4"),
        [{"representation": "regular"}, {"representation": "irrep", "id": [1, 1]}],
    )
    z = np.zeros((1, 10, 1, 1), dtype=np.float32)
    z[:, 0] = 1
    z[:, 8:10] = 1
    assert code_density(z, ft)[0] == pytest.approx(2 / 9)
    moved = transform_fields(z, ft, (0, 1))
    assert code_density(moved, ft)[0] == pytest.approx(2 / 9)


def test_repeated_saves_are_explicit_and_not_extra_seeds(tmp_path):
    cfg = config()
    s = np.ones((1, 1, 6, 6), dtype=np.float32)
    path = train_dictionary("ECDL", s, cfg, tmp_path / "models")
    model = load_dictionary(path)
    second = save_dictionary(
        tmp_path / "models",
        "ECDL",
        model["D"],
        model["info"]["config"],
        model["weights"],
    )
    assert second.name == path.name + "_02"
    assert (
        len(list_dictionaries(tmp_path / "models", method="ECDL", filters={"seed": 0}))
        == 2
    )
    np.testing.assert_array_equal(load_dictionary(second)["D"], model["D"])
    protocol = {"task": "reconstruction", "domain": "image", "lambda": 0.05}
    rows = [{"sample_id": "a", "psnr": 20.0}, {"sample_id": "b", "psnr": 24.0}]
    result1 = save_evaluation(tmp_path / "results", model, protocol, rows)
    result2 = save_evaluation(
        tmp_path / "results", load_dictionary(second), protocol, rows
    )
    with pytest.raises(ValueError, match="Repeated seed"):
        summarize_evaluations([result1, result2])
    other = copy.deepcopy(model)
    other["info"]["config"]["seed"] = 1
    result3 = save_evaluation(
        tmp_path / "results",
        other,
        protocol,
        [{"sample_id": "a", "psnr": 24.0}, {"sample_id": "b", "psnr": 28.0}],
    )
    summary = summarize_evaluations([result1, result3])[0]
    assert summary["psnr_mean"] == pytest.approx(24.0)
    assert summary["psnr_std"] == pytest.approx(np.sqrt(8.0))
    name = build_folder_name("ECDL", model["info"]["config"])
    assert "--" in name and "|" not in name and "+" not in name

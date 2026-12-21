"""Real IDX/FLO file parsing, fixed sampling and dataset split semantics."""

import gzip
import struct
import numpy as np
import pytest

from ecdl.datasets import prepare_mnist, prepare_sintel, load_split, read_flo


def idx(path, array):
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">HBB", 0, 8, array.ndim))
        f.write(struct.pack(">" + "I" * array.ndim, *array.shape))
        f.write(array.astype(np.uint8).tobytes())


def test_mnist_is_balanced_disjoint_and_fixed(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    labels = np.repeat(np.arange(10), 4).astype(np.uint8)
    images = np.zeros((40, 28, 28), dtype=np.uint8)
    images[:, 6:20, 10:18] = np.arange(40, dtype=np.uint8)[:, None, None] + 50
    for name, value in [
        ("train-images-idx3-ubyte", images),
        ("train-labels-idx1-ubyte", labels),
        ("t10k-images-idx3-ubyte", images),
        ("t10k-labels-idx1-ubyte", labels),
    ]:
        idx(raw / (name + ".gz"), value)
    for folder in ("one", "two"):
        prepare_mnist(
            raw,
            tmp_path / folder,
            train_per_class=2,
            val_per_class=1,
            test_per_class=1,
            seed=7,
            mosaics=1,
            grid=2,
        )
    train = load_split(tmp_path / "one/train.npz")
    val = load_split(tmp_path / "one/validation.npz")
    test = load_split(tmp_path / "one/test.npz")
    assert set(train["sample_ids"]).isdisjoint(val["sample_ids"])
    assert set(train["sample_ids"]).isdisjoint(test["sample_ids"])
    counts = np.bincount([labels[int(s.split(":")[1])] for s in train["sample_ids"]])
    np.testing.assert_array_equal(counts, np.full(10, 2))
    a = load_split(tmp_path / "one/test_mosaic.npz")
    b = load_split(tmp_path / "two/test_mosaic.npz")
    np.testing.assert_array_equal(a["signals"], b["signals"])
    assert a["signals"].shape == (1, 1, 84, 84)

    for folder in ("pose_one", "pose_two"):
        prepare_mnist(
            raw, tmp_path / folder, train_per_class=2, val_per_class=1,
            test_per_class=1, seed=7, random_pose=True,
        )
    original = {"train": train, "validation": val, "test": test}
    for split, upright in original.items():
        posed = load_split(tmp_path / "pose_one" / f"{split}.npz")
        repeat = load_split(tmp_path / "pose_two" / f"{split}.npz")
        assert posed["signals"].shape == (len(upright["sample_ids"]), 1, 42, 42)
        assert posed["signals"].dtype == np.float32
        np.testing.assert_array_equal(posed["sample_ids"], upright["sample_ids"])
        np.testing.assert_array_equal(posed["signals"], repeat["signals"])
        recipes = posed["info"]["pose_recipes"][split]
        assert [recipe["sample_id"] for recipe in recipes] == list(posed["sample_ids"])
        assert all(0 <= recipe["angle_degrees"] < 360 for recipe in recipes)
        assert any(recipe["reflection"] for recipe in recipes)
        assert not (tmp_path / "pose_one" / f"{split}_mosaic.npz").exists()


def test_sintel_vector_coordinates_scale_and_scene_splits(tmp_path):
    root = tmp_path / "training"
    for scene in ("a", "b", "c"):
        folder = root / "flow" / scene
        folder.mkdir(parents=True)
        field = np.empty((9, 9, 2), dtype="<f4")
        field[..., 0] = 3
        field[..., 1] = 4
        path = folder / "frame_0001.flo"
        with path.open("wb") as f:
            f.write(b"PIEH" + struct.pack("<ii", 9, 9) + field.tobytes())
    flow = read_flo(path)
    np.testing.assert_allclose(flow[:, 0, 0], [3, -4])
    prepare_sintel(
        root,
        tmp_path / "data",
        {"train": ["a"], "validation": ["b"], "test": ["c"]},
        crop_size=6,
        crops_per_frame=1,
        frames_per_sequence=1,
        scale=2.0,
    )
    data = load_split(tmp_path / "data/train.npz")
    np.testing.assert_allclose(data["signals"][0, :, 0, 0], [1.5, -2.0])
    assert data["info"]["vector"]
    with pytest.raises(ValueError, match="disjoint"):
        prepare_sintel(
            root, tmp_path / "bad", {"train": ["a"], "validation": ["a"], "test": ["c"]}
        )

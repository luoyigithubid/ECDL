"""Plain NCHW dataset files, MNIST preparation and Sintel flow loading.

Each prepared split is an NPZ with signals, sample_ids, optional reference
and masks. info.json records preparation and the physical signal fields.
Data selection uses a data seed independent of dictionary-training seeds.
"""

import gzip
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate
from PIL import Image

from .baselines import as_nchw
from .dictionary_io import read_json, write_json


def save_split(path, signals, sample_ids, reference=None, masks=None):
    """Write a numeric split; sample identifiers are Unicode, never objects."""
    arrays = {
        "signals": as_nchw(signals),
        "sample_ids": np.asarray(sample_ids, dtype=str),
    }
    if len(arrays["sample_ids"]) != len(signals):
        raise ValueError("There must be one id per sample.")
    if reference is not None:
        if np.shape(reference) != signals.shape:
            raise ValueError("Reference shape must match signals.")
        arrays["reference"] = as_nchw(reference)
    if masks is not None:
        if np.shape(masks) != (len(signals), *signals.shape[-2:]):
            raise ValueError("Masks must have shape (N,H,W).")
        arrays["masks"] = np.asarray(masks, dtype=bool)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Prepared split already exists: {path}")
    np.savez_compressed(path, **arrays)


def load_split(path):
    """Load a prepared split and its adjacent dataset info.json."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    as_nchw(data["signals"])
    data["info"] = read_json(path.parent / "info.json")
    if len(data["sample_ids"]) != len(data["signals"]):
        raise ValueError("Stored sample identifiers do not match signals.")
    return data


def _mnist_array(root, name, download):
    path = root / (name + ".gz")
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Place {path.name} in {root}, or use --download.")
        root.mkdir(parents=True, exist_ok=True)
        url = "https://storage.googleapis.com/cvdf-datasets/mnist/" + path.name
        with tempfile.TemporaryDirectory(dir=root) as staging:
            temporary = Path(staging) / path.name
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            temporary.replace(path)
    with gzip.open(path, "rb") as stream:
        _, dtype, ndim = struct.unpack(">HBB", stream.read(4))
        if dtype != 8:
            raise ValueError("Expected unsigned-byte MNIST IDX data.")
        shape = struct.unpack(">" + "I" * ndim, stream.read(4 * ndim))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def _render_digit(image, size, angle, reflected):
    height, width = image.shape
    if size < int(np.ceil(np.hypot(height, width))):
        raise ValueError("The canvas must contain a rotated digit without clipping.")
    canvas = np.zeros((size, size), dtype=np.float32)
    top, left = (size - height) // 2, (size - width) // 2
    canvas[top : top + height, left : left + width] = image
    if reflected:
        canvas = canvas[::-1]
    return rotate(
        canvas, angle, reshape=False, order=1, mode="constant", cval=0.0,
        prefilter=False,
    )


def make_mosaics(images, ids, count, grid, cell_size, rng):
    """Compose fixed random-angle/reflection mosaics and their recipes.

    A padded cell avoids clipping digit corners. These arbitrary rotations
    are reconstruction/generalization data, not an exact-equivariance test.
    """
    output = np.zeros((count, 1, grid * cell_size, grid * cell_size), dtype=np.float32)
    recipes = []
    for n in range(count):
        cells = []
        for row in range(grid):
            for column in range(grid):
                index = int(rng.integers(len(images)))
                angle, flip = float(rng.uniform(0.0, 360.0)), bool(rng.integers(2))
                canvas = _render_digit(images[index, 0], cell_size, angle, flip)
                output[
                    n,
                    0,
                    row * cell_size : (row + 1) * cell_size,
                    column * cell_size : (column + 1) * cell_size,
                ] = canvas
                cells.append(
                    {
                        "source_id": str(ids[index]),
                        "angle_degrees": angle,
                        "reflection": flip,
                        "row": row,
                        "column": column,
                    }
                )
        recipes.append(cells)
    return output, recipes


def _pose_mnist_split(signals, ids, labels, seed, size):
    output = np.empty((len(ids), 1, size, size), dtype=np.float32)
    recipes = []
    for index, source_id in enumerate(ids):
        part, number = source_id.split(":")
        rng = np.random.default_rng([seed, int(part == "test"), int(number), 1])
        angle = float(rng.uniform(0.0, 360.0))
        reflected = bool(rng.integers(2))
        output[index, 0] = _render_digit(signals[index, 0], size, angle, reflected)
        recipes.append(dict(sample_id=source_id, label=int(labels[index]),
                            angle_degrees=angle, reflection=reflected))
    return output, recipes


def prepare_mnist(
    raw_root,
    output,
    train_per_class=100,
    val_per_class=20,
    test_per_class=20,
    seed=100,
    mosaics=10,
    grid=3,
    cell_size=42,
    download=False,
    *,
    random_pose=False,
):
    """Make class-balanced splits with one fixed pose per digit when requested."""
    raw_root, output = Path(raw_root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty prepared-data directory.")
    if seed < 0 or min(train_per_class, val_per_class, test_per_class, mosaics, grid) < 1:
        raise ValueError("Split counts, mosaic count and grid must be positive.")
    train = _mnist_array(raw_root, "train-images-idx3-ubyte", download)
    train_labels = _mnist_array(raw_root, "train-labels-idx1-ubyte", download)
    test = _mnist_array(raw_root, "t10k-images-idx3-ubyte", download)
    test_labels = _mnist_array(raw_root, "t10k-labels-idx1-ubyte", download)
    rng = np.random.default_rng(seed)
    selections = {"train": [], "validation": [], "test": []}
    for label in range(10):
        a = rng.permutation(np.flatnonzero(train_labels == label))
        b = rng.permutation(np.flatnonzero(test_labels == label))
        if len(a) < train_per_class + val_per_class or len(b) < test_per_class:
            raise ValueError("Requested more class samples than MNIST provides.")
        selections["train"].extend(a[:train_per_class])
        selections["validation"].extend(
            a[train_per_class : train_per_class + val_per_class]
        )
        selections["test"].extend(b[:test_per_class])
    info = {
        "dataset": "MNIST",
        "data_seed": seed,
        "layout": "N,C,H,W",
        "signal_fields": [{"representation": "trivial", "count": 1}],
        "vector": False,
        "data_range": 1.0,
        "scale": 1.0,
        "normalization": "uint8 / 255",
        "coordinate_convention": "x right, y up",
    }
    if random_pose:
        info.update(
            protocol="random-pose-v1", canvas_size=cell_size, pose_recipes={},
            pose=dict(angle_degrees="uniform [0, 360)", reflection_probability=0.5,
                      order="horizontal-axis reflection, then counterclockwise rotation",
                      sampling="one bilinear resampling on a padded canvas"),
        )
    else:
        info["mosaic_recipes"] = {}
    for split, indices in selections.items():
        source = test if split == "test" else train
        ids = [f"{'test' if split == 'test' else 'train'}:{i}" for i in indices]
        signals = source[indices, None].astype(np.float32) / 255.0
        if random_pose:
            labels = test_labels if split == "test" else train_labels
            signals, recipes = _pose_mnist_split(signals, ids, labels[indices], seed, cell_size)
            info["pose_recipes"][split] = recipes
        save_split(output / f"{split}.npz", signals, ids)
        if not random_pose and split != "train":
            composed, recipes = make_mosaics(
                signals, ids, mosaics, grid, cell_size, rng
            )
            save_split(
                output / f"{split}_mosaic.npz",
                composed,
                [f"{split}_mosaic:{i}" for i in range(mosaics)],
            )
            info["mosaic_recipes"][split] = recipes
    write_json(output / "info.json", info)
    return output


def read_flo(path):
    """Read Middlebury/Sintel .flo and convert right/down (u,v) to x/y-up."""
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"PIEH":
            raise ValueError(f"Invalid .flo header: {path}")
        w, h = struct.unpack("<ii", stream.read(8))
        if min(w, h) <= 0:
            raise ValueError("Invalid flow dimensions.")
        flow = np.frombuffer(stream.read(), dtype="<f4").reshape(h, w, 2).copy()
    flow[..., 1] *= -1
    return flow.transpose(2, 0, 1)


def prepare_sintel(
    training_root,
    output,
    split_sequences,
    crop_size=63,
    crops_per_frame=2,
    frames_per_sequence=5,
    scale=20.0,
    seed=100,
):
    """Prepare flow patches from local Sintel TRAINING ground truth.

    split_sequences explicitly maps train/validation/test to disjoint scene
    names. No sequence is automatically chosen. Optional invalid PNG masks
    are used to reject crops with missing flow; occluded but valid flow is
    retained. Scale is one fixed positive number shared by both components.
    """
    root, output = Path(training_root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty prepared-data directory.")
    if set(split_sequences) != {"train", "validation", "test"}:
        raise ValueError("Specify train, validation and test sequence lists.")
    names = [name for values in split_sequences.values() for name in values]
    if len(names) != len(set(names)) or any(not v for v in split_sequences.values()):
        raise ValueError("Scene splits must be nonempty and disjoint.")
    if min(crop_size, crops_per_frame, frames_per_sequence, scale) <= 0:
        raise ValueError("Crop settings and vector scale must be positive.")
    rng = np.random.default_rng(seed)
    for split, sequences in split_sequences.items():
        signals, ids = [], []
        for sequence in sequences:
            files = sorted((root / "flow" / sequence).glob("*.flo"))
            if not files:
                raise FileNotFoundError(f"No flow files for scene {sequence}.")
            chosen = np.sort(
                rng.choice(
                    len(files), min(frames_per_sequence, len(files)), replace=False
                )
            )
            for i in chosen:
                path = files[i]
                flow = read_flo(path)
                h, w = flow.shape[-2:]
                if min(h, w) < crop_size:
                    raise ValueError("Flow is smaller than the requested crop.")
                valid = np.isfinite(flow).all(axis=0) & (np.abs(flow).max(axis=0) < 1e9)
                mask_path = root / "invalid" / sequence / (path.stem + ".png")
                if mask_path.exists():
                    valid &= np.asarray(Image.open(mask_path)) == 0
                taken = 0
                for attempt in range(100 * crops_per_frame):
                    y, x = int(rng.integers(h - crop_size + 1)), int(
                        rng.integers(w - crop_size + 1)
                    )
                    if valid[y : y + crop_size, x : x + crop_size].all():
                        signals.append(
                            flow[:, y : y + crop_size, x : x + crop_size] / scale
                        )
                        ids.append(f"{sequence}/{path.stem}:y{y}:x{x}")
                        taken += 1
                    if taken == crops_per_frame:
                        break
                if taken < crops_per_frame:
                    raise ValueError(f"Cannot find enough fully valid crops in {path}.")
        save_split(output / f"{split}.npz", np.stack(signals).astype(np.float32), ids)
    write_json(
        output / "info.json",
        {
            "dataset": "Sintel",
            "data_seed": seed,
            "signal_fields": [{"representation": "irrep", "id": [1, 1], "count": 1}],
            "layout": "N,C,H,W",
            "vector": True,
            "scale": scale,
            "normalization": f"flow / {scale}",
            "coordinate_convention": "x right, y up",
            "split_sequences": split_sequences,
            "crop_size": crop_size,
        },
    )
    return output

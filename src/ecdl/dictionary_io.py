"""Readable dictionary folders containing info.json and dictionary.npz.

Folder names are hints. Loading and filtering always read info.json.
Only arrays and plain JSON values are stored; no Python objects are pickled.
"""

import json
import re
import shutil
from pathlib import Path

import numpy as np


def json_value(value):
    """Convert NumPy scalars/arrays and paths for the standard json module."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Convert {type(value).__name__} to a plain JSON value.")


def write_json(path, value):
    """Write one UTF-8 JSON document, rejecting NaN and infinity."""
    Path(path).write_text(
        json.dumps(
            value, indent=2, ensure_ascii=False, default=json_value, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def read_json(path):
    """Read an ordinary UTF-8 JSON document."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def name_part(value):
    """Validate a portable filename component without silently changing it."""
    value = str(value)
    if (
        not value
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        or value.endswith((" ", "."))
    ):
        raise ValueError(f"Invalid folder-name component: {value!r}")
    return value


def field_name(fields):
    """Format ordered fields; merge only adjacent identical representations."""
    groups = []
    for field in fields:
        count = field.get("count", 1)
        if type(count) is not int or count < 1:
            raise ValueError("Field count must be a positive integer.")
        kind = field["representation"]
        if kind in ("trivial", "regular"):
            label = {"trivial": "T", "regular": "Reg"}[kind]
        elif kind == "irrep":
            ids = field["id"]
            ids = ids if isinstance(ids, list) else [ids]
            if not ids or any(type(i) is not int for i in ids):
                raise ValueError("Use the full integer irrep id.")
            label = "Irrep(" + ",".join(map(str, ids)) + ")x"
        else:
            raise ValueError(f"Unknown representation {kind}")
        if groups and groups[-1][0] == label:
            groups[-1][1] += count
        else:
            groups.append([label, count])
    if not groups:
        raise ValueError("Field configuration cannot be empty.")
    return "--".join(f"{label}{count}" for label, count in groups)


def build_folder_name(method, config):
    """METHOD_DATA_Aug-X_HxWxCs_lambdaX_SeedN_ZCz[_ECDL fields]."""
    method = method.upper()
    if method not in ("DL", "CDL", "ECDL"):
        raise ValueError("Method must be DL, CDL or ECDL.")
    size = config["dictionary_size"]
    if len(size) != 3 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("dictionary_size must be [H, W, signal_channels].")
    parts = [
        method,
        name_part(config["dataset"]),
        "Aug-" + name_part(config.get("augmentation") or "none"),
        "x".join(map(str, size)),
        "lambda" + format(float(config["lambda"]), ".8g"),
        "Seed" + name_part(config["seed"]),
        "Z" + str(config["code_channels"]),
    ]
    if method == "ECDL":
        parts += [
            name_part(config["symmetry_group"]),
            "Sig-" + field_name(config["signal_fields"]),
            "Code-" + field_name(config["code_fields"]),
        ]
    result = "_".join(parts)
    if len(result) > 230:
        raise ValueError(
            "Folder name too long; use fewer alternating field entries or a shorter dataset name."
        )
    return result


def unique_directory(root, name):
    """Reserve a directory; repeated names receive _02, _03, ..."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = root / (name if index == 1 else f"{name}_{index:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def save_dictionary(root, method, D, config, weights=None, history=None):
    """Save one trained dictionary; return the exact directory used for load.

    DL: D has shape (H*W*Cs, Cz), C-order flattened CHW patches.
    CDL/ECDL: D has shape (H, W, Cs, Cz). ECDL also saves 1D weights.
    This is a frozen model artifact, not a resumable ADMM checkpoint.
    """
    config = json.loads(json.dumps(config, default=json_value, allow_nan=False))
    method = method.upper()
    D = np.asarray(D)
    h, w, cs = config["dictionary_size"]
    cz = config["code_channels"]
    expected = (h * w * cs, cz) if method == "DL" else (h, w, cs, cz)
    if D.shape != expected or D.dtype.kind != "f" or not np.isfinite(D).all():
        raise ValueError(f"D must be a finite floating array of shape {expected}.")
    arrays = {"D": D}
    if weights is not None:
        arrays["weights"] = np.asarray(weights).reshape(-1)
    if method == "ECDL" and weights is None:
        raise ValueError(
            "Save ECDL basis coefficients as well as its sampled dictionary."
        )
    if method == "ECDL" and arrays["weights"].size != config["learnable_parameters"]:
        raise ValueError(
            "ECDL weight count differs from the recorded learned parameter count."
        )
    if any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Dictionary arrays must be finite real floating-point arrays.")
    info = {
        "method": method,
        "config": config,
        "arrays": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype)}
            for k, v in arrays.items()
        },
    }
    path = unique_directory(root, build_folder_name(method, config))
    try:
        np.savez_compressed(path / "dictionary.npz", **arrays)
        if history is not None:
            info["training_history"] = history
        write_json(path / "info.json", info)
    except Exception:
        shutil.rmtree(path)
        raise
    return path


def load_dictionary(model_dir):
    """Load by directory (including _02 when intended); never guess a run."""
    path = Path(model_dir).expanduser().resolve()
    info = read_json(path / "info.json")
    with np.load(path / "dictionary.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key, description in info["arrays"].items():
        if key not in arrays or list(arrays[key].shape) != description["shape"]:
            raise ValueError(f"Array metadata mismatch: {key}")
    return {
        "path": path,
        "D": arrays["D"],
        "weights": arrays.get("weights"),
        "info": info,
    }


def list_dictionaries(root, method=None, filters=None):
    """Filter saved JSON fields, returning explicit paths and readable info."""
    matches = []
    for path in sorted(Path(root).glob("*/info.json")):
        if not (path.parent / "dictionary.npz").is_file():
            continue
        info = read_json(path)
        if method is not None and info["method"] != method.upper():
            continue
        if all(info["config"].get(k) == v for k, v in (filters or {}).items()):
            matches.append({"path": path.parent, "info": info})
    return matches

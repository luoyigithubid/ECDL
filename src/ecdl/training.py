"""Shared training steps used by the three short method scripts."""

import copy
import importlib.metadata
import time

import numpy as np
import torch

from .baselines import as_nchw, to_sporco, train_baseline
from .dictionary_learning import EquivariantConvDictionaryLearning
from .dictionary_io import save_dictionary
from .fields import (
    make_space,
    make_field_type,
    model_fields,
    make_basis,
    radial_profile,
    transform_fields,
)


def resolve_config(method, config):
    """Resolve actual channel/parameter counts before constructing a solver.

    parameter_budget is optional. For ECDL, its budget is split equally
    across the listed field types, then rounded DOWN to whole fields. The
    saved actual count, rather than the target, is used in result tables.
    """
    result = copy.deepcopy(config)
    h, w, cs = result["dictionary_size"]
    if h != w or min(h, w, cs) <= 0:
        raise ValueError("Use a square positive dictionary support.")
    if method != "DL" and h % 2 != 1:
        raise ValueError(
            "Convolutional dictionaries require odd support for phase alignment."
        )
    if not np.isfinite(result["lambda"]) or result["lambda"] < 0:
        raise ValueError("lambda must be finite and nonnegative.")
    result.setdefault("augmentation", "none")
    if "signal_fields" not in result and cs != 1:
        raise ValueError(
            "Declare signal_fields explicitly for multiple signal channels."
        )
    result.setdefault("signal_fields", [{"representation": "trivial", "count": 1}])
    result.setdefault("training", {})
    result.setdefault("seed", 0)
    result.setdefault("threads", 1)
    result["array_layout"] = (
        "patch_elements,code_channels"
        if method == "DL"
        else "height,width,signal_channels,code_channels"
    )
    result["boundary"] = "nonoverlapping patches" if method == "DL" else "periodic"
    result["synthesis"] = {
        "DL": "matrix product",
        "CDL": "convolution",
        "ECDL": "correlation",
    }[method]
    result["regularizer"] = (
        "2D irreps: group l2; other channels: l1"
        if method == "ECDL"
        else "componentwise l1"
    )
    result["regularizer_weight"] = 1.0
    result["reflection_axis"] = 0.0
    if method == "DL":
        result.update(
            patch_stride=h,
            flatten_order="C (channel,row,column)",
            aggregation="nonoverlapping assembly",
        )
    budget = result.get("parameter_budget")
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError("parameter_budget must be a positive integer.")
    if method == "ECDL":
        if result.get("basis_mode", "compact") not in {"compact", "full"}:
            raise ValueError("basis_mode must be compact or full.")
        result["basis"] = radial_profile(h, result.get("basis"))
        if budget is not None:
            fields = result["code_fields"]
            for field in fields:
                single = copy.deepcopy(result)
                single["code_fields"] = [dict(field, count=1)]
                per_field = int(make_basis(single).basisexpansion.dimension())
                count = int(budget // (len(fields) * per_field))
                if count < 1:
                    raise ValueError(
                        "Budget cannot fit every requested code field type."
                    )
                field["count"] = count
        signal_type, code_type = model_fields(result)
        if signal_type.size != cs:
            raise ValueError("signal_fields and dictionary signal channels disagree.")
        result["code_channels"] = int(code_type.size)
        expansion = make_basis(result).basisexpansion
        result["learnable_parameters"] = int(expansion.dimension())
        if result.get("basis_mode") == "full":
            result["full_basis_audit"] = expansion.audit
        result["complete_atoms"] = len(code_type.representations)
    else:
        signal_type = make_field_type(make_space("D4"), result["signal_fields"])
        if signal_type.size != cs:
            raise ValueError("signal_fields and dictionary signal channels disagree.")
        if budget is not None:
            result["code_channels"] = int(budget // (h * w * cs))
        if type(result.get("code_channels")) is not int or result["code_channels"] < 1:
            raise ValueError(
                "Provide positive code_channels or a sufficient parameter_budget."
            )
        result["learnable_parameters"] = h * w * cs * result["code_channels"]
    if budget is not None:
        result["unused_parameters"] = budget - result["learnable_parameters"]
    return result


def augment_training(signals, method, config):
    """Use a full finite training orbit; DL augmentation acts on patches."""
    # if method == "DL":
    #     signals = split_patches_overlap(signals, config["dictionary_size"][0])
    augmentation = config.get("augmentation", "none")
    if augmentation in (None, "none"):
        return signals
    if augmentation not in ("D4", "D8"):
        raise ValueError("Training augmentation must be none, D4 or D8.")
    if signals.shape[-2] != signals.shape[-1]:
        raise ValueError("Group augmentation expects square images/patches.")
    field_type = make_field_type(make_space(augmentation), config["signal_fields"])
    return np.concatenate(
        [
            transform_fields(signals, field_type, g)
            for g in field_type.gspace.fibergroup.elements
        ]
    )


def train_dictionary(method, signals, config, root="dictionaries", data_info=None, *, callback=None):
    """Train once and save D/config (plus ECDL weights); return its directory."""
    method = method.upper()
    config = resolve_config(method, config)
    signals = as_nchw(signals)
    if signals.shape[1] != config["dictionary_size"][2]:
        raise ValueError("Training signal channels do not match dictionary_size.")
    if data_info is not None:
        if data_info["signal_fields"] != config["signal_fields"]:
            raise ValueError(
                "Dataset and model declare different physical signal fields."
            )
        config["preprocessing"] = {
            k: v for k, v in data_info.items() if k not in {"mosaic_recipes", "pose_recipes"}
        }
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    signals = augment_training(signals, method, config)
    config["training_shape"] = list(signals.shape)
    config["versions"] = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "torch", "sporco", "e2cnn")
    }
    start = time.perf_counter()
    weights = None
    if method == "ECDL":
        signal_type, code_type = model_fields(config)
        settings = config["training"]
        inner = settings.get("inner_iterations", 1)
        tol = settings.get("tolerance", 1e-3)
        options = EquivariantConvDictionaryLearning.Options(
            {
                "MaxMainIter": settings.get("iterations", 100),
                "Verbose": settings.get("verbose", True),
                "Callback": callback,
                "EquivarianceSetting": {
                    "signal_fieldtype": signal_type,
                    "feature_fieldtype": code_type,
                    "kernel_size": config["dictionary_size"][0],
                    "basis_mode": config.get("basis_mode", "compact"),
                    **config["basis"],
                },
                "ECSC": {"MaxMainIter": inner, "RelStopTol": tol},
                "wCMOD": {
                    "MaxMainIter": inner,
                    "RelStopTol": tol,
                    "Device": settings.get("device", "auto"),
                    "BatchSize": settings.get("batch_size", 500),
                },
            }
        )
        solver = EquivariantConvDictionaryLearning(
            to_sporco(signals), lmbda=config["lambda"], options=options, dimK=1
        )
        solver.solve()
        h, w, cs = config["dictionary_size"]
        D = solver.getdict().reshape(h, w, cs, config["code_channels"])
        weights = solver.get_weights()
        config["dictionary_update"] = "block_householder_qr"
        config["atom_norms"] = solver.get_atom_norms().tolist()
    else:
        D, solver = train_baseline(method, signals, config, callback=callback)
    config["training_seconds"] = time.perf_counter() - start
    history = []
    for stat in solver.itstat:
        row = {}
        for name, value in stat._asdict().items():
            row[name] = (
                float(value) if value is not None and np.isfinite(value) else None
            )
        history.append(row)
    return save_dictionary(root, method, D, config, weights, history)

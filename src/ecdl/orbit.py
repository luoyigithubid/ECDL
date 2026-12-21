"""Evaluation-time D4 atom expansion for frozen DL/CDL dictionaries."""

from copy import deepcopy

import numpy as np

from .fields import make_field_type, make_space, transform_fields


def expand_d4(model):
    """Expand each seed atom in E2CNN group-element order, without training."""
    method = model["info"]["method"]
    cfg = model["info"]["config"]
    if method not in ("DL", "CDL") or cfg.get("atom_expansion"):
        raise ValueError("D4 atom expansion requires an unexpanded DL or CDL dictionary.")
    if cfg.get("augmentation") not in (None, "", "none"):
        raise ValueError("DL-AE/CDL-AE require dictionaries trained without augmentation.")
    h, w, cs = cfg["dictionary_size"]
    if h != w or (method == "CDL" and h % 2 == 0):
        raise ValueError("D4-AE requires square atoms and odd CDL kernel size.")
    d = model["D"]
    n = int(cfg["code_channels"])
    atoms = (d.T.reshape(n, cs, h, w) if method == "DL"
             else d.transpose(3, 2, 0, 1))
    space = make_space("D4")
    field = make_field_type(space, cfg["signal_fields"])
    elements = space.fibergroup.elements
    # Use the physical signal representation, including vector components.
    # Keep the same scalar dtype without the GeometricTensor float32 round-trip.
    copies = [
        space.featurefield_action(atoms, field.representation, g)
        for g in elements
    ]
    expanded = np.stack(copies, axis=1).astype(d.dtype, copy=False)
    expanded = expanded.reshape(n * len(elements), cs, h, w)
    new_d = (expanded.reshape(n * len(elements), -1).T if method == "DL"
             else expanded.transpose(2, 3, 1, 0))
    new_d = np.ascontiguousarray(new_d)
    info = deepcopy(model["info"])
    info["config"].update(
        label=f"{method}-AE", atom_expansion="D4",
        base_code_channels=n, code_channels=n * len(elements),
        symmetry_group="D4",
        code_fields=[{"representation": "regular", "count": n}],
    )
    info["arrays"]["D"] = {"shape": list(new_d.shape), "dtype": str(new_d.dtype)}
    return dict(model, D=new_d, info=info)


def baseline_code_type(space, config):
    """Use orbit permutation fields for AE and scalar fields for plain DL/CDL."""
    fields = (
        config["code_fields"]
        if config.get("atom_expansion") == "D4"
        else [{"representation": "trivial", "count": config["code_channels"]}]
    )
    return make_field_type(space, fields)


def transform_codes(codes, coder, code_type, element):
    """DL has no spatial code grid; AE still permutes its orbit channels."""
    if coder.method != "DL":
        return transform_fields(codes, code_type, element)
    if not coder.config.get("atom_expansion"):
        return codes
    # Regular representation is a permutation; gather preserves dtype exactly.
    order = np.argmax(code_type.representation(element), axis=1)
    return codes[:, order]

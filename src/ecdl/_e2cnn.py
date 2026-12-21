"""Narrow compatibility layer for E2CNN 0.2.3 on modern NumPy/PyTorch.

E2CNN 0.2.3 uses old ``uint8`` basis-selection masks and can also receive
``numpy.object_`` boolean arrays. PyTorch rejects some byte-mask indexing
paths and the assignment of byte values into a boolean destination.
The context below repairs these basis-mask construction operations while
an ``R2Conv`` is constructed and restores the original PyTorch functions in a
``finally`` block.

The monkey patch is protected by a re-entrant lock because PyTorch functions
are process-global.  No patch remains active after layer construction.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np
import torch
from e2cnn.nn import R2Conv

_PATCH_LOCK = threading.RLock()


@contextmanager
def _e2cnn_mask_compatibility():
    original_tensor = torch.tensor
    original_zeros_like = torch.zeros_like
    converted_masks: list[torch.Tensor] = []

    def tensor_compat(data, *args, **kwargs):
        object_mask = (
            kwargs.get("dtype") is torch.bool
            and isinstance(data, np.ndarray)
            and data.dtype == object
        )
        byte_mask = (
            isinstance(data, np.ndarray)
            and data.dtype == np.uint8
            and data.ndim == 1
            and kwargs.get("dtype") in (None, torch.uint8)
            and np.all((data == 0) | (data == 1))
        )
        if object_mask:
            boolean_data = np.empty(data.shape, dtype=np.bool_)
            for index, value in np.ndenumerate(data):
                value_array = np.asarray(value)
                if value_array.size != 1:
                    raise TypeError(
                        "E2CNN produced a non-scalar object in its basis mask "
                        f"at index {index!r}."
                    )
                scalar = value_array.reshape(-1)[0]
                if isinstance(scalar, (bool, np.bool_)):
                    boolean_data[index] = bool(scalar)
                elif isinstance(scalar, (int, np.integer)) and int(scalar) in (0, 1):
                    boolean_data[index] = bool(scalar)
                else:
                    raise TypeError(
                        f"E2CNN produced non-boolean mask value {scalar!r} at "
                        f"index {index!r}."
                    )
            data = boolean_data

        if byte_mask:
            data = data.astype(np.bool_)
            kwargs["dtype"] = torch.bool

        result = original_tensor(data, *args, **kwargs)
        if object_mask or byte_mask:
            converted_masks.append(result)
        return result

    def zeros_like_compat(input_tensor, *args, **kwargs):
        if (
            any(input_tensor is mask for mask in converted_masks)
            and "dtype" not in kwargs
        ):
            kwargs["dtype"] = torch.uint8
        return original_zeros_like(input_tensor, *args, **kwargs)

    with _PATCH_LOCK:
        torch.tensor = tensor_compat
        torch.zeros_like = zeros_like_compat
        try:
            yield
        finally:
            torch.tensor = original_tensor
            torch.zeros_like = original_zeros_like


def build_r2conv(*args, **kwargs) -> R2Conv:
    """Construct ``R2Conv`` with the scoped E2CNN mask compatibility fix."""

    with _e2cnn_mask_compatibility():
        return R2Conv(*args, **kwargs)

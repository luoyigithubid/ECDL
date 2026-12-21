"""SPORCO baselines and a small common interface for frozen dictionaries."""

import copy
import time

import numpy as np
from sporco.admm.bpdn import BPDN
from sporco.admm.cbpdn import ConvBPDN
from sporco.dictlrn.bpdndl import BPDNDictLearn
from sporco.dictlrn.cbpdndl import ConvBPDNDictLearn

from .fields import model_fields
from .sparse_coding import EquivariantConvSparseCoding


def as_nchw(signals):
    """Validate the public signal layout without guessing channel semantics."""
    value = np.asarray(signals)
    if value.ndim != 4 or any(n == 0 for n in value.shape):
        raise ValueError("Signals must have nonempty shape (N,C,H,W).")
    if value.dtype.kind != "f" or not np.isfinite(value).all():
        raise ValueError("Signals must be finite, real floating-point arrays.")
    return value


def to_sporco(signals):
    """Convert NCHW to HWN (Cs=1) or HWCsN (Cs>1)."""
    signals = as_nchw(signals)
    if signals.shape[1] == 1:
        return signals[:, 0].transpose(1, 2, 0)
    return signals.transpose(2, 3, 1, 0)


# def split_patches(signals, patch_size):
#     """Return nonoverlapping patches in image, row, column order.

#     Output has shape (N*rows*columns, C, p, p). No padding or overlap is
#     silently introduced. Image dimensions must be divisible by p.
#     """
#     signals = as_nchw(signals)
#     n, c, h, w = signals.shape
#     p = int(patch_size)
#     if p < 1 or h % p or w % p:
#         raise ValueError(f"Image size {(h,w)} must be divisible by patch size {p}.")
#     return (
#         signals.reshape(n, c, h // p, p, w // p, p)
#         .transpose(0, 2, 4, 1, 3, 5)
#         .reshape(-1, c, p, p)
#     )
# import numpy as np
import numpy as np


def split_patches(signals, patch_size):
    """Return nonoverlapping patches in image, row, column order.

    Pad the bottom and right with zeros when necessary.
    Output shape: (N * ceil(H/p) * ceil(W/p), C, p, p).
    """
    signals = as_nchw(signals)
    n, c, h, w = signals.shape
    p = int(patch_size)

    if p < 1:
        raise ValueError("patch_size must be positive.")

    pad_h = (-h) % p
    pad_w = (-w) % p

    if pad_h or pad_w:
        signals = np.pad(
            signals,
            ((0, 0), (0, 0), (0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=0,
        )

    h, w = signals.shape[-2:]

    return (
        signals.reshape(n, c, h // p, p, w // p, p)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(-1, c, p, p)
    )

def split_patches_overlap(signals, patch_size, stride=1):
    """Extract overlapping image patches.

    Parameters
    ----------
    signals : ndarray
        Input images. It can be arranged as NCHW, NHWC, CHW, or HW;
        ``as_nchw`` converts it to shape (N, C, H, W).

    patch_size : int
        Spatial size of each square patch.

    stride : int, optional
        Step between neighboring patches. The default is 1, which
        extracts all overlapping patches.

    Returns
    -------
    patches : ndarray
        Array with shape

        (N * rows * columns, C, patch_size, patch_size)

        Patches are ordered by image, row, and column.
        No padding is applied.
    """
    signals = as_nchw(signals)

    n, c, h, w = signals.shape
    p = int(patch_size)
    stride = int(stride)

    if p < 1:
        raise ValueError("patch_size must be positive.")

    if stride < 1:
        raise ValueError("stride must be positive.")

    if h < p or w < p:
        raise ValueError(
            f"Image size {(h, w)} is smaller than patch size {p}."
        )

    rows = (h - p) // stride + 1
    cols = (w - p) // stride + 1
    num_positions = rows * cols

    # Shape before flattening:
    # (N, rows * cols, C, p, p)
    patches = np.empty(
        (n, num_positions, c, p, p),
        dtype=signals.dtype,
    )

    position = 0

    for row in range(rows):
        top = row * stride

        for col in range(cols):
            left = col * stride

            patches[:, position] = signals[
                :,
                :,
                top : top + p,
                left : left + p,
            ]

            position += 1

    # Final order:
    # image 1: row 1, col 1; row 1, col 2; ...
    # image 2: row 1, col 1; row 1, col 2; ...
    return patches.reshape(-1, c, p, p)

# def assemble_patches(patches, image_shape):
#     """Invert split_patches, with no averaging or changed field components."""
#     n, c, h, w = image_shape
#     p = patches.shape[-1]
#     if patches.shape != (n * (h // p) * (w // p), c, p, p) or h % p or w % p:
#         raise ValueError("Patch count or shape does not match the image layout.")
#     return (
#         patches.reshape(n, h // p, w // p, c, p, p)
#         .transpose(0, 3, 1, 4, 2, 5)
#         .reshape(image_shape)
#     )
def assemble_patches(patches, image_shape):
    """Assemble nonoverlapping patches and crop away zero padding."""
    n, c, h, w = image_shape
    p = patches.shape[-1]

    padded_h = h + (-h) % p
    padded_w = w + (-w) % p
    rows = padded_h // p
    columns = padded_w // p

    expected_shape = (n * rows * columns, c, p, p)
    if patches.shape != expected_shape:
        raise ValueError(
            f"Expected patch shape {expected_shape}, got {patches.shape}."
        )

    reconstruction = (
        patches.reshape(n, rows, columns, c, p, p)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(n, c, padded_h, padded_w)
    )

    return reconstruction[:, :, :h, :w]

def train_baseline(method, signals, config, *, callback=None):
    """Train DL or CDL, returning sampled D and the SPORCO training solver."""
    signals = as_nchw(signals)
    h, w, cs = config["dictionary_size"]
    cz = config["code_channels"]
    rng = np.random.default_rng(config["seed"])
    options = config.get("training", {})
    outer = options.get("iterations", 100)
    inner = options.get("inner_iterations", 1)
    tol = options.get("tolerance", 1e-3)
    common = {
        "MaxMainIter": outer,
        "Verbose": options.get("verbose", True),
        "AccurateDFid": True,
        "Callback": callback,
    }
    if method == "DL":
        patches = split_patches_overlap(signals, h)
        S = patches.reshape(len(patches), -1).T
        D = rng.standard_normal((h * w * cs, cz)).astype(signals.dtype)
        D /= np.maximum(np.linalg.norm(D, axis=0, keepdims=True), 1e-12)
        common.update(
            BPDN={"MaxMainIter": inner, "RelStopTol": tol},
            CMOD={"MaxMainIter": inner, "RelStopTol": tol},
        )
        solver = BPDNDictLearn(D, S, config["lambda"], BPDNDictLearn.Options(common))
    elif method == "CDL":
        D = rng.standard_normal((h, w, cs, cz)).astype(signals.dtype)
        D /= np.maximum(np.sqrt(np.sum(D**2, axis=(0, 1, 2), keepdims=True)), 1e-12)
        common.update(
            CBPDN={"MaxMainIter": inner, "RelStopTol": tol},
            CCMOD={"MaxMainIter": inner, "RelStopTol": tol},
        )
        opt = ConvBPDNDictLearn.Options(common, dmethod="cns")
        solver = ConvBPDNDictLearn(
            D, to_sporco(signals), config["lambda"], opt, dmethod="cns", dimK=1, dimN=2
        )
    else:
        raise ValueError("train_baseline accepts DL or CDL.")
    solver.solve()
    D = np.asarray(solver.getdict()).reshape(
        (h * w * cs, cz) if method == "DL" else (h, w, cs, cz)
    )
    return D, solver


class FrozenDictionary:
    """Encode and decode with a saved DL, CDL or ECDL dictionary.

    Conv codes returned to callers are filter-centred N,Cz,H,W arrays.
    DL codes have shape Npatch,Cz. This class never trains or mutates D.
    """

    def __init__(self, model, lmbda=None, options=None):
        self.D = np.array(model["D"], copy=True)
        self.method = model["info"]["method"]
        self.config = copy.deepcopy(model["info"]["config"])
        self.lmbda = float(self.config["lambda"] if lmbda is None else lmbda)
        if not np.isfinite(self.lmbda) or self.lmbda < 0:
            raise ValueError("lambda must be finite and nonnegative.")
        self.options = {
            "MaxMainIter": 500,
            "RelStopTol": 1e-6,
            "AbsStopTol": 1e-8,
            "Verbose": False,
        }
        self.options.update(options or {})
        # Weighted or constrained codes need their own recorded metric contract.
        if self.options.get("L1Weight", 1.0) != 1.0 or self.options.get(
            "NonNegCoef", False
        ):
            raise ValueError(
                "The common evaluator uses the unweighted, signed coding model."
            )
        self.code_type = self.signal_type = None
        if self.method == "ECDL":
            if not self.options.get("CorrelationMode", True):
                raise ValueError(
                    "Saved ECDL dictionaries require correlation synthesis."
                )
            self.signal_type, self.code_type = model_fields(self.config)
        self.last_stats = {}

    @property
    def code_phase(self):
        half = self.config["dictionary_size"][0] // 2
        return -half if self.method == "ECDL" else half

    def encode(self, signals):
        """Solve fixed-D BPDN/CBPDN/ECSC from zero initialization."""
        signals = as_nchw(signals).astype(self.D.dtype, copy=False)
        h, w, cs = self.config["dictionary_size"]
        if signals.shape[1] != cs or min(signals.shape[-2:]) < max(h, w):
            raise ValueError(
                "Input channel count or spatial size is incompatible with D."
            )
        start = time.perf_counter()
        if self.method == "DL":
            if signals.shape[-2:] != (h, w):
                raise ValueError("DL.encode expects patches; split full images first.")
            S = signals.reshape(len(signals), -1).T
            solver = BPDN(self.D, S, self.lmbda, BPDN.Options(self.options))
            solver.solve()
            codes = solver.getcoef().T
        else:
            S = to_sporco(signals)
            if self.method == "ECDL":
                solver = EquivariantConvSparseCoding(
                    self.D,
                    S,
                    self.code_type,
                    self.lmbda,
                    EquivariantConvSparseCoding.Options(self.options),
                    dimK=1,
                )
            else:
                solver = ConvBPDN(
                    self.D,
                    S,
                    self.lmbda,
                    ConvBPDN.Options(self.options),
                    dimK=1,
                    dimN=2,
                )
            solver.solve()
            internal = solver.getcoef()[:, :, 0, :, :].transpose(2, 3, 0, 1)
            shift = self.code_phase
            codes = np.roll(internal, (shift, shift), axis=(-2, -1))
        stats = solver.itstat[-1] if solver.itstat else None
        self.last_stats = {
            "iterations": len(solver.itstat),
            "seconds": time.perf_counter() - start,
            "primal_residual": float(stats.PrimalRsdl) if stats else 0.0,
            "dual_residual": float(stats.DualRsdl) if stats else 0.0,
            "hit_iteration_limit": len(solver.itstat) >= self.options["MaxMainIter"],
        }
        return codes

    def decode(self, codes):
        """Synthesize patches or images, undoing the recorded code phase."""
        h, w, cs = self.config["dictionary_size"]
        if self.method == "DL":
            return (codes @ self.D.T).reshape(len(codes), cs, h, w)
        shape = codes.shape[-2:]
        shift = -self.code_phase
        internal = np.roll(codes, (shift, shift), axis=(-2, -1))
        Df = np.fft.rfft2(self.D.transpose(2, 3, 0, 1), s=shape)
        if self.method == "ECDL":
            Df = Df.conj()
        Zf = np.fft.rfft2(internal)
        result = np.fft.irfft2(np.einsum("cmhw,nmhw->nchw", Df, Zf), s=shape)
        return result.astype(self.D.dtype, copy=False)

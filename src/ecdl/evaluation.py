"""External evaluation for frozen DL, CDL and ECDL dictionaries."""

import numpy as np
from scipy.ndimage import minimum_filter
from skimage.metrics import structural_similarity

from .baselines import FrozenDictionary, as_nchw, split_patches, assemble_patches
from .dictionary_io import load_dictionary
from .orbit import baseline_code_type, transform_codes
from .fields import (
    make_space,
    make_field_type,
    test_actions,
    transform_fields,
    code_density,
    regularizer_units,
)


def relative_error(left, right, eps=1e-12):
    """Symmetric relative l2 error: ||a-b|| / max(||a||, ||b||, eps)."""
    if left.shape != right.shape:
        raise ValueError("Compared arrays must have the same shape.")
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), eps))


def reconstruction_metrics(
    reference, reconstruction, data_range=1.0, mask=None, vector=False, scale=1.0
):
    """Compute one image's metrics; vector EPE is restored to physical units.

    Images have shape C,H,W, mask has shape H,W. PSNR uses all valid scalar
    entries. Masked SSIM averages only windows containing entirely valid data.
    Vector fields report EPE and relative l2, not image PSNR or SSIM.
    """
    if reference.shape != reconstruction.shape:
        raise ValueError("Reference and reconstruction shapes differ.")
    valid = (
        np.ones(reference.shape[-2:], dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)
    )
    if valid.shape != reference.shape[-2:] or not valid.any():
        raise ValueError("Metric mask must contain valid pixels and match the image.")
    a, b = reference.astype(np.float64), reconstruction.astype(np.float64)
    diff = a - b
    result = {
        "relative_l2": float(
            np.linalg.norm(diff[:, valid]) / max(np.linalg.norm(a[:, valid]), 1e-12)
        )
    }
    if vector:
        if a.shape[0] != 2:
            raise ValueError("EPE requires a declared two-component vector field.")
        result["epe"] = float(scale * np.linalg.norm(diff, axis=0)[valid].mean())
        return result
    if data_range <= 0:
        raise ValueError("data_range must be positive and fixed across methods.")
    mse = float(np.mean(diff[:, valid] ** 2))
    result["psnr"] = float(10 * np.log10(data_range**2 / mse)) if mse else float("inf")
    win = min(7, min(a.shape[-2:]))
    win -= 1 - win % 2
    if win < 3:
        raise ValueError("SSIM requires image dimensions >= 3.")
    centres = minimum_filter(valid.astype(np.uint8), size=win, mode="constant") > 0
    if not centres.any():
        raise ValueError("No fully valid SSIM window remains in the mask.")
    scores = []
    for channel in range(len(a)):
        _, score_map = structural_similarity(
            a[channel], b[channel], data_range=data_range, win_size=win, full=True
        )
        scores.append(score_map[centres].mean())
    result["ssim"] = float(np.mean(scores))
    return result


class DictionaryEvaluator:
    """Evaluate a saved dictionary, using the same metrics for every method.

    Parameters
    ----------
    model : dict or directory
        Output of load_dictionary, or its directory path.
    lmbda : float, optional
        Evaluation lambda; defaults to the saved training value.
    options : dict, optional
        SPORCO/ECSC options for fixed-D sparse coding only.

    Notes
    -----
    Reconstruction and equivariance are explicit methods. Constructing this
    class or solving ECSC never starts additional equivariance solves.
    """

    def __init__(self, model, lmbda=None, options=None, *, fft_device=None,
                 rho=1.0, gap_target=1e-3):
        self.model = model if isinstance(model, dict) else load_dictionary(model)
        if fft_device is not None and self.model["info"]["method"] != "DL":
            from .frozen_fft import FourierFrozenDictionary

            self.coder = FourierFrozenDictionary(
                self.model, lmbda, options, device=fft_device, rho=rho, relative_gap=gap_target,
            )
        else:
            self.coder = FrozenDictionary(self.model, lmbda, options)
        self.last_reconstructions = None

    def reconstruction(
        self,
        signals,
        reference=None,
        masks=None,
        sample_ids=None,
        data_range=1.0,
        vector=False,
        scale=1.0,
        threshold=1e-6,
        *,
        progress=None,
    ):
        """Return one metric row per original image; DL patches are assembled."""
        signals = as_nchw(signals)
        reference = signals if reference is None else as_nchw(reference)
        if reference.shape != signals.shape:
            raise ValueError("Reference must match the input shape.")
        rows, reconstructed = [], []
        for index, sample in enumerate(signals):
            batch = sample[None]
            patches = (
                split_patches(batch, self.coder.config["dictionary_size"][0])
                if self.coder.method == "DL"
                else batch
            )
            codes = self.coder.encode(patches)
            output = self.coder.decode(codes)
            if self.coder.method == "DL":
                output = assemble_patches(output, batch.shape)
            row = {
                "sample_id": str(index if sample_ids is None else sample_ids[index]),
                "domain": "image",
                "density": float(
                    code_density(codes, self.coder.code_type, threshold).mean()
                ),
            }
            row.update(
                reconstruction_metrics(
                    reference[index],
                    output[0],
                    data_range,
                    None if masks is None else masks[index],
                    vector,
                    scale,
                )
            )
            row.update(self.coder.last_stats)
            rows.append(row)
            reconstructed.append(output[0])
            if progress is not None:
                progress(index + 1, len(signals))
        self.last_reconstructions = np.stack(reconstructed)
        return rows

    def equivariance(
        self, signals, test_group="D4", sample_ids=None, objective_gap=False, *, progress=None
    ):
        """Return SCEE, DEE and REE per sample/patch and nonidentity element.

        DL is evaluated within patches. Plain DL codes are unchanged,
        and plain CDL code maps transform only in space. Atom-expanded
        baselines also permute channels within each D4 orbit. ECDL uses
        the subgroup embedding on the original signal/code representations.
        This metric currently uses full finite arrays without missing pixels.
        """
        if test_group != "D4":
            raise ValueError("The horizontal equivariance protocol uses D4 only.")
        signals = as_nchw(signals)
        if self.coder.method == "ECDL":
            signal_type, code_type = self.coder.signal_type, self.coder.code_type
        else:
            space = make_space(test_group)
            signal_type = make_field_type(space, self.coder.config["signal_fields"])
            code_type = baseline_code_type(space, self.coder.config)
        actions = test_actions(signal_type.gspace, test_group)
        rows = []
        for index, sample in enumerate(signals):
            batch = sample[None]
            if self.coder.method == "DL":
                batch = split_patches(batch, self.coder.config["dictionary_size"][0])
            if batch.shape[-2] != batch.shape[-1]:
                raise ValueError(
                    "D4 evaluation requires square images or square DL patches."
                )
            codes = self.coder.encode(batch)
            base_stats = dict(self.coder.last_stats)
            reconstruction = self.coder.decode(codes)
            for element, embedded in actions:
                moved_signal = transform_fields(batch, signal_type, embedded)
                moved_codes = transform_codes(codes, self.coder, code_type, embedded)
                recoded = self.coder.encode(moved_signal)
                recoded_reconstruction = self.coder.decode(recoded)
                decoded_moved_codes = self.coder.decode(moved_codes)
                moved_reconstruction = transform_fields(
                    reconstruction, signal_type, embedded
                )
                for patch in range(len(batch)):
                    row = {
                        "sample_id": str(
                            index if sample_ids is None else sample_ids[index]
                        ),
                        "patch_id": patch if self.coder.method == "DL" else "",
                        "domain": "patch" if self.coder.method == "DL" else "image",
                        "group": test_group,
                        "element": f"f{element[0]}r{element[1]}",
                        "scee": relative_error(recoded[patch], moved_codes[patch]),
                        "dee": relative_error(
                            decoded_moved_codes[patch], moved_reconstruction[patch]
                        ),
                        "ree": relative_error(
                            recoded_reconstruction[patch], moved_reconstruction[patch]
                        ),
                    }
                    if objective_gap:
                        candidate = self._objective(
                            moved_codes[patch : patch + 1],
                            moved_signal[patch : patch + 1],
                        )
                        optimum = self._objective(
                            recoded[patch : patch + 1], moved_signal[patch : patch + 1]
                        )
                        row["objective_gap"] = abs(candidate - optimum) / max(
                            abs(optimum), 1e-12
                        )
                    row.update(self.coder.last_stats)
                    row["original_iterations"] = base_stats["iterations"]
                    row["original_hit_iteration_limit"] = base_stats[
                        "hit_iteration_limit"
                    ]
                    rows.append(row)
            if progress is not None:
                progress(index + 1, len(signals))
        return rows

    def _objective(self, codes, signals):
        """Compute the same unweighted field penalty used by frozen coding."""
        residual = self.coder.decode(codes).astype(np.float64) - signals
        penalty = sum(
            float(u.sum()) for u in regularizer_units(codes, self.coder.code_type)
        )
        return float(0.5 * np.sum(residual**2) + self.coder.lmbda * penalty)

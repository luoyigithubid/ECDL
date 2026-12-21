# Validation report — 2026-09-15

Historical validation of the September 2026 code snapshot, not a validation report for the current release or measured benchmark performance. Some peripheral scripts described below are not distributed in the current release.

## Environment actually used

Linux CPU, Python 3.12.14; PyTorch 2.2.2+cpu; NumPy 1.26.4; SciPy 1.12.0; SPORCO 0.2.1; E2CNN 0.2.3; scikit-image 0.24.0; Matplotlib 3.9.4. Dependency checking found no broken requirements.

## Automated checks

`python -m pytest -q --disable-warnings`: **31 passed**. These include:

- Short, actual DL/CDL/ECDL training for scalar and vector inputs, followed by disk save/load and both types of evaluation.
- Public centred-code decoding against the numerical solvers' own synthesis, for scalar and multi-channel signals.
- Complete-atom Gram norms against sampled filters; projection against an independent SLSQP constrained solve.
- Empty sampled field-pair blocks with correct channel offsets during dictionary update.
- D8 irrep `[1,2]` evaluated through its D4 subgroup, retaining its original 2D regularizer despite reducibility under restriction.
- Physical vector rotation, componentwise regular density, nonoverlapping patch ordering and full-image assembly.
- Repeated dictionary saves, explicit reload, metadata filtering, duplicate-seed rejection and independent-seed sample SD.
- MNIST IDX parsing with local fixtures, balanced/disjoint selection, deterministic mosaic recipes; Sintel FLO parsing, coordinate sign/scale and scene separation.
- Restoration of patched PyTorch functions after an E2CNN construction exception.

The pinned dependencies still emit deprecation warnings in pytest (`np.product`, `tostring`, and `imghdr`). These are retained in the underlying libraries and are separate from test failures. The E2CNN byte-mask runtime failure found during D8 tests was repaired.

## Complete workflows

Both scalar and physical-vector quickstarts completed for all three methods and two seeds each, generating saved dictionaries, reconstruction previews, atom previews, equivariance rows and aggregated CSVs.

All eight experiment entry points were exercised. The command-line chain prepared local MNIST-shaped IDX fixtures, trained two seeds for each method, evaluated both tasks from saved-model manifests, aggregated results, and ran a two-configuration/two-seed validation comparison. The ECDL command-line case used D8 and evaluated D4. Basis counting also ran the supplied full D4/O2 configuration and generated both 3D figures. Augmented DL/CDL variants were checked with short D4 and D8 training runs.

Rendered basis-count and vector-reconstruction figures were visually inspected. Reference/reconstruction previews share colour limits; vector arrow scales are also shared. CSVs retain all numerical data independently of plots.

## Not measured here

No full five-seed MNIST benchmark, real Sintel reconstruction benchmark, GPU run or Windows execution was performed. The supplied GitHub Actions configuration can run the numerical checks on Linux and Windows after publication; it has not been executed on GitHub here. Default hyperparameters and the example Sintel scene lists remain starting configurations requiring experimental selection.

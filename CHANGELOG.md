# Changelog

## Unreleased

- Prepared the public repository: retained training, evaluation and data preparation entry points, bundled the original rotation demonstration and the formal frozen dictionaries; removed old standalone figure scripts and generated evaluation outputs.
- Added an evaluation-only model-root option to use the released dictionaries independently of new output folders.

- Added the shared random-pose MNIST and SVF protocol and a resumable runner for both paper comparisons.
- Added full sampled mother-atom ECDL bases for D4 and D8 and bounded the temporary storage of the block QR update.
- Added a shared Fourier evaluator for frozen convolutional dictionaries and solver diagnostics in the summary CSVs.

## 0.3.0

- Replaced the peripheral experiment framework with eight entry scripts and plain JSON configurations.
- Added DL patch baselines alongside CDL and ECDL, using one external frozen-dictionary evaluator.
- Reworked dictionary storage around the supplied `info.json`/`dictionary.npz` naming example, with explicit paths, ordered field descriptions and repeat-save suffixes.
- Added D4 evaluation for D8 models through subgroup embedding, retaining the original code regularizer.
- Added field-aware density and phase-correct reconstruction, full-image DL scoring and patch-domain DL equivariance.
- Added fixed balanced MNIST splits and random-angle mosaics, local Sintel flow preparation, and a generic numeric split format.
- Added actual parameter-budget resolution, basis-count plots, validation field/lambda sweeps, raw metric CSVs and seed statistics.
- Removed compatibility-only old names and the legacy block-sphere branch; retained complete-atom Gram projection.
- Handled empty sampled field-pair blocks and repaired an additional E2CNN byte-mask indexing failure exposed by D8 irreps.
- Added a no-download scalar/vector quickstart, English module documentation, a Chinese experiment guide and numerical regression tests.

The sampled-basis radial amplitudes and dense coefficient update remain as in the numerical method. No new application dataset has been selected on behalf of the authors.

# Module guide

The package contains numerical solvers plus ordinary data and experiment functions. Scripts choose configurations and call these functions. There is no registry, plugin factory, inheritance tree of experiment types, or dynamically generated experiment code.

| File in `src/ecdl/` | Responsibility |
|---|---|
| `dictionary_learning.py` | Alternating ECSC and basis-coefficient dictionary update; training history |
| `sparse_coding.py` | Fixed-D correlation coding with invariant scalar/group penalties |
| `dictionary_update.py` | Reduce augmented design blocks by QR and solve the dictionary ADMM subproblem |
| `full_basis.py` | Select and orthonormalize a full sampled mother-atom basis for regular code fields |
| `constraints.py` | Sampled-basis Gram matrices and complete-atom ellipsoid projection |
| `_e2cnn.py` | Necessary scoped mask compatibility repair for E2CNN 0.2.3 and PyTorch 2.2 |
| `fields.py` | Ordered JSON field specifications, basis sampling, group actions, subgroup embedding and sparsity units |
| `baselines.py` | Nonoverlapping patches, SPORCO DL/CDL and the `FrozenDictionary` coding/synthesis interface |
| `training.py` | Resolve actual budgets, apply augmentation, train one seed and save its dictionary |
| `dictionary_io.py` | Standard JSON/NPZ save, explicit load, metadata queries and readable names |
| `datasets.py` | Standard split files, balanced MNIST/mosaics and local Sintel `.flo` preparation |
| `evaluation.py` | External `DictionaryEvaluator` shared by all three models |
| `frozen_fft.py` | Shared CPU or CUDA Fourier ADMM evaluation for convolutional L1 codes |
| `reporting.py` | Raw CSVs, within-sample averaging, seed-level statistics and duplicate detection |
| `visualization.py` | Dictionary atoms, scalar/vector reconstructions and result plots |

`experiments/run_paper.py` runs the benchmark defined by `configs/paper.json`. It prepares the shared splits, schedules unique fits, and writes the paired comparisons. `experiments/_common.py` supplies the individual training commands.

## Small public API

`train_dictionary(method, signals, config, root, data_info)` trains and returns the exact saved directory. `load_dictionary(path)` returns a plain dictionary with `D`, `weights`, `info`, and `path`. `DictionaryEvaluator(path)` loads a frozen model and exposes explicit `reconstruction()` and `equivariance()` calls.

For lower-level research, the original descriptive solver classes remain available: `EquivariantConvDictionaryLearning`, `EquivariantConvSparseCoding`, and `EquivariantConvMOD`. Their existing SPORCO-style option trees (`ECSC` and `wCMOD`) remain because they express the two mathematical subproblems. New scripts use a smaller JSON `training` section and translate it in one place.

## Data paths

Configuration paths are interpreted relative to the working directory, normally the repository root. Saved references use absolute paths so the exact files used locally are identifiable. Moving a model folder does not affect numerical loading; moving evaluation results may require selecting new local paths when running additional evaluations. Source paths are provenance, not required input to frozen decoding.

## What was removed

Compatibility-only import modules `ecdl.py`, `ecsc.py`, `wcmod.py`, and `utils.py`; old class and method spellings; legacy keyword aliases; the old `ecdl_experiments` framework; duplicate peripheral scripts; old build/wheel outputs; and the legacy nonconvex block-sphere branch. The complete-atom Gram model and its numerical solver structure are retained.

The `_e2cnn.py` file repairs a real dependency problem, so it remains. It restores patched PyTorch functions even if basis construction raises. Building one basis at a time is the supported workflow; do not construct unrelated PyTorch objects concurrently inside this short process-global compatibility context.

## Extending the code

For a new dataset, write arrays with `save_split()` and declare physical fields/preprocessing in `info.json`. For a new reconstruction application, provide `signals` and independent `reference` arrays, then call the existing evaluator. If the model or regularizer changes, update its numerical contract and metrics together; do not hide those changes in a plotting script.

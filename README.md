# ECDL: E(2)-Equivariant Convolutional Dictionary Learning for Unified Sparse Representation of Images and Vector Fields

This repository contains the Python implementation of **Equivariant Convolutional Dictionary Learning (ECDL)** accompanying the manuscript of the same name. ECDL extends convolutional dictionary learning beyond translation symmetry by learning group-constrained convolutional dictionaries and sparse codes for data defined on the Euclidean plane.

<p align="center">
  <img src="rotation_equivariance.gif" alt="A rotating handwritten digit 6 with sparse codes and aligned activation maps for ECDL-C24 and conventional CDL" width="100%">
</p>

**Rotation equivariance demo.** A handwritten digit rotates while ECDL-C24 and conventional CDL encode the same input with 48 code channels. The 3D scatter plots display active sparse coefficients at their spatial and channel coordinates. The rightmost column aligns the channel-summed absolute activation maps with the original orientation: the spatial activation pattern of ECDL remains comparatively stable. This is an illustrative animation from the original repository, not a quantitative benchmark. The continuous sweep includes angles between modeled rotations; off-grid rotations require interpolation. The animation is supplied as a standalone GIF.

## Method

ECDL models signals and codes as fields over the Euclidean plane, with their channel transformations specified by group representations. For groups of the form `R² ⋊ H`, where `H` specifies rotations and, optionally, reflections, the method combines:

- **Group-equivariant decoding:** steerable basis expansions parameterize convolutional dictionaries, tying filters related by symmetry.
- **Geometrically consistent sparse coding:** an invariant field-aware sparsity penalty complements the equivariant dictionary.
- **Unified field representation:** the same formulation handles scalar images and planar vector fields; code field types are configurable.
- **Alternating optimization:** ADMM-based sparse coding and dictionary updates, with a Gram-based dictionary norm constraint and block Householder QR for the dictionary least-squares subproblem.

The released benchmark uses the dihedral groups D4 and D8, with exact discrete equivariance guarantees restricted to grid- and boundary-preserving transformations. The C24 animation above illustrates the broader rotation-equivariance principle.

## Installation

Use Python 3.10–3.12 and run the commands from the repository root. Install the PyTorch build appropriate for your hardware first. For CPU:

```bash
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
```

If you already have a compatible CUDA-enabled PyTorch environment, run only the second command. The original experiments used PyTorch 2.2.2 and NumPy 1.26.4. SPORCO 0.2.1 provides the baseline solvers; E2CNN 0.2.3 provides the steerable kernel bases.

For a short check on synthetic arrays, without downloading a dataset:

```bash
python examples/quickstart.py
python examples/quickstart.py --vector
python -m pytest -q
```

## Data and pretrained dictionaries

The prepared random-pose MNIST and synthetic vector field (SVF) splits are provided in `data/paper/`. Their metadata and preparation receipts describe the original splits, poses, normalization, and representation of physical fields. They can also be regenerated with the preparation scripts. Raw MNIST IDX files are not included.

`pretrained/models/` contains 70 frozen dictionaries from the formal comparisons (35 per dataset), covering DL, CDL, ECDL-D4 and ECDL-D8 across five independent initializations and the two comparison budgets. The atom-expanded baselines reuse the respective eight-atom DL/CDL dictionaries with orbit expansion at inference. See [the pretrained model guide](pretrained/README.md) for their organization.

Each model directory contains `dictionary.npz` and `info.json`; ECDL models include both sampled kernels and learned basis coefficients. These are inference-ready dictionaries, not resumable ADMM states. No historical evaluation outputs or paper-figure plotting scripts are distributed.

## Evaluate the provided dictionaries

The paper runner can evaluate the supplied dictionaries without training again. For example, evaluate the first ECDL-D4 dictionary on the MNIST test split on a CPU:

```bash
python experiments/run_paper.py evaluate --model-root pretrained/models --device cuda --eval-device cpu --dataset mnist --methods ECDL-D4 --seeds 0
```

Here, `--device cuda` identifies the **original training configuration** for locating the released ECDL models; `--eval-device cpu` controls actual evaluation. Use `--eval-device cuda` on a CUDA-enabled machine for faster convolutional evaluation. Omit `--dataset`, `--methods`, and `--seeds` to evaluate the full set across both datasets and budgets.

For a single frozen dictionary, `experiments/evaluate.py` accepts its exact directory or a JSON manifest, and offers reconstruction and equivariance tasks. It uses the native fixed-dictionary solver; use `run_paper.py` for the full paper evaluation protocol and shared Fourier solver.

```bash
python experiments/evaluate.py --manifest pretrained/mnist_ecdl_d4_seed0.json --data data/paper/mnist/test.npz --task reconstruction
```

## Train and reproduce the comparisons

The benchmark configuration is `configs/paper.json`. The runner compares BPDN, BPDN-AE, CBPDN, CBPDN-AE, ECDL-D4, and ECDL-D8 under matched learned parameter counts and matched code dimensionalities. The paper protocol uses five independent dictionary initializations.

```bash
# Inspect the configurations without training.
python experiments/run_paper.py plan

# Train and evaluate a small, separate SVF smoke experiment.
python experiments/run_paper.py all --smoke --dataset svf --device cpu --eval-device cpu

# Train the full comparisons and write new results.
python experiments/run_paper.py all --device cuda --download
```

The stages can also be run separately:

```bash
python experiments/run_paper.py prepare --download
python experiments/run_paper.py train --device cuda
python experiments/run_paper.py evaluate --device cuda --eval-device cuda
```

These commands reuse the supplied formal data splits if present. To regenerate them, use `prepare --download --data-root data/recreated` and specify the same `--data-root` on subsequent stages. The SVF data are synthetic kinematic fields, not measurements or CFD simulations.

Use `--dataset`, `--methods` or `--seeds` to select a subset. For ECDL training, `--qr-batch-size` controls the dictionary-update memory usage. SPORCO baseline training and patch evaluation operate on the CPU. The full runner reuses completed fits with matching data and settings; interrupted fits restart. New models and evaluations are written to `results/paper/` (or `--output`), separate from the provided dictionaries.

## Individual entry points

| Script | Purpose |
|---|---|
| `experiments/train_ecdl.py` | Train ECDL with configurable group and code field types |
| `experiments/train_ecdl_full_basis.py` | Train ECDL with full sampled mother-atom bases for D4/D8 |
| `experiments/train_cdl.py` | Train conventional convolutional dictionaries |
| `experiments/train_dl.py` | Train patch dictionaries |
| `experiments/evaluate.py` | Frozen-dictionary reconstruction and equivariance evaluation |
| `experiments/equivariance_trajectory.py` | Measure equivariance along sparse-coding iterations |
| `experiments/compare_fields.py` | Train and evaluate code field configurations on validation data |
| `experiments/prepare_data.py` | Prepare MNIST or local Sintel data |
| `experiments/generate_flow_fields.py` | Generate synthetic planar vector fields |
| `experiments/run_paper.py` | Run the configured MNIST/SVF training and evaluation workflow |

Each script has `--help`. For the older field-configuration comparisons, the supplied JSON configurations point to separately generated MNIST/SVF data; use `prepare_data.py mnist --download` and `generate_flow_fields.py --output data/svf --mode mixed` or provide your own matching training and validation paths in the JSON. To train an individual ECDL model on the prepared MNIST data:

```bash
python experiments/train_ecdl_full_basis.py --config configs/mnist/ecdl_d4.json --data data/paper/mnist/train.npz --seeds 0 --device auto --output dictionaries/ecdl_d4
```

The individual JSON configurations are example settings and need not match the benchmark budget; the paper runner is the source of the formal comparison configurations.

## Repository layout

```text
src/ecdl/              Numerical solvers, fields, training and evaluation
experiments/           Training, evaluation and data preparation commands
configs/               Experiment configurations
data/paper/            Prepared MNIST and SVF splits
pretrained/            Trained dictionaries and model metadata
examples/              Scalar and vector quickstart
tests/                 Numerical regression tests
docs/                  Implementation and usage documentation
rotation_equivariance.gif
```

Public signal arrays use `(N, Cs, H, W)`. The declared field representation distinguishes, for example, two scalar channels from one planar vector field. The benchmark tests reconstruction and D4-grid sparse coding, decoding and reconstruction equivariance. DL equivariance is measured in patch space. See [numerical conventions](docs/numerics.md) for solver settings and metrics.

**Documentation:** [中文运行指南](docs/使用指南.md) · [Module guide](docs/architecture.md) · [Numerical conventions](docs/numerics.md)

## License and acknowledgments

The software is distributed under the [BSD 3-Clause License](LICENSE). ECDL uses SPORCO and E2CNN; see [third-party notices](THIRD_PARTY_NOTICES.md) for attribution. The included MNIST splits are derived from the MNIST database of Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The SVF splits are generated by the supplied code.

If you use ECDL in your research, please cite the accompanying manuscript.

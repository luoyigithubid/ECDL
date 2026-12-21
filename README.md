<h1 align="center">ECDL</h1>

<h3 align="center">E(2)-Equivariant Convolutional Dictionary Learning for Unified Sparse Representation of Images and Vector Fields</h3>

<p align="center">
  Yi Luo · Dong Ji · Chang Liu · Lixin Tang
  <br>
  Northeastern University
</p>

<p align="center">
  <a href="#rotation-equivariance-in-action">Demo</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#pretrained-dictionaries">Pretrained Dictionaries</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <b>Sparse representations that respect geometry.</b><br>
  One framework for scalar images and planar vector fields.
</p>

## Rotation equivariance in action

<p align="center">
  <img src="rotation_equivariance.gif" width="100%" alt="A rotating handwritten digit and sparse activation maps for ECDL-C24 and conventional CDL">
</p>

As the input digit rotates, its sparse representation should transform predictably instead of changing arbitrarily. The 3D scatter plots show active coefficients in spatial and channel coordinates; the rightmost column shows channel-summed absolute activation maps aligned to the initial orientation. ECDL-C24 retains a comparatively stable spatial activation pattern, in contrast to conventional CDL.

This animation illustrates the geometric principle. It is not a quantitative benchmark, and angles outside the modeled rotation group are not covered by its exact symmetry; off-grid rotations involve interpolation. The experiments reported below use the dihedral groups D4 and D8.

## Why ECDL?

Convolutional dictionary learning (CDL) shares filters across spatial locations, but does not impose correspondence between filters related by other Euclidean transformations. A pattern appearing at a new orientation can therefore require separately learned parameters, and its sparse code may change in a geometrically inconsistent way.

**ECDL extends translation symmetry to planar Euclidean symmetries.** It learns a dictionary whose kernels respect the transformation laws of both the input and code fields. The same model can represent ordinary images, where values are scalars, and velocity or displacement fields, where the vector components also transform.

<p align="center">
  <img src="assets/dictionary_models.png" width="100%" alt="Comparison of patch dictionary learning, conventional convolutional dictionary learning, and equivariant convolutional dictionary learning">
</p>

*From patchwise coding (DL), to translation-equivariant coding (CDL), to representation-constrained dictionary learning (ECDL). Figure 2 of the manuscript.*

## Method

The key idea is to learn not arbitrary convolution kernels, but coefficients of a basis of **group-equivariant convolution kernels**. For the planar motion group $G=\mathbb{R}^2\rtimes H$, with $H\leq \mathrm{O}(2)$, the model distinguishes the prescribed transformations of signal values and code values. The field types and their multiplicities can be configured independently, much like choosing feature types in equivariant networks.

ECDL combines three components:

- **Representation-constrained dictionaries.** Steerable kernel bases enforce the required transformation laws and tie coefficients across symmetry-related filters.
- **Field-aware sparse coding.** Invariant sparsity penalties account for the representation of the codes, rather than treating all channels as independent scalars.
- **Constrained dictionary learning.** An atom-wise Gram-based normalization controls scaling ambiguity. Alternating ADMM updates learn the codes and basis coefficients, using block Householder QR for the dictionary least-squares subproblem.

### From equivariant decoding to invariant learning

For a fixed dictionary, let $A$ denote its decoding operator, $T_s(g)$ and $T_z(g)$ the group actions on signals and codes, and $R$ the sparsity penalty. The two compatibility conditions are

$$
A T_z(g)=T_s(g) A,\qquad R(T_z(g)z)=R(z).
$$

Under the hypotheses in the manuscript, these conditions are necessary and sufficient for invariance of the sparse coding objective and imply equivariance of the optimal-code set. The manuscript also establishes an equivariant minimum-norm selection when optimal codes are nonunique, reconstruction equivariance with a unique optimal reconstruction under the discrete assumptions, an error bound for inexact inference, and invariance of the reduced dictionary-learning objective to independent transformations of the training samples.

The exact discrete guarantees apply to actions preserving the sampling grid, kernel support, and boundary conditions; for D8 models, the grid-preserving D4 subgroup satisfies these conditions, while other actions require resampling.

## Results

The manuscript evaluates both randomly transformed MNIST digits and synthetic vector fields (SVF) using five independent dictionary initializations. The experiments distinguish **parameter efficiency** from **code dimensionality**, so reconstruction quality and geometric consistency are not conflated.

### Learned dictionaries

<p align="center">
  <img src="assets/learned_dictionaries.png" width="100%" alt="Learned scalar and vector-valued convolutional kernels for CDL, CDL with atom expansion, ECDL-D4, and ECDL-D8">
</p>

*Learned filters at matched code dimensionality (Figure 5 of the manuscript). Each row of CDL-AE and ECDL-D4 corresponds to one D4 orbit; pairs of rows form D8 orbits for ECDL-D8. In vector fields, the orbit acts on both spatial positions and vector components. ECDL learns symmetry-related filters jointly with the sparse codes rather than expanding independently trained prototypes after training.*

### Parameter efficiency

At equal numbers of learned dictionary parameters (392 on MNIST and 1,936 on SVF), ECDL-D4 improves MNIST PSNR by **2.56 dB** over convolutional atom expansion at the same code dimensionality. ECDL-D8 uses the same learned parameter budget with more deployed code maps.

| Method | Code maps | MNIST PSNR ↑ (dB) | MNIST SSIM ↑ | SVF EPE ↓ | SVF relative L2 ↓ (%) |
|:--|--:|--:|--:|--:|--:|
| CBPDN | 8 | 39.46 ± 0.17 | 0.99324 | 0.011469 | 1.3920 |
| CBPDN-AE | 64 | 42.37 ± 0.18 | 0.99705 | 0.008757 | 1.0499 |
| **ECDL-D4** | 64 | 44.93 ± 0.17 | **0.99843** | 0.009104 | 1.0525 |
| **ECDL-D8** | 128 | **45.49 ± 0.42** | 0.99790 | **0.008728** | **1.0063** |

*Selected convolutional methods from Table II of the manuscript. All metrics are means over five initializations; PSNR is shown with its sample standard deviation. The full uncertainty statistics and patch-based baselines are reported in the manuscript. EPE is endpoint error in the experiment's normalized velocity units, and AE denotes atom expansion.*

### Geometric consistency

- At matched parameter counts and code dimensionality, ECDL-D4 reduces mean SVF sparse coding equivariance error (SCEE) by approximately **80%**, and reconstruction equivariance error (REE) by approximately **67%**, relative to CBPDN-AE.
- At matched code dimensionality, ECDL-D4 learns only **one-eighth** as many dictionary parameters as unconstrained CBPDN, while improving mean MNIST PSNR from 42.92 to 44.93 dB.
- In the training-reorientation experiment, independent D4 transformations of the training samples produce median changes in the coding objective of **0.0043% on MNIST** and **0.042% on SVF** for ECDL-D4, compared with 0.754% and 0.504%, respectively, for CBPDN.

These results support the joint learning of symmetry-related filters and sparse codes. They do not imply that higher symmetry always improves reconstruction: the chosen group, code dimensionality, and parameter budget all matter.

## Getting started

### Installation

The released implementation uses Python 3.10–3.12, PyTorch, NumPy, SPORCO (baseline solvers), and E2CNN (steerable kernel bases).

Clone the repository and install it:

```bash
git clone https://github.com/luoyigithubid/ECDL.git
cd ECDL
python -m pip install -e ".[test]"
```

If PyTorch is not installed, install the build appropriate for your system first. For CPU:

```bash
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
```

The original experiments used PyTorch 2.2.2, NumPy 1.26.4, SPORCO 0.2.1 and E2CNN 0.2.3. An existing compatible CUDA environment can be reused.

### Quickstart

Run small scalar and vector-field examples without downloading a dataset:

```bash
python examples/quickstart.py
python examples/quickstart.py --vector
python -m pytest -q
```

## Pretrained dictionaries

The repository includes **70 trained dictionaries** (35 for MNIST and 35 for SVF), corresponding to the formal comparison configurations and five independent initializations. They are organized in [pretrained/models](pretrained/models/) alongside [the model guide](pretrained/README.md).

Each saved model contains the dictionary arrays and metadata (`dictionary.npz` and `info.json`), including the sampled kernels and, for ECDL, the learned basis coefficients. The prepared data splits are available in [data/paper](data/paper/). These dictionaries support frozen-dictionary inference and evaluation without retraining; they do not include resumable optimizer states.

To evaluate the first released ECDL-D4 initialization on MNIST using a CPU:

```bash
python experiments/run_paper.py evaluate --model-root pretrained/models --device cuda --eval-device cpu --dataset mnist --methods ECDL-D4 --seeds 0
```

Here, `--device cuda` identifies the original training configuration of the saved dictionary, whereas `--eval-device cpu` specifies the actual evaluation device. A compatible GPU can be used by changing the latter to `cuda`.

For a standalone frozen-dictionary reconstruction evaluation (native solver):

```bash
python experiments/evaluate.py --manifest pretrained/mnist_ecdl_d4_seed0.json --data data/paper/mnist/test.npz --task reconstruction
```

Omit the dataset, method and seed selectors in the paper runner to evaluate the full released set. New evaluation outputs are generated locally, rather than distributed in the repository.

## Train and reproduce the comparisons

The formal protocol is configured in [configs/paper.json](configs/paper.json). It compares BPDN, BPDN-AE, CBPDN, CBPDN-AE, ECDL-D4 and ECDL-D8, at matched parameter counts and matched code dimensionalities.

```bash
# Inspect planned configurations and budgets.
python experiments/run_paper.py plan

# Quick CPU smoke experiment on synthetic vector fields.
python experiments/run_paper.py all --smoke --dataset svf --device cpu --eval-device cpu

# Train and evaluate the full MNIST and SVF comparisons.
python experiments/run_paper.py all --device cuda --download
```

The stages can also be run independently:

```bash
python experiments/run_paper.py prepare --download
python experiments/run_paper.py train --device cuda
python experiments/run_paper.py evaluate --device cuda --eval-device cuda
```

The prepared data are reused if available. Use `--dataset`, `--methods`, and `--seeds` to run selected comparisons. `--qr-batch-size` controls ECDL's dictionary-update memory use. Baseline training and patch evaluation use the CPU. New model and evaluation outputs are written to `results/paper/` or the specified `--output` directory.

To regenerate the formal data splits, execute the prepare stage with a new `--data-root`, and pass that same root to subsequent stages. Raw MNIST IDX files can be downloaded as needed. SVF is generated by the supplied code; it is synthetic kinematic data rather than measured or CFD-simulated flow.

<details>
<summary><b>Individual training, evaluation and data-preparation commands</b></summary>

| Entry point | Purpose |
|:--|:--|
| `experiments/train_ecdl.py` | Configurable ECDL training |
| `experiments/train_ecdl_full_basis.py` | Full sampled mother-atom bases for D4/D8 |
| `experiments/train_cdl.py` | Conventional CDL training |
| `experiments/train_dl.py` | Patch-based DL training |
| `experiments/evaluate.py` | Frozen-dictionary reconstruction and equivariance |
| `experiments/equivariance_trajectory.py` | Equivariance during iterative sparse inference |
| `experiments/compare_fields.py` | Training and validation of field configurations |
| `experiments/prepare_data.py` | MNIST and local Sintel preparation |
| `experiments/generate_flow_fields.py` | Synthetic planar vector-field generation |
| `experiments/run_paper.py` | Formal training and evaluation workflow |

Each script supports `--help`. To train a single model:

```bash
python experiments/train_ecdl_full_basis.py --config configs/mnist/ecdl_d4.json --data data/paper/mnist/train.npz --seeds 0 --device auto --output dictionaries/ecdl_d4
```

The individual JSON files are example configurations rather than the formal comparison budgets. For field-comparison scripts, separately prepare the training and validation data referenced by their JSON files or supply corresponding paths. Public signal arrays use `(N, Cs, H, W)`; the representation distinguishes, for example, two scalar channels from a planar vector field.

</details>

## Repository layout

```text
ECDL/
├── assets/               Selected manuscript figures for this README
├── configs/              Experiment configurations
├── data/paper/           Prepared MNIST and SVF data
├── examples/             Scalar and vector quickstart
├── experiments/          Training, evaluation and data preparation
├── pretrained/           Trained dictionaries and model metadata
├── src/ecdl/             Core numerical implementation
├── tests/                Numerical regression tests
├── rotation_equivariance.gif
├── LICENSE
└── README.md
```

## Citation

If ECDL is useful in your research, please cite the accompanying manuscript:

```bibtex
@misc{luo2026ecdl,
  title  = {{E(2)}-Equivariant Convolutional Dictionary Learning for
            Unified Sparse Representation of Images and Vector Fields},
  author = {Luo, Yi and Ji, Dong and Liu, Chang and Tang, Lixin},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

The software is distributed under the [BSD 3-Clause License](LICENSE). ECDL uses SPORCO and E2CNN; see [third-party notices](THIRD_PARTY_NOTICES.md). The included MNIST splits are derived from the MNIST database of Yann LeCun, Corinna Cortes and Christopher J. C. Burges; SVF samples are generated by the supplied code.

# Numerical conventions

## Paper protocol

- **Full basis.** A regular code field contains a mother atom and its group views. At support `k × k` with `Cs` signal channels, the full basis has `k² × Cs` directions per mother. Candidates come from sampled E2CNN radial-angular kernels. Pivoted QR selects columns on the identity view, and a second QR orthonormalizes the complete sampled orbit in its normalized Gram norm. Full rank is checked on the resulting float32 identity view. For D8 the selected continuous basis fixes the off-grid views once the mother is specified. Arbitrary independent values on the additional rotated grid points would define a larger sampled kernel space.
- **Frozen coding.** The paper runner uses one Fourier ADMM implementation for all convolutional methods, with the same lambda, fixed rho, and relative primal-dual gap target. Each run records the fraction of solves meeting the target and the fraction hitting the iteration cap. Patch BPDN uses SPORCO with its residual-based stopping rule. The original native frozen evaluators remain available via `experiments/evaluate.py`.
- **SVF pose.** Streamfunctions and potentials are evaluated at pulled-back coordinates before taking finite differences on the observation grid. A reflection changes the sign of the streamfunction term and reorients the background velocity. Canonical component scales are shared by both views. All three stored splits use a common scale fitted on the posed training fields.

## Arrays and fields

Public signals are `N,Cs,H,W`. DL dictionaries are `(H*W*Cs,Cz)` and each patch is flattened in C-order from `(Cs,H,W)`. CDL/ECDL dictionaries are `(H,W,Cs,Cz)`. Internal SPORCO layouts are converted only at the solver boundary.

`dictionary_size=[H,W,Cs]` uses the number of scalar signal components, not code fields. `code_channels=Cz` counts scalar code components. `complete_atoms` counts ECDL fields. `learnable_parameters` is the actual expansion dimension for ECDL, and the dense dictionary entry count for DL/CDL.

Fields are ordered. A scalar channel is trivial; a physical Cartesian vector is dihedral/O2 irrep `[1,1]`. Coordinates are x-right/y-up; image rows increase downwards. All dihedral spaces use reflection axis 0 (the x axis). Sintel's down-positive v component is negated at loading; plots reverse that sign when drawing image arrows.

## Synthesis and phase

CDL uses ordinary convolution. ECDL uses the existing correlation convention, with conjugated sampled dictionary in the Fourier synthesis. Support is odd and square for convolutional models, with periodic boundaries.

The code returned to evaluation is filter-centred: CDL rolls its internal map by `+(k//2)` on both axes, ECDL by `-(k//2)`. Decoding applies the inverse roll. A regression test compares public decoding against each solver's own synthesis for scalar and multi-channel arrays.

## Complete-atom constraint

The retained original normalization is

\[
\|D_j\|_{\mathrm{atom}}^2=\frac{1}{c_j}\sum_i\|D_{ij}\|_F^2
=w_j^\mathsf{T}G_jw_j\le1.
\]

This is dimension-normalized by the code field size. The Gram matrix uses the actual sampled basis and need not be diagonal. `constraints.py` diagonalizes it once and projects through a scalar multiplier found by bisection to the configured tolerance. A feasible point is unchanged; the method does not force every ADMM iterate onto the boundary. Initialization radially puts nonzero atoms on the boundary.

Field-pair blocks with no sampled basis contribute zero and are skipped. A complete code-field atom with no basis is rejected. Independent SLSQP and direct sampled-kernel checks cover projection and norm consistency.

## Penalty and density

Each 2D irreducible field has an l2 norm at each pixel; other supported fields use componentwise absolute values. The common experiment interface uses unit penalty weights and signed codes. For density, every 2D irrep contributes one norm, while every component of regular/1D fields contributes one scalar absolute value. Density is the fraction above the recorded absolute threshold, default `1e-6`.

Regular fields are treated componentwise for the penalty and density because their group action is a permutation. They are not changed into trivial representations. A D8 field that becomes reducible under D4 restriction still uses the original D8 penalty/grouping during evaluation.

Matching channels or learned parameters does not automatically match the entire regularization objective. Lambda should be selected on validation data under the stated comparison setting. Training lambda and frozen-coding lambda are recorded independently.

## Equivariance

Let `C` be fixed-dictionary sparse coding and `D` synthesis. For original code `z=C(s)`, the evaluator compares

- SCEE: `C(Ts s)` and `Tz C(s)`;
- DEE: `D(Tz z)` and `Ts D(z)`;
- REE: `D(C(Ts s))` and `Ts D(C(s))`.

All three use `norm(a-b)/max(norm(a),norm(b),1e-12)`, a symmetric relative l2 normalization. DEE is evaluated on the observed sparse codes; it is not an operator norm or a numerical proof for all possible codes.

DL transforms each nonoverlapping patch separately, uses identity action on code vectors and does not reassemble for these metrics. CDL transforms code positions with trivial fibre action and unchanged channel indices. ECDL uses its declared spatial and fibre actions. The table retains `domain=patch` or `image`.

The common test group is D4 (8 elements, 7 tested). D8 has 16 elements. E2CNN's subgroup map embeds D4 rotation index r into D8 index 2r. Testing does not replace the original FieldType passed to ECSC. D4 image operations preserve the square grid; D8 45-degree operations and arbitrary mosaic angles involve interpolation. No strict off-grid equivariance is claimed.

Optional objective gap compares the objective values of transformed original codes and newly solved transformed codes, evaluated on the same transformed signal, with absolute difference divided by `max(abs(reference_objective),1e-12)`. This is a diagnostic between two numerical solutions, not a certified suboptimality bound. Solvers start from zero and use the recorded stopping settings. A large SCEE can reflect different near-minimizers. The original and transformed iteration-limit flags remain in the CSV.

## Reconstruction and aggregation

DL patches are reassembled before image PSNR/SSIM. Scalar scores use a fixed `data_range`, and reconstructions are not clipped. Multi-scalar SSIM averages channels. Vector EPE is the average endpoint distance after restoring the common physical scale; vector inputs do not receive image PSNR/SSIM by default.

Masks affect reconstruction scores only. SSIM uses windows fully contained in valid pixels; if no such window exists it raises an error. Fixed-D inference still uses an unmasked quadratic fidelity on finite arrays. The full-grid equivariance script rejects partially valid masks.

Raw rows preserve sample, patch and group-element identifiers. Aggregation averages within each original sample, then within each run, then across independent training seeds. Sample SD and variance use `ddof=1`; they are left blank for one seed. Repeated saves or repeated evaluations of the same seed are not additional repetitions.

## Compute and reproducibility

The dictionary update reduces blocks of the augmented least-squares design using Householder QR, then solves the resulting coefficient-space triangular system. `BatchSize` controls QR block memory, not stochastic training. Avoid assuming that a small sampled kernel implies a small coefficient-space system. Run a pilot configuration before a full five-seed sweep.

Model files record package versions, training options, radial sampling rules, actual dimensions, normalization and physical fields. They restore D and w, but not ADMM dual variables or a mid-training random state. Exact bitwise equality across hardware is not promised. The test report states the environment actually exercised.

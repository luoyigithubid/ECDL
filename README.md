# ECDL · Equivariant Convolutional Dictionary Learning

Changes in input orientation should induce predictable changes in a sparse representation. **Equivariant Convolutional Dictionary Learning (ECDL)** extends convolutional dictionary learning with group-structured filters so that sparse codes and their reconstructions transform consistently under the modeled geometric transformations. By sharing learnable parameters across filters related by symmetry, ECDL can represent multiple orientations with fewer independent parameters.

## Rotation equivariance demo

<p align="center">
  <img src="assets/rotation_equivariance.gif"
       alt="A rotating handwritten digit 6, with 3D sparse codes and channel-summed activation maps for ECDL-C24 and conventional CDL"
       width="100%">
</p>

A handwritten **6** rotates continuously. ECDL-C24 and conventional CDL each encode the same input using **48 channels**. The 3D scatter plots show the spatial locations and channels of active coefficients. The heatmaps sum the absolute coefficients across channels, using a common color scale across both methods and all frames.

**Watch the rightmost column.** It rotates each heatmap back to the input's initial orientation. The spatial activation pattern of ECDL-C24 stays comparatively stable after alignment, while that of conventional CDL changes more visibly.

The channel sum is unchanged by a permutation of the code channels. It therefore shows how the **spatial distribution** of activation changes with input orientation. The 3D scatter plots retain the channel coordinates. The continuous sweep includes angles between the 24 modeled rotations, and rotations off the pixel grid require interpolation.

## Method

ECDL extends convolutional dictionary learning to symmetry groups of the form \(\mathbb{R}^2 \rtimes H\), where \(H\) specifies the rotations and, when included, reflections of interest.

- **Structured dictionaries.** Basis expansions enforce the transformation laws of the convolutional filters and tie parameters across symmetry-related orientations.
- **Sparse coding and reconstruction.** The dictionary structure gives sufficient conditions for geometric consistency of the sparse coding and reconstruction maps.
- **Scalar and vector fields.** The same formulation handles images and planar vector fields by specifying how their values transform under the group action.

## Reproduce the demo

From the repository root, run the following in the ECDL Python environment. If MNIST is missing, `--download` allows the script to fetch it.

```bash
python experiments/ecdl_c24_animation.py --download --output outputs/c24_animation
```

The animation is written to `outputs/c24_animation/rotation_equivariance.gif`. To display a regenerated version in this README, copy it to `assets/rotation_equivariance.gif`.

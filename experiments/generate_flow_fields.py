"""Generate diverse synthetic planar velocity fields for DL/CDL experiments.

Requirements: Python >= 3.9, numpy, matplotlib. No PyTorch or CFD package.

Example:
    python experiments/generate_flow_fields.py --output data/synthetic_flows
    python experiments/generate_flow_fields.py --mode mixed --random-pose --output data/svf_pose

Outputs:
    train.npz, validation.npz, test.npz, info.json, preview.png, preview.pdf
    signals: float32, (N, 2, H, W); channels are u (right) and v (up).
    sample_ids: unique identifiers; flow_types: names of the flow families.

These are random kinematic fields, not Navier--Stokes solutions or measurements.
All samples are generated separately, with no trajectories or reused rotations.
The finite square is an open observation window; no wall or periodic boundary
condition is imposed. Units are nondimensional. The data seed is
independently of dictionary-training seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np


INCOMPRESSIBLE_FAMILIES = [
    "vortex", "vortex_pair", "shear_jet", "strain", "multiscale", "mixed"
]
DIVERGENT_FAMILIES = ["spiral", "source_sink"]
TITLES = {
    "vortex": "Vortex",
    "vortex_pair": "Vortex pair",
    "shear_jet": "Shear / jet",
    "strain": "Strain + rotation",
    "multiscale": "Multiscale flow",
    "mixed": "Mixed structures",
    "spiral": "Spiral flow",
    "source_sink": "Sources / sinks",
}


def make_grid(size):
    """Return Cartesian coordinates with row zero at the TOP of the image.

    x increases to the right, y increases upwards. A positive v means upward
    motion even though image row indices increase downwards.
    """
    axis = np.linspace(-0.5, 0.5, size, dtype=np.float64)
    x, y = np.meshgrid(axis, axis[::-1])
    return x, y, float(axis[1] - axis[0])


def gradient_xy(array, spacing):
    """Differentiate in physical x and y, accounting for descending rows."""
    dx = np.gradient(array, spacing, axis=-1, edge_order=2)
    dy = np.gradient(array, -spacing, axis=-2, edge_order=2)
    return dx, dy


def stream_velocity(psi, spacing):
    """Discrete curl: (u, v) = (dpsi/dy, -dpsi/dx)."""
    dx, dy = gradient_xy(psi, spacing)
    return np.stack([dy, -dx])


def vector_rms(velocity):
    """RMS vector magnitude; never normalize u and v separately."""
    return float(np.sqrt(np.mean(np.sum(velocity * velocity, axis=0))))


def local_potential(x, y, rng, min_scale, max_scale, center=None):
    """A rotated elliptical potential with one of three smooth radial profiles.

    Profile diversity avoids making every structure a Gaussian template.
    This potential can be used as either a streamfunction or a scalar potential.
    """
    if center is None:
        center = rng.uniform(-0.38, 0.38, size=2)
    sx = float(rng.uniform(min_scale, max_scale))
    sy = float(np.clip(sx * rng.uniform(0.6, 1.6), min_scale, max_scale))
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    a = (x - center[0]) * np.cos(angle) + (y - center[1]) * np.sin(angle)
    b = -(x - center[0]) * np.sin(angle) + (y - center[1]) * np.cos(angle)
    radius_squared = (a / sx) ** 2 + (b / sy) ** 2
    profile = str(rng.choice(["gaussian", "algebraic", "super_gaussian"]))
    algebraic_power = None
    if profile == "gaussian":
        value = np.exp(-0.5 * radius_squared)
    elif profile == "algebraic":
        algebraic_power = float(rng.uniform(0.8, 1.8))
        value = (1.0 + radius_squared) ** (-algebraic_power)
    else:
        value = np.exp(-0.5 * radius_squared ** 2)
    strength = float(rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0]))
    value = strength * np.sqrt(sx * sy) * value
    recipe = {
        "center": [float(center[0]), float(center[1])],
        "widths": [sx, sy], "angle": angle,
        "profile": profile, "algebraic_power": algebraic_power,
        "strength": strength,
    }
    return value, recipe


def vortex_potential(x, y, rng, args, count):
    """Sum independently positioned, shaped and signed local structures."""
    psi = np.zeros_like(x)
    recipes = []
    for _ in range(count):
        value, recipe = local_potential(x, y, rng, args.min_scale, args.max_scale)
        psi += value
        recipes.append(recipe)
    return psi, {"structures": recipes}


def pair_potential(x, y, rng, args):
    """Two nearby vortices, with opposite or equal circulation signs."""
    center = rng.uniform(-0.18, 0.18, size=2)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    separation = rng.uniform(0.14, 0.38)
    offset = 0.5 * separation * np.array([np.cos(angle), np.sin(angle)])
    first, recipe1 = local_potential(
        x, y, rng, args.min_scale, args.max_scale, center - offset
    )
    second, recipe2 = local_potential(
        x, y, rng, args.min_scale, args.max_scale, center + offset
    )
    opposite = bool(rng.random() < 0.75)
    sign = -1.0 if opposite else 1.0
    if np.sign(recipe2["strength"]) != sign * np.sign(recipe1["strength"]):
        second = -second
        recipe2["strength"] = -recipe2["strength"]
    return first + second, {"opposite_circulation": opposite,
                            "structures": [recipe1, recipe2]}


def shear_potential(x, y, rng, args):
    """A randomly oriented smooth shear layer or a finite-width jet."""
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    offset = float(rng.uniform(-0.2, 0.2))
    width = float(rng.uniform(args.min_scale, args.max_scale))
    q = (x * np.cos(angle) + y * np.sin(angle) - offset) / width
    kind = str(rng.choice(["shear", "jet"]))
    sign = float(rng.choice([-1.0, 1.0]))
    if kind == "shear":
        psi = sign * width * (np.logaddexp(q, -q) - np.log(2.0))
    else:
        psi = sign * width * np.tanh(q)
    return psi, {"kind": kind, "angle": angle, "offset": offset,
                 "width": width, "sign": sign}


def strain_potential(x, y, rng):
    """An incompressible linear strain field plus solid-body rotation."""
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    center = rng.uniform(-0.25, 0.25, size=2)
    a = (x - center[0]) * np.cos(angle) + (y - center[1]) * np.sin(angle)
    b = -(x - center[0]) * np.sin(angle) + (y - center[1]) * np.cos(angle)
    strain = float(rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0]))
    rotation = float(rng.uniform(-0.8, 0.8))
    psi = strain * a * b - 0.5 * rotation * (a * a + b * b)
    return psi, {"angle": angle, "center": center.tolist(),
                 "strain": strain, "rotation": rotation}


def wave_potential(x, y, rng, args):
    """Random smooth Fourier modes, sometimes modulated by a broad envelope.

    Wavelength, orientation, phase and spectral decay are sampled independently.
    This is a random spatial field, not a claim of developed physical turbulence.
    """
    count = int(rng.integers(12, 29))
    cutoff = min(6.0, (args.size - 1) / 10.0)
    decay = float(rng.uniform(0.4, 1.4))
    psi = np.zeros_like(x)
    modes = []
    for _ in range(count):
        frequency = float(np.exp(rng.uniform(np.log(0.8), np.log(cutoff))))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amplitude = float(rng.normal() / (2.0 * np.pi * frequency ** (1.0 + decay)))
        q = x * np.cos(angle) + y * np.sin(angle)
        psi += amplitude * np.cos(2.0 * np.pi * frequency * q + phase)
        modes.append([frequency, angle, phase, amplitude])
    envelope = None
    if rng.random() < 0.5:
        center = rng.uniform(-0.25, 0.25, size=2)
        width = float(rng.uniform(0.25, 0.6))
        psi *= np.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / (2.0 * width ** 2))
        envelope = {"center": center.tolist(), "width": width}
    return psi, {"spectral_decay": decay, "modes": modes, "envelope": envelope}


def normalize_potential(psi, spacing):
    """Give a component unit velocity RMS before assigning mixture weights."""
    canonical = psi[0] if psi.ndim == 3 else psi
    rms = vector_rms(stream_velocity(canonical, spacing))
    if not np.isfinite(rms) or rms < 1e-12:
        raise ValueError("A sampled component has negligible or nonfinite velocity.")
    return psi / rms


def make_sample(family, rng, args, x, y, spacing, pose=None):
    """Construct one new field; return float64 velocity and its parameters."""
    if pose is not None:
        angle, reflected = pose
        cosine, sine = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        parity = -1.0 if reflected else 1.0
        motion = np.array([[cosine, -parity * sine], [sine, parity * cosine]])
        # Evaluate the same potentials at x and Q.T @ x. The first view
        # supplies normalization constants for both, even on a square window.
        x, y = (np.stack((x, motion[0, 0] * x + motion[1, 0] * y)),
                np.stack((y, motion[0, 1] * x + motion[1, 1] * y)))
    phi = np.zeros_like(x)
    recipe = {"family": family}
    if family == "vortex":
        psi, recipe["main"] = vortex_potential(x, y, rng, args, 1)
    elif family == "vortex_pair":
        psi, recipe["main"] = pair_potential(x, y, rng, args)
    elif family == "shear_jet":
        psi, recipe["main"] = shear_potential(x, y, rng, args)
    elif family == "strain":
        psi, recipe["main"] = strain_potential(x, y, rng)
    elif family == "multiscale":
        psi, recipe["main"] = wave_potential(x, y, rng, args)
    elif family == "mixed":
        psi = np.zeros_like(x)
        count = int(rng.integers(2, 7))
        parts = [vortex_potential(x, y, rng, args, count),
                 shear_potential(x, y, rng, args),
                 strain_potential(x, y, rng),
                 wave_potential(x, y, rng, args)]
        weights = rng.uniform(0.2, 1.0, size=len(parts))
        weights /= weights.sum()
        recipe["parts"] = []
        for weight, (part, parameters) in zip(weights, parts):
            psi += weight * normalize_potential(part, spacing)
            recipe["parts"].append({"weight": float(weight), "parameters": parameters})
    elif family == "spiral":
        psi, parameters = local_potential(x, y, rng, args.min_scale, args.max_scale)
        # Sharing the center creates inward/outward spiralling around an eddy.
        phi, potential_parameters = local_potential(
            x, y, rng, args.min_scale, args.max_scale, parameters["center"]
        )
        recipe["main"] = parameters
        recipe["potential"] = potential_parameters
    elif family == "source_sink":
        psi, recipe["main"] = wave_potential(x, y, rng, args)
        phi, recipe["potential"] = vortex_potential(x, y, rng, args, int(rng.integers(2, 6)))
    else:
        raise ValueError("Unknown family: " + family)

    psi = normalize_potential(psi, spacing)
    # A weak, structured perturbation in ALL families; it remains divergence-free.
    perturbation, recipe["perturbation"] = wave_potential(x, y, rng, args)
    perturbation_weight = float(rng.uniform(0.03, args.perturbation))
    psi += perturbation_weight * normalize_potential(perturbation, spacing)
    recipe["perturbation_weight"] = perturbation_weight
    velocity = stream_velocity(psi, spacing)
    if pose is not None:
        # The streamfunction is a pseudoscalar under a reflection.
        velocity[:, 1] *= parity
    if family in DIVERGENT_FAMILIES:
        dx, dy = gradient_xy(phi, spacing)
        potential_velocity = np.stack([dx, dy])
        canonical = potential_velocity[:, 0] if pose is not None else potential_velocity
        potential_velocity /= vector_rms(canonical)
        weight = float(rng.uniform(0.3, 0.8) if family == "spiral" else rng.uniform(0.8, 1.8))
        velocity += weight * potential_velocity
        recipe["potential_weight"] = weight
    # Random amplitudes retain between-sample magnitude variation.
    amplitude = float(np.exp(rng.uniform(np.log(0.5), np.log(1.5))))
    canonical = velocity[:, 0] if pose is not None else velocity
    velocity *= amplitude / vector_rms(canonical)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    background = amplitude * float(rng.uniform(0.0, args.background))
    drift = background * np.array([np.cos(angle), np.sin(angle)])
    if pose is not None:
        velocity = velocity[:, 1]
        drift = motion @ drift
        recipe["pose"] = {"angle_degrees": pose[0], "reflection": pose[1]}
    velocity += drift[:, None, None]
    recipe["shape_rms_amplitude"] = amplitude
    recipe["background"] = {"magnitude": background, "angle": angle}
    return velocity, recipe


def field_diagnostics(velocity, spacing):
    """Use the same physical derivatives as in the generating construction."""
    du_dx, du_dy = gradient_xy(velocity[0].astype(np.float64), spacing)
    dv_dx, dv_dy = gradient_xy(velocity[1].astype(np.float64), spacing)
    divergence = du_dx + dv_dy
    vorticity = dv_dx - du_dy
    derivative_rms = np.sqrt(np.mean(du_dx ** 2 + du_dy ** 2 + dv_dx ** 2 + dv_dy ** 2))
    return {
        "vector_rms": vector_rms(velocity),
        "max_speed": float(np.hypot(velocity[0], velocity[1]).max()),
        "relative_divergence_rms": float(np.sqrt(np.mean(divergence ** 2)) / max(derivative_rms, 1e-12)),
        "vorticity_rms": float(np.sqrt(np.mean(vorticity ** 2))),
    }


def generate_split(name, split_index, count, families, args, x, y, spacing):
    """Generate a balanced mixture using a separate RNG stream per sample.

    Streams depend on (sample index, split index, data seed). Increasing one
    split's size does not change the raw fields in the other splits.
    """
    signals = np.empty((count, 2, args.size, args.size), dtype=np.float32)
    sample_ids, flow_types, recipes = [], [], []
    for index in range(count):
        family = families[index % len(families)]
        rng = np.random.default_rng([index, split_index, args.seed])
        pose = None
        if args.random_pose:
            pose_rng = np.random.default_rng([index, split_index, args.seed, 1])
            pose = float(pose_rng.uniform(0.0, 360.0)), bool(pose_rng.integers(2))
        velocity, recipe = make_sample(family, rng, args, x, y, spacing, pose=pose)
        signals[index] = velocity
        sample_id = "%s:%s:%06d" % (name, family, index)
        sample_ids.append(sample_id)
        flow_types.append(family)
        recipe.update({"sample_id": sample_id,
                       "rng_key": [index, split_index, args.seed]})
        recipes.append(recipe)
    return signals, np.asarray(sample_ids), np.asarray(flow_types), recipes


def plot_preview(signals, flow_types, output, count, spacing):
    """Use a shared color scale and a clearly marked per-panel arrow scale.

    The shared 98th-percentile color limit makes distributed structures visible;
    the colorbar extension marks speeds above this limit. Velocity data are NOT
    clipped. Arrow lengths are comparable within, but not across, panels.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Show one example per family first, then additional independent examples.
    chosen, seen = [], set()
    for index, family in enumerate(flow_types):
        if family not in seen:
            chosen.append(index)
            seen.add(family)
    chosen += [i for i in range(len(signals)) if i not in chosen]
    chosen = chosen[:min(count, len(signals))]
    columns = min(4, len(chosen))
    rows = (len(chosen) + columns - 1) // columns
    x, y, _ = make_grid(signals.shape[-1])
    speed = np.hypot(signals[chosen, 0], signals[chosen, 1])
    speed_max = max(float(np.percentile(speed, 98)), 1e-12)
    step = max(1, signals.shape[-1] // 10)
    subset = (slice(step // 2, None, step), slice(step // 2, None, step))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 9})
    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.0 * rows),
                             squeeze=False, constrained_layout=True)
    for panel, index in enumerate(chosen):
        ax = axes.ravel()[panel]
        u, v = signals[index]
        arrow_speed = max(float(np.percentile(np.hypot(u, v), 95)), 1e-12)
        image = ax.imshow(np.hypot(u, v), origin="upper", cmap="jet",
                          extent=[-0.5 - spacing / 2, 0.5 + spacing / 2,
                                  -0.5 - spacing / 2, 0.5 + spacing / 2],
                          vmin=0, vmax=speed_max, interpolation="none")
        ax.quiver(x[subset], y[subset], u[subset], v[subset],
                  angles="xy", scale_units="xy", scale=arrow_speed / 0.085,
                  color="white", edgecolor="#263238", linewidth=0.25,
                  width=0.005, headwidth=3.4, pivot="mid")
        ax.set_title(TITLES[str(flow_types[index])] + "  [%d]" % index)
        ax.set_aspect("equal")
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_yticks([-0.5, 0, 0.5])
    for ax in axes.ravel()[len(chosen):]:
        ax.set_visible(False)
    colorbar = fig.colorbar(image, ax=list(axes.ravel()), shrink=0.85, pad=0.02, extend="max")
    colorbar.set_label("Normalized speed")
    fig.supxlabel("x right, y up. Shared color scale; saturated above the 98th percentile.\n"
                  "Arrow length scaled per panel to show local structure.", fontsize=10)
    fig.savefig(output / "preview.png", dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output / "preview.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="data/synthetic_flows")
    parser.add_argument("--size", type=int, default=64, help="Square grid size; minimum 24.")
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--val", type=int, default=32)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--seed", type=int, default=666666, help="Data seed, separate from model seeds.")
    parser.add_argument("--mode", choices=["incompressible", "mixed"], default="incompressible",
                        help="mixed also includes spiral and source/sink fields with nonzero in-plane divergence.")
    parser.add_argument("--min-scale", type=float, default=0.06, help="Minimum local width as a fraction of domain side.")
    parser.add_argument("--max-scale", type=float, default=0.24)
    parser.add_argument("--perturbation", type=float, default=0.25, help="Maximum structured perturbation weight; >= 0.03.")
    parser.add_argument("--background", type=float, default=0.2, help="Maximum uniform-flow magnitude / shape RMS.")
    parser.add_argument("--preview-count", type=int, default=128)
    parser.add_argument("--no-preview", action="store_true", help="Generate NPZ/JSON without importing matplotlib.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--random-pose", action="store_true",
        help="Draw a continuous rotation and optional reflection before sampling each field.",
    )
    args = parser.parse_args(argv)
    if args.size < 24 or min(args.train, args.val, args.test) < 1 or args.seed < 0:
        parser.error("Use size >= 24, positive split counts, and a nonnegative seed.")
    values = [args.min_scale, args.max_scale, args.perturbation, args.background]
    if not all(np.isfinite(value) for value in values):
        parser.error("All numeric generation settings must be finite.")
    if not 0 < args.min_scale < args.max_scale <= 0.5:
        parser.error("Use 0 < min-scale < max-scale <= 0.5.")
    if args.min_scale * (args.size - 1) < 2:
        parser.error("min-scale must cover at least two grid spacings; increase size or min-scale.")
    if args.perturbation < 0.03 or args.background < 0 or args.preview_count < 1:
        parser.error("Use perturbation >= 0.03, background >= 0, and preview-count >= 1.")
    return args


def prepare_svf(args):
    """Generate the requested SVF splits and return their directory."""
    output = Path(args.output)
    targets = [output / name for name in
               ["train.npz", "validation.npz", "test.npz", "info.json", "preview.png", "preview.pdf"]]
    if not args.overwrite and any(path.exists() for path in targets):
        raise FileExistsError("Output already contains generated files. Choose another --output or use --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    x, y, spacing = make_grid(args.size)
    families = list(INCOMPRESSIBLE_FAMILIES)
    if args.mode == "mixed":
        families += DIVERGENT_FAMILIES
    counts = {"train": args.train, "validation": args.val, "test": args.test}
    splits = {}
    for split_index, (name, count) in enumerate(counts.items()):
        splits[name] = generate_split(name, split_index, count, families, args, x, y, spacing)
        print("Generated %s: %s" % (name, splits[name][0].shape), flush=True)

    # ONE common scale estimated from training only; it is used for all splits.
    train = splits["train"][0].astype(np.float64)
    scale = float(np.sqrt(np.mean(np.sum(train * train, axis=1))))
    info = {
        "dataset": "SyntheticPlanarFlows", "generator_version": "1.0",
        "data_kind": "synthetic kinematic fields; not CFD or measured steel flow",
        "settings": vars(args), "numpy_version": np.__version__,
        "layout": "NCHW", "channels": ["u", "v"], "size": args.size,
        "coordinates": {"x": "rightwards", "y": "upwards", "row_zero": "top",
                        "extent": [-0.5, 0.5, -0.5, 0.5], "grid_spacing": spacing},
        "coordinate_conversion": "physical x right/y up; array rows run from top to bottom",
        "units": "nondimensional", "boundary": "open observation window; no wall or periodic condition",
        "mode": args.mode, "families": families,
        "velocity_scale": scale, "normalization": "signals = generated velocity / training-set RMS vector magnitude",
        "sampling": "independent parameter draws per sample; balanced family counts; no trajectories or group augmentation",
        "sample_rng": "np.random.default_rng([sample_index, split_index, data_seed])",
        "divergence_note": "incompressible families use a discrete streamfunction curl; float32 storage introduces roundoff",
        "splits": {},
    }
    if args.random_pose:
        settings = {key: value for key, value in vars(args).items()
                    if key not in {"output", "overwrite", "preview_count", "no_preview"}}
        info.update(
            dataset="SVF", generator_version="2.0", protocol="random-pose-v1",
            settings=settings,
            layout="N,C,H,W", vector=True, scale=1.0,
            signal_fields=[{"representation": "irrep", "id": [1, 1], "count": 1}],
            coordinate_convention="x right, y up",
            pose=dict(angle_degrees="uniform [0, 360)", reflection_probability=0.5,
                      order="horizontal-axis reflection, then counterclockwise rotation",
                      sampling="continuous potentials evaluated at pulled-back coordinates",
                      normalization="canonical component and sample RMS before split scaling"),
        )
    for name, (signals, sample_ids, flow_types, recipes) in splits.items():
        signals /= np.float32(scale)
        np.savez_compressed(output / (name + ".npz"), signals=signals,
                            sample_ids=sample_ids, flow_types=flow_types)
        diagnostics = [field_diagnostics(sample, spacing) for sample in signals]
        info["splits"][name] = {
            "count": len(signals), "shape": list(signals.shape),
            "family_counts": {family: int(np.count_nonzero(flow_types == family)) for family in families},
            "max_relative_divergence_rms": max(row["relative_divergence_rms"] for row in diagnostics),
            "samples": [dict(recipe, diagnostics=diagnostic)
                        for recipe, diagnostic in zip(recipes, diagnostics)],
        }
        print("Saved %s.npz" % name, flush=True)
    (output / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.no_preview:
        for split_name in ("train", "validation", "test"):
            signals = splits[split_name][0]
            flow_types = splits[split_name][2]

            preview_output = output / "previews" / split_name
            preview_output.mkdir(parents=True, exist_ok=True)

            plot_preview(
                signals,
                flow_types,
                preview_output,
                args.preview_count,
                spacing,
            )

            print(
                "Preview: %s" % (preview_output / "preview.png"),
                flush=True,
            )
            print(
                "PDF: %s" % (preview_output / "preview.pdf"),
                flush=True,
            )

    return output


def main():
    output = prepare_svf(parse_args())
    print(f"Finished: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

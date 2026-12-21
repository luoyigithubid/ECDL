"""Track equivariance during frozen-dictionary sparse coding.

Place this script in experiments/ of the ECDL project. For each input and
each D4 action, run one ADMM solve and record the requested checkpoints.
Outputs SCEE and REE (optionally DEE), with no PSNR, EPE or cost tests.
"""

import argparse
import importlib.metadata
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np


def model_paths(args):
    paths = [Path(p).expanduser() for p in (args.models or [])]
    for manifest in map(Path, args.manifest or []):
        for value in json.loads(manifest.read_text(encoding="utf-8-sig"))["dictionaries"]:
            path = Path(value).expanduser()
            paths.append(path if path.is_absolute() or path.exists() else manifest.parent / path)
    paths = [path.resolve() for path in paths]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Supply distinct saved dictionary directories.")
    return paths


def load_data(path, limit):
    from ecdl.datasets import load_split

    data = load_split(path)
    if "masks" in data and not np.asarray(data["masks"]).all():
        raise ValueError("Use a fully observed split for this experiment.")
    if "reference" in data and not np.array_equal(data["signals"], data["reference"]):
        raise ValueError("Use clean inputs for this experiment.")
    data["signals"] = data["signals"][:limit]
    data["sample_ids"] = data["sample_ids"][:limit]
    ids = list(map(str, data["sample_ids"]))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The selected split must contain inputs with unique sample IDs.")
    return data


def load_model(path, data, dtype):
    from ecdl.dictionary_io import load_dictionary

    model = load_dictionary(path)
    config = model["info"]["config"]
    if config["signal_fields"] != data["info"].get("signal_fields"):
        raise ValueError("Model and dataset describe different physical signal fields.")
    saved = config.get("preprocessing", {})
    for key in ("normalization", "scale", "velocity_scale", "coordinate_convention", "coordinates"):
        if saved.get(key) != data["info"].get(key):
            raise ValueError("Training/evaluation preprocessing mismatch: " + key)
    if dtype != "saved":
        model["D"] = model["D"].astype(dtype)
    if model["D"].dtype not in (np.float32, np.float64):
        raise ValueError("Use a float32 or float64 dictionary.")
    return model


def model_identity(model):
    info = model["info"]
    cfg = info["config"]
    method = info["method"]
    keys = ("dataset", "augmentation", "dictionary_size", "signal_fields", "code_fields",
            "symmetry_group", "maximum_frequency", "code_channels", "learnable_parameters",
            "lambda", "basis", "training", "regularizer", "regularizer_weight", "synthesis")
    case = {key: cfg.get(key) for key in keys}
    case.update(method=method, dtype=str(model["D"].dtype))
    label = {"DL": "BPDN", "CDL": "CBPDN", "ECDL": "ECDL"}[method]
    if method == "ECDL":
        label += "-" + cfg["symmetry_group"]
    elif cfg.get("augmentation", "none") != "none":
        label += "-Aug"
    return {"case": json.dumps(case, sort_keys=True, separators=(",", ":")), "label": label,
            "seed": int(cfg["seed"]), "channels": int(cfg["code_channels"]),
            "parameters": int(cfg["learnable_parameters"])}


def configure_threads(count):
    import sporco.fft
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(count)
    sporco.fft.pyfftw_threads = count
    return threadpool_limits(limits=count)


def prepare_batch(signal, method, patch_size):
    """For DL, tile with nonoverlapping patches and zero pad the bottom/right."""
    if method != "DL":
        return np.ascontiguousarray(signal[None])
    c, h, w = signal.shape
    p = patch_size
    hp, wp = ((h + p - 1) // p) * p, ((w + p - 1) // p) * p
    padded = np.pad(signal, ((0, 0), (0, hp - h), (0, wp - w)))
    return (padded.reshape(c, hp // p, p, wp // p, p)
            .transpose(1, 3, 0, 2, 4).reshape(-1, c, p, p).copy())


def action_types(coder):
    from ecdl.fields import make_field_type, make_space, test_actions

    if coder.method == "ECDL":
        signal_type, code_type = coder.signal_type, coder.code_type
    else:
        space = make_space("D4")
        signal_type = make_field_type(space, coder.config["signal_fields"])
        code_type = make_field_type(space, [{"representation": "trivial",
                                            "count": coder.config["code_channels"]}])
    return test_actions(signal_type.gspace, "D4"), (signal_type, code_type)


def mean_patch_error(a, b):
    from ecdl.evaluation import relative_error

    value = float(np.mean([relative_error(x, y) for x, y in zip(a, b)]))
    if not np.isfinite(value):
        raise ValueError("The solver produced a nonfinite equivariance error.")
    return value


def checkpoint_codes(solver, coder):
    """Read the current returned ADMM code in FrozenDictionary's layout."""
    coefficients = solver.getcoef()
    if coder.method == "DL":
        return coefficients.T
    internal = coefficients[:, :, 0, :, :].transpose(2, 3, 0, 1)
    half = coder.config["dictionary_size"][0] // 2
    shift = -half if coder.method == "ECDL" else half
    return np.roll(internal, (shift, shift), axis=(-2, -1))


def trace_encode(coder, batch, checkpoints, record):
    """Call record(step, codes) after the selected ADMM updates."""
    pending = set(checkpoints)

    def callback(solver):
        step = int(solver.k) + 1
        if step in pending:
            record(step, checkpoint_codes(solver, coder))
            pending.remove(step)
        return False

    coder.options["Callback"] = callback
    try:
        coder.encode(batch)
    finally:
        coder.options.pop("Callback", None)
    if pending:
        raise RuntimeError("Solver did not reach checkpoints: %s" % sorted(pending))


def trace_sample(coder, signal, checkpoints, actions, types, decoder_error=False):
    from ecdl.fields import transform_fields

    batch = prepare_batch(signal, coder.method, coder.config["dictionary_size"][0])
    if batch.shape[-1] != batch.shape[-2]:
        raise ValueError("D4 trajectories require square inputs (square patches for DL).")
    signal_type, code_type = types
    originals, rows = {}, []

    def record_original(step, codes):
        originals[step] = (codes.copy(), coder.decode(codes))

    trace_encode(coder, batch, checkpoints, record_original)
    for element, embedded in actions:
        moved = transform_fields(batch, signal_type, embedded)

        def record_moved(step, codes):
            original_code, original_signal = originals[step]
            expected_code = (original_code if coder.method == "DL"
                             else transform_fields(original_code, code_type, embedded))
            expected_signal = transform_fields(original_signal, signal_type, embedded)
            row = {
                "phase": "equivariance",
                "cap": step,
                "iterations": step,
                "element": "f%sr%s" % (element[0], element[1]),
                "domain": "patch" if coder.method == "DL" else "image",
                "coding_units": len(batch),
                "scee": mean_patch_error(codes, expected_code),
                "ree": mean_patch_error(coder.decode(codes), expected_signal),
                "both_codes_zero_fraction": float(np.mean([
                    not a.any() and not b.any() for a, b in zip(codes, expected_code)
                ])),
            }
            if decoder_error:
                row["dee"] = mean_patch_error(coder.decode(expected_code), expected_signal)
            rows.append(row)

        trace_encode(coder, moved, checkpoints, record_moved)
    return rows


def export_results(output, rows):
    """Average actions within each input, then inputs within each seed."""
    from ecdl.reporting import write_csv

    metrics = [name for name in ("scee", "ree", "dee", "both_codes_zero_fraction") if name in rows[0]]
    sample_groups = defaultdict(list)
    for row in rows:
        key = (row["case"], row["cap"], row["seed"], row["sample_id"])
        sample_groups[key].append(row)
    seed_groups = defaultdict(list)
    for (case, cap, seed, _), records in sample_groups.items():
        seed_groups[case, cap, seed].append((records[0], {
            name: float(np.mean([r[name] for r in records])) for name in metrics
        }))

    runs, curves = [], defaultdict(list)
    identity = ("case", "label", "channels", "parameters", "phase", "cap")
    for (case, cap, seed), samples in seed_groups.items():
        first = samples[0][0]
        row = {key: first[key] for key in identity + ("run_id",)}
        row.update(seed=seed, samples=len(samples))
        row.update({name: float(np.mean([values[name] for _, values in samples])) for name in metrics})
        runs.append(row)
        curves[case, cap].append(row)

    summary = []
    for records in curves.values():
        row = {key: records[0][key] for key in identity}
        row.update(runs=len(records), seeds=",".join(map(str, sorted(r["seed"] for r in records))))
        for name in metrics:
            values = [r[name] for r in records]
            row[name + "_mean"] = float(np.mean(values))
            row[name + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        summary.append(row)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "per_run.csv", runs)
    write_csv(output / "summary.csv", summary)
    return summary


def plot_summary(summary, output):
    """Plot mean equivariance errors with standard-deviation bands."""
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, NullLocator

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    style = {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
    }

    with plt.rc_context(style):
        for metric in ("scee", "ree", "dee"):
            curves = defaultdict(list)

            for row in summary:
                if metric + "_mean" in row:
                    curves[row["case"]].append(row)

            if not curves:
                continue

            fig, ax = plt.subplots(figsize=(4.2, 2.8))
            lower, upper = [], []
            positive_means = []
            max_step = 0

            for records in curves.values():
                records.sort(key=lambda r: int(r["cap"]))

                steps = np.array([int(r["cap"]) for r in records])
                means = np.array(
                    [float(r[metric + "_mean"]) for r in records]
                )
                max_step = max(max_step, int(steps.max()))
                positive_means.extend(means[means > 0])

                first = records[0]
                label = "%s (C%s/P%s)" % (
                    first["label"],
                    first["channels"],
                    first["parameters"],
                )

                # Keep every checkpoint, without dense point markers.
                line, = ax.plot(
                    steps,
                    means,
                    linewidth=1.6,
                    label=label,
                )

                if all(
                    r.get(metric + "_std") not in ("", None)
                    for r in records
                ):
                    std = np.array(
                        [float(r[metric + "_std"]) for r in records]
                    )
                    lo = np.maximum(0.0, means - std)
                    hi = means + std

                    ax.fill_between(
                        steps,
                        lo,
                        hi,
                        color=line.get_color(),
                        alpha=0.18,
                        linewidth=0,
                    )
                else:
                    lo, hi = means, means

                lower.append(float(lo.min()))
                upper.append(float(hi.max()))

            # Uniform iteration sampling: use a linear x-axis.
            ax.set_xlim(0, max_step * 1.02)
            ax.xaxis.set_major_locator(MultipleLocator(200))
            ax.xaxis.set_minor_locator(NullLocator())

            if min(lower) > 0:
                ax.set_yscale("log")
            elif max(upper) > 0:
                # Allow zero-valued errors or bands that reach zero.
                linthresh = (
                    min(positive_means) / 10.0
                    if positive_means else max(upper) / 10.0
                )
                ax.set_yscale("symlog", linthresh=linthresh)
                ax.set_ylim(bottom=0)
            else:
                ax.set_ylim(bottom=0)

            ax.yaxis.set_minor_locator(NullLocator())

            ax.set_xlabel("Sparse coding iteration", labelpad=5)
            ax.set_ylabel(metric.upper(), labelpad=5)
            ax.tick_params(
                axis="both",
                direction="out",
                length=3,
                width=0.7,
                pad=3,
            )

            ax.set_axisbelow(True)
            ax.grid(
                which="major",
                linewidth=0.5,
                alpha=0.22,
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_linewidth(0.7)

            ax.legend(frameon=False, loc="best")
            fig.tight_layout(pad=0.7)

            fig.savefig(
                output / (metric + ".pdf"),
                format="pdf",
                bbox_inches="tight",
                pad_inches=0.04,
            )
            plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--manifest", nargs="+", help="One or more saved dictionary manifests.")
    selection.add_argument("--models", nargs="+", help="Exact saved dictionary directories.")
    parser.add_argument("--data", required=True, help="Prepared test split (e.g. MNIST test.npz).")
    parser.add_argument("--output", required=True, help="Empty output directory.")
    parser.add_argument("--iterations", nargs="+", type=int, default=list(range(10,1010,10)))
    parser.add_argument("--limit", type=int, help="Use the first N inputs for a pilot. Default: all.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dtype", choices=["saved", "float32", "float64"], default="saved")
    parser.add_argument("--decoder-error", action="store_true", help="Also track DEE at checkpoints.")
    args = parser.parse_args()
    if min(args.iterations) < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Iterations, threads and sample limit must be positive.")
    args.iterations = sorted(set(args.iterations))
    return args


def main():
    args = parse_args()
    from ecdl.baselines import FrozenDictionary
    from ecdl.dictionary_io import write_json
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data, args.limit)
    models, identities = [], []
    for path in model_paths(args):
        model = load_model(path, data, args.dtype)
        identity = dict(model_identity(model), run_id=str(Path(path).resolve()))
        if any(r["case"] == identity["case"] and r["seed"] == identity["seed"] for r in identities):
            raise ValueError("Repeated dictionary seed for the same model configuration.")
        models.append(model)
        identities.append(identity)

    # FastSolve skips objective/stat logging; AutoRho updates remain active.
    # The callback reads solver.k directly, not the unused statistics list.
    options = dict(MaxMainIter=max(args.iterations), RelStopTol=0.0, AbsStopTol=0.0,
                   FastSolve=True, AutoRho={"Enabled": False}, ReturnX=False, Verbose=False)
    output.mkdir(parents=True, exist_ok=True)
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "sporco", "e2cnn", "torch")}
    write_json(output / "info.json", {
        "protocol": {"task": "equivariance_trajectory", "test_group": "D4",
                     "data": str(Path(args.data).resolve()), "sample_ids": list(map(str, data["sample_ids"])),
                     "iterations": args.iterations, "dtype": args.dtype, "threads": args.threads,
                     "decoder_error": args.decoder_error, "solver_options": options,
                     "dl_layout": "nonoverlapping, bottom/right zero padding, patch equivariance"},
        "models": [dict(r, path=r["run_id"]) for r in identities],
        "machine": platform.node(), "platform": platform.platform(),
        "processor": platform.processor(), "versions": versions,
    })

    limits = configure_threads(args.threads)
    raw = []
    try:
        for model, base in zip(models, identities):
            coder = FrozenDictionary(model, options=options)
            actions, types = action_types(coder)
            count = len(data["signals"])
            print("%s, seed %s: %d inputs, %d solves per input, %d iterations per solve" %
                  (base["label"], base["seed"], count, 1 + len(actions), max(args.iterations)), flush=True)
            for i, (signal, sample_id) in enumerate(zip(data["signals"], data["sample_ids"]), 1):
                records = trace_sample(coder, signal, args.iterations, actions, types, args.decoder_error)
                raw.extend(dict(base, sample_id=str(sample_id), **r) for r in records)
                if i == count or i % 5 == 0:
                    print("  %d/%d inputs complete" % (i, count), flush=True)
            # Write all completed seeds; aggregation keeps images and seeds distinct.
            summary = export_results(output, raw)
        plot_summary(summary, output)
    finally:
        limits.restore_original_limits()
    print("Finished:", output, flush=True)


if __name__ == "__main__":
    main()

"""Prepare data, train dictionaries, and reproduce the two paper comparisons."""

import argparse
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sporco.fft
import torch
from threadpoolctl import threadpool_limits

from ecdl.datasets import load_split, prepare_mnist
from ecdl.dictionary_io import load_dictionary, read_json, write_json
from ecdl.evaluation import DictionaryEvaluator
from ecdl.orbit import expand_d4
from ecdl.reporting import METRICS, read_csv, save_evaluation, write_csv
from ecdl.training import resolve_config, train_dictionary
from generate_flow_fields import parse_args as svf_arguments
from generate_flow_fields import prepare_svf

PROTOCOL = "random-pose-v1"
ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
SUPPORT = {"mnist": (7, 7, 1), "svf": (11, 11, 2)}
FIELDS = {
    "mnist": [{"representation": "trivial", "count": 1}],
    "svf": [{"representation": "irrep", "id": [1, 1], "count": 1}],
}
METHODS = (
    ("BPDN", "DL", 1, None), ("BPDN-AE", "DL", 8, None),
    ("CBPDN", "CDL", 1, None), ("CBPDN-AE", "CDL", 8, None),
    ("ECDL-D4", "ECDL", 8, "D4"), ("ECDL-D8", "ECDL", 16, "D8"),
)


@dataclass(frozen=True)
class Condition:
    label: str
    method: str
    atoms: int
    orbit_size: int
    group: Optional[str]

    @property
    def fit_name(self):
        return f"{(self.group or self.method).lower()}-{self.atoms}"

    @property
    def expand(self):
        return self.method != "ECDL" and self.orbit_size > 1

    @property
    def width(self):
        return self.atoms * self.orbit_size


def comparisons(settings, labels=None):
    width = settings["code_channels"]
    atoms = settings["parameter_budget_atoms"]
    if type(width) is not int or width < 16 or width % 16 or type(atoms) is not int or atoms < 1:
        raise ValueError("Code width must be a positive multiple of 16 and the parameter budget positive.")
    return [
        (budget, Condition(label, method, width // order if budget == "channels" else atoms,
                           order, group))
        for budget in ("channels", "parameters")
        for label, method, order, group in METHODS
        if labels is None or label in labels
    ]


def config_for(dataset, condition, settings, device, qr_batch):
    setup = dict(settings["training"], verbose=False)
    config = dict(
        dataset=dataset, label=f"ECDL-{condition.group}" if condition.group else condition.method,
        dictionary_size=list(SUPPORT[dataset]), signal_fields=FIELDS[dataset],
        augmentation="none", training=setup, threads=settings["threads"],
        experiment_protocol=PROTOCOL,
    )
    config["lambda"] = settings["lambda"]
    if condition.group:
        setup.update(device=device, batch_size=qr_batch or settings["datasets"][dataset]["qr_batch_size"])
        config.update(
            symmetry_group=condition.group, basis_mode="full",
            code_fields=[{"representation": "regular", "count": condition.atoms}],
        )
    else:
        config["code_channels"] = condition.atoms
    return config


def note(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    hash_value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            hash_value.update(block)
    return hash_value.hexdigest()


def publish(directory, build):
    """Publish a completed directory atomically so interrupted work is never reused."""
    if directory.exists():
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".work-") as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        build(stage)
        try:
            stage.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise


def prepare_data(dataset, directory, spec, args, create):
    signature = {"protocol": PROTOCOL, "dataset": dataset, "settings": spec}

    def build(stage):
        if dataset == "mnist":
            prepare_mnist(args.raw_mnist, stage, download=args.download, random_pose=True, **spec)
        else:
            options = [str(item) for key, value in spec.items()
                       for item in (f"--{key.replace('_', '-')}", value)]
            prepare_svf(svf_arguments(["--output", str(stage), "--random-pose", "--no-preview", *options]))
        paths = [stage / f"{split}.npz" for split in SPLITS] + [stage / "info.json"]
        write_json(stage / "prepared.json", {
            "signature": signature, "files": {path.name: file_digest(path) for path in paths},
        })

    if not directory.exists() and not create:
        raise ValueError(f"{directory} is missing. Run prepare or all first.")
    publish(directory, build)
    marker = directory / "prepared.json"
    if not marker.is_file():
        raise ValueError(f"{directory} is not a prepared paper split. Choose a fresh --data-root.")
    saved = read_json(marker)
    if saved["signature"] != signature:
        raise ValueError(f"Data settings differ in {directory}. Choose a fresh --data-root.")
    if any(file_digest(directory / name) != expected for name, expected in saved["files"].items()):
        raise ValueError(f"Prepared data changed in {directory}. Choose a fresh --data-root.")
    note(f"{dataset}: verified train, validation, and test splits in {directory}")
    return saved["files"]


def progress(message, every, seconds=60):
    start = last = time.monotonic()

    def update(done, total):
        nonlocal last
        now = time.monotonic()
        if done in (1, total) or done % every == 0 or now - last >= seconds:
            note(f"{message}: {done}/{total} in {now - start:.1f}s")
            last = now
    return update


def fit(root, dataset, condition, seed, settings, device, args, train, data_hashes):
    config = config_for(dataset, condition, settings, device, args.qr_batch_size)
    config.update(seed=seed, data_sha256=data_hashes["train.npz"])
    signature = digest({"config": config, "dataset_info": data_hashes["info.json"]})
    path = root / dataset / condition.fit_name / f"s{seed}-{signature[:12]}"
    description = f"{dataset} {condition.fit_name}, seed {seed}"

    def build(stage):
        note(f"Training {description} on {config['training'].get('device', 'cpu')}")
        update = progress(description, every=25)

        def callback(solver):
            update(solver.j + 1, config["training"]["iterations"])
            return False

        data_info = {key: value for key, value in train["info"].items() if key != "splits"}
        saved = train_dictionary(condition.method, train["signals"], config, stage,
                                 data_info, callback=callback)
        write_json(stage / "run.json", {"signature": signature, "dictionary": saved.name})

    if path.exists():
        note(f"Reusing {description}")
    elif args.stage == "evaluate":
        raise ValueError(f"Missing {description}. Run train with the same fit settings first.")
    publish(path, build)
    marker = read_json(path / "run.json")
    if marker["signature"] != signature:
        raise ValueError(f"Model settings do not match {path}.")
    return load_dictionary(path / marker["dictionary"])


def metrics(root, dataset, model, condition, seed, task, data, split, fingerprint, settings, device):
    evaluation = settings["evaluation"]
    options = dict(MaxMainIter=evaluation["max_iterations"],
                   RelStopTol=evaluation["patch_tolerance"], AbsStopTol=1e-8)
    vector = data["info"].get("vector", False)
    model_hash = file_digest(model["path"] / "dictionary.npz")
    protocol = dict(
        task=task, split=split, data_sha256=fingerprint,
        dictionary_sha256=model_hash, experiment_protocol=PROTOCOL, evaluation=evaluation,
        solver="SPORCO BPDN" if condition.method == "DL" else "Fourier L1 ADMM",
        device="cpu" if condition.method == "DL" else device,
        threads=settings["threads"],
    )
    protocol["lambda"] = model["info"]["config"]["lambda"]
    identifier = digest(protocol)
    path = root / "evaluations" / dataset / condition.label / f"z{condition.width}-s{seed}-{task}-{identifier[:10]}"
    description = f"{dataset} {condition.label}, {condition.width} channels, seed {seed}, {task}"

    def build(stage):
        note(f"Evaluating {description} on {protocol['device']}")
        evaluator = DictionaryEvaluator(
            model, options=options, fft_device=device,
            rho=evaluation["rho"], gap_target=evaluation["relative_gap"],
        )
        update = progress(description, every=25)
        if task == "reconstruction":
            rows = evaluator.reconstruction(
                data["signals"], data.get("reference"), data.get("masks"), data["sample_ids"],
                data["info"].get("data_range", 1.0), vector, data["info"].get("scale", 1.0),
                evaluation["density_threshold"], progress=update,
            )
        else:
            rows = evaluator.equivariance(data["signals"], sample_ids=data["sample_ids"], progress=update)
        physical_domain = "patch" if task == "equivariance" and condition.method == "DL" else "image"
        saved = save_evaluation(stage, model, dict(protocol, domain=physical_domain), rows)
        gap_rates = [float(row["gap_target_met"]) for row in rows if "gap_target_met" in row]
        write_json(stage / "run.json", {
            "signature": identifier, "evaluation": saved.name, "domain": physical_domain,
            "iteration_cap_rate": float(np.mean([row["hit_iteration_limit"] for row in rows])),
            "gap_target_rate": float(np.mean(gap_rates)) if gap_rates else None,
        })

    if path.exists():
        note(f"Reusing {description}")
    publish(path, build)
    marker = read_json(path / "run.json")
    if marker["signature"] != identifier:
        raise ValueError(f"Evaluation settings do not match {path}.")
    record = read_csv(path / marker["evaluation"] / "summary.csv")[0]
    result = {key: float(record[key]) for key in METRICS if key in record}
    result.update(samples=int(record["samples"]), iteration_cap_rate=marker["iteration_cap_rate"])
    if marker["gap_target_rate"] is not None:
        result["gap_target_rate"] = marker["gap_target_rate"]
    return result


def run_dataset(dataset, directory, data_hashes, plan, seeds, settings, device, eval_device, args):
    train = load_split(directory / "train.npz")
    heldout_file = f"{args.split}.npz"
    heldout = load_split(directory / heldout_file) if args.stage != "train" else None
    for data in (train,) if heldout is None else (train, heldout):
        if data["signals"].dtype != np.float32 or data["info"]["protocol"] != PROTOCOL:
            raise ValueError(f"{dataset} requires prepared float32 {PROTOCOL} data.")
    unique_fits = {condition.fit_name: condition for _, condition in plan}
    rows = []
    for seed in seeds:
        models = {
            key: fit(args.model_root, dataset, condition, seed, settings, device, args, train, data_hashes)
            for key, condition in unique_fits.items()
        }
        if heldout is None:
            continue
        finished = {}
        for budget, condition in plan:
            model = models[condition.fit_name]
            if condition.expand:
                model = expand_d4(model)
            config = model["info"]["config"]
            if config["code_channels"] != condition.width:
                raise ValueError(f"Unexpected deployment width for {condition.label}.")
            tasks = ("reconstruction", "equivariance") if budget == "channels" else ("reconstruction",)
            row = dict(
                dataset=dataset, split=args.split, budget=budget, method=condition.label, seed=seed,
                code_channels=condition.width, learned_parameters=config["learnable_parameters"],
                training_device=config["training"].get("device", "cpu"),
                training_seconds=config["training_seconds"],
            )
            for task in tasks:
                key = (condition, task)
                if key not in finished:
                    finished[key] = metrics(
                        args.output, dataset, model, condition, seed, task, heldout, args.split,
                        data_hashes[heldout_file], settings, eval_device,
                    )
                prefix = "recon" if task == "reconstruction" else "equiv"
                measurements = finished[key]
                row.update({k: v for k, v in measurements.items() if k in METRICS})
                row.update({f"{prefix}_{k}": v for k, v in measurements.items() if k not in METRICS})
            if budget == "channels":
                row["equiv_domain"] = "patch" if condition.method == "DL" else "image"
            rows.append(row)
    return rows


def save_summary(output, rows):
    groups = {}
    keys = ("dataset", "split", "budget", "method", "code_channels", "learned_parameters",
            "training_device", "equiv_domain")
    for row in rows:
        groups.setdefault(tuple(row.get(key, "") for key in keys), []).append(row)
    summary = []
    for identity, runs in groups.items():
        record = dict(zip(keys, identity))
        record["seeds"] = ",".join(str(run["seed"]) for run in runs)
        record["runs"] = len(runs)
        for key in runs[0]:
            if key in {*METRICS, "training_seconds"} or key.endswith(("_rate", "_samples")):
                values = [run[key] for run in runs]
                record[f"{key}_mean"] = float(np.mean(values))
                record[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        summary.append(record)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".summary-") as temporary:
        for name, records in (("per_seed.csv", rows), ("summary.csv", summary)):
            path = Path(temporary) / name
            write_csv(path, records)
            path.replace(output / name)
    note(f"Results: {output / 'summary.csv'}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "train", "evaluate", "all"), nargs="?", default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper.json")
    parser.add_argument("--dataset", nargs="+", choices=tuple(SUPPORT), help="Run only the selected datasets.")
    parser.add_argument("--seeds", nargs="+", type=int, help="Run only the selected model seeds.")
    parser.add_argument("--methods", nargs="+", choices=[row[0] for row in METHODS],
                        help="Run only the selected methods under both budgets.")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--data-root", type=Path, help="Prepared data directory.")
    parser.add_argument("--raw-mnist", type=Path, default=Path("data/raw/mnist"))
    parser.add_argument("--download", action="store_true", help="Download MNIST IDX files when missing.")
    parser.add_argument("--output", type=Path, help="Directory for new models, evaluations, and CSV summaries.")
    parser.add_argument("--model-root", type=Path, help="For evaluate only: existing model tree, e.g. pretrained/models.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="ECDL dictionary update device.")
    parser.add_argument("--eval-device", choices=("auto", "cpu", "cuda"), default="auto", help="Frozen convolutional evaluation device.")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--qr-batch-size", type=int, help="Fields per ECDL QR block. Try 1 if CUDA memory is limited.")
    parser.add_argument("--eval-iters", type=int, help="Override the frozen coding iteration cap.")
    parser.add_argument("--smoke", action="store_true", help="Use small splits, one seed and a separate output directory.")
    args = parser.parse_args()
    for value in (args.threads, args.qr_batch_size, args.eval_iters):
        if value is not None and value < 1:
            parser.error("Threads, QR batch size, and iteration limits must be positive.")
    name = "paper_smoke" if args.smoke else "paper"
    args.data_root = (args.data_root or Path("data") / name).resolve()
    args.output = (args.output or Path("results") / name).resolve()
    if args.model_root is not None and args.stage != "evaluate":
        parser.error("--model-root is only supported for evaluate.")
    args.model_root = (args.model_root or args.output / "models").resolve()
    return args


def main():
    args = arguments()
    settings = read_json(args.config)
    if args.smoke:
        settings["seeds"] = [0]
        settings["training"]["iterations"] = 1
        settings["evaluation"]["max_iterations"] = 5
        settings["datasets"]["mnist"]["prepare"].update(train_per_class=1, val_per_class=1, test_per_class=1)
        settings["datasets"]["svf"]["prepare"].update(train=8, val=8, test=8)
    if args.threads is not None:
        settings["threads"] = args.threads
    if args.eval_iters is not None:
        settings["evaluation"]["max_iterations"] = args.eval_iters
    datasets = args.dataset or list(settings["datasets"])
    seeds = args.seeds or settings["seeds"]
    if not seeds or len(set(datasets)) != len(datasets) or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Use distinct datasets and distinct nonnegative seeds.")
    cuda = torch.cuda.is_available()
    # In evaluate mode --device identifies the original training configuration;
    # only --eval-device controls execution. A CUDA-trained model can be loaded on CPU.
    if not cuda and ((args.stage in ("all", "train") and args.device == "cuda")
                     or (args.stage in ("all", "evaluate") and args.eval_device == "cuda")):
        raise ValueError("CUDA was requested but unavailable. Select cpu or install a CUDA build of PyTorch.")
    device, eval_device = [("cuda" if cuda else "cpu") if dev == "auto" else dev
                           for dev in (args.device, args.eval_device)]
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(settings["threads"])
    sporco.fft.pyfftw_threads = settings["threads"]
    with threadpool_limits(limits=settings["threads"]):
        run(args, settings, datasets, seeds, device, eval_device)


def run(args, settings, datasets, seeds, device, eval_device):
    plan = comparisons(settings, args.methods)
    fit_count = len({condition.fit_name for _, condition in plan}) * len(seeds) * len(datasets)
    profile = "smoke" if args.smoke else "paper"
    note(f"{profile}: {', '.join(datasets)} | seeds {seeds} | {fit_count} unique fits before cache reuse")
    note(f"Dictionary update {device} for ECDL, CPU for baselines | convolutional evaluation {eval_device}")
    if args.smoke:
        note("Smoke scores check the software only.")
    rows = []
    for dataset in datasets:
        prepared = settings["datasets"][dataset]["prepare"]
        if args.stage == "plan":
            for budget, condition in plan:
                config = config_for(dataset, condition, settings, device, args.qr_batch_size)
                resolved = resolve_config(condition.method, config)
                rank = resolved.get("full_basis_audit", {}).get("final_rank")
                extra = f", rank {rank}/mother" if rank is not None else ""
                print(f"  {dataset:<6} {budget:<10} {condition.label:<9} {condition.width:>3} channels, "
                      f"{resolved['learnable_parameters']:>5} parameters{extra}", flush=True)
            continue
        directory = args.data_root / dataset
        data_hashes = prepare_data(dataset, directory, prepared, args, args.stage in ("prepare", "all"))
        if args.stage != "prepare":
            rows.extend(run_dataset(dataset, directory, data_hashes, plan, seeds, settings, device, eval_device, args))
    if args.stage == "train":
        note(f"Models: {args.output / 'models'}")
    if rows:
        output = args.output
        if (set(datasets) != set(settings["datasets"]) or set(seeds) != set(settings["seeds"])
                or args.methods is not None or args.split != "test"):
            selection = "-".join(sorted(datasets)) + "-seeds-" + "-".join(map(str, sorted(seeds)))
            if args.methods is not None:
                selection += "-" + "-".join(sorted(set(args.methods)))
            if args.split != "test":
                selection += "-" + args.split
            output /= f"summary-{selection}"
        save_summary(output, rows)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f"CUDA memory exhausted: {error}\nTry --qr-batch-size 1 for ECDL or --eval-device cpu for evaluation.") from None
    except (OSError, ValueError, KeyError, FloatingPointError) as error:
        raise SystemExit(f"Error: {error}") from None

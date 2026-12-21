"""Small shared command-line helpers; numerical work stays in ecdl."""

import argparse
from pathlib import Path

from ecdl.datasets import load_split
from ecdl.dictionary_io import read_json, write_json
from ecdl.training import resolve_config, train_dictionary


def run_training(method, basis_mode=None):
    """Run one method/configuration for the requested independent seeds."""
    parser = argparse.ArgumentParser(description=f"Train {method} dictionaries.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", help="Prepared training NPZ; overrides config.")
    parser.add_argument("--output", default="dictionaries")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--augmentation", choices=["none", "D4", "D8"])
    parser.add_argument("--lambda", dest="lmbda", type=float)
    if method == "ECDL":
        parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
        parser.add_argument("--batch-size", type=int, help="Fields per dictionary QR block.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--channels", type=int, help="DL/CDL scalar code channels.")
    budget.add_argument("--parameter-budget", type=int)
    parser.add_argument(
        "--dry-run", action="store_true", help="Show resolved counts without training."
    )
    args = parser.parse_args()
    config = read_json(args.config)
    if method == "ECDL":
        if basis_mode is not None:
            config["basis_mode"] = basis_mode
        training = config.setdefault("training", {})
        if config.get("basis_mode") == "full":
            training.setdefault("batch_size", 2)
        if args.device is not None:
            training["device"] = args.device
        if args.batch_size is not None:
            if args.batch_size < 1:
                parser.error("Batch size must be positive.")
            training["batch_size"] = args.batch_size
    configured_data = config.pop("data", None)
    configured_seeds = config.pop("seeds", [config.get("seed", 0)])
    data_path = args.data or configured_data
    seeds = args.seeds or configured_seeds
    if len(set(seeds)) != len(seeds):
        parser.error("Seeds must be distinct.")
    if args.augmentation is not None:
        config["augmentation"] = args.augmentation
    if args.lmbda is not None:
        config["lambda"] = args.lmbda
    if args.parameter_budget is not None:
        config["parameter_budget"] = args.parameter_budget
    if args.channels is not None:
        if method == "ECDL":
            parser.error("Set ECDL channels through code_fields in JSON.")
        config.pop("parameter_budget", None)
        config["code_channels"] = args.channels
    resolved = resolve_config(method, config)
    print(
        f"{method}: {resolved['code_channels']} code channels, {resolved['learnable_parameters']} learned parameters"
    )
    if args.dry_run:
        return
    if data_path is None:
        parser.error("Provide --data or data in config.")
    data = load_split(data_path)
    config["training_file"] = str(Path(data_path).resolve())
    paths = []
    for seed in seeds:
        print(f"training the {seed}-th seed")
        config["seed"] = seed
        path = train_dictionary(
            method, data["signals"], config, args.output, data["info"]
        )
        paths.append(str(path))
        print(path)
    # A short manifest makes repeated saves unambiguous to evaluate.py.
    manifest = Path(args.output) / (Path(args.config).stem + "_last_runs.json")
    write_json(manifest, {"dictionaries": paths})
    print(f"Run selection: {manifest}")

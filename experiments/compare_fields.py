"""A2/A4: field configurations and optional lambda sweeps on VALIDATION data."""

import argparse
import copy
from pathlib import Path

from ecdl.datasets import load_split
from ecdl.dictionary_io import read_json, write_json, load_dictionary
from ecdl.evaluation import DictionaryEvaluator
from ecdl.reporting import save_evaluation, summarize_evaluations, write_csv
from ecdl.training import resolve_config, train_dictionary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/field_comparison.json")
    parser.add_argument("--output", default="results/field_comparison")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = read_json(args.config)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    configurations = []
    for variant in settings["variants"]:
        for lmbda in settings.get("lambdas", [settings["base"]["lambda"]]):
            config = copy.deepcopy(settings["base"])
            config.update(variant)
            config["lambda"] = lmbda
            configurations.append(resolve_config("ECDL", config))
    write_csv(
        root / "configurations.csv",
        [
            {
                "label": c["label"],
                "lambda": c["lambda"],
                "channels": c["code_channels"],
                "parameters": c["learnable_parameters"],
                "fields": str(c["code_fields"]),
            }
            for c in configurations
        ],
    )
    if args.dry_run:
        print(root / "configurations.csv")
        return
    train = load_split(settings["train_data"])
    validation = load_split(settings["validation_data"])
    for key in ("signal_fields", "normalization", "scale", "coordinate_convention"):
        if train["info"].get(key) != validation["info"].get(key):
            raise ValueError(f"Training and validation metadata differ: {key}.")
    if "test" in Path(settings["validation_data"]).stem.lower():
        raise ValueError("Choose validation data for configuration selection.")
    model_paths, evaluation_paths = [], []
    options = settings.get("coding_options", {"MaxMainIter": 500, "RelStopTol": 1e-6})
    for conf_i, config in enumerate(configurations):
        config["training_file"] = str(Path(settings["train_data"]).resolve())
        for seed in settings.get("seeds", [0, 1, 2, 3, 4]):
            print(f"training, the {conf_i}-th config, the {seed}-th seed")
            config["seed"] = seed
            path = train_dictionary(
                "ECDL", train["signals"], config, root / "dictionaries", train["info"]
            )
            model_paths.append(str(path))
            evaluator = DictionaryEvaluator(path, options=options)
            info = validation["info"]
            rows = evaluator.reconstruction(
                validation["signals"],
                validation.get("reference"),
                validation.get("masks"),
                validation["sample_ids"],
                info.get("data_range", 1.0),
                info.get("vector", False),
                info.get("scale", 1.0),
            )
            protocol = {
                "task": "reconstruction",
                "split_role": "validation",
                "domain": "image",
                "data": str(Path(settings["validation_data"]).resolve()),
                "lambda": config["lambda"],
                "solver_options": options,
                "density_threshold": 1e-6,
            }
            evaluation = save_evaluation(
                root / "evaluations", load_dictionary(path), protocol, rows
            )
            evaluation_paths.append(str(evaluation))
            print(evaluation)
    write_json(
        root / "runs.json",
        {"dictionaries": model_paths, "evaluations": evaluation_paths},
    )
    write_csv(root / "summary.csv", summarize_evaluations(evaluation_paths))
    print(root / "summary.csv")


if __name__ == "__main__":
    main()

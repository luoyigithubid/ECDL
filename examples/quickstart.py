"""Run a tiny complete workflow without downloading any dataset.

These random arrays exercise the software; their scores are NOT research
results. Use --vector for a physical two-component input field.
"""

import argparse
from pathlib import Path

import numpy as np

from ecdl.datasets import save_split
from ecdl.dictionary_io import write_json, load_dictionary, unique_directory
from ecdl.evaluation import DictionaryEvaluator
from ecdl.reporting import save_evaluation, summarize_evaluations, write_csv
from ecdl.training import train_dictionary
from ecdl.visualization import plot_dictionary, plot_reconstruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/quickstart")
    parser.add_argument("--vector", action="store_true")
    args = parser.parse_args()
    root = unique_directory(Path(args.output).parent, Path(args.output).name)
    channels = 2 if args.vector else 1
    fields = (
        [{"representation": "irrep", "id": [1, 1], "count": 1}]
        if args.vector
        else [{"representation": "trivial", "count": 1}]
    )
    rng = np.random.default_rng(100)
    train = rng.normal(size=(3, channels, 12, 12)).astype(np.float32) * 0.2
    validation = rng.normal(size=(1, channels, 12, 12)).astype(np.float32) * 0.2
    test = rng.normal(size=(1, channels, 12, 12)).astype(np.float32) * 0.2
    data_info = {
        "dataset": "DEMO",
        "signal_fields": fields,
        "vector": args.vector,
        "normalization": "none",
        "scale": 1.0,
        "data_range": 1.0,
        "coordinate_convention": "x right, y up",
        "data_seed": 100,
    }
    for split, values in [("train", train), ("validation", validation), ("test", test)]:
        save_split(
            root / "data" / f"{split}.npz",
            values,
            [f"{split}:{i}" for i in range(len(values))],
        )
    write_json(root / "data/info.json", data_info)
    evaluation_paths, model_paths = [], []
    for method in ("DL", "CDL", "ECDL"):
        for seed in (0, 1):
            config = {
                "dataset": "DEMO",
                "dictionary_size": [3, 3, channels],
                "signal_fields": fields,
                "lambda": 0.05,
                "seed": seed,
                "code_channels": 8,
                "training": {"iterations": 3},
                "symmetry_group": "D4",
                "code_fields": [{"representation": "regular", "count": 1}],
            }
            if method != "ECDL":
                config.pop("symmetry_group")
                config.pop("code_fields")
            path = train_dictionary(
                method, train, config, root / "dictionaries", data_info
            )
            model_paths.append(str(path))
            model = load_dictionary(path)
            evaluator = DictionaryEvaluator(model, options={"MaxMainIter": 80})
            recon = evaluator.reconstruction(test, vector=args.vector)
            ee = evaluator.equivariance(test, objective_gap=True)
            plot_dictionary(model, path / "atoms.png")
            for task, rows in [("reconstruction", recon), ("equivariance", ee)]:
                protocol = {
                    "task": task,
                    "lambda": 0.05,
                    "domain": (
                        "patch"
                        if method == "DL" and task == "equivariance"
                        else "image"
                    ),
                }
                result = save_evaluation(root / "results", model, protocol, rows)
                evaluation_paths.append(str(result))
                if task == "reconstruction":
                    plot_reconstruction(
                        test[0],
                        evaluator.last_reconstructions[0],
                        result / "preview.png",
                        args.vector,
                    )
            print(method, seed, path.name)
    write_csv(root / "summary.csv", summarize_evaluations(evaluation_paths))
    write_json(
        root / "runs.json",
        {"dictionaries": model_paths, "evaluations": evaluation_paths},
    )
    print(f"Completed demo: {root}")


if __name__ == "__main__":
    main()

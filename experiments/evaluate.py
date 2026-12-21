"""Evaluate selected saved dictionaries; training is never invoked here."""

import argparse
from pathlib import Path

from ecdl.datasets import load_split
from ecdl.dictionary_io import load_dictionary, read_json, write_json, unique_directory
from ecdl.evaluation import DictionaryEvaluator
from ecdl.orbit import expand_d4
from ecdl.reporting import save_evaluation
from ecdl.visualization import plot_reconstruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--models", nargs="+", help="Exact dictionary directories.")
    selection.add_argument("--manifest", help="JSON with dictionaries: [paths].")
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--task", choices=["reconstruction", "equivariance"], required=True
    )
    parser.add_argument("--output", default="results")
    parser.add_argument("--lambda", dest="lmbda", type=float)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--density-threshold", type=float, default=1e-6)
    parser.add_argument("--objective-gap", action="store_true")
    parser.add_argument("--orbit-expand", choices=["D4"], help="Evaluate frozen DL/CDL with D4 atom expansion.")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    models = args.models or read_json(args.manifest)["dictionaries"]
    data = load_split(args.data)
    options = {
        "MaxMainIter": args.max_iter,
        "RelStopTol": args.tolerance,
        "AbsStopTol": 1e-8,
    }
    evaluations = []
    for model_path in models:
        model = load_dictionary(model_path)
        if args.orbit_expand:
            model = expand_d4(model)
        config = model["info"]["config"]
        if data["info"]["signal_fields"] != config["signal_fields"]:
            raise ValueError(
                "Evaluation data and dictionary have different physical fields."
            )
        for key in ("normalization", "scale", "coordinate_convention"):
            if config.get("preprocessing", {}).get(key) != data["info"].get(key):
                raise ValueError(
                    f"Evaluation preprocessing differs from training: {key}."
                )
        evaluator = DictionaryEvaluator(model, args.lmbda, options)
        protocol = {
            "task": args.task,
            "data": str(Path(args.data).resolve()),
            "lambda": evaluator.coder.lmbda,
            "solver_options": options,
            "domain": (
                "patch"
                if args.task == "equivariance" and model["info"]["method"] == "DL"
                else "image"
            ),
            "relative_error": "norm(a-b) / max(norm(a), norm(b), 1e-12)",
        }
        if args.task == "reconstruction":
            protocol.update(
                density_threshold=args.density_threshold,
                data_range=data["info"].get("data_range", 1.0),
                scale=data["info"].get("scale", 1.0),
            )
            rows = evaluator.reconstruction(
                data["signals"],
                data.get("reference"),
                data.get("masks"),
                data["sample_ids"],
                protocol["data_range"],
                data["info"].get("vector", False),
                protocol["scale"],
                args.density_threshold,
            )
        else:
            if "masks" in data and not data["masks"].all():
                raise ValueError(
                    "Use fully valid data for the full-grid equivariance protocol."
                )
            protocol.update(test_group="D4", objective_gap=args.objective_gap)
            rows = evaluator.equivariance(
                data["signals"],
                sample_ids=data["sample_ids"],
                objective_gap=args.objective_gap,
            )
        path = save_evaluation(args.output, model, protocol, rows)
        if args.figures and args.task == "reconstruction":
            reference = data.get("reference", data["signals"])
            plot_reconstruction(
                reference[0],
                evaluator.last_reconstructions[0],
                path / "reconstruction.png",
                data["info"].get("vector", False),
            )
        evaluations.append(str(path))
        print(path)
    selection_dir = unique_directory(args.output, "selection_" + args.task)
    write_json(selection_dir / "runs.json", {"evaluations": evaluations})
    print(f"Result selection: {selection_dir / 'runs.json'}")


if __name__ == "__main__":
    main()

"""CSV output and seed-level statistics, with no database or run hashes."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dictionary_io import read_json, write_json, unique_directory

METRICS = (
    "psnr",
    "ssim",
    "epe",
    "relative_l2",
    "density",
    "scee",
    "dee",
    "ree",
    "objective_gap",
)


def write_csv(path, rows):
    """Write ordinary rows; preserve identifiers and all per-sample metrics."""
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to save.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Read CSV with the Python standard library."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sample_means(rows):
    """Average group elements and patches within an original sample first."""
    samples = defaultdict(list)
    for row in rows:
        samples[row["sample_id"]].append(row)
    result = []
    for sample, records in samples.items():
        row = {"sample_id": sample}
        for key in METRICS:
            values = [float(r[key]) for r in records if r.get(key, "") != ""]
            if values:
                row[key] = float(np.mean(values))
        result.append(row)
    return result


def save_evaluation(root, model, protocol, rows):
    """Save a separate evaluation run and its complete dictionary reference."""
    name = model["path"].name + "_" + protocol["task"]
    path = unique_directory(root, name)
    write_json(
        path / "info.json",
        {
            "dictionary_path": str(model["path"]),
            "model": model["info"],
            "evaluation": protocol,
        },
    )
    write_csv(path / "metrics.csv", rows)
    samples = sample_means(rows)
    summary = {"samples": len(samples)}
    for key in METRICS:
        values = [r[key] for r in samples if key in r]
        if values:
            summary[key] = float(np.mean(values))
    write_csv(path / "summary.csv", [summary])
    return path


def _comparison_key(info):
    """Group identical experimental conditions, excluding seed/run details."""
    config = dict(info["model"]["config"])
    for key in ("seed", "training_seconds", "atom_norms", "versions"):
        config.pop(key, None)
    return json.dumps(
        {
            "method": info["model"]["method"],
            "config": config,
            "evaluation": info["evaluation"],
        },
        sort_keys=True,
    )


def summarize_evaluations(paths):
    """Return means and sample SD across independent training seeds.

    Duplicate saves/evaluations of the same seed and conditions are rejected.
    List the intended run directories explicitly to resolve duplicates.
    """
    groups = defaultdict(list)
    for path in paths:
        path = Path(path)
        info = read_json(path / "info.json")
        records = read_csv(path / "metrics.csv")
        ids = {
            (r["sample_id"], r.get("patch_id", ""), r.get("element", ""))
            for r in records
        }
        if len(ids) != len(records):
            raise ValueError(f"Duplicate metric records in {path}.")
        groups[_comparison_key(info)].append((info, sample_means(records), ids))
    output = []
    for runs in groups.values():
        info = runs[0][0]
        config = info["model"]["config"]
        seeds = [run[0]["model"]["config"]["seed"] for run in runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                "Repeated seed under the same conditions; select one explicit evaluation directory per seed."
            )
        if any(run[2] != runs[0][2] for run in runs):
            raise ValueError(
                "Runs do not evaluate the same samples/patches/group elements."
            )
        row = {
            "method": info["model"]["method"],
            "label": config.get("label", ""),
            "augmentation": config["augmentation"],
            "group": config.get("symmetry_group", ""),
            "code_fields": json.dumps(
                config.get("code_fields", []), separators=(",", ":")
            ),
            "code_channels": config["code_channels"],
            "parameters": config["learnable_parameters"],
            "training_lambda": config["lambda"],
            "evaluation_lambda": info["evaluation"]["lambda"],
            "task": info["evaluation"]["task"],
            "domain": info["evaluation"]["domain"],
            "seeds": ",".join(map(str, sorted(seeds))),
            "runs": len(runs),
        }
        for key in METRICS:
            values = [
                np.mean([sample[key] for sample in samples])
                for _, samples, _ in runs
                if key in samples[0]
            ]
            if values:
                row[key + "_mean"] = float(np.mean(values))
                row[key + "_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else ""
                )
                row[key + "_var"] = (
                    float(np.var(values, ddof=1)) if len(values) > 1 else ""
                )
        output.append(row)
    return output

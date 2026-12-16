#!/usr/bin/env python3
"""Verify fold selection and aggregate only the selected held-out predictions."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import evaluation_split
from data_prep.create_hierarchy_5fold_split import DEFAULT_FOLD_DIR, fold_keys
from data_prep.create_validation_test_split import json_bytes
from analysis.select_hierarchy_from_validation import score_candidate, select_hierarchy


def load_folds(split_dir: Path):
    split_dir = Path(split_dir).resolve()
    parent = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    if (parent.get("schema_version") != 1 or parent.get("kind") != "fixed_weight_hierarchy_5fold"
            or parent.get("n_splits") != 5 or len(parent["folds"]) != 5):
        raise ValueError("Invalid five-fold manifest")
    records, seen, universe = [], set(), None
    for i, fold in enumerate(parent["folds"], 1):
        if fold["name"] != f"fold_{i}":
            raise ValueError("Unexpected fold name/order")
        root = split_dir / fold["name"]
        if evaluation_split.sha256_file(root / "manifest.json") != fold["manifest_sha256"]:
            raise ValueError("Fold manifest has changed")
        manifest = evaluation_split.load_manifest(root)
        validation, test = (set(manifest["splits"][s]["keys"]) for s in ("validation", "test"))
        if (manifest["seed"] != parent["seed"] or manifest["source_sha256"] != parent["source_sha256"]
                or manifest["source_count"] != parent["source_count"]
                or manifest["training_data"]["overlap_count"] != 0
                or len(fold["test_keys"]) != len(test)
                or test != set(fold["test_keys"]) or seen & test):
            raise ValueError("Fold identity, coverage, or training separation mismatch")
        if universe is None:
            universe = validation | test
        if validation | test != universe:
            raise ValueError("Folds do not share the same source samples")
        seen.update(test)
        records.append((root, manifest))
    if seen != universe or len(seen) != parent["source_count"]:
        raise ValueError("Held-out folds must cover each sample exactly once")
    if [sorted(m["splits"]["test"]["keys"]) for _, m in records] != fold_keys(list(universe), parent["seed"]):
        raise ValueError("Fold membership does not match the recorded sampling rule")
    return parent, records


def write_new_or_identical(path: Path, content: bytes):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace existing result: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(content)


def summarize(split_dir: Path, results_dir: Path):
    split_dir, results_dir = Path(split_dir).resolve(), Path(results_dir).resolve()
    parent, folds = load_folds(split_dir)
    run_config = json.loads((results_dir / "run_config.json").read_text(encoding="utf-8"))
    if run_config["split_manifest_sha256"] != evaluation_split.sha256_file(split_dir / "manifest.json"):
        raise ValueError("Results belong to another five-fold split")
    expected = set(run_config["candidates"])
    if len(expected) != 16:
        raise ValueError("Expected all sixteen hierarchy candidates")
    summaries, predictions, seen = [], [], set()
    for root, manifest in folds:
        result = results_dir / root.name
        selection = select_hierarchy(result / "validation", root)
        saved = json.loads((result / "validation" / "selection.json").read_text(encoding="utf-8"))
        if saved != selection or {c["pattern"] for c in selection["rankings"]} != expected:
            raise ValueError("Selection changed or validation candidates are incomplete")
        tasks = json.loads((result / "test" / "test_data_manifest.json").read_text(encoding="utf-8"))
        if len(tasks) != 1 or tasks[0]["name"] != selection["selected_pattern"]:
            raise ValueError("Test must contain only the validation-selected hierarchy")
        task = tasks[0]
        if task["layer"] != selection["rankings"][0]["layer"]:
            raise ValueError("Selected hierarchy layer mismatch")
        count = manifest["splits"]["test"]["count"]
        score = score_candidate(task, result / "test", root, count, split="test")
        data = json.loads(Path(score["evaluation_data_path"]).read_text(encoding="utf-8"))
        with Path(score["csv_path"]).open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file, escapechar="\\"))
        for key, row in zip(data, rows):
            if key in seen:
                raise ValueError("Duplicate held-out sample")
            seen.add(key)
            predictions.append({"sample_key": key, "fold": root.name,
                                "selected_pattern": selection["selected_pattern"],
                                "prediction": row})
        summaries.append({"fold": root.name, "validation_count": selection["validation_count"],
                          "validation_mean_f1": selection["sample_mean_f1"], **score})
    if len(predictions) != parent["source_count"]:
        raise ValueError("Incomplete held-out predictions")
    means = [f["sample_mean_f1"] for f in summaries]
    summary = {
        "schema_version": 1, "evaluation": "fixed_weight_hierarchy_selection_5fold",
        "metric": "sample_mean_f1", "sample_count": len(predictions),
        "fold_mean_f1": statistics.mean(means),
        "fold_std_f1": statistics.stdev(means), "std_ddof": 1,
        "pooled_sample_mean_f1": math.fsum(float(p["prediction"]["f1"]) for p in predictions) / len(predictions),
        "split_manifest_sha256": evaluation_split.sha256_file(split_dir / "manifest.json"),
        "historical_caveat": parent["historical_caveat"], "folds": summaries,
    }
    predictions.sort(key=lambda p: p["sample_key"])
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=["sample_key", "fold", "selected_pattern", "f1"])
    writer.writeheader()
    writer.writerows({"sample_key": p["sample_key"], "fold": p["fold"],
                     "selected_pattern": p["selected_pattern"], "f1": p["prediction"]["f1"]}
                    for p in predictions)
    artifacts = {results_dir / "summary.json": json_bytes(summary),
                 results_dir / "oof_predictions.json": json_bytes(predictions),
                 results_dir / "oof_scores.csv": csv_buffer.getvalue().encode("utf-8")}
    for path, content in artifacts.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace existing result: {path}")
    for path, content in artifacts.items():
        write_new_or_identical(path, content)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = summarize(args.split_dir, args.results_dir)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Five-fold summary failed: {exc}\n")
    print(f"Fold mean F1: {summary['fold_mean_f1']:.6f} +/- {summary['fold_std_f1']:.6f} (sample SD)")
    print(f"Pooled sample mean F1: {summary['pooled_sample_mean_f1']:.6f}")


if __name__ == "__main__":
    main()

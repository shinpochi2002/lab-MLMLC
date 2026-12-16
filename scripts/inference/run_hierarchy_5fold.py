#!/usr/bin/env python3
"""Select a hierarchy on four folds and test the fixed choice on the fifth."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluation_split import resolve_split_path, sha256_file
from data_prep.create_hierarchy_5fold_split import DEFAULT_FOLD_DIR
from data_prep.create_validation_test_split import json_bytes
from analysis.select_hierarchy_from_validation import select_hierarchy
from analysis.summarize_hierarchy_5fold import load_folds, summarize, write_new_or_identical
from inference import run_all_existing_hierarchy_patterns as runner


def build_plan(split_dir: Path, results_dir: Path, dataset: str):
    _, folds = load_folds(split_dir)
    candidates = [t for t in runner.discover_tasks(results_dir, dataset) if t.layer in {2, 3, 4}]
    if len(candidates) != 16 or len({t.name for t in candidates}) != 16:
        raise ValueError(f"Expected all 16 hierarchy candidates; found {len(candidates)}")
    plan = []
    for root, manifest in folds:
        tasks = {}
        for split in ("validation", "test"):
            destination = results_dir / root.name / split
            tasks[split] = [replace(
                t, evaluation_data_path=str(resolve_split_path(Path(t.evaluation_data_path), split, root)),
                out_csv_path=str(destination / f"{t.name}_results.csv"),
                log_path=str(destination / "logs" / f"{t.name}.log")) for t in candidates]
            runner.validate_evaluation_data(tasks[split], dataset)
        plan.append((root, manifest, tasks))
    return candidates, plan


def execute_tasks(tasks, destination, python_cmd):
    runner.write_manifest(tasks, destination)
    records = []
    for task in tasks:
        print(f"Running {destination.parent.name}/{destination.name}/{task.name}", flush=True)
        record = runner.run_task(task, python_cmd, skip_existing=False)
        records.append(record)
        write_path = destination / "run_summary.json"
        # This directory is exclusively owned by this invocation.
        write_path.write_bytes(json_bytes(records))
        if record["returncode"] != 0:
            raise RuntimeError(f"Evaluation failed: {task.name}; log: {task.log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--results-dir", type=Path, required=True, help="New, non-existing output directory.")
    parser.add_argument("--dataset", choices=["masked", "unmasked"], default="masked")
    parser.add_argument("--python", default=os.getenv("MODEL_PYTHON", sys.executable))
    parser.add_argument("--dry-run", action="store_true", help="Verify all folds and list candidates without writes or model execution.")
    args = parser.parse_args()
    split_dir, results_dir = args.split_dir.resolve(), args.results_dir.resolve()
    try:
        candidates, plan = build_plan(split_dir, results_dir, args.dataset)
        for root, manifest, _ in plan:
            print(f"{root.name}: validation={manifest['splits']['validation']['count']}, "
                  f"test={manifest['splits']['test']['count']}; 16 validation runs + 1 selected test run")
        print("Candidates: " + ", ".join(t.name for t in candidates))
        if args.dry_run:
            return 0
        # Never reuse old predictions or replace research artifacts implicitly.
        results_dir.mkdir(parents=True, exist_ok=False)
        config = {
            "schema_version": 1, "dataset": args.dataset, "python": args.python,
            "candidates": [t.name for t in candidates],
            "split_manifest_sha256": sha256_file(split_dir / "manifest.json"),
            "inference_script_sha256": {t.script_path: sha256_file(Path(t.script_path)) for t in candidates},
            "inference_threshold_environment": os.getenv("INFERENCE_THRESHOLD"),
        }
        write_new_or_identical(results_dir / "run_config.json", json_bytes(config))
        for root, _, tasks in plan:
            validation_dir = results_dir / root.name / "validation"
            execute_tasks(tasks["validation"], validation_dir, args.python)
            selection = select_hierarchy(validation_dir, root)
            write_new_or_identical(validation_dir / "selection.json", json_bytes(selection))
            selected = [t for t in tasks["test"] if t.name == selection["selected_pattern"]]
            execute_tasks(selected, results_dir / root.name / "test", args.python)
        summary = summarize(split_dir, results_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, csv.Error) as exc:
        print(f"Five-fold evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Mean F1={summary['fold_mean_f1']:.6f}; sample SD={summary['fold_std_f1']:.6f}")
    print(f"Pooled F1={summary['pooled_sample_mean_f1']:.6f}; results: {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

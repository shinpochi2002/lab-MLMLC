#!/usr/bin/env python3
"""Compare v1 final API recommendations at thresholds 0.1 through 0.9.

No inference or output by default. --run is required. Both hierarchy and API
classification use the same threshold. Existing selection records are untouched.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from run_all_existing_hierarchy_patterns import (
    LAB_ROOT, MASKED_DATASET, discover_tasks, validate_evaluation_data,
    resolve_split_path, DEFAULT_SPLIT_DIR,
)
from common.project_paths import (
    HIERARCHY_CHECKPOINTS_DIR, CATEGORY_KFOLD_CHECKPOINTS_DIR,
    API_CATEGORY_LIST_DIR, BERT_BASE_DIR,
)

THRESHOLDS = tuple(i / 10 for i in range(1, 10))
DEFAULT_OUTPUT = LAB_ROOT / "results/hierarchy/v1_test_threshold_sweep_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def validate_csv(path, dataset):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(dataset), f"Incomplete CSV: {path}")
    means = {key: 0.0 for key in ("precision", "recall", "f1")}
    for index, (row, entry) in enumerate(zip(rows, dataset.values())):
        text = str(entry.get("description", "")) if isinstance(entry, dict) else str(entry[1])
        true = set(map(str, entry.get("apis", []))) if isinstance(entry, dict) else set(map(str, entry[2]))
        require(int(row["idx"]) == index and row["text"] == text
                and set(json.loads(row["true_apis"])) == true,
                f"CSV sample identity differs: {path}, row {index}")
        pred = set(json.loads(row["pred_apis"]))
        tp = len(true & pred)
        precision = tp / len(pred) if pred else 0.0
        recall = tp / len(true) if true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        for key, value in zip(means, (precision, recall, f1)):
            require(math.isclose(float(row[key]), value, abs_tol=1e-12),
                    f"CSV {key} differs: {path}, row {index}")
            means[key] += value / len(rows)
    return {"samples": len(rows), **{"sample_mean_" + k: v for k, v in means.items()}}


def prepare(output, split):
    tasks = [t for t in discover_tasks(output, dataset=MASKED_DATASET) if t.layer in {2, 3, 4}]
    expected = {r["pattern"] for r in read(
        LAB_ROOT / "results/hierarchy/hierarchy_existing_models_api_name_masked/validation/selection.json"
    )["rankings"]}
    require(len(tasks) == 16 and {t.name for t in tasks} == expected,
            "Expected exactly the 16 v1 structures")
    tasks = [replace(t, evaluation_data_path=str(resolve_split_path(
        Path(t.evaluation_data_path), split, DEFAULT_SPLIT_DIR))) for t in tasks]
    validate_evaluation_data(tasks, MASKED_DATASET)
    count = 236 if split == "test" else 100
    datasets = {t.name: read(t.evaluation_data_path) for t in tasks}
    canonical = None
    for task in tasks:
        data = datasets[task.name]
        require(len(data) == count, f"Fixed {split} sample count differs: {task.name}")
        normalized = [(k, str(v["description"]), sorted(set(v["apis"])))
                      for k, v in data.items()]
        if canonical is None:
            canonical = normalized
        require(normalized == canonical, "Evaluation records differ across structures")
    scripts = {Path(t.script_path) for t in tasks} | {
        Path(__file__), LAB_ROOT / "scripts/common/inference_threshold.py",
        LAB_ROOT / "scripts/common/project_paths.py",
        LAB_ROOT / "scripts/common/evaluation_split.py",
        LAB_ROOT / "scripts/inference/run_all_existing_hierarchy_patterns.py",
    }
    # Stat snapshots avoid reading hundreds of GB of unchanged v1 weights.
    # They detect common model edits but are not content-hash guarantees.
    inventory = {}
    for directory in [HIERARCHY_CHECKPOINTS_DIR, CATEGORY_KFOLD_CHECKPOINTS_DIR,
                      API_CATEGORY_LIST_DIR, BERT_BASE_DIR]:
        require(directory.is_dir(), f"Missing model/label directory: {directory}")
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                st = p.stat()
                inventory[str(p)] = [st.st_size, st.st_mtime_ns]
    identity = {
        "model": "v1_legacy", "purpose": "threshold_sensitivity_comparison",
        "split": split, "samples": count, "thresholds": list(THRESHOLDS),
        "threshold_scope": "hierarchy_and_final_api", "comparison": ">=",
        "python": str(Path(sys.executable).resolve()),
        "split_manifest_sha256": sha(DEFAULT_SPLIT_DIR / "manifest.json"),
        "code_sha256": {str(p): sha(p) for p in sorted(scripts)},
        "model_label_inventory_size_mtime_ns": inventory,
        "tasks": [{k: v for k, v in asdict(t).items() if k not in
                   {"out_csv_path", "log_path"}} for t in tasks],
        "dataset_sha256": {t.name: sha(t.evaluation_data_path) for t in tasks},
    }
    return tasks, datasets, identity


def completed_attempt(directory, fingerprint, dataset):
    completed = list(directory.glob("attempt_*/completion.json"))
    require(len(completed) <= 1, f"Multiple completions: {directory}")
    if not completed:
        return None
    p = completed[0]
    record = read(p)
    require(record["fingerprint"] == fingerprint, f"Completion identity differs: {p}")
    require(record["returncode"] == 0, f"Invalid completion return code: {p}")
    csv_path = p.parent / "results.csv"
    require(sha(csv_path) == record["csv_sha256"], f"Completed CSV changed: {csv_path}")
    metrics = validate_csv(csv_path, dataset)
    require(metrics == record["metrics"], f"Completed metrics changed: {p}")
    return record


def run_attempt(task, threshold, directory, dataset, fingerprint):
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while (directory / f"attempt_{number:04d}").exists():
        number += 1
    attempt = directory / f"attempt_{number:04d}"
    attempt.mkdir()
    env = os.environ.copy()
    env.update(INFERENCE_THRESHOLD=f"{threshold:.1f}", TARGET=task.target,
               EVALUATION_DATA_PATH=task.evaluation_data_path,
               OUT_CSV_PATH=str(attempt / "results.csv"), PYTHONUNBUFFERED="1")
    if task.layer1_category_num:
        env["LAYER1_CATEGORY_NUM"] = task.layer1_category_num
    started = time.monotonic()
    atomic_json(attempt / "task.json", {"fingerprint": fingerprint,
                "threshold": threshold, "task": asdict(task)})
    with (attempt / "console.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, task.script_path], cwd=LAB_ROOT,
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            returncode = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    require(returncode == 0, f"Inference failed rc={returncode}: {attempt / 'console.log'}")
    metrics = validate_csv(attempt / "results.csv", dataset)
    record = {"pattern": task.name, "threshold": threshold,
              "fingerprint": fingerprint, "returncode": returncode,
              "seconds": time.monotonic() - started,
              "csv_path": str(attempt / "results.csv"),
              "csv_sha256": sha(attempt / "results.csv"), "metrics": metrics}
    atomic_json(attempt / "completion.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    try:
        require(not args.resume or args.run, "--resume requires --run")
        require(not output.exists() or args.resume, "Output exists; use matching --run --resume or a new output")
        require(not args.resume or output.is_dir(), "Resume output does not exist")
        tasks, datasets, identity = prepare(output, args.split)
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        print(json.dumps({"mode": "run" if args.run else "dry-run", "split": args.split,
              "patterns": len(tasks), "thresholds": list(THRESHOLDS),
              "conditions": len(tasks) * len(THRESHOLDS), "samples": identity["samples"],
              "threshold_scope": identity["threshold_scope"], "output": str(output)}, ensure_ascii=False), flush=True)
        if not args.run:
            return 0
        manifest = output / "run_manifest.json"
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
        run_lock = (output / ".launcher.lock").open("a")
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            run_lock.close()
            raise ValueError("Another launcher is using this output")
        if args.resume:
            saved = read(manifest)
            require(saved["fingerprint"] == fingerprint and saved["identity"] == identity,
                    "Resume inputs changed; preserve output and use a new directory")
        else:
            atomic_json(manifest, {"fingerprint": fingerprint, "identity": identity})
        records = []
        try:
            for threshold in THRESHOLDS:
                for task in tasks:
                    directory = output / f"threshold_{threshold:.1f}" / task.name
                    record = completed_attempt(directory, fingerprint, datasets[task.name])
                    if record is None:
                        print(f"[{len(records)+1}/144] threshold={threshold:.1f} {task.name}", flush=True)
                        record = run_attempt(task, threshold, directory, datasets[task.name], fingerprint)
                    records.append(record)
                    atomic_json(output / "run_summary.json", {
                        "state": "running", "completed": len(records), "total": 144,
                        "summaries": records})
            atomic_json(output / "run_summary.json", {
                "state": "complete", "completed": 144, "total": 144, "summaries": records})
        except BaseException:
            atomic_json(output / "run_summary.json", {
                "state": "interrupted", "completed": len(records), "total": 144,
                "summaries": records})
            raise
        print(f"Complete: {output / 'run_summary.json'}", flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; use the same command with --resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

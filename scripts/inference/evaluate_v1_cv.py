#!/usr/bin/env python3
"""v1-CV ⑥: 保存した予測確率から、階層全体の推薦性能 S_k と CV Score を計算する（モデル・GPU は使わない）。

設計書: docs/common_outer_cv_design.md §3。
- 回 k の CV検証fold の Mashup を、回 k の分類器の予測だけで第1層から API まで辿る（閾値 >= 0.5）。
  辿り方・サンプルごとの Precision/Recall/F1・CSV は既存の評価器 run_phase4_v2_hierarchy_evaluation.py の
  関数（evaluate / traverse_pattern / f_metrics / csv_bytes）をそのまま使い、ここでは書き直さない。
- S_k = サンプルごとの F1 の平均（主指標。API ラベル単位の macro-F1 ではない）。
  CV Score = S_1..S_5 の平均 ± 標本標準偏差（n-1）。補助として Precision・Recall・micro-F1、最小・最大、
  回ごとの構造の順位を出す。16構造すべてを固定の順（定義順）で出し、CV Score で構造を選ばない。
- 学習しなかった分類器は空集合を返す。
- 全ジョブ（4,025件）が完了し、すべての予測がタスク定義・ハッシュと一致したときだけ点数を計算する。
  途中の点数は出さない。
- 既定は dry-run（照合だけで、点数を計算も表示もしない）。--write のときだけ新規ディレクトリに書き、
  既存なら停止する。
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import statistics
import sys
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
DRIVER_PATH = Path(__file__).with_name("run_phase4_v2_hierarchy_evaluation.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


driver = _load("v1_cv_evaluation_driver", DRIVER_PATH)  # standard library only at import time
require, read, sha, digest = driver.require, driver.read, driver.sha256_file, driver.digest

FOLDS = [f"fold_{i:02d}" for i in range(1, 6)]
DEFAULT_RUN = ROOT / "results/hierarchical_api_selection/v1_cv_folds_v1"
DEFAULT_TASKS = ROOT / "data/hierarchical_api_selection/v1_cv_tasks_v1"
DEFAULT_MASKED = ROOT / "data/hierarchical_api_selection/v1_cv_masked_inputs_v1"
DEFAULT_OUTPUT = ROOT / "results/hierarchy/v1_cv_eval_v1/cv_score"
RECORDS = "data/hierarchical_api_selection/group_5fold_v1/source_records/unified_services.json"
DEFINITIONS = "data/hierarchical_api_selection/classifier_cv_v1/manifests/classifier_manifest.json"
FORMAT_VERSION = "v1_cv_evaluation_v1"
LAUNCHER_FORMAT = "v1_cv_launcher_v1"
TASKS_FORMAT = "v1_cv_tasks_v2"
WORKER_FORMAT = "v1_cv_train_fold_v2"
EXPECTED_CLASSIFIERS = 805
METRICS = ["f1", "precision", "recall", "micro_f1"]  # f1 (sample mean) is the primary metric


# --------------------------------------------------------------------------- inputs

def load_task_definitions(tasks_dir: Path) -> dict[str, Any]:
    """Task definitions, ground truth and classifier definitions, all hash-checked against the manifest."""
    manifest = read(tasks_dir / "manifest.json")
    require(manifest["format_version"] == TASKS_FORMAT, "Task definition format differs")
    outputs = manifest["outputs_sha256"]
    for name in ["classifiers.json"] + [f"partitions/{f}.json" for f in FOLDS]:
        require(sha(tasks_dir / name) == outputs[name], f"Task definition changed: {name}")
    for name in [RECORDS, DEFINITIONS]:
        require(sha(ROOT / name) == manifest["inputs_sha256"][name], f"Input changed: {name}")
    classifiers = read(tasks_dir / "classifiers.json")
    require(len(classifiers) == EXPECTED_CLASSIFIERS, "Classifier count differs")
    definitions = {d["classifier_uid"]: d for d in read(ROOT / DEFINITIONS)["classifiers"]}
    require(set(definitions) == set(classifiers), "Classifier definitions differ from the tasks")
    for uid, c in classifiers.items():
        require(definitions[uid]["output_labels"] == c["output_labels"] and definitions[uid]["task"] == c["task"],
                f"Classifier definition differs: {uid}")
    partitions = {f: read(tasks_dir / f"partitions/{f}.json") for f in FOLDS}
    for f, part in partitions.items():
        require(part["partition"] == f and set(part["tasks"]) == set(classifiers), f"Partition content differs: {f}")
    truth = {r["entity_id"]: list(r["api_labels"] or []) for r in read(ROOT / RECORDS) if r["source_type"] == "mashup"}
    check_ground_truth(partitions, truth, classifiers)
    return {"manifest": manifest, "manifest_sha256": sha(tasks_dir / "manifest.json"), "classifiers": classifiers,
            "definitions": definitions, "partitions": partitions, "truth": truth}


def check_ground_truth(partitions: dict[str, Any], truth: dict[str, list[str]], classifiers: dict[str, Any]) -> None:
    ids = [e for f in FOLDS for e in partitions[f]["cv_validation_mashup_ids"]]
    require(len(ids) == len(set(ids)) and set(ids) == set(truth),
            "CV validation folds must cover every development mashup exactly once")
    candidates = {a for c in classifiers.values() if c["task"] == "api_classification" for a in c["output_labels"]}
    for e in ids:
        require(bool(truth[e]) and set(truth[e]) <= candidates, f"Empty or non-candidate ground truth: {e}")


def load_masked_texts(masked_dir: Path, plan: dict[str, Any]) -> dict[str, str]:
    expected = plan["identity"]["masked"]
    require(sha(masked_dir / "manifest.json") == expected["manifest_sha256"]
            and sha(masked_dir / "mashup_masked_texts.json") == expected["masked_texts_sha256"],
            "Masked texts differ from the ones used for prediction")
    return {e: v["masked_text"] for e, v in read(masked_dir / "mashup_masked_texts.json").items()}


def load_plan(run_dir: Path, tasks: dict[str, Any]) -> dict[str, Any]:
    """The complete production folds run of these task definitions; never a pilot or a partial run."""
    require((run_dir / "run_manifest.json").is_file(), f"Not a v1-CV run: {run_dir}")
    plan = read(run_dir / "run_manifest.json")
    identity = plan["identity"]
    require(digest(identity) == plan["fingerprint"], "Run fingerprint does not match its identity")
    require(identity["format_version"] == LAUNCHER_FORMAT and identity["worker_format_version"] == WORKER_FORMAT,
            "Run format differs")
    require(identity["stage"] == "folds" and identity["partitions"] == FOLDS
            and identity["pilot"] is None and identity["pilot_jobs"] is None, "Not the full folds run (pilot or final)")
    require(identity["tasks_manifest_sha256"] == tasks["manifest_sha256"], "Run used other task definitions")
    for f in FOLDS:
        ids = identity["input_identities"][f]
        require(ids["partition_sha256"] == tasks["manifest"]["outputs_sha256"][f"partitions/{f}.json"]
                and ids["classifiers_sha256"] == tasks["manifest"]["outputs_sha256"]["classifiers.json"],
                f"Run used another partition file: {f}")
    keys = [(j["partition"], j["uid"]) for j in plan["jobs"]]
    require(len(keys) == len(set(keys)) == len(FOLDS) * EXPECTED_CLASSIFIERS
            and set(keys) == {(f, u) for f in FOLDS for u in tasks["classifiers"]}, "Run job list differs")
    require(digest([list(k) for k in keys]) == identity["jobs_sha256"], "Run job list was edited")
    done = sum((run_dir / "classifiers" / f / u / "completed.json").is_file() for f, u in keys)
    require(done == len(keys) and (run_dir / "all_completed.json").is_file(),
            f"Training is not complete ({done}/{len(keys)}). Scores are computed only after all jobs finish.")
    completed = read(run_dir / "all_completed.json")
    require(completed["fingerprint"] == plan["fingerprint"] and completed["count"] == len(keys),
            "Completion record differs")
    return plan


def load_job(run_dir: Path, plan: dict[str, Any], fold: str, uid: str, task: dict[str, Any], labels: list[str],
             cv_ids: list[str]) -> dict[str, Any]:
    """One verified job: {trained, actual_epochs, probabilities (None if not trained)}."""
    name = f"{fold}/{uid}"
    directory = run_dir / "classifiers" / fold / uid
    marker = read(directory / "completed.json")
    require(marker["partition"] == fold and marker["uid"] == uid and marker["fingerprint"] == plan["fingerprint"],
            f"Completion identity differs: {name}")
    require(re.fullmatch(r"attempt_\d{4}", marker["attempt"]) is not None, f"Unsafe attempt name: {name}")
    result = directory / marker["attempt"] / "result"
    report, verified = read(result / "training_results.json"), marker["verification"]
    require(report["format_version"] == WORKER_FORMAT and report["classifier_uid"] == uid and report["partition"] == fold
            and report["inputs"] == plan["identity"]["input_identities"][fold], f"Result identity differs: {name}")
    require(report["stopping"] == verified["stopping"] == task["stopping"]
            and report["fixed_epochs"] == task["fixed_epochs"], f"Stopping rule differs: {name}")
    trained = task["stopping"] != "not_trained"
    require(report["trained"] is trained and verified["trained"] is trained, f"Trained flag differs: {name}")
    if not trained:
        require(not (result / "predictions.json").exists(), f"Untrained classifier has predictions: {name}")
        return {"trained": False, "actual_epochs": None, "probabilities": None}
    path = result / "predictions.json"
    require(sha(path) == report["predictions_sha256"] == verified["predictions_sha256"], f"Predictions changed: {name}")
    p = read(path)
    require(p["format_version"] == WORKER_FORMAT and p["classifier_uid"] == uid and p["partition"] == fold
            and p["weights_sha256"] == report["weights_sha256"] == verified["weights_sha256"],
            f"Prediction identity differs: {name}")
    require(p["entity_ids"] == cv_ids, f"Prediction entities differ from the CV validation fold: {name}")
    require(p["output_labels"] == labels, f"Prediction label order differs: {name}")
    require(p["threshold"] == driver.THRESHOLD and p["threshold_comparison"] == ">=", f"Threshold differs: {name}")
    rows = p["probabilities"]
    require(len(rows) == len(cv_ids) and all(
        len(row) == len(labels) and all(type(v) is float and math.isfinite(v) and 0.0 <= v <= 1.0 for v in row)
        for row in rows), f"Invalid probabilities: {name}")
    return {"trained": True, "actual_epochs": verified["actual_epochs"], "probabilities": rows}


# --------------------------------------------------------------------------- scoring

class SavedPredictor:
    """Drop-in for the driver's Predictor: thresholds saved probabilities of ONE fold's classifiers."""

    def __init__(self, labels: dict[str, list[str]], probabilities: dict[str, Any]):
        self.labels, self.probabilities = labels, probabilities

    def predict(self, uid: str, indices: list[int]) -> dict[int, list[str]]:
        rows = self.probabilities[uid]
        if rows is None:  # not trained in this fold -> recommends nothing
            return {i: [] for i in indices}
        labels = self.labels[uid]
        return {i: [z for z, v in zip(labels, rows[i]) if v >= driver.THRESHOLD] for i in indices}


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp, fp, fn = (sum(r[k] for r in rows) for k in ["tp", "fp", "fn"])
    return {"samples": len(rows), "f1": statistics.fmean(r["f1"] for r in rows),
            "precision": statistics.fmean(r["precision"] for r in rows),
            "recall": statistics.fmean(r["recall"] for r in rows),
            "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "empty_recommendations": sum(not r["pred_apis"] for r in rows),
            "mean_recommended_apis": statistics.fmean(len(r["pred_apis"]) for r in rows)}


def evaluate_fold(patterns: list[dict[str, Any]], records: list[tuple], labels: dict[str, list[str]],
                  probabilities: dict[str, Any], definitions: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    category_index, api_index = driver.category_indexes({"definitions": definitions})
    return driver.evaluate(patterns, records, SavedPredictor(labels, probabilities), category_index, api_index)


def cv_summary(patterns: list[str], scores: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """scores[fold][pattern] -> CV Score per pattern, in definition order (never sorted by score)."""
    ranks = {f: {p: 1 + sum(scores[f][q]["f1"] > scores[f][p]["f1"] for q in patterns) for p in patterns} for f in scores}
    out = []
    for p in patterns:
        row: dict[str, Any] = {"pattern": p}
        for m in METRICS:
            values = [scores[f][p][m] for f in scores]
            row[m] = {"mean": statistics.fmean(values), "std": statistics.stdev(values), "min": min(values),
                      "max": max(values), "folds": dict(zip(scores, values))}
        row["f1_rank_by_fold"] = {f: ranks[f][p] for f in scores}
        row["empty_recommendations_by_fold"] = {f: scores[f][p]["empty_recommendations"] for f in scores}
        row["mean_recommended_apis_by_fold"] = {f: scores[f][p]["mean_recommended_apis"] for f in scores}
        out.append(row)
    return out


def disclosure_counts(tasks: dict[str, Any], jobs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Counts that must be reported with the CV Score (design §4, §11)."""
    positives = {}
    for uid, c in tasks["classifiers"].items():
        if c["task"] == "api_classification":
            require(sha(ROOT / c["input_path"]) == c["input_sha256"], f"Pool changed: {uid}")
            positives[uid] = {m["entity_id"]: m["target_labels"] for m in read(ROOT / c["input_path"])["members"]}
    out = {}
    for f in FOLDS:
        part = tasks["partitions"][f]["tasks"]
        unseen = []
        for uid, target in positives.items():
            seen = {z for e in part[uid]["train_entity_ids"] for z in target[e]}
            unseen += [z for z in tasks["classifiers"][uid]["output_labels"] if z not in seen]
        in_truth = {a for e in tasks["partitions"][f]["cv_validation_mashup_ids"] for a in tasks["truth"][e]}
        out[f] = {
            "cv_validation_mashups": len(tasks["partitions"][f]["cv_validation_mashup_ids"]),
            "m2_multi_output_tasks": tasks["manifest"]["summary"][f]["m2_multi_output_tasks"],
            "not_trained": sorted(u for u, t in part.items() if t["stopping"] == "not_trained"),
            "one_positive_3_epochs": sum(t["fixed_epochs"] == 3 for t in part.values()),
            "fixed_50_epochs": sum(t["fixed_epochs"] == 50 for t in part.values()),
            "api_labels_without_train_positive": sorted(unseen),
            "api_labels_without_train_positive_in_ground_truth": sorted(set(unseen) & in_truth),
            "es_jobs_reaching_max_epochs": sum(j["actual_epochs"] == 50 for u, j in jobs[f].items()
                                               if part[u]["stopping"] == "early_stopping"),
        }
    return out


# --------------------------------------------------------------------------- output

def csv_text(fields: list[str], rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def summary_csv(summary: list[dict[str, Any]]) -> bytes:
    rows = []
    for s in summary:
        row = {"pattern": s["pattern"]}
        for m in METRICS:
            row.update({f"{m}_mean": s[m]["mean"], f"{m}_std": s[m]["std"], f"{m}_min": s[m]["min"], f"{m}_max": s[m]["max"]})
        row.update({f"f1_{f}": v for f, v in s["f1"]["folds"].items()})
        row.update({f"rank_{f}": v for f, v in s["f1_rank_by_fold"].items()})
        rows.append(row)
    return csv_text(list(rows[0]), rows)


def write_outputs(output: Path, files: dict[str, bytes]) -> None:
    require(not output.exists(), f"Output already exists; refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.tmp.{secrets.token_hex(8)}"
    os.mkdir(staging, 0o755)
    created: list[Path] = []
    try:
        for name, content in files.items():
            path = staging / name
            path.parent.mkdir(exist_ok=True)
            created.append(path)
            with path.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        require(not output.exists(), f"Output already exists; refusing to overwrite: {output}")
        os.rename(staging, output)
    except BaseException:
        if staging.exists():  # only the files and directories created above
            for path in created:
                path.unlink(missing_ok=True)
            for path in sorted({p.parent for p in created} - {staging}):
                path.rmdir()
            staging.rmdir()
        raise


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- main

def load_all(run_dir: Path, tasks_dir: Path, masked_dir: Path) -> dict[str, Any]:
    """Load and verify everything. Raises before any score is computed if anything is missing or differs."""
    tasks = load_task_definitions(tasks_dir)
    plan = load_plan(run_dir, tasks)
    texts = load_masked_texts(masked_dir, plan)
    jobs = {f: {uid: load_job(run_dir, plan, f, uid, tasks["partitions"][f]["tasks"][uid], c["output_labels"],
                              tasks["partitions"][f]["cv_validation_mashup_ids"])
                for uid, c in tasks["classifiers"].items()} for f in FOLDS}
    return {"tasks": tasks, "plan": plan, "texts": texts, "jobs": jobs}


def compute(loaded: dict[str, Any]) -> dict[str, bytes]:
    tasks, jobs = loaded["tasks"], loaded["jobs"]
    patterns = driver.load_patterns()
    names = [p["pattern"] for p in patterns]
    labels = {u: c["output_labels"] for u, c in tasks["classifiers"].items()}
    files: dict[str, bytes] = {}
    scores: dict[str, dict[str, dict[str, Any]]] = {}
    for f in FOLDS:
        records = [(e, loaded["texts"][e], tasks["truth"][e], None)
                   for e in tasks["partitions"][f]["cv_validation_mashup_ids"]]
        rows = evaluate_fold(patterns, records, labels, {u: j["probabilities"] for u, j in jobs[f].items()},
                             tasks["definitions"])
        scores[f] = {p: score_rows(rows[p]) for p in names}
        for p in names:
            files[f"{f}/{p}_results.csv"] = driver.csv_bytes(rows[p])
    summary = cv_summary(names, scores)
    fold_rows = [{"fold": f, "pattern": p, **scores[f][p]} for f in FOLDS for p in names]
    files["cv_score.csv"] = summary_csv(summary)
    files["fold_scores.csv"] = csv_text(list(fold_rows[0]), fold_rows)
    files["cv_score.json"] = json_bytes({
        "format_version": FORMAT_VERSION,
        "primary_metric": "f1 = mean over mashups of per-mashup F1 (not label-wise macro-F1)",
        "std": "sample standard deviation over 5 folds (n-1)",
        "rank": "1 = highest fold f1 among the 16 hierarchies; ties share the better rank",
        "notes": ["Hierarchies are listed in definition order. Do not select a hierarchy by CV Score.",
                  "Do not compare directly with the fixed 100/236 results: ground truth has 1.54 APIs per mashup here "
                  "and 2.13 in the fixed 336, and fold models train on 64% of the data.",
                  "The 5 fold scores share training data; the std describes variation over folds, not a confidence interval."],
        "cv_score": summary, "disclosure": disclosure_counts(tasks, jobs)})
    files["manifest.json"] = json_bytes({
        "format_version": FORMAT_VERSION, "run_fingerprint": loaded["plan"]["fingerprint"],
        "tasks_manifest_sha256": tasks["manifest_sha256"], "masked": loaded["plan"]["identity"]["masked"],
        "label_schema_sha256": sha(driver.P1 / "manifests/label_schema.json"),
        "threshold": driver.THRESHOLD, "threshold_comparison": ">=",
        "implementation_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), DRIVER_PATH.resolve()]},
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "outputs_sha256": {k: driver.hashlib.sha256(v).hexdigest() for k, v in files.items()}})
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="Completed --stage folds output.")
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--masked-dir", type=Path, default=DEFAULT_MASKED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write", action="store_true", help="Compute scores and create the output directory.")
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists(), f"Output already exists; refusing to overwrite: {args.output}")
        loaded = load_all(args.run_dir, args.tasks_dir, args.masked_dir)
        stopping = collections.Counter(t["stopping"] for f in FOLDS for t in loaded["tasks"]["partitions"][f]["tasks"].values())
        print(json.dumps({"verified_jobs": sum(map(len, loaded["jobs"].values())), "stopping": dict(stopping),
                          "fingerprint": loaded["plan"]["fingerprint"], "output": str(args.output)}, ensure_ascii=False))
        if not args.write:
            print("Dry-run: all inputs verified. No score computed, nothing written. Use --write to evaluate.")
            return 0
        write_outputs(args.output, compute(loaded))
        print(f"Wrote {args.output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"v1-CV evaluation stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

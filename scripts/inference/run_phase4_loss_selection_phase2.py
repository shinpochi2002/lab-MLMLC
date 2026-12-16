#!/usr/bin/env python3
"""Validation-only Phase 2 evaluator for the loss-selection audit.

This runner reuses the Phase 4 v2 hierarchy evaluator but deliberately exposes
no Test split.  It can replace exactly one root category classifier with a
Phase 1 epoch checkpoint while leaving every downstream classifier unchanged.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BASE_SCRIPT = ROOT / "scripts/inference/run_phase4_v2_hierarchy_evaluation.py"
AUDIT_ROOT = ROOT / "results/hierarchical_api_selection/phase4_loss_selection_audit"

SPEC = importlib.util.spec_from_file_location("phase4_v2_hierarchy_evaluation", BASE_SCRIPT)
BASE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(BASE)

EXPERIMENT_ID = "phase4_loss_selection_audit_phase2_v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pattern", required=True, help="One exact hierarchy pattern")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=BASE.DEFAULT_MODEL_ROOT)
    parser.add_argument("--split-dir", type=Path, default=BASE.DEFAULT_SPLIT_DIR)
    parser.add_argument("--override-manifest", type=Path,
                        help="Optional Phase 1 root-checkpoint override manifest")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--run", action="store_true", help="Execute inference; otherwise dry-run")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def load_validation_manifest(split_dir: Path) -> dict[str, Any]:
    """Load only the Validation100 contract; Test membership is never accessed."""
    manifest_path = split_dir / "manifest.json"
    manifest = BASE.read(manifest_path)
    BASE.require(manifest.get("schema_version") == 1, "Unsupported fixed split manifest")
    validation = manifest["splits"]["validation"]
    BASE.require(validation.get("count") == 100 and len(validation.get("keys", [])) == 100,
                 "Fixed Validation100 size changed")
    BASE.require(len(set(validation["keys"])) == 100, "Duplicate fixed Validation100 key")
    return manifest


def _under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _best_epoch(history: list[dict[str, Any]], view: str) -> int:
    fields = {
        "loss_min": ("validation_loss", False),
        "micro_f1_max": ("micro_f1", True),
        "sample_f1_max": ("sample_f1", True),
        "recall_max": ("recall", True),
    }
    BASE.require(view in fields, f"Unsupported selection_view: {view}")
    field, maximize = fields[view]
    key = (lambda row: (row[field], -row["epoch"])) if maximize else (
        lambda row: (-row[field], -row["epoch"]))
    return int(max(history, key=key)["epoch"])


def apply_override(registry: dict[str, Any], manifest_path: Path,
                   pattern: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = manifest_path.resolve()
    BASE.require(manifest_path.is_file() and not manifest_path.is_symlink(),
                 "Override manifest must be a regular non-symlink file")
    manifest = BASE.read(manifest_path)
    BASE.require(manifest.get("schema_version") == 1, "Unsupported override manifest")
    BASE.require(manifest.get("experiment_id") == EXPERIMENT_ID, "Wrong override experiment")
    BASE.require(manifest.get("evaluation_split") == "validation", "Override is not Validation-only")
    BASE.require(manifest.get("pattern") == pattern, "Override pattern differs")
    entries = manifest.get("overrides")
    BASE.require(isinstance(entries, list) and len(entries) == 1,
                 "Exactly one root override is required")
    entry = entries[0]
    uid = entry.get("classifier_uid")
    BASE.require(uid in registry["definitions"], f"Unknown override classifier: {uid}")
    definition = registry["definitions"][uid]
    BASE.require(definition["task"] == "category_classification"
                 and definition["pattern"] == pattern
                 and int(definition["layer"]) == 1
                 and definition["parent_path"] == [],
                 "Override must be the selected pattern's root category classifier")

    checkpoint = Path(entry.get("checkpoint_path", "")).resolve()
    source_results_path = Path(entry.get("source_training_results", "")).resolve()
    source_config_path = Path(entry.get("source_experiment_config", "")).resolve()
    for candidate, name in [(checkpoint, "checkpoint"),
                            (source_results_path, "source results"),
                            (source_config_path, "source config")]:
        BASE.require(_under(candidate, AUDIT_ROOT.resolve()), f"Override {name} is outside audit root")
        BASE.require(candidate.is_file() and not candidate.is_symlink(),
                     f"Override {name} must be a regular non-symlink file")

    source_results = BASE.read(source_results_path)
    source_config = BASE.read(source_config_path)
    BASE.require(source_results.get("status") == "complete"
                 and source_results.get("classifier_uid") == uid,
                 "Phase 1 source result is incomplete or belongs to another classifier")
    BASE.require(source_results.get("fixed_validation_used") is False
                 and source_results.get("fixed_test_used") is False,
                 "Phase 1 source used fixed evaluation data")
    BASE.require(source_config.get("classifier_uid") == uid
                 and source_config.get("output_labels") == registry["artifacts"][uid]["labels"],
                 "Override output-label identity/order differs")
    BASE.require(source_config.get("threshold") == BASE.THRESHOLD,
                 "Phase 1 threshold differs from hierarchy evaluation")

    epoch = int(entry.get("epoch", 0))
    history = source_results.get("history", [])
    row = next((item for item in history if int(item.get("epoch", -1)) == epoch), None)
    BASE.require(row is not None, "Override epoch is absent from Phase 1 history")
    BASE.require(epoch == _best_epoch(history, entry.get("selection_view", "")),
                 "Override epoch does not match its declared selection_view")
    expected_checkpoint = (source_results_path.parent / row["checkpoint_path"]).resolve()
    BASE.require(checkpoint == expected_checkpoint, "Override checkpoint is not the recorded epoch file")
    checkpoint_sha = BASE.sha256_file(checkpoint)
    BASE.require(checkpoint_sha == row["checkpoint_sha256"] == entry.get("checkpoint_sha256"),
                 "Override checkpoint SHA-256 differs")
    BASE.require(BASE.sha256_file(source_results_path) == entry.get("source_training_results_sha256"),
                 "Phase 1 source result SHA-256 differs")
    BASE.require(BASE.sha256_file(source_config_path) == entry.get("source_experiment_config_sha256"),
                 "Phase 1 source config SHA-256 differs")

    updated = dict(registry)
    updated["artifacts"] = {key: dict(value) for key, value in registry["artifacts"].items()}
    updated["artifacts"][uid]["model"] = checkpoint
    updated["artifacts"][uid]["model_sha256"] = checkpoint_sha
    override_identity = {
        "manifest": str(manifest_path),
        "manifest_sha256": BASE.sha256_file(manifest_path),
        "classifier_uid": uid,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "epoch": epoch,
        "selection_view": entry["selection_view"],
    }
    return updated, override_identity


def root_path_rows(pattern: dict[str, Any], records: list[tuple[str, str, list[str], int | None]],
                   root_predictions: dict[int, list[str]], registry: dict[str, Any],
                   api_index: dict[str, str]) -> list[dict[str, Any]]:
    root_definitions = [definition for definition in registry["definitions"].values()
                        if definition["task"] == "category_classification"
                        and definition["pattern"] == pattern["pattern"]
                        and int(definition["layer"]) == 1
                        and definition["parent_path"] == []]
    BASE.require(len(root_definitions) == 1, "Expected exactly one root category definition")
    semantic_paths = root_definitions[0]["semantic_label_map"]
    root_to_apis: dict[str, set[str]] = {}
    for leaf, uid in api_index.items():
        BASE.require(leaf in semantic_paths, f"API category is absent from hierarchy: {leaf}")
        root = semantic_paths[leaf].split("-", 1)[0]
        root_to_apis.setdefault(root, set()).update(registry["artifacts"][uid]["labels"])
    all_candidate_apis = set().union(*root_to_apis.values())
    rows = []
    for index, (key, _text, true_apis, numeric_id) in enumerate(records):
        predicted_roots = sorted(set(root_predictions[index]))
        candidate_after_root = set().union(*(root_to_apis.get(root, set()) for root in predicted_roots))
        true_candidate = set(true_apis) & all_candidate_apis
        reachable = true_candidate & candidate_after_root
        true_roots = {root for root, apis in root_to_apis.items() if apis & true_candidate}
        rows.append({
            "idx": index, "key": key, "entity_id": numeric_id,
            "predicted_root_labels": predicted_roots,
            "true_root_labels": sorted(true_roots),
            "predicted_root_count": len(predicted_roots),
            "unnecessary_root_count": sum(not (root_to_apis.get(root, set()) & true_candidate)
                                            for root in predicted_roots),
            "candidate_api_count_after_root": len(candidate_after_root),
            "candidate_true_api_count": len(true_candidate),
            "non_candidate_true_api_count": len(set(true_apis) - all_candidate_apis),
            "root_reachable_true_api_count": len(reachable),
            "root_pruned_true_api_count": len(true_candidate - reachable),
            "root_true_api_recall": len(reachable) / len(true_candidate) if true_candidate else None,
        })
    return rows


def write_path_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    encoded = []
    for row in rows:
        item = dict(row)
        for key in ["predicted_root_labels", "true_root_labels"]:
            item[key] = json.dumps(item[key], ensure_ascii=False)
        encoded.append(item)
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows(encoded)
    content = buffer.getvalue().encode("utf-8")
    if path.exists():
        BASE.require(path.read_bytes() == content, f"Existing path metrics differ: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output = args.output.resolve()
        model_root = args.model_root.resolve()
        split_dir = args.split_dir.resolve()
        BASE.require(args.batch_size > 0, "Batch size must be positive")
        BASE.require(not output.exists() or args.resume,
                     f"Output exists; preserve it and choose a new directory: {output}")
        BASE.require(not args.resume or args.run, "--resume requires --run")

        split_manifest = load_validation_manifest(split_dir)
        patterns = [item for item in BASE.load_patterns() if item["pattern"] == args.pattern]
        BASE.require(len(patterns) == 1, f"Unknown pattern: {args.pattern}")
        pattern = patterns[0]
        registry = BASE.load_registry(model_root)
        override_identity = None
        if args.override_manifest:
            registry, override_identity = apply_override(registry, args.override_manifest, args.pattern)
        category_index, api_index = BASE.category_indexes(registry)
        dataset = BASE.resolve_pattern_dataset(pattern, "validation", split_dir, split_manifest)
        data = BASE.read(dataset)
        records = [(key, *BASE.extract_record(entry)) for key, entry in data.items()]
        BASE.require(len(records) == 100, "Phase 2 requires all fixed Validation100 records")

        identity = {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "evaluation_split": "validation", "pattern": args.pattern,
            "base_training_fingerprint": registry["training_fingerprint"],
            "model_root": str(model_root), "dataset": str(dataset),
            "dataset_sha256": BASE.sha256_file(dataset),
            "validation_keys": [row[0] for row in records],
            "threshold": BASE.THRESHOLD, "threshold_comparison": ">=",
            "batch_size": args.batch_size, "device": args.device,
            "override": override_identity,
            "evaluator_sha256": BASE.sha256_file(Path(__file__)),
            "base_evaluator_sha256": BASE.sha256_file(BASE_SCRIPT),
        }
        fingerprint = BASE.digest(identity)
        print(json.dumps({"mode": "run" if args.run else "dry-run", "split": "validation",
                          "pattern": args.pattern, "samples": 100,
                          "override": override_identity, "output": str(output),
                          "fingerprint": fingerprint}, ensure_ascii=False))
        if not args.run:
            return 0

        if output.exists():
            saved = BASE.read(output / "run_manifest.json")
            BASE.require(saved["state"] in {"running", "interrupted"}
                         and saved["fingerprint"] == fingerprint and saved["identity"] == identity,
                         "Resume identity differs")
        else:
            output.mkdir(parents=True, exist_ok=False)
            BASE.atomic_json(output / "run_manifest.json",
                             {"state": "running", "fingerprint": fingerprint, "identity": identity})

        texts = [row[1] for row in records]
        keys = [row[0] for row in records]
        predictor = BASE.Predictor(registry, texts, keys, output, args.device,
                                   args.batch_size, fingerprint)
        root_uid = category_index[(args.pattern, 1, ())]
        root_predictions = predictor.predict(root_uid, list(range(len(records))))
        path_rows = root_path_rows(pattern, records, root_predictions, registry, api_index)
        results = BASE.evaluate([pattern], records, predictor, category_index, api_index)[args.pattern]
        result_csv = output / f"{args.pattern}_results.csv"
        path_csv = output / "path_metrics.csv"
        BASE.write_csv(result_csv, results)
        write_path_csv(path_csv, path_rows)
        valid_root_recall = [row["root_true_api_recall"] for row in path_rows
                             if row["root_true_api_recall"] is not None]
        summary = {
            "state": "complete", "split": "validation", "pattern": args.pattern,
            "samples": len(results), "override": override_identity,
            "api_sample_mean_precision": statistics.fmean(row["precision"] for row in results),
            "api_sample_mean_recall": statistics.fmean(row["recall"] for row in results),
            "api_sample_mean_f1": statistics.fmean(row["f1"] for row in results),
            "root_true_api_recall_mean": statistics.fmean(valid_root_recall),
            "root_pruned_true_api_total": sum(row["root_pruned_true_api_count"] for row in path_rows),
            "candidate_api_count_after_root_mean": statistics.fmean(
                row["candidate_api_count_after_root"] for row in path_rows),
            "predicted_root_count_mean": statistics.fmean(row["predicted_root_count"] for row in path_rows),
            "unnecessary_root_count_mean": statistics.fmean(
                row["unnecessary_root_count"] for row in path_rows),
            "result_csv_sha256": BASE.sha256_file(result_csv),
            "path_metrics_sha256": BASE.sha256_file(path_csv),
        }
        BASE.atomic_json(output / "run_summary.json", summary)
        BASE.atomic_json(output / "run_manifest.json",
                         {"state": "complete", "fingerprint": fingerprint, "identity": identity})
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"Phase 2 validation-only evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

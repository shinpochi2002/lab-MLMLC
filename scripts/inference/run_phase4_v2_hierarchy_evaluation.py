#!/usr/bin/env python3
"""Evaluate Phase 4 v2 models without replacing legacy checkpoints.

Validation runs all 16 fixed hierarchies. Test requires the selection.json made
from that validation run and defaults to its selected hierarchy. Explicit
--all-test-patterns evaluates all 16 for comparison without changing selection. The
default mode is a read-only dry-run; --run is required to create a new output.
--split full evaluates the existing masked336 on all 16 patterns for comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "data/hierarchical_api_selection/group_5fold_v1"
P2 = ROOT / "data/hierarchical_api_selection/classifier_cv_v1"
DEFAULT_MODEL_ROOT = ROOT / "results/hierarchical_api_selection/phase4_all_training_v2"
DEFAULT_SPLIT_DIR = ROOT / "data/splits/model_selection"
SOURCE_ROOT = ROOT / "results/hierarchy/output"
EXPERIMENT_ID = "phase4_lr2e5_api_validation_negative_half_v1"
THRESHOLD = 0.5
MASKED_SUFFIX = "_drop_unknown_samples_categories_from_collaboration_api_name_masked.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_fixed_split(split_dir: Path) -> dict[str, Any]:
    manifest_path = split_dir / "manifest.json"
    manifest = read(manifest_path)
    require(manifest.get("schema_version") == 1, "Unsupported fixed split manifest")
    validation = manifest["splits"]["validation"]["keys"]
    test = manifest["splits"]["test"]["keys"]
    require(len(validation) == 100 and len(test) == 236, "Fixed split sizes changed")
    require(not set(validation) & set(test), "Fixed Validation/Test overlap")
    require(len(validation) + len(test) == manifest["source_count"] == 336,
            "Fixed split does not cover the 336-record source")
    return manifest


def resolve_pattern_dataset(pattern: dict[str, Any], split: str, split_dir: Path,
                            split_manifest: dict[str, Any]) -> Path:
    definition = Path(pattern["definition_path"])
    source_directory = definition.parent.relative_to("results/hierarchy/output").as_posix()
    candidates = [relative for relative in split_manifest["datasets"]
                  if str(Path(relative).parent) == source_directory
                  and relative.endswith(MASKED_SUFFIX)]
    require(len(candidates) == 1,
            f"Expected one masked fixed-evaluation dataset for {pattern['pattern']}; got {candidates}")
    relative = candidates[0]
    record = split_manifest["datasets"][relative]
    source = SOURCE_ROOT / relative
    subset = split_dir / split / relative
    require(source.is_file() and (split == "full" or subset.is_file()),
            f"Missing fixed evaluation data: {relative}")
    require(sha256_file(source) == record["source_sha256"], f"Evaluation source changed: {relative}")
    if split == "full":
        data = read(source)
        expected = set(split_manifest["splits"]["validation"]["keys"]) | set(split_manifest["splits"]["test"]["keys"])
        require(isinstance(data, dict) and set(data) == expected, f"Full336 membership differs: {relative}")
        return source.resolve()
    require(sha256_file(subset) == record["sha256"][split], f"Evaluation subset changed: {relative}")
    data = read(subset)
    require(isinstance(data, dict), f"Evaluation subset must be an object: {subset}")
    require(set(data) == set(split_manifest["splits"][split]["keys"]),
            f"Evaluation membership differs: {relative}")
    return subset.resolve()


def extract_record(entry: Any) -> tuple[str, list[str], int | None]:
    if isinstance(entry, dict):
        return str(entry.get("description", "")), list(entry.get("apis", [])), entry.get("id")
    if isinstance(entry, list) and len(entry) >= 4:
        return str(entry[1]), list(entry[2]), entry[3]
    raise ValueError("Unsupported fixed evaluation record")


def load_patterns() -> list[dict[str, Any]]:
    schema = read(P1 / "manifests/label_schema.json")
    patterns = schema["patterns"]
    require(len(patterns) == 16 and len({p["pattern"] for p in patterns}) == 16,
            "Expected the 16 fixed hierarchy patterns")
    return patterns


def load_registry(model_root: Path) -> dict[str, Any]:
    progress = read(model_root / "progress.json")
    summary = read(model_root / "summary.json")
    plan = read(model_root / "run_manifest.json")
    require(progress["state"] == summary["state"] == "complete", "Phase 4 v2 training is not complete")
    require(progress["completed"] == summary["completed"] == 805, "Phase 4 v2 completion count differs")
    require(progress.get("error") is None, "Phase 4 v2 completion contains an error")
    jobs = {job["uid"]: job for job in plan["jobs"]}
    rows = {row["uid"]: row for row in summary["classifiers"]}
    require(len(jobs) == len(rows) == 805 and set(jobs) == set(rows), "Phase 4 v2 job/model coverage differs")
    require(all(row["status"] == "completed" for row in rows.values()), "Incomplete v2 model in summary")

    classifier_manifest = read(P2 / "manifests/classifier_manifest.json")
    definitions = {entry["classifier_uid"]: entry for entry in classifier_manifest["classifiers"]}
    require(len(definitions) == 805 and set(definitions) == set(jobs), "Classifier definition coverage differs")

    artifacts: dict[str, dict[str, Any]] = {}
    for uid, job in jobs.items():
        row = rows[uid]
        model = model_root / row["model"]
        directory = model.parent
        label_name = "api_labels.json" if job["task"] == "api_classification" else "category_labels.json"
        labels = read(directory / label_name)
        run_manifest = read(directory / "run_manifest.json")
        results = read(directory / "training_results.json")
        require(model.is_file() and not model.is_symlink(), f"Missing/linked v2 model: {uid}")
        require(labels == job["output_labels"] == definitions[uid]["output_labels"],
                f"Output label order differs: {uid}")
        require(run_manifest["classifier_uid"] == results["classifier_uid"] == uid,
                f"Artifact UID differs: {uid}")
        require(run_manifest["phase4_experiment_id"] == results["phase4_experiment_id"] == EXPERIMENT_ID,
                f"Wrong experiment artifact: {uid}")
        require(results["roundtrip_predictions_equal"] is True
                and results["legacy_inference_strict_load_and_logits_equal"] is True,
                f"Saved/reloaded verification absent: {uid}")
        require(results["single_output_sigmoid_shape"] == [1, len(labels)],
                f"Saved output dimension differs: {uid}")
        artifacts[uid] = {
            "model": model.resolve(), "labels": labels,
            "model_sha256": results["model_sha256"],
            "pretrained": Path(run_manifest["local_pretrained_path"]).resolve(),
            "task": job["task"],
        }
    require(len({str(a["pretrained"]) for a in artifacts.values()}) == 1,
            "Models do not share one local pretrained BERT")
    return {"jobs": jobs, "rows": rows, "definitions": definitions,
            "artifacts": artifacts, "training_fingerprint": plan["fingerprint"]}


def category_indexes(registry: dict[str, Any]) -> tuple[dict[tuple[str, int, tuple[int, ...]], str], dict[str, str]]:
    categories: dict[tuple[str, int, tuple[int, ...]], str] = {}
    apis: dict[str, str] = {}
    for uid, definition in registry["definitions"].items():
        if definition["task"] == "category_classification":
            key = (definition["pattern"], int(definition["layer"]), tuple(definition["parent_path"]))
            require(key not in categories, f"Duplicate category classifier definition: {key}")
            categories[key] = uid
        else:
            category = definition["parent_path"][0]
            require(category not in apis, f"Duplicate API classifier category: {category}")
            apis[category] = uid
    require(len(categories) == 653 and len(apis) == 152, "Expected 653 category and 152 API classifiers")
    return categories, apis


def child_path(label: str, parent: tuple[int, ...], layer: int) -> tuple[int, ...]:
    try:
        path = tuple(int(token) for token in label.split("-"))
    except ValueError as exc:
        raise ValueError(f"Non-numeric non-leaf category label: {label}") from exc
    require(len(path) == layer and path[:-1] == parent,
            f"Child category path {path} does not extend {parent} at layer {layer}")
    return path


def f_metrics(true_labels: list[str], predicted_labels: list[str]) -> dict[str, float | int]:
    true, predicted = set(true_labels), set(predicted_labels)
    tp = len(true & predicted)
    fp = len(predicted - true)
    fn = len(true - predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


class Predictor:
    def __init__(self, registry: dict[str, Any], texts: list[str], keys: list[str], output: Path,
                 device: str, batch_size: int, fingerprint: str):
        self.registry = registry
        self.texts = texts
        self.keys = keys
        self.output = output
        self.device = device
        self.batch_size = batch_size
        self.fingerprint = fingerprint
        self._torch = None
        self._tokenizer = None

    def _imports(self):
        if self._torch is None:
            import torch
            from transformers import BertModel, BertTokenizer
            self._torch = torch
            self._BertModel = BertModel
            pretrained = next(iter(self.registry["artifacts"].values()))["pretrained"]
            self._tokenizer = BertTokenizer.from_pretrained(str(pretrained), local_files_only=True)
        return self._torch

    def _cache_path(self, uid: str) -> Path:
        return self.output / "classifier_predictions" / (uid + ".json")

    def predict(self, uid: str, indices: list[int]) -> dict[int, list[str]]:
        indices = sorted(set(indices))
        artifact = self.registry["artifacts"][uid]
        cache_path = self._cache_path(uid)
        if cache_path.exists():
            cached = read(cache_path)
            require(cached["fingerprint"] == self.fingerprint and cached["classifier_uid"] == uid,
                    f"Prediction cache identity differs: {uid}")
            require(cached["model_sha256"] == artifact["model_sha256"]
                    and cached["entity_indices"] == indices and cached["output_labels"] == artifact["labels"],
                    f"Prediction cache inputs differ: {uid}")
            return {int(k): value for k, value in cached["predictions"].items()}

        torch = self._imports()
        require(self.device == "cpu" or torch.cuda.is_available(), f"CUDA unavailable for {self.device}")
        model_path = artifact["model"]
        actual_hash = sha256_file(model_path)
        require(actual_hash == artifact["model_sha256"], f"Model SHA-256 differs: {uid}")
        state = torch.load(model_path, map_location="cpu", weights_only=True)

        class Model(torch.nn.Module):
            def __init__(inner_self):
                super().__init__()
                inner_self.bert = self._BertModel.from_pretrained(
                    str(artifact["pretrained"]), local_files_only=True)
                inner_self.classifier = torch.nn.Linear(
                    inner_self.bert.config.hidden_size, len(artifact["labels"]))

            def forward(inner_self, input_ids, attention_mask):
                pooled = inner_self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
                return inner_self.classifier(pooled)

        model = Model()
        model.load_state_dict(state, strict=True)
        del state
        model.to(self.device).eval()
        predictions: dict[int, list[str]] = {}
        probabilities: dict[str, list[float]] = {}
        with torch.inference_mode():
            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start:start + self.batch_size]
                encoded = self._tokenizer(
                    [self.texts[i] for i in batch_indices], padding="max_length", truncation=True,
                    max_length=512, return_tensors="pt", return_token_type_ids=False)
                logits = model(encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device))
                probs = torch.sigmoid(logits).detach().cpu()
                require(torch.isfinite(probs).all().item(), f"Nonfinite inference probability: {uid}")
                for row_index, sample_index in enumerate(batch_indices):
                    values = [float(value) for value in probs[row_index]]
                    probabilities[str(sample_index)] = values
                    predictions[sample_index] = [label for label, value in zip(artifact["labels"], values)
                                                  if value >= THRESHOLD]
        del model
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        atomic_json(cache_path, {
            "schema_version": 1, "fingerprint": self.fingerprint, "classifier_uid": uid,
            "model_sha256": artifact["model_sha256"], "output_labels": artifact["labels"],
            "threshold": THRESHOLD, "threshold_comparison": ">=", "entity_indices": indices,
            "entity_keys": [self.keys[i] for i in indices], "probabilities": probabilities,
            "predictions": {str(k): v for k, v in predictions.items()},
        })
        return predictions


def traverse_pattern(pattern: dict[str, Any], predictor: Predictor,
                     category_index: dict[tuple[str, int, tuple[int, ...]], str],
                     sample_count: int) -> dict[int, list[str]]:
    pattern_id = pattern["pattern"]
    depth = int(pattern["category_layers"])
    active: dict[int, set[tuple[int, ...]]] = {i: {()} for i in range(sample_count)}
    leaves: dict[int, set[str]] = {i: set() for i in range(sample_count)}
    for layer in range(1, depth + 1):
        requests: dict[str, list[int]] = {}
        uid_parent: dict[str, tuple[int, ...]] = {}
        for sample_index, parents in active.items():
            for parent in parents:
                uid = category_index.get((pattern_id, layer, parent))
                require(uid is not None, f"Missing classifier for {pattern_id}/layer{layer}/{parent}")
                requests.setdefault(uid, []).append(sample_index)
                uid_parent[uid] = parent
        next_active: dict[int, set[tuple[int, ...]]] = {i: set() for i in range(sample_count)}
        for uid, indices in sorted(requests.items()):
            predicted = predictor.predict(uid, indices)
            parent = uid_parent[uid]
            for sample_index in indices:
                for label in predicted[sample_index]:
                    if layer == depth:
                        leaves[sample_index].add(label)
                    else:
                        next_active[sample_index].add(child_path(label, parent, layer))
        active = next_active
    return {i: sorted(value) for i, value in leaves.items()}


def evaluate(patterns: list[dict[str, Any]], records: list[tuple[str, str, list[str], int | None]],
             predictor: Predictor, category_index: dict[tuple[str, int, tuple[int, ...]], str],
             api_index: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    leaves_by_pattern = {
        pattern["pattern"]: traverse_pattern(pattern, predictor, category_index, len(records))
        for pattern in patterns
    }
    api_requests: dict[str, set[int]] = {}
    for leaves in leaves_by_pattern.values():
        for sample_index, categories in leaves.items():
            for category in categories:
                uid = api_index.get(category)
                require(uid is not None, f"No API classifier for predicted category: {category}")
                api_requests.setdefault(uid, set()).add(sample_index)
    api_predictions = {uid: predictor.predict(uid, sorted(indices))
                       for uid, indices in sorted(api_requests.items())}

    result: dict[str, list[dict[str, Any]]] = {}
    for pattern in patterns:
        pattern_id = pattern["pattern"]
        rows = []
        for index, (key, text, true_apis, numeric_id) in enumerate(records):
            predicted_apis: set[str] = set()
            categories = leaves_by_pattern[pattern_id][index]
            for category in categories:
                uid = api_index[category]
                predicted_apis.update(api_predictions.get(uid, {}).get(index, []))
            metrics = f_metrics(true_apis, sorted(predicted_apis))
            rows.append({"idx": index, "key": key, "entity_id": numeric_id, "text": text,
                         "true_apis": sorted(set(true_apis)), "pred_apis": sorted(predicted_apis),
                         "predicted_leaf_categories": categories, **metrics})
        result[pattern_id] = rows
    return result


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    fields = ["idx", "key", "entity_id", "text", "true_apis", "pred_apis",
              "predicted_leaf_categories", "precision", "recall", "f1", "tp", "fp", "fn"]
    writer = csv.DictWriter(buffer, fieldnames=fields, quoting=csv.QUOTE_ALL, escapechar="\\")
    writer.writeheader()
    for row in rows:
        encoded = dict(row)
        for key in ["true_apis", "pred_apis", "predicted_leaf_categories"]:
            encoded[key] = json.dumps(encoded[key], ensure_ascii=False)
        writer.writerow(encoded)
    return buffer.getvalue().encode("utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = csv_bytes(rows)
    if path.exists():
        require(path.read_bytes() == content, f"Existing result CSV differs during resume: {path}")
        return
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_selection(path: Path, split_dir: Path, patterns: list[dict[str, Any]],
                       model_root: Path) -> str:
    selection = read(path)
    require(selection.get("selection_split") == "validation"
            and selection.get("metric") == "sample_mean_f1", "Selection is not fixed Validation100 sample F1")
    require(selection.get("validation_count") == 100 and selection.get("candidate_count") == 16,
            "Selection did not compare all 16 patterns on Validation100")
    require(selection.get("split_manifest_sha256") == sha256_file(split_dir / "manifest.json"),
            "Selection fixed split differs")
    expected = {p["pattern"] for p in patterns}
    require({row["pattern"] for row in selection.get("rankings", [])} == expected,
            "Selection ranking pattern coverage differs")
    task_manifest_path = Path(selection.get("task_manifest_path", "")).resolve()
    require(task_manifest_path.is_file(), "Selection task manifest is missing")
    require(selection.get("task_manifest_sha256") == sha256_file(task_manifest_path),
            "Selection task manifest changed")
    tasks = read(task_manifest_path)
    require(isinstance(tasks, list) and len(tasks) == 16
            and {task.get("name") for task in tasks} == expected,
            "Selection task manifest does not contain the 16 v2 hierarchies")
    require(all(task.get("phase4_experiment_id") == EXPERIMENT_ID for task in tasks),
            "Selection was not produced by the Phase 4 v2 experiment")
    require(all(Path(task.get("model_root", "")).resolve() == model_root for task in tasks),
            "Selection was produced from a different model root")
    selected = selection.get("selected_pattern")
    require(selected in expected and selection["rankings"][0]["pattern"] == selected,
            "Selected pattern is not the first Validation ranking")
    return selected



def test_patterns(patterns: list[dict[str, Any]], selected: str,
                  all_test_patterns: bool) -> list[dict[str, Any]]:
    require(selected in {p["pattern"] for p in patterns}, "Unknown Validation-selected pattern")
    return patterns if all_test_patterns else [p for p in patterns if p["pattern"] == selected]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test", "full"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--selection", type=Path, help="Required for test; v2 Validation100 selection.json")
    parser.add_argument("--all-test-patterns", action="store_true",
                        help="Test-only: evaluate all 16 for comparison; preserve Validation selection")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--run", action="store_true", help="Execute inference; otherwise read-only dry-run")
    parser.add_argument("--resume", action="store_true", help="Resume only matching per-classifier prediction caches")
    parser.add_argument("--smoke-limit", type=int, help="Validation-only non-selection smoke sample count")
    parser.add_argument("--smoke-pattern", help="One exact pattern; required with --smoke-limit")
    args = parser.parse_args()
    try:
        model_root = args.model_root.resolve()
        split_dir = args.split_dir.resolve()
        output = args.output.resolve()
        require(args.batch_size > 0, "Batch size must be positive")
        require(not output.exists() or args.resume, f"Output exists; use --resume only for this same run: {output}")
        require(not args.resume or args.run, "--resume requires --run")
        split_manifest = load_fixed_split(split_dir)
        all_patterns = load_patterns()
        registry = load_registry(model_root)
        category_index, api_index = category_indexes(registry)

        require(not args.all_test_patterns or args.split == "test",
                "--all-test-patterns requires --split test")
        smoke = args.smoke_limit is not None
        if smoke:
            require(args.split == "validation" and args.smoke_limit > 0 and args.smoke_pattern,
                    "Smoke requires validation, positive --smoke-limit, and --smoke-pattern")
            require(args.smoke_limit <= split_manifest["splits"]["validation"]["count"],
                    "Smoke limit exceeds fixed Validation100")
            require(args.selection is None, "Smoke must not use a hierarchy selection")
            patterns = [p for p in all_patterns if p["pattern"] == args.smoke_pattern]
            require(len(patterns) == 1, f"Unknown smoke pattern: {args.smoke_pattern}")
        elif args.split == "validation":
            require(args.selection is None and args.smoke_pattern is None,
                    "Production Validation evaluates all 16 patterns without --selection/--smoke-pattern")
            patterns = all_patterns
        elif args.split == "full":
            require(args.selection is None and args.smoke_pattern is None,
                    "Full336 comparison evaluates all 16 patterns without selection/pattern overrides")
            patterns = all_patterns
        else:
            require(args.selection is not None and not smoke and args.smoke_pattern is None,
                    "Test requires the v2 Validation100 --selection and forbids smoke/pattern overrides")
            selected = validate_selection(args.selection.resolve(), split_dir, all_patterns, model_root)
            patterns = test_patterns(all_patterns, selected, args.all_test_patterns)

        datasets = {p["pattern"]: resolve_pattern_dataset(p, args.split, split_dir, split_manifest)
                    for p in patterns}
        canonical = None
        for pattern in patterns:
            data = read(datasets[pattern["pattern"]])
            rows = [(key, *extract_record(entry)) for key, entry in data.items()]
            if canonical is None:
                canonical = rows
            else:
                require(rows == canonical, f"Fixed evaluation records differ across patterns: {pattern['pattern']}")
        records = canonical or []
        if smoke:
            records = records[:args.smoke_limit]
        expected_count = args.smoke_limit if smoke else (
            split_manifest["source_count"] if args.split == "full" else split_manifest["splits"][args.split]["count"])
        require(len(records) == expected_count, f"Evaluation sample count differs: {len(records)}")

        identity = {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "training_fingerprint": registry["training_fingerprint"],
            "model_root": str(model_root), "split": args.split,
            "split_manifest": str(split_dir / "manifest.json"),
            "split_manifest_sha256": sha256_file(split_dir / "manifest.json"),
            "patterns": [p["pattern"] for p in patterns], "datasets": {k: str(v) for k, v in datasets.items()},
            "sample_keys": [row[0] for row in records], "threshold": THRESHOLD,
            "threshold_comparison": ">=", "batch_size": args.batch_size,
            "device": args.device, "smoke_only": smoke,
            "selection": str(args.selection.resolve()) if args.selection else None,
            "selection_sha256": sha256_file(args.selection.resolve()) if args.selection else None,
            "evaluator_sha256": sha256_file(Path(__file__)),
        }
        if args.all_test_patterns:
            identity.update(evaluation_purpose="all_patterns_test_comparison",
                            validation_selected_pattern=selected, all_test_patterns=True)
        if args.split == "full":
            identity["evaluation_purpose"] = "all_patterns_full336_comparison"
        fingerprint = digest(identity)
        print(json.dumps({"mode": "run" if args.run else "dry-run", "split": args.split,
                          "patterns": len(patterns), "samples": len(records), "models": 805,
                          "output": str(output), "fingerprint": fingerprint}, ensure_ascii=False))
        if not args.run:
            return 0

        if output.exists():
            saved = read(output / "run_manifest.json")
            require(saved["fingerprint"] == fingerprint and saved["identity"] == identity,
                    "Resume identity differs; preserve the old output and use a new directory")
            require(saved["state"] in {"running", "interrupted"}, "Only an incomplete matching run can resume")
        else:
            output.mkdir(parents=True, exist_ok=False)
            atomic_json(output / "run_manifest.json", {"fingerprint": fingerprint, "identity": identity,
                                                        "state": "running"})

        texts = [row[1] for row in records]
        keys = [row[0] for row in records]
        predictor = Predictor(registry, texts, keys, output, args.device, args.batch_size, fingerprint)
        results = evaluate(patterns, records, predictor, category_index, api_index)
        tasks = []
        summaries = []
        for pattern in patterns:
            pattern_id = pattern["pattern"]
            csv_path = output / f"{pattern_id}_results.csv"
            write_csv(csv_path, results[pattern_id])
            rows = results[pattern_id]
            summaries.append({"pattern": pattern_id, "samples": len(rows),
                              "sample_mean_precision": statistics.fmean(row["precision"] for row in rows),
                              "sample_mean_recall": statistics.fmean(row["recall"] for row in rows),
                              "sample_mean_f1": statistics.fmean(row["f1"] for row in rows),
                              "csv_sha256": sha256_file(csv_path)})
            tasks.append({"name": pattern_id, "layer": pattern["category_layers"],
                          "evaluation_data_path": str(datasets[pattern_id]),
                          "out_csv_path": str(csv_path), "model_root": str(model_root),
                          "phase4_experiment_id": EXPERIMENT_ID})
        manifest_name = "smoke_task_manifest.json" if smoke else (
            "full_task_manifest.json" if args.split == "full" else "test_data_manifest.json")
        atomic_json(output / manifest_name, tasks)
        atomic_json(output / "run_summary.json", {"state": "complete", "split": args.split,
                                                   "smoke_only": smoke, "summaries": summaries})
        atomic_json(output / "run_manifest.json", {"fingerprint": fingerprint, "identity": identity,
                                                    "state": "complete"})
        print(json.dumps({"state": "complete", "summary": str(output / "run_summary.json")},
                         ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"Phase 4 v2 evaluation preflight/run failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

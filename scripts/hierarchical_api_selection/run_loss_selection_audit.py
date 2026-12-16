#!/usr/bin/env python3
"""Phase 4 diagnostic: retain every executed epoch without changing selection policy."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
ENGINE_PATH = ROOT / "scripts/hierarchical_api_selection/api_negative_sampling/training_fast_v2.py"
DEFAULT_OUTPUT_ROOT = ROOT / "results/hierarchical_api_selection/phase4_loss_selection_audit"
EXPERIMENT_ID = "phase4_loss_selection_audit_v1"
THRESHOLD = 0.5
ALLOWED_CLASSIFIERS = {
    "category_classification/layer3_12_4_3/layer_01_parent_root": "A",
    "category_classification/layer2_51_3/layer_01_parent_root": "B",
    "category_classification/layer2_4_43/layer_01_parent_root": "C",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_checkpoint(torch: Any, path: Path, state: dict[str, Any]) -> str:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("xb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return sha256_file(path)


def append_event(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_engine() -> Any:
    spec = importlib.util.spec_from_file_location("phase4_loss_audit_engine", ENGINE_PATH)
    require(spec is not None and spec.loader is not None, "Could not load Phase 4 v2 engine")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_metrics_from_boolean_rows(
    predicted_rows: list[list[bool]], true_rows: list[list[bool]]
) -> dict[str, float | int]:
    require(len(predicted_rows) == len(true_rows) and bool(true_rows), "Invalid metric rows")
    sample_f1_sum = 0.0
    predicted_labels = 0
    zero_prediction_samples = 0
    for predicted, true in zip(predicted_rows, true_rows):
        require(len(predicted) == len(true), "Metric row width differs")
        tp = sum(p and t for p, t in zip(predicted, true))
        fp = sum(p and not t for p, t in zip(predicted, true))
        fn = sum(not p and t for p, t in zip(predicted, true))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        sample_f1_sum += (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        count = sum(predicted)
        predicted_labels += count
        zero_prediction_samples += int(count == 0)
    n = len(true_rows)
    return {
        "sample_f1": sample_f1_sum / n,
        "mean_predicted_labels": predicted_labels / n,
        "zero_prediction_samples": zero_prediction_samples,
    }


def evaluate_detailed(model: Any, loader: Any, loss_fn: Any, device: str, engine: Any) -> dict[str, Any]:
    torch, _, _ = engine.imports()
    model.eval()
    total = 0.0
    services = 0
    tp = fp = fn = 0
    sample_f1_sum = 0.0
    predicted_labels = 0
    zero_prediction_samples = 0
    with torch.no_grad():
        for input_ids, attention_mask, targets in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, targets)
            engine.require(torch.isfinite(loss).item(), "Nonfinite validation loss")
            batch_size = len(targets)
            total += float(loss) * batch_size
            services += batch_size
            predicted = torch.sigmoid(logits) >= THRESHOLD
            true = targets.bool()
            tp += int((predicted & true).sum())
            fp += int((predicted & ~true).sum())
            fn += int((~predicted & true).sum())
            row_tp = (predicted & true).sum(dim=1).float()
            row_fp = (predicted & ~true).sum(dim=1).float()
            row_fn = (~predicted & true).sum(dim=1).float()
            row_precision = torch.where(row_tp + row_fp > 0, row_tp / (row_tp + row_fp), 0.0)
            row_recall = torch.where(row_tp + row_fn > 0, row_tp / (row_tp + row_fn), 0.0)
            row_f1 = torch.where(
                row_precision + row_recall > 0,
                2 * row_precision * row_recall / (row_precision + row_recall),
                0.0,
            )
            sample_f1_sum += float(row_f1.sum())
            row_predicted = predicted.sum(dim=1)
            predicted_labels += int(row_predicted.sum())
            zero_prediction_samples += int((row_predicted == 0).sum())
    engine.require(services > 0, "Empty validation")
    aggregate = engine.metrics_from_counts(tp, fp, fn)
    return {
        "validation_loss": total / services,
        **aggregate,
        "sample_f1": sample_f1_sum / services,
        "mean_predicted_labels": predicted_labels / services,
        "zero_prediction_samples": zero_prediction_samples,
        "services": services,
    }


def validate_request(classifier: str, output: Path) -> None:
    require(classifier in ALLOWED_CLASSIFIERS, f"Classifier is not in audit allowlist: {classifier}")
    resolved_root = DEFAULT_OUTPUT_ROOT.resolve()
    resolved_output = output.resolve()
    require(resolved_output != resolved_root, "Output must be a classifier-specific child directory")
    require(resolved_output.is_relative_to(resolved_root), "Output must remain inside audit root")
    require(not output.exists(), f"Refuse existing output: {output}")


def prepare_environment(device: str) -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if device.startswith("cuda"):
        existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        require(existing in (None, ":4096:8"), "CUBLAS_WORKSPACE_CONFIG differs from v2")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def build_plan(classifier: str, output: Path, device: str, engine: Any) -> dict[str, Any]:
    engine.verify_inputs()
    obj, ratios, _, _ = engine.load_classifier(classifier)
    require(obj["task"] == "category_classification", "Audit accepts category classifiers only")
    require(set(ratios) == {0}, "Unexpected category ratio configuration")
    folds = ratios[0]["folds"]
    require(len(folds) == 1 and folds[0]["fold_id"] == "fold_01", "Expected one holdout Fold")
    split_path = ROOT / "data/hierarchical_api_selection/classifier_cv_v1/splits" / f"{classifier}.json"
    return {
        "experiment_id": EXPERIMENT_ID,
        "target": ALLOWED_CLASSIFIERS[classifier],
        "classifier_uid": classifier,
        "output": str(output.resolve()),
        "device": device,
        "split_path": str(split_path.relative_to(ROOT)),
        "split_sha256": sha256_file(split_path),
        "train_services": len(folds[0]["train_entity_ids"]),
        "validation_services": len(folds[0]["validation_entity_ids"]),
        "fold_id": folds[0]["fold_id"],
        "output_labels": obj["output_labels"],
        "output_dimensions": len(obj["output_labels"]),
        "learning_rate": 2e-5,
        "batch_size": 8,
        "maximum_length": 512,
        "maximum_epochs": 50,
        "early_stopping_patience": 3,
        "selection_metric": "minimum weighted validation loss",
        "threshold": THRESHOLD,
        "threshold_comparison": ">=",
        "save_each_executed_epoch": True,
        "final_refit": False,
        "fixed_validation_used": False,
        "fixed_test_used": False,
    }


def run(classifier: str, output: Path, device: str) -> dict[str, Any]:
    validate_request(classifier, output)
    prepare_environment(device)
    engine = load_engine()
    plan = build_plan(classifier, output, device, engine)
    torch, _, Tokenizer = engine.imports()
    require(torch.cuda.is_available() if device.startswith("cuda") else True, "CUDA is unavailable")

    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    started_at = utc_now()
    base = engine._base
    obj, ratios, lookup, targets = engine.load_classifier(classifier)
    fold = ratios[0]["folds"][0]
    train_ids = fold["train_entity_ids"]
    validation_ids = fold["validation_entity_ids"]
    labels = obj["output_labels"]
    from huggingface_hub import snapshot_download

    pretrained = Path(snapshot_download("bert-base-uncased", local_files_only=True)).resolve()
    manifest = {
        **plan,
        "status": "running",
        "started_at": started_at,
        "git_head": git_head(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "engine_path": str(ENGINE_PATH.relative_to(ROOT)),
        "engine_sha256": sha256_file(ENGINE_PATH),
        "base_training_path": "scripts/hierarchical_api_selection/api_negative_sampling/training.py",
        "base_training_sha256": sha256_file(
            ROOT / "scripts/hierarchical_api_selection/api_negative_sampling/training.py"
        ),
        "pretrained_path": str(pretrained),
        "pretrained_files": {
            path.name: sha256_file(path)
            for path in sorted(pretrained.iterdir())
            if path.is_file() and path.suffix in {".json", ".txt", ".safetensors", ".bin"}
        },
        "numeric_environment": {
            key: os.environ.get(key)
            for key in [
                "CUDA_VISIBLE_DEVICES",
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            ]
        },
    }
    atomic_json(output / "experiment_config.json", plan)
    atomic_json(output / "run_manifest.json", manifest)
    append_event(
        output / "events.jsonl",
        {"event": "started", "at": started_at, "classifier_uid": classifier},
    )

    base.seed_everything()
    tokenizer = Tokenizer.from_pretrained(str(pretrained), local_files_only=True)
    model = base.model_class()(str(pretrained), len(labels)).to(device)
    initial_hash = base.state_hash(model)
    train_dataset = base.encode(train_ids, lookup, targets, labels, tokenizer, 512)
    generator = torch.Generator().manual_seed(42)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=8, shuffle=True, generator=generator, num_workers=0
    )
    validation_loader = torch.utils.data.DataLoader(
        base.encode(validation_ids, lookup, targets, labels, tokenizer, 512),
        batch_size=8,
        num_workers=0,
    )
    loss_fn, weights = base.make_loss(train_ids, targets, labels, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0, eps=1e-8)

    best_state = None
    best_value = math.inf
    best_epoch = None
    best_hash = None
    stale = 0
    history: list[dict[str, Any]] = []
    fields = [
        "epoch", "train_loss", "validation_loss", "precision", "recall", "micro_f1",
        "sample_f1", "mean_predicted_labels", "zero_prediction_samples", "tp", "fp", "fn",
        "train_services", "validation_services", "epoch_seconds", "checkpoint_path",
        "checkpoint_sha256", "state_sha256", "is_loss_best_at_epoch",
    ]
    run_started = time.perf_counter()
    for epoch in range(1, 51):
        epoch_started = time.perf_counter()
        model.train()
        running = 0.0
        trained = 0
        for input_ids, attention_mask, target in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(input_ids, attention_mask), target)
            base.require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(target)
            trained += len(target)
        metrics = evaluate_detailed(model, validation_loader, loss_fn, device, base)
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        state_digest = base.state_hash(model)
        checkpoint_path = checkpoints / f"epoch_{epoch:03d}.pth"
        checkpoint_digest = atomic_checkpoint(torch, checkpoint_path, state)
        improved = metrics["validation_loss"] < best_value
        if improved:
            best_value = metrics["validation_loss"]
            best_epoch = epoch
            stale = 0
            best_state = state
            best_hash = state_digest
        else:
            stale += 1
            del state
        row = {
            "epoch": epoch,
            "train_loss": running / trained,
            **metrics,
            "train_services": trained,
            "validation_services": metrics["services"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            "checkpoint_path": str(checkpoint_path.relative_to(output)),
            "checkpoint_sha256": checkpoint_digest,
            "state_sha256": state_digest,
            "is_loss_best_at_epoch": improved,
        }
        row.pop("services")
        history.append(row)
        atomic_csv(output / "epoch_metrics.csv", history, fields)
        atomic_json(
            output / "progress.json",
            {
                "status": "running",
                "classifier_uid": classifier,
                "completed_epochs": epoch,
                "current_loss_best_epoch": best_epoch,
                "current_loss_best": best_value,
                "stale_epochs": stale,
                "updated_at": utc_now(),
            },
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": row["train_loss"],
                    "validation_loss": row["validation_loss"],
                    "micro_f1": row["micro_f1"],
                    "sample_f1": row["sample_f1"],
                    "checkpoint": row["checkpoint_path"],
                    "stale": stale,
                },
                allow_nan=False,
            ),
            flush=True,
        )
        append_event(
            output / "events.jsonl",
            {
                "event": "epoch_complete",
                "at": utc_now(),
                "epoch": epoch,
                "validation_loss": row["validation_loss"],
                "micro_f1": row["micro_f1"],
                "sample_f1": row["sample_f1"],
                "checkpoint_path": row["checkpoint_path"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "stale_epochs": stale,
            },
        )
        if stale >= 3:
            break

    base.require(best_state is not None and best_epoch is not None, "No Loss-best epoch")
    model.load_state_dict(best_state)
    restored = base.state_hash(model) == best_hash
    base.require(restored, "Loss-best state restoration failed")
    loss_best_checkpoint = checkpoints / f"epoch_{best_epoch:03d}.pth"
    reloaded = base.model_class()(str(pretrained), len(labels))
    reloaded.load_state_dict(
        torch.load(loss_best_checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    reload_hash = base.state_hash(reloaded)
    base.require(reload_hash == best_hash, "Saved Loss-best checkpoint state differs")
    del reloaded

    completed_at = utc_now()
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "classifier_uid": classifier,
        "status": "complete",
        "started_at": started_at,
        "completed_at": completed_at,
        "elapsed_seconds": time.perf_counter() - run_started,
        "executed_epochs": len(history),
        "loss_best_epoch": best_epoch,
        "loss_best_validation_loss": best_value,
        "loss_best_checkpoint": str(loss_best_checkpoint.relative_to(output)),
        "loss_best_state_sha256": best_hash,
        "best_weights_restored": restored,
        "initial_model_sha256": initial_hash,
        "threshold": THRESHOLD,
        "threshold_changed": False,
        "selection_rule_changed": False,
        "final_refit_performed": False,
        "fixed_validation_used": False,
        "fixed_test_used": False,
        "train_label_weights": weights,
        "history": history,
    }
    atomic_json(output / "training_results.json", summary)
    manifest.update(status="complete", completed_at=completed_at, executed_epochs=len(history))
    atomic_json(output / "run_manifest.json", manifest)
    atomic_json(
        output / "progress.json",
        {
            "status": "complete",
            "classifier_uid": classifier,
            "completed_epochs": len(history),
            "loss_best_epoch": best_epoch,
            "completed_at": completed_at,
        },
    )
    append_event(
        output / "events.jsonl",
        {
            "event": "completed",
            "at": completed_at,
            "executed_epochs": len(history),
            "loss_best_epoch": best_epoch,
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    validate_request(args.classifier, args.output)
    prepare_environment(args.device)
    engine = load_engine()
    plan = build_plan(args.classifier, args.output, args.device, engine)
    if not args.run:
        print(json.dumps({"mode": "dry-run", **plan}, ensure_ascii=False, allow_nan=False))
        return
    try:
        summary = run(args.classifier, args.output, args.device)
    except BaseException as exc:
        if args.output.exists():
            failure = {
                "status": "failed_or_interrupted",
                "at": utc_now(),
                "classifier_uid": args.classifier,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
            atomic_json(args.output / "failure.json", failure)
            append_event(args.output / "events.jsonl", {"event": "failed_or_interrupted", **failure})
        raise
    print(json.dumps({"mode": "complete", **summary}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

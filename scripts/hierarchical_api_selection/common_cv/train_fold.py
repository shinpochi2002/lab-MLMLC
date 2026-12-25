#!/usr/bin/env python3
"""v1-CV ③: 1分類器 × 1区画（fold_01..05 / final）を旧方式＋M1〜M3で学習する。

設計書: docs/common_outer_cv_design.md §4・§5・§7。
- 旧方式のまま：旧スクリプトの TextDataset / BertForMultilabelClassification、旧HF版 AdamW、
  batch 8、最大512トークン、FP32、学習率 2e-5、ES（val_loss・patience 3・min_delta 0）、
  停止時点の重みを使う（最良epochに戻さない）。これらは新v1 の実装（run_legacy_v1_on_v2_data.py）
  から import して使い、ここでは書き直さない。
- M1：seed 42（Python / NumPy / torch / CUDA）、DataLoader の generator、
  torch.use_deterministic_algorithms(True)、cuDNN deterministic、TF32 無効、
  CUBLAS_WORKSPACE_CONFIG=:4096:8。新v1 の fit が第3・4層で有効にしていた TF32 /
  cudnn.benchmark は使わない。
- M2：負例は ② のタスク定義に入っている（ここでは選ばない）。② は内側学習データで負例のないラベルが
  残らないようにしており、ここでも pos_weight がすべて正であることを学習前に確かめる。
- M3：pos_weight は勾配更新に使うデータ（train_entity_ids）だけから計算する。
- M4：学習中は dropout を効かせる。transformers は事前学習モデルを eval モードで読み込み、
  pytorch_lightning 2.x はそれを学習モードに戻さないため、新v1 は BERT 本体が eval モードのまま
  （dropout なし）で学習していた。fit の直前に model.train() を呼び、学習バッチごとに
  全モジュールが学習モードであることを検査する（ES の検証は Lightning が eval にして戻す）。
- fold：CV検証fold の Mashup（API名マスク版）の予測確率と、重みの内容 SHA-256 を保存。重みは保存しない。
- final：重み（model_weights.pth）を保存し、再読込した重みのハッシュと出力（logits）が一致することを確かめる。
- 出力先ディレクトリは新規のみ（既存なら停止）。GPU 学習は人間が起動する。
- training_results.json は最後に書く。これがない出力先は未完了（途中で失敗）であり、ランチャーは完了扱いしない。
- 再現用の記録：入力ハッシュ、実装ファイル（旧スクリプト含む）と事前学習 BERT のファイルハッシュ、
  使用デバイス名・ドライバ・ライブラリのバージョン。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
# Offline pretrained weights only (same as new v1); set before transformers/huggingface_hub import.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# transformers 5.x swaps layers for Hugging Face Hub "kernels" when that package is installed (on by default).
# Unpinned downloaded kernels would change the computation; new v1's environment had no kernels package.
os.environ.setdefault("USE_HUB_KERNELS", "0")
ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scripts/hierarchical_api_selection"
DATA_ROOT = ROOT  # root for classifier pool paths (tests point this at a temp dir)

SEED = 42
BATCH_SIZE = 8
PREDICT_BATCH_SIZE = 8
MAX_LENGTH = 512
THRESHOLD = 0.5
CUBLAS = ":4096:8"
FORMAT_VERSION = "v1_cv_train_fold_v2"  # v2: M4 (dropout active in training)
MASKED_FORMAT_VERSION = "v1_cv_masked_inputs_v1"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# New v1 recipe module: definitions only at import (its launcher runs only under __main__).
recipe = _load("v1_cv_legacy_recipe", HERE / "run_legacy_v1_on_v2_data.py")
tasks_mod = _load("v1_cv_fold_tasks_for_training", HERE / "common_cv/build_fold_tasks.py")
require = tasks_mod.require


# --------------------------------------------------------------------------- determinism (M1)

def determinism_environment_problems(environ=os.environ) -> list[str]:
    """Must be set before CUDA initialises, so the launcher sets them; the worker only checks."""
    problems = []
    if environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS:
        problems.append(f"CUBLAS_WORKSPACE_CONFIG must be {CUBLAS}")
    if environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "0"):
        problems.append("NVIDIA_TF32_OVERRIDE must be unset or 0")
    if environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") not in (None, "0"):
        problems.append("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE must be unset or 0")
    if str(environ.get("USE_HUB_KERNELS", "YES")).upper() not in ("0", "NO", "FALSE", "OFF"):
        problems.append("USE_HUB_KERNELS must be 0 (plain torch layers, as in new v1)")
    return problems


def configure_determinism(torch) -> dict[str, Any]:
    problems = determinism_environment_problems()
    require(not problems, "; ".join(problems))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS")}


def seed_all(torch, seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy
        numpy.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)  # also seeds every CUDA device
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_sha256(state: dict[str, Any]) -> str:
    """Content hash of a state_dict (name, dtype, shape, raw bytes), independent of file format."""
    import torch
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(dtype=torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def model_state(model) -> dict[str, Any]:
    return {k: v for k, v in model.state_dict().items() if "loss_fn" not in k}


# --------------------------------------------------------------------------- inputs

def load_inputs(tasks_dir: Path, partition: str, uid: str, masked_dir: Path | None):
    """Task (②), classifier pool targets, records and (for folds) masked CV validation texts."""
    tasks_manifest = recipe.read(tasks_dir / "manifest.json")
    require(tasks_manifest.get("format_version") == tasks_mod.FORMAT_VERSION, "Task definition format differs")
    outputs = tasks_manifest["outputs_sha256"]
    for name in ["classifiers.json", f"partitions/{partition}.json"]:
        require(recipe.sha(tasks_dir / name) == outputs[name], f"Task file hash differs: {name}")
    classifier = recipe.read(tasks_dir / "classifiers.json")[uid]
    part = recipe.read(tasks_dir / f"partitions/{partition}.json")
    require(part["partition"] == partition, "Partition name differs")
    task = part["tasks"][uid]
    require(recipe.sha(DATA_ROOT / classifier["input_path"]) == classifier["input_sha256"], f"Pool hash differs: {uid}")
    pool = recipe.read(DATA_ROOT / classifier["input_path"])
    require(pool["classifier_uid"] == uid and pool["output_labels"] == classifier["output_labels"], "Pool identity differs")
    targets = {m["entity_id"]: list(m["target_labels"]) for m in pool["members"]}
    for eid in task["train_entity_ids"] + task["early_stopping_entity_ids"]:
        require(eid in targets, f"Task entity outside the classifier pool: {uid}/{eid}")
    require(recipe.sha(tasks_mod.RECORDS) == tasks_mod.RECORDS_SHA256, "Unified records changed")
    lookup = {r["entity_id"]: r for r in recipe.read(tasks_mod.RECORDS)}
    predict_ids = part["cv_validation_mashup_ids"]
    texts: dict[str, str] = {}
    if predict_ids:
        require(masked_dir is not None, "Masked inputs are required for CV folds")
        masked_manifest = recipe.read(masked_dir / "manifest.json")
        # Masked texts must come from the same unified records and must have reproduced the fixed 336 masking.
        require(masked_manifest.get("format_version") == MASKED_FORMAT_VERSION, "Masked input format differs")
        require(masked_manifest["inputs"]["unified_records"]["sha256"] == tasks_mod.RECORDS_SHA256,
                "Masked inputs were built from different unified records")
        reproduction = masked_manifest["fixed336_reproduction"]
        require(reproduction["records"] == 336 and reproduction["mismatches"] == 0,
                "Masked inputs did not reproduce the fixed 336 masking")
        require(recipe.sha(masked_dir / "mashup_masked_texts.json")
                == masked_manifest["outputs_sha256"]["mashup_masked_texts.json"], "Masked text hash differs")
        masked = recipe.read(masked_dir / "mashup_masked_texts.json")
        texts = {eid: masked[eid]["masked_text"] for eid in predict_ids}
    identity = {"tasks_manifest_sha256": recipe.sha(tasks_dir / "manifest.json"),
                "partition_sha256": outputs[f"partitions/{partition}.json"],
                "classifiers_sha256": outputs["classifiers.json"],
                "masked_texts_sha256": recipe.sha(masked_dir / "mashup_masked_texts.json") if predict_ids else None}
    return classifier, task, targets, lookup, predict_ids, texts, identity


# --------------------------------------------------------------------------- training

def fit_v1cv(uid: str, classifier: dict[str, Any], task: dict[str, Any], targets: dict[str, list[str]],
             lookup: dict[str, dict[str, Any]], cache: str, device: str):
    """New v1 `fit` with M1 (determinism) and M3 (train-only pos_weight); everything else unchanged."""
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping
    from transformers import BertTokenizer

    determinism = configure_determinism(torch)
    api = classifier["task"] == "api_classification"
    labels = classifier["output_labels"]
    train_ids, es_ids = task["train_entity_ids"], task["early_stopping_entity_ids"]
    use_es = task["stopping"] == "early_stopping"
    epochs = recipe.POLICY["maximum_epochs"] if use_es else task["fixed_epochs"]
    require(task["stopping"] in ["early_stopping", "fixed_epochs"] and train_ids, f"Not trainable: {uid}")
    require(bool(es_ids) == use_es, f"ES data must exist iff early stopping is used: {uid}")
    lr = tasks_mod.LEARNING_RATE
    require(lr == 2e-5 and recipe.POLICY["batch_size"] == BATCH_SIZE and recipe.POLICY["maximum_length"] == MAX_LENGTH,
            "Legacy settings differ")

    symbols = recipe.runtime_symbols(api)
    tokenizer = recipe.LegacyTokenizerCompatibility(BertTokenizer.from_pretrained(cache, local_files_only=True))

    def dataset(ids):
        return symbols["TextDataset"]([lookup[e]["description"].strip() if api else lookup[e]["description"] for e in ids],
                                      recipe.vectors_for(ids, targets, labels), tokenizer, max_length=MAX_LENGTH)

    seed_all(torch)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(dataset(train_ids), batch_size=BATCH_SIZE, shuffle=True,
                                               num_workers=0, generator=generator)
    val_loader = (torch.utils.data.DataLoader(dataset(es_ids), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
                  if use_es else None)
    weights = recipe.label_weights(train_ids, targets, labels, api)  # M3: train ids only
    # M2 (extended): a zero pos_weight means a label with no train negative, which would never learn.
    require(bool((weights > 0).all()), f"Zero pos_weight (label without train negative): {uid}")
    seed_all(torch)  # model init (classifier head) starts from the same RNG state on every run
    model = symbols["BertForMultilabelClassification"](cache, len(labels), weights, lr=lr)
    require(not getattr(model.bert, "use_kernels", False), "Hub kernels are enabled on BERT")
    history: list[dict[str, Any]] = []

    class RequireTrainMode(pl.Callback):
        """M4: every module (BERT dropout included) must be in training mode for every training batch."""
        batches = 0

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            eval_modules = [name for name, m in module.named_modules() if not m.training]
            require(not eval_modules, f"Modules in eval mode during training: {eval_modules[:3]}")
            self.batches += 1

    class RecordEpoch(pl.Callback):
        def on_train_epoch_end(self, trainer, module):
            row = {"epoch": int(trainer.current_epoch) + 1}
            for key in ["train_loss", "val_loss"]:
                value = trainer.callback_metrics.get(key)
                if value is not None:
                    row[key] = float(value.detach().cpu())
                    require(math.isfinite(row[key]), "Nonfinite " + key)
            history.append(row)
            print(recipe.base.canonical({"uid": uid, "lr": lr, **row}), flush=True)

    train_mode = RequireTrainMode()
    callbacks: list[Any] = [train_mode, RecordEpoch()]
    if use_es:
        callbacks.append(EarlyStopping(monitor="val_loss", patience=3, mode="min", min_delta=0.0))
    sanity_steps = 2 if api or "/layer_01_" in uid or "/layer_02_" in uid else 0
    if device == "cpu":
        accelerator, devices = "cpu", 1
    else:
        require(device.startswith("cuda:"), "Use cpu or cuda:N")
        accelerator, devices = "gpu", [int(device.split(":")[1])]
    print(f"[FIT] {uid} train={len(train_ids)} early_stopping={len(es_ids)} lr={lr} max_epochs={epochs}", flush=True)
    trainer = pl.Trainer(max_epochs=epochs, accelerator=accelerator, devices=devices, callbacks=callbacks,
                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, deterministic=True,
                         num_sanity_val_steps=sanity_steps if use_es else 0)
    model.train()  # M4: from_pretrained left BERT in eval mode (dropout off); Lightning keeps module modes
    trainer.fit(model, train_loader, val_loader)
    require(train_mode.batches > 0, "No training batch was checked for training mode")
    require(1 <= len(history) <= epochs, "Incomplete fit history")
    info = {"learning_rate": lr, "actual_epochs": len(history), "history": history,
            "train_entity_ids": train_ids, "validation_entity_ids": es_ids if use_es else [],
            "weight_entity_ids": train_ids, "pos_weight": weights.tolist(), "best_weights_restored": False,
            "dropout_active_in_training": True, "train_mode_checked_batches": train_mode.batches}
    if use_es:
        info["validation_loss"] = float(trainer.callback_metrics["val_loss"].detach().cpu())
    # Same checks as new v1: ES semantics, epoch history, loss weights from the declared ids.
    recipe.verify_fit_record(info, {"output_labels": labels, "task": classifier["task"]}, targets,
                             train_ids, info["validation_entity_ids"], train_ids, lr, epochs)
    model.eval()
    return model, info, determinism


def predict(model, texts: list[str], cache: str, device: str, labels: list[str]) -> list[list[float]]:
    """Same tokenisation as the hierarchy evaluator (Predictor): direct tokenizer, pad to 512."""
    import torch
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(cache, local_files_only=True)
    model = model.to(device).eval()
    rows: list[list[float]] = []
    with torch.inference_mode():
        for start in range(0, len(texts), PREDICT_BATCH_SIZE):
            encoded = tokenizer(texts[start:start + PREDICT_BATCH_SIZE], padding="max_length", truncation=True,
                                max_length=MAX_LENGTH, return_tensors="pt", return_token_type_ids=False)
            logits = model(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
            probs = torch.sigmoid(logits).detach().cpu()
            require(torch.isfinite(probs).all().item(), "Nonfinite probability")
            require(probs.shape[1] == len(labels), "Probability width differs")
            rows.extend([float(v) for v in row] for row in probs)
    return rows


def nvidia_driver(index: int) -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=driver_version", "--format=csv,noheader"],
                             check=True, capture_output=True, text=True, timeout=30).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment(torch, device: str) -> dict[str, Any]:
    import numpy
    import pytorch_lightning
    import transformers
    index = int(device.split(":")[1]) if device.startswith("cuda:") else None
    return {"python": sys.version, "executable": sys.executable, "torch": torch.__version__,
            "transformers": transformers.__version__, "pytorch_lightning": pytorch_lightning.__version__,
            "numpy": numpy.__version__, "cuda_runtime": torch.version.cuda, "device": device,
            "gpu_name": torch.cuda.get_device_name(index) if index is not None else None,
            "gpu_capability": list(torch.cuda.get_device_capability(index)) if index is not None else None,
            "nvidia_driver": nvidia_driver(index) if index is not None else None,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}


def implementation_files() -> list[Path]:
    """Every file whose code decides training: this worker, new v1 recipe and its launcher base,
    the legacy model/dataset scripts, the task builder and the modules it loads."""
    return [Path(__file__), HERE / "run_legacy_v1_on_v2_data.py", HERE / "run_all_training.py",
            Path(recipe.OLD_API), Path(recipe.OLD_CATEGORY), HERE / "common_cv/build_fold_tasks.py",
            HERE / "pipeline.py", HERE / "api_negative_sampling/pipeline.py",
            HERE / "classifier_cv/classifier_pipeline.py"]


def pretrained_hashes(cache: str) -> dict[str, Any]:
    directory = Path(cache)
    return {"path": str(directory), "files_sha256": {p.name: recipe.sha(p) for p in sorted(directory.iterdir())
                                                     if p.is_file()}}


def write_json_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_one(*, tasks_dir: Path, partition: str, uid: str, masked_dir: Path | None, out_dir: Path,
            cache: str, device: str) -> dict[str, Any]:
    """Train (or record not_trained) one classifier and write results into a new out_dir."""
    out_dir = Path(out_dir)
    require(not out_dir.exists(), f"Output already exists; refusing to overwrite: {out_dir}")
    classifier, task, targets, lookup, predict_ids, texts, identity = load_inputs(tasks_dir, partition, uid, masked_dir)
    report: dict[str, Any] = {"format_version": FORMAT_VERSION, "classifier_uid": uid, "partition": partition,
                              "task": classifier["task"], "output_labels": classifier["output_labels"],
                              "stopping": task["stopping"], "fixed_epochs": task["fixed_epochs"],
                              "inputs": identity, "seed": SEED, "fixed_evaluation_used": False,
                              "implementation_sha256": {str(p.resolve().relative_to(ROOT)): recipe.sha(p)
                                                        for p in implementation_files()}}
    out_dir.mkdir(parents=True)
    if task["stopping"] == "not_trained":
        report.update(trained=False, reason="empty inner train", recommendation="empty set for this classifier")
        write_json_new(out_dir / "training_results.json", report)
        return report

    import torch
    model, info, determinism = fit_v1cv(uid, classifier, task, targets, lookup, cache, device)
    state = model_state(model)
    report.update(trained=True, fit=info, determinism=determinism, environment=environment(torch, device),
                  pretrained=pretrained_hashes(cache), weights_sha256=state_sha256(state))
    if predict_ids:
        probabilities = predict(model, [texts[e] for e in predict_ids], cache, device, classifier["output_labels"])
        predictions = {"format_version": FORMAT_VERSION, "classifier_uid": uid, "partition": partition,
                       "output_labels": classifier["output_labels"], "entity_ids": predict_ids,
                       "probabilities": probabilities, "threshold": THRESHOLD, "threshold_comparison": ">=",
                       "weights_sha256": report["weights_sha256"], "input_text": "API-name-masked masked_text"}
        write_json_new(out_dir / "predictions.json", predictions)
        report["predictions_sha256"] = recipe.sha(out_dir / "predictions.json")
        report["weights_saved"] = False
    if partition == tasks_mod.FINAL:
        weights_path = out_dir / "model_weights.pth"
        with weights_path.open("xb") as stream:
            torch.save(state, stream)
        reloaded = recipe.runtime_symbols(classifier["task"] == "api_classification")["BertForMultilabelClassification"](
            cache, len(classifier["output_labels"]), None, lr=tasks_mod.LEARNING_RATE)
        loaded = torch.load(weights_path, map_location="cpu", weights_only=True)
        reloaded.load_state_dict(loaded, strict=True)
        require(state_sha256(loaded) == report["weights_sha256"], "Saved weights differ from trained weights")
        # Same check as new v1: the reloaded model gives identical logits on a training text.
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(cache, local_files_only=True)
        first = lookup[task["train_entity_ids"][0]]["description"]
        encoded = tokenizer(first, return_tensors="pt", max_length=32, truncation=True, return_token_type_ids=False)
        model, reloaded = model.to(device).eval(), reloaded.to(device).eval()
        with torch.inference_mode():
            before = model(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
            after = reloaded(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
        require(torch.equal(before, after), "Saved/reloaded logits differ")
        label_name = "api_labels.json" if classifier["task"] == "api_classification" else "category_labels.json"
        write_json_new(out_dir / label_name, classifier["output_labels"])
        report.update(weights_saved=True, model_sha256=recipe.sha(weights_path))
    write_json_new(out_dir / "training_results.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks-dir", type=Path, default=tasks_mod.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--masked-dir", type=Path,
                        default=ROOT / "data/hierarchical_api_selection/v1_cv_masked_inputs_v1")
    parser.add_argument("--partition", required=True, choices=tasks_mod.FOLDS + [tasks_mod.FINAL])
    parser.add_argument("--uid", required=True)
    parser.add_argument("--out-dir", type=Path, help="New directory for results (required unless --check).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", help="Local bert-base-uncased snapshot (default: HF cache, offline).")
    parser.add_argument("--check", action="store_true", help="Validate inputs only; no model, no writes.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        classifier, task, *_ = load_inputs(args.tasks_dir, args.partition, args.uid, args.masked_dir)
        print(json.dumps({"uid": args.uid, "partition": args.partition, "stopping": task["stopping"],
                          "train": len(task["train_entity_ids"]), "early_stopping": len(task["early_stopping_entity_ids"]),
                          "environment_problems": determinism_environment_problems()}, ensure_ascii=False))
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --check")
    cache = args.cache
    if cache is None:
        from huggingface_hub import snapshot_download
        cache = str(Path(snapshot_download("bert-base-uncased", local_files_only=True)).resolve())
    report = run_one(tasks_dir=args.tasks_dir, partition=args.partition, uid=args.uid, masked_dir=args.masked_dir,
                     out_dir=args.out_dir, cache=cache, device=args.device)
    print(json.dumps({k: report.get(k) for k in ["classifier_uid", "partition", "stopping", "trained",
                                                 "weights_sha256", "predictions_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

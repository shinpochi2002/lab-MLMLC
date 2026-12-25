#!/usr/bin/env python3
"""v1-CV ②: 回×分類器ごとの学習タスク定義を作る（学習はしない。標準ライブラリのみ）。

設計書: docs/common_outer_cv_design.md §3〜§6・§8。
- 分類器ごとの教師データ（members）は新v1 と同じ（classifier_cv_v1 / api_negative_sampling_v2 の
  プールを、新v1 の規則で絞ったもの）。作成時に新v1 の run_manifest と一致するか照合する。
- 回 k の内側学習／内側判定／CV検証fold は group_5fold_v1 の共通の group 割り当てで決める。
  分類器ごとに分け直さない。
- M2：API 分類器の内側学習データに「負例が1件もないラベル」があれば、その回のその分類器に負例を 1:3 で
  加える（pos_weight=0 で学習しないラベルを防ぐ）。出力APIが1つの68分類器は常に該当（従来の M2 と同一）。
  出力が複数の分類器は回ごとに内側学習データだけで判定する（CV検証foldは見ない）。負例は v2 の
  sample_negatives（group単位、seed42）で、その区画（内側学習／内側判定）の group からだけ取る。
- 止め方：内側判定データに正例があれば Early Stopping。なければ学習データの正例1件→3 epoch、
  2件以上→50 epoch。内側学習データが空なら学習しない。
- 最終モデル：全データを group 単位で 80/20（group_5fold_v1 の内側分割と同じ stratify、seed42）。
- 既定は dry-run。--write のときだけ新規ディレクトリに書き、既存なら停止する。
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scripts/hierarchical_api_selection"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Both are standard-library-only, definition-only modules (no top-level I/O).
p1 = _load("v1_cv_group_fold_pipeline", HERE / "pipeline.py")
negs = _load("v1_cv_api_negative_sampling", HERE / "api_negative_sampling/pipeline.py")

P1 = ROOT / "data/hierarchical_api_selection/group_5fold_v1"
P2 = ROOT / "data/hierarchical_api_selection/classifier_cv_v1"
P3 = ROOT / "data/hierarchical_api_selection/api_negative_sampling_v2"
RECORDS = P1 / "source_records/unified_services.json"
RECORDS_SHA256 = "b67caffa3fb947644f343b3bec2f23bdde886475801f1ce4ce05461fe712e8bd"
GROUPS = P1 / "source_records/groups.json"
EXCLUSION = P1 / "manifests/exclusion_manifest.json"
SPLIT_MANIFEST = P1 / "manifests/split_manifest.json"
P2_MANIFEST = P2 / "manifests/classifier_manifest.json"
P3_MANIFEST = P3 / "manifests/classifier_manifest.json"
# Every input is pinned to the version the design was checked against; any change stops the build.
PINNED_SHA256 = {
    RECORDS: RECORDS_SHA256,
    GROUPS: "d0cabccee2ef6cc28a8460e59dfac7d89b50b5fbd94702e59bc7931fbdfa19fd",
    EXCLUSION: "2ef20b2ef77d923ab8ce48f77f0ec32386d267a8f11db2e5e4389e3a6a5d2e8c",
    SPLIT_MANIFEST: "5610c18999c1b05738861987f7385edef21d90b1c7f46de45f66d1653915d9ae",
    P2_MANIFEST: "a51c425972091d689ad00fa5164f977db1b4c51b87ce614b76297287fa398ab7",
    P3_MANIFEST: "90cb42161a201bb0fdc87d3434290621567fc996fc531bebc9614f626b6b8a75",
}
NEW_V1_MANIFEST = ROOT / "results/hierarchical_api_selection/legacy_v1_recipe_group_split_on_v2_data_v1/run_manifest.json"
DEFAULT_OUTPUT_DIR = ROOT / "data/hierarchical_api_selection/v1_cv_tasks_v1"

FOLDS = [f"fold_{i:02d}" for i in range(1, 6)]
FINAL = "final"
SEED = 42
NEGATIVE_RATIO = 3
LEARNING_RATE = 2e-5
MAX_EPOCHS = 50
FIXED_EPOCHS_ONE_POSITIVE = 3
FIXED_EPOCHS_MULTI_POSITIVE = 50
FORMAT_VERSION = "v1_cv_tasks_v2"  # v2: M2 extended to multi-output API labels without train negatives

POLICY = {
    "format_version": FORMAT_VERSION,
    "design": "docs/common_outer_cv_design.md",
    "split": "group_5fold_v1 shared groups: train_groups=inner train, early_stopping_groups=inner ES, "
             "validation_groups=CV validation fold; no per-classifier repartition",
    "final_split": "all groups, group_5fold_v1 stratify(group_features, [0.8, 0.2], seed 42)",
    "members": "new v1 effective pools: category = all pool members; API = non-empty target and non-blank text",
    "m2_negatives": "API tasks with a label that has no negative in inner train (always for the 68 single-output "
                    "classifiers; per partition from inner-train ids only for multi-output); "
                    "api_negative_sampling_v2.sample_negatives, ratio 1:3, "
                    "uid-specific seed-42 group order, positive-sharing groups first; inner-train negatives from "
                    "inner-train groups, inner-ES negatives from inner-ES groups; never from CV validation fold",
    "stopping": f"ES positives > 0 -> early_stopping (val_loss, patience 3, min_delta 0, terminal weights); "
                f"else train positives == 1 -> {FIXED_EPOCHS_ONE_POSITIVE} epochs, >= 2 -> "
                f"{FIXED_EPOCHS_MULTI_POSITIVE} epochs; empty inner train -> not_trained",
    "learning_rate": LEARNING_RATE,
    "max_epochs": MAX_EPOCHS,
    "pos_weight_source": "train_entity_ids only (M3 for category; API as legacy, clamp 100)",
    "fixed_evaluation_used": False,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    return p1.sha(path)


def sha256_json(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def read_pinned(path: Path) -> Any:
    require(sha256_file(path) == PINNED_SHA256[path], f"Pinned input changed: {rel(path)}")
    return p1.read(path)


# --------------------------------------------------------------------------- inputs

def load_records() -> dict[str, dict[str, Any]]:
    return {r["entity_id"]: r for r in read_pinned(RECORDS)}


def load_classifiers(lookup: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """805 classifiers with new-v1 effective members; pool files are hash-checked."""
    entries = []
    for entry in read_pinned(P2_MANIFEST)["classifiers"]:
        if entry["task"] == "category_classification":
            entries.append(("category_classification", entry, P2 / entry["artifact_path"], entry["artifact_sha256"]))
    for entry in read_pinned(P3_MANIFEST)["classifiers"]:
        entries.append(("api_classification", entry, P3 / entry["path"], entry["sha256"]))
    classifiers = []
    for task, entry, path, expected_sha in sorted(entries, key=lambda x: x[1]["classifier_uid"]):
        require(sha256_file(path) == expected_sha, f"Pool file hash differs: {rel(path)}")
        obj = p1.read(path)
        uid = entry["classifier_uid"]
        labels = list(obj["output_labels"])
        require(obj["classifier_uid"] == uid and labels == entry["output_labels"], f"Pool definition differs: {uid}")
        api = task == "api_classification"
        positives, negative_candidates = [], []
        for member in obj["members"]:
            record = lookup[member["entity_id"]]
            require(member["group_id"] == record["group_id"], f"Member/source group mismatch: {uid}")
            if not record["description"].strip():
                continue
            if member["target_labels"]:
                require(set(member["target_labels"]) <= set(labels), f"Target outside output labels: {uid}")
                positives.append(member)
            elif api:
                require(record["source_type"] == "mashup", f"Non-mashup negative candidate: {uid}")
                negative_candidates.append(member)
            else:
                raise ValueError(f"Category member without target: {uid}")
        positives.sort(key=lambda m: m["entity_id"])
        negative_candidates.sort(key=lambda m: m["entity_id"])
        require(positives, f"Empty pool: {uid}")
        require(set(labels) == {z for m in positives for z in m["target_labels"]}, f"Effective labels differ: {uid}")
        classifiers.append({
            "uid": uid, "task": task, "output_labels": labels,
            "input_path": rel(path), "input_sha256": expected_sha,
            "m2_negatives": api and len(labels) == 1,  # single-output: M2 always applies
            "positives": positives,
            "negative_candidates": negative_candidates if api else [],
        })
    require(len(classifiers) == 805, f"Expected 805 classifiers, got {len(classifiers)}")
    require(sum(c["task"] == "category_classification" for c in classifiers) == 653, "Expected 653 category classifiers")
    require(sum(c["m2_negatives"] for c in classifiers) == 68, "Expected 68 single-output API classifiers")
    return classifiers


def verify_against_new_v1(classifiers: list[dict[str, Any]], manifest_path: Path = NEW_V1_MANIFEST) -> dict[str, Any]:
    """Unmodified parts must equal new v1: same classifiers, output labels, pools and positive members."""
    jobs = {j["uid"]: j for j in p1.read(manifest_path)["jobs"]}
    require(set(jobs) == {c["uid"] for c in classifiers}, "Classifier set differs from new v1")
    for c in classifiers:
        job = jobs[c["uid"]]
        require(job["task"] == c["task"] and job["output_labels"] == c["output_labels"], f"Labels differ from new v1: {c['uid']}")
        require(job["input_path"] == c["input_path"], f"Pool path differs from new v1: {c['uid']}")
        require(job["input_entity_ids"] == [m["entity_id"] for m in c["positives"]], f"Members differ from new v1: {c['uid']}")
    return {"classifiers": len(jobs), "manifest_sha256": sha256_file(manifest_path)}


def load_partitions(lookup: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """group_id -> role ('train' / 'early_stopping' / 'validation') for each fold and the final split."""
    groups = read_pinned(GROUPS)
    require({g["group_id"] for g in groups} == {r["group_id"] for r in lookup.values()}, "Group inventory differs")
    features = p1.group_features(list(lookup.values()), groups)
    outer, planned = p1.plan_folds(list(lookup.values()), groups, SEED)
    stored = p1.read_folds(P1)
    # The split method must reproduce the stored group_5fold_v1 split exactly before it is reused.
    require(planned == stored, "plan_folds does not reproduce group_5fold_v1 splits")
    roles: dict[str, dict[str, str]] = {}
    for fold in FOLDS:
        role = {}
        for name, key in [("train", "train_groups"), ("early_stopping", "early_stopping_groups"),
                          ("validation", "validation_groups")]:
            for g in stored[fold][key]:
                require(g not in role, f"Group in two roles: {fold}")
                role[g] = name
        require(set(role) == set(features), f"Fold does not cover all groups: {fold}")
        roles[fold] = role
    final = p1.stratify(features, [0.8, 0.2], SEED)
    roles[FINAL] = {g: ("train" if index == 0 else "early_stopping") for g, index in final.items()}
    final_groups = {"train_groups": sorted(g for g, r in roles[FINAL].items() if r == "train"),
                    "early_stopping_groups": sorted(g for g, r in roles[FINAL].items() if r == "early_stopping")}
    return roles, final_groups


# --------------------------------------------------------------------------- tasks

def stopping_rule(train_positive: int, es_positive: int) -> dict[str, Any]:
    if train_positive == 0:
        return {"stopping": "not_trained", "fixed_epochs": None}
    if es_positive > 0:
        return {"stopping": "early_stopping", "fixed_epochs": None}
    return {"stopping": "fixed_epochs",
            "fixed_epochs": FIXED_EPOCHS_ONE_POSITIVE if train_positive == 1 else FIXED_EPOCHS_MULTI_POSITIVE}


def sample_part(c: dict[str, Any], role: dict[str, str], part: str, positives: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [m for m in c["negative_candidates"] if role[m["group_id"]] == part]
    return negs.sample_negatives(candidates, len(positives), NEGATIVE_RATIO, c["uid"],
                                 {m["group_id"] for m in positives})


def m2_trigger(c: dict[str, Any], train_pos: list[dict[str, Any]]) -> Any:
    """Why M2 negatives are added to this task, or None. Uses inner-train positives only (no CV fold)."""
    if c["m2_negatives"]:
        return "single_output"
    if c["task"] != "api_classification" or not train_pos:
        return None
    # Every train row is positive for these labels -> neg=0 -> pos_weight 0 -> the label never learns.
    labels = [z for z in c["output_labels"] if all(z in m["target_labels"] for m in train_pos)]
    return {"labels_without_train_negative": labels} if labels else None


def build_task(c: dict[str, Any], role: dict[str, str]) -> dict[str, Any]:
    train_pos = [m for m in c["positives"] if role[m["group_id"]] == "train"]
    es_pos = [m for m in c["positives"] if role[m["group_id"]] == "early_stopping"]
    task: dict[str, Any] = {
        "train_positive": len(train_pos), "early_stopping_positive": len(es_pos),
        "cv_validation_positive": sum(role[m["group_id"]] == "validation" for m in c["positives"]),
        **stopping_rule(len(train_pos), len(es_pos)),
    }
    train_ids = [m["entity_id"] for m in train_pos]
    es_ids = [m["entity_id"] for m in es_pos]
    m2_reason = m2_trigger(c, train_pos)
    if m2_reason is not None:
        train_neg = sample_part(c, role, "train", train_pos)
        es_neg = sample_part(c, role, "early_stopping", es_pos)
        task["negative_sampling"] = {"train": train_neg, "early_stopping": es_neg, "reason": m2_reason}
        train_ids += train_neg["entity_ids"]
        es_ids += es_neg["entity_ids"]
    if task["stopping"] == "not_trained":
        train_ids, es_ids = [], []
    elif task["stopping"] == "fixed_epochs":
        es_ids = []  # no ES decision is made; never fed to the model
    task["train_entity_ids"] = sorted(train_ids)
    task["early_stopping_entity_ids"] = sorted(es_ids)
    return task


def build_partition(classifiers: list[dict[str, Any]], role: dict[str, str], lookup: dict[str, dict[str, Any]],
                    name: str) -> dict[str, Any]:
    cv_ids = sorted((e for e, r in lookup.items() if r["source_type"] == "mashup" and role[r["group_id"]] == "validation"),
                    key=lambda e: int(e.split(":", 1)[1]))
    tasks = {c["uid"]: build_task(c, role) for c in classifiers}
    return {"partition": name, "cv_validation_mashup_ids": cv_ids, "tasks": tasks}


# --------------------------------------------------------------------------- checks

def check_partition(part: dict[str, Any], classifiers: list[dict[str, Any]], role: dict[str, str],
                    lookup: dict[str, dict[str, Any]], exclusion: dict[str, Any]) -> None:
    name = part["partition"]
    fixed_ids = set(exclusion["fixed_evaluation_entity_ids"])
    fixed_texts = set(exclusion["fixed_evaluation_text_sha256"])
    by_uid = {c["uid"]: c for c in classifiers}
    if name == FINAL:
        require(not part["cv_validation_mashup_ids"], "Final split must not have a CV validation fold")
    for eid in part["cv_validation_mashup_ids"]:
        require(role[lookup[eid]["group_id"]] == "validation", f"CV validation id outside its fold: {name}")
        require(eid not in fixed_ids and lookup[eid]["normalized_text_sha256"] not in fixed_texts,
                f"Fixed evaluation data in CV validation fold: {name}")
    for uid, task in part["tasks"].items():
        c = by_uid[uid]
        targets = {m["entity_id"]: m["target_labels"] for m in c["positives"]}
        for key, expected_role in [("train_entity_ids", "train"), ("early_stopping_entity_ids", "early_stopping")]:
            ids = task[key]
            require(len(ids) == len(set(ids)), f"Duplicate ids: {name}/{uid}")
            for eid in ids:
                record = lookup[eid]
                require(role[record["group_id"]] == expected_role, f"Role leakage: {name}/{uid}/{key}")
                require(eid not in fixed_ids and record["normalized_text_sha256"] not in fixed_texts,
                        f"Fixed evaluation data in {name}/{uid}")
                if eid not in targets:
                    require("negative_sampling" in task and record["source_type"] == "mashup"
                            and not set(record["api_labels"] or []) & set(c["output_labels"]),
                            f"Invalid negative: {name}/{uid}")
        train_groups = {lookup[e]["group_id"] for e in task["train_entity_ids"]}
        es_groups = {lookup[e]["group_id"] for e in task["early_stopping_entity_ids"]}
        require(not train_groups & es_groups, f"Group overlap: {name}/{uid}")
        if task["stopping"] == "early_stopping":
            require(any(e in targets for e in task["early_stopping_entity_ids"]), f"ES without positive: {name}/{uid}")
        # M3 computes category pos_weight from train ids only and has no clamp (legacy): a label with no
        # train positive would get n/1e-6 and dominate val_loss. Not present in group_5fold_v1; stop if it appears.
        require(not labels_without_train_positive(c, task), f"Category label without train positive: {name}/{uid}")
        # pos_weight = neg/pos is 0 for a label whose train rows are all positive: it would never learn.
        require(not labels_without_train_negative(c, task), f"Label without train negative: {name}/{uid}")


def labels_without_train_positive(c: dict[str, Any], task: dict[str, Any]) -> list[str]:
    if c["task"] != "category_classification" or task["stopping"] == "not_trained":
        return []
    targets = {m["entity_id"]: m["target_labels"] for m in c["positives"]}
    seen = {z for e in task["train_entity_ids"] for z in targets.get(e, [])}
    return [z for z in c["output_labels"] if z not in seen]


def labels_without_train_negative(c: dict[str, Any], task: dict[str, Any]) -> list[str]:
    ids = task["train_entity_ids"]
    if task["stopping"] == "not_trained" or not ids:
        return []
    targets = {m["entity_id"]: m["target_labels"] for m in c["positives"]}
    return [z for z in c["output_labels"] if all(z in targets.get(e, []) for e in ids)]


def summarize(part: dict[str, Any], classifiers: list[dict[str, Any]]) -> dict[str, Any]:
    tasks = part["tasks"]
    api = [c["uid"] for c in classifiers if c["task"] == "api_classification"]
    m2 = [u for u, t in tasks.items() if "negative_sampling" in t]
    m2_multi = sorted(u for u in m2 if tasks[u]["negative_sampling"]["reason"] != "single_output")
    ratios = [len(tasks[u]["negative_sampling"]["train"]["entity_ids"]) / tasks[u]["train_positive"]
              for u in m2 if tasks[u]["train_positive"]]
    return {
        "cv_validation_mashups": len(part["cv_validation_mashup_ids"]),
        "stopping_counts": dict(sorted(collections.Counter(t["stopping"] for t in tasks.values()).items())),
        "fixed_epoch_counts": dict(sorted(collections.Counter(str(t["fixed_epochs"]) for t in tasks.values()
                                                              if t["fixed_epochs"]).items())),
        "api_not_trained": sum(tasks[u]["stopping"] == "not_trained" for u in api),
        "api_without_es_positive": sum(tasks[u]["early_stopping_positive"] == 0 for u in api),
        # The final split has no CV validation fold, so this count is not defined there.
        "api_without_cv_validation_positive": (None if part["partition"] == FINAL else
                                               sum(tasks[u]["cv_validation_positive"] == 0 for u in api)),
        "category_labels_without_train_positive": sum(len(labels_without_train_positive(c, tasks[c["uid"]]))
                                                      for c in classifiers),
        "category_not_early_stopping": sum(t["stopping"] != "early_stopping" for u, t in tasks.items() if u not in set(api)),
        "m2_single_output_tasks": len(m2) - len(m2_multi),
        "m2_multi_output_tasks": {u: tasks[u]["negative_sampling"]["reason"]["labels_without_train_negative"]
                                  for u in m2_multi},
        "labels_without_train_negative": sum(len(labels_without_train_negative(c, tasks[c["uid"]]))
                                             for c in classifiers),
        "m2_train_negative_ratio_min_max": [min(ratios), max(ratios)] if ratios else None,
        "m2_negative_shortage": sum(tasks[u]["negative_sampling"][p]["shortage"] for u in m2
                                    for p in ["train", "early_stopping"]),
        "train_entity_total": sum(len(t["train_entity_ids"]) for t in tasks.values()),
    }


# --------------------------------------------------------------------------- build / write

def git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(*, new_v1_manifest: Path = NEW_V1_MANIFEST) -> dict[str, Any]:
    lookup = load_records()
    classifiers = load_classifiers(lookup)
    new_v1 = verify_against_new_v1(classifiers, new_v1_manifest)
    roles, final_groups = load_partitions(lookup)
    exclusion = read_pinned(EXCLUSION)
    read_pinned(SPLIT_MANIFEST)
    partitions = {}
    for name in FOLDS + [FINAL]:
        part = build_partition(classifiers, roles[name], lookup, name)
        check_partition(part, classifiers, roles[name], lookup, exclusion)
        partitions[name] = part
    # every development mashup is in exactly one CV validation fold
    cv_all = [e for f in FOLDS for e in partitions[f]["cv_validation_mashup_ids"]]
    require(len(cv_all) == len(set(cv_all)) == sum(r["source_type"] == "mashup" for r in lookup.values()),
            "CV validation folds must cover every development mashup exactly once")
    classifier_table = {c["uid"]: {k: c[k] for k in ["task", "output_labels", "input_path", "input_sha256", "m2_negatives"]}
                        for c in classifiers}
    manifest = {
        "format_version": FORMAT_VERSION,
        "policy": POLICY,
        "inputs_sha256": {rel(p): sha256_file(p) for p in PINNED_SHA256},
        "implementation_sha256": {rel(p): sha256_file(p) for p in [
            Path(__file__), HERE / "pipeline.py", HERE / "api_negative_sampling/pipeline.py",
            HERE / "classifier_cv/classifier_pipeline.py"]},
        "new_v1_consistency": new_v1,
        "group_5fold_v1_split_reproduced": True,
        "summary": {name: summarize(partitions[name], classifiers) for name in FOLDS + [FINAL]},
        "git_commit": git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return {"classifiers": classifier_table, "partitions": partitions, "final_split_groups": final_groups,
            "manifest": manifest}


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    require(not output_dir.exists(), f"Output already exists; refusing to overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Hidden staging dir created with mode 0o755 (no chmod), filled, then renamed into place.
    staging = output_dir.parent / f".{output_dir.name}.tmp.{secrets.token_hex(8)}"
    os.mkdir(staging, 0o755)
    try:
        os.mkdir(staging / "partitions", 0o755)
        files = {"classifiers.json": result["classifiers"], "final_split_groups.json": result["final_split_groups"]}
        files.update({f"partitions/{name}.json": part for name, part in result["partitions"].items()})
        hashes = {}
        for name, value in files.items():
            dump(staging / name, value)
            hashes[name] = sha256_file(staging / name)
        manifest = dict(result["manifest"], outputs_sha256=hashes)
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Checked above that output_dir does not exist. rename(2) would replace an *empty* directory
        # created in between, but never a non-empty one, so existing outputs cannot be lost.
        os.rename(staging, output_dir)
    except BaseException:
        if staging.exists():
            for path in sorted(staging.rglob("*"), reverse=True):
                path.rmdir() if path.is_dir() else path.unlink()
            staging.rmdir()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--write", action="store_true", help="Write outputs (default: dry-run).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = build()
    print(json.dumps({"new_v1_consistency": result["manifest"]["new_v1_consistency"]["classifiers"],
                      "summary": result["manifest"]["summary"], "output_dir": str(args.output_dir),
                      "write": args.write}, ensure_ascii=False, indent=1))
    if args.write:
        write_outputs(result, args.output_dir)
        print(f"Wrote {args.output_dir}")
    else:
        print("Dry-run: nothing written. Use --write to create the output directory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

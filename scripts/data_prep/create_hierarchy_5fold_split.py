#!/usr/bin/env python3
"""Create immutable five-fold validation/test splits for fixed model weights."""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluation_split import BASELINE_SOURCE, SOURCE_ROOT
from common.project_paths import ROOT_JSON_DIR, SPLITS_DIR
from data_prep.create_validation_test_split import create_split, digest, json_bytes, load_dataset

DEFAULT_FOLD_DIR = SPLITS_DIR / "hierarchy_5fold_v1"


def fold_keys(keys: list[str], seed: int = 42) -> list[list[str]]:
    if len(keys) < 5 or len(keys) != len(set(keys)):
        raise ValueError("Five folds require at least five unique sample keys")
    shuffled = sorted(keys)
    random.Random(seed).shuffle(shuffled)
    sizes = [len(keys) // 5 + (i < len(keys) % 5) for i in range(5)]
    folds, start = [], 0
    for size in sizes:
        folds.append(sorted(shuffled[start:start + size]))
        start += size
    return folds


def create_folds(source_root=SOURCE_ROOT, source_path=BASELINE_SOURCE,
                 train_path=ROOT_JSON_DIR / "study_data_mashup_apis.json",
                 output_dir=DEFAULT_FOLD_DIR, seed=42):
    output_dir = Path(output_dir).resolve()
    source_root, source_path, train_path = map(Path, (source_root, source_path, train_path))
    # Staging lets all variants/folds and every destination pass preflight before
    # any persistent split file is written.
    source, source_hash = load_dataset(source_path)
    tests = fold_keys(list(source), seed)
    with tempfile.TemporaryDirectory(prefix="hierarchy-5fold-") as temporary:
        staging = Path(temporary)
        folds = []
        for i, test in enumerate(tests, 1):
            name = f"fold_{i}"
            validation = sorted(set(source) - set(test))
            create_split(source_root, source_path, train_path, staging / name,
                         len(validation), seed, validation_keys=validation)
            folds.append({"name": name, "test_keys": test,
                          "manifest_sha256": digest((staging / name / "manifest.json").read_bytes())})
        manifest = {
            "schema_version": 1, "kind": "fixed_weight_hierarchy_5fold", "n_splits": 5,
            "seed": seed, "source_count": len(source), "source_sha256": source_hash,
            "sampling": "shuffle sorted keys with random.Random(seed); contiguous balanced folds",
            "historical_caveat": "Post-hoc split of previously evaluated data; not an unseen test pool.",
            "folds": folds,
        }
        (staging / "manifest.json").write_bytes(json_bytes(manifest))
        artifacts = {output_dir / p.relative_to(staging): p.read_bytes()
                     for p in staging.rglob("*.json")}
        inputs = {p.resolve() for p in source_root.rglob("*.json")} | {train_path.resolve()}
        for path, content in artifacts.items():
            if path.resolve() in inputs:
                raise ValueError(f"Output would overwrite an input: {path}")
            if path.exists() and path.read_bytes() != content:
                raise FileExistsError(f"Refusing to change existing split: {path}; use a new --output-dir")
        for path, content in artifacts.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        manifest = create_folds(output_dir=args.output_dir, seed=args.seed)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Five-fold split failed: {exc}\n")
    print(json.dumps({"source_count": manifest["source_count"],
                      "test_counts": [len(f["test_keys"]) for f in manifest["folds"]],
                      "output_dir": str(args.output_dir.resolve())}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""v1-CV ①: 開発用Mashup（group_5fold_v1 の 3,946件）のAPI名マスク版を作る。

設計書: docs/common_outer_cv_design.md §3・§8。
- マスク規則は scripts/baselines/mask_test_api_names.py の関数をそのまま使う
  （正式API名909件のみ、手動別名なし、placeholder <API_NAME>）。
- 書き込み前に、同じ処理を固定336件（構造選定データ100件＋テストデータ236件）に
  かけ、既存のマスク済みファイル（layer1 と by_pattern の全ファイル）の本文と
  完全一致することを確認する。一致しなければ何も書かずに停止する。
- マスク版は評価入力（CV検証foldでの予測）専用。学習には元の本文を使う。
- 既定は dry-run。--write のときだけ新規ディレクトリに書き込み、
  出力先が既に存在すれば停止する（上書きしない）。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MASK_MODULE_PATH = ROOT / "scripts/baselines/mask_test_api_names.py"

UNIFIED_RECORDS = ROOT / "data/hierarchical_api_selection/group_5fold_v1/source_records/unified_services.json"
UNIFIED_RECORDS_SHA256 = "b67caffa3fb947644f343b3bec2f23bdde886475801f1ce4ce05461fe712e8bd"
CATALOG = ROOT / "data/processed/root_json/api_dataset_like_manifest.json"
CATALOG_SHA256 = "c5d3bd19c19026e8380e24f01896650badf749ad5c57a5f6cc3a5b91aa6b2df9"

FIXED_SPLIT_MANIFEST = ROOT / "data/splits/model_selection/manifest.json"
FIXED_SOURCE_ROOT = ROOT / "results/hierarchy/output"
FIXED_LAYER1_SOURCE = "layer1_direct_api/test_data_mashup_apis_layer1_drop_unknown_samples_categories_from_collaboration.json"
FIXED_LAYER1_SOURCE_SHA256 = "6c78aad686e8ea78d6ea6937ef933da36c18e1c341ff8ed54bbadbe1e242bdb3"
FIXED_LAYER1_MASKED_SHA256 = "3322ec645391a0942f82e7e885f7dfdadfd5e0988f28106a206bc6ecc954f609"
MASKED_SUFFIX = "_api_name_masked.json"

DEFAULT_OUTPUT_DIR = ROOT / "data/hierarchical_api_selection/v1_cv_masked_inputs_v1"
EXPECTED_MASHUPS = 3946
EXPECTED_FIXED = 336
EXPECTED_CATALOG_ENTRIES = 909
OUTPUT_FORMAT_VERSION = "v1_cv_masked_inputs_v1"


def load_mask_module():
    spec = importlib.util.spec_from_file_location("v1_cv_mask_test_api_names", MASK_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


mask = load_mask_module()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    return mask.sha256(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class Masker:
    """mask_test_api_names.py の main と同じ手順で1本文ずつマスクする。"""

    def __init__(self, catalog_path: Path, placeholder: str = mask.PLACEHOLDER):
        records = mask.load_catalog(catalog_path, api_name_column=None, api_id_column=None)
        entries, duplicates = mask.build_api_name_entries(records)
        require(not duplicates, f"Duplicate normalized API names in catalog: {duplicates[:3]}")
        self.catalog_records = len(records)
        self.entry_count = len(entries)
        self.first_token_index = mask.build_first_token_index(entries)
        self.placeholder = placeholder

    def __call__(self, text: str) -> tuple[str, list]:
        matches = mask.locate_matches(text, self.first_token_index, placeholder=self.placeholder)
        masked = mask.apply_matches(text, matches, placeholder=self.placeholder)
        return masked, matches


def record_description(value: Any) -> str:
    if isinstance(value, dict):
        text = value["description"]
    elif isinstance(value, list) and len(value) >= 2:
        text = value[1]
    else:
        raise ValueError("Unsupported fixed evaluation record")
    require(isinstance(text, str), "Fixed evaluation description is not a string")
    return text


def verify_fixed336(masker: Masker, *, source_root: Path = FIXED_SOURCE_ROOT,
                    split_manifest_path: Path = FIXED_SPLIT_MANIFEST) -> dict[str, Any]:
    """固定336件の元本文をマスクし、既存の全マスク済みファイルと本文が一致するか確認する。"""
    source_path = source_root / FIXED_LAYER1_SOURCE
    layer1_masked_path = source_root / FIXED_LAYER1_SOURCE.replace(".json", MASKED_SUFFIX)
    require(sha256_file(source_path) == FIXED_LAYER1_SOURCE_SHA256, "Fixed 336 source changed")
    require(sha256_file(layer1_masked_path) == FIXED_LAYER1_MASKED_SHA256, "Fixed 336 masked file changed")
    source = read_json(source_path)
    require(isinstance(source, dict) and len(source) == EXPECTED_FIXED, "Fixed source must hold 336 records")

    reproduced = {key: masker(record_description(value))[0] for key, value in source.items()}

    manifest = read_json(split_manifest_path)
    masked_files = sorted(rel for rel in manifest["datasets"] if rel.endswith(MASKED_SUFFIX))
    require(FIXED_LAYER1_SOURCE.replace(".json", MASKED_SUFFIX) in masked_files,
            "layer1 masked file missing from the fixed split manifest")
    mismatches: list[dict[str, str]] = []
    for relative in masked_files:
        path = source_root / relative
        require(sha256_file(path) == manifest["datasets"][relative]["source_sha256"],
                f"Masked evaluation source changed: {relative}")
        existing = read_json(path)
        require(set(existing) == set(reproduced), f"Fixed 336 membership differs: {relative}")
        for key, value in existing.items():
            if record_description(value) != reproduced[key]:
                mismatches.append({"file": relative, "key": key})
    require(not mismatches, f"Masking does not reproduce existing masked336: {mismatches[:5]} "
            f"({len(mismatches)} mismatches)")
    return {
        "checked_files": len(masked_files),
        "records": len(reproduced),
        "masked_records": sum(mask.PLACEHOLDER in text for text in reproduced.values()),
        "mismatches": 0,
    }


def load_dev_mashups(path: Path = UNIFIED_RECORDS, expected_sha: str | None = UNIFIED_RECORDS_SHA256
                     ) -> list[dict[str, Any]]:
    if expected_sha is not None:
        require(sha256_file(path) == expected_sha, "group_5fold_v1 unified records changed")
    records = read_json(path)
    mashups = [record for record in records if record.get("source_type") == "mashup"]
    ids = [record["entity_id"] for record in mashups]
    require(len(ids) == len(set(ids)), "Duplicate mashup entity_id")
    for record in mashups:
        require(isinstance(record.get("description"), str) and record["description"].strip(),
                f"Empty mashup description: {record.get('entity_id')}")
    return sorted(mashups, key=lambda record: int(record["entity_id"].split(":", 1)[1]))


def build_masked_mashups(mashups: list[dict[str, Any]], masker: Masker
                         ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    output: dict[str, dict[str, Any]] = {}
    log_rows: list[dict[str, Any]] = []
    for row_index, record in enumerate(mashups):
        text = record["description"]
        masked, matches = masker(text)
        entity_id = record["entity_id"]
        output[entity_id] = {
            "entity_id": entity_id,
            "group_id": record["group_id"],
            "masked_text": masked,
            "num_masked_api_mentions": len(matches),
            "original_text_sha256": sha256_text(text),
        }
        record_ref = mask.TextRecord(row_index=row_index, text_id=entity_id, text=text,
                                     location_kind="unified", key=entity_id)
        log_rows.extend(mask.match_to_log_row(record_ref, match) for match in matches)
    return output, log_rows


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(*, unified_path: Path = UNIFIED_RECORDS, unified_sha: str | None = UNIFIED_RECORDS_SHA256,
          catalog_path: Path = CATALOG, expected_mashups: int | None = EXPECTED_MASHUPS,
          fixed_check=verify_fixed336) -> dict[str, Any]:
    require(sha256_file(catalog_path) == CATALOG_SHA256, "API catalog differs from the masked336 audit")
    masker = Masker(catalog_path)
    require(masker.entry_count == EXPECTED_CATALOG_ENTRIES, "API catalog entry count changed")
    fixed = fixed_check(masker)
    mashups = load_dev_mashups(unified_path, unified_sha)
    if expected_mashups is not None:
        require(len(mashups) == expected_mashups, f"Expected {expected_mashups} mashups, got {len(mashups)}")
    masked, log_rows = build_masked_mashups(mashups, masker)
    summary = {
        "mashups": len(masked),
        "masked_mashups": sum(row["num_masked_api_mentions"] > 0 for row in masked.values()),
        "total_masked_api_mentions": sum(row["num_masked_api_mentions"] for row in masked.values()),
    }
    manifest = {
        "format_version": OUTPUT_FORMAT_VERSION,
        "purpose": "API-name-masked development Mashup texts for v1-CV fold prediction only; "
                   "training uses the original unmasked text.",
        "design": "docs/common_outer_cv_design.md",
        "masking_rule": {
            "implementation": "scripts/baselines/mask_test_api_names.py",
            "version": "official-api-name-only-v1",
            "placeholder": masker.placeholder,
            "normalization": mask.normalization_steps(),
            "catalog_entries": masker.entry_count,
        },
        "inputs": {
            "unified_records": {"path": str(unified_path.relative_to(ROOT)) if unified_path.is_relative_to(ROOT)
                                else str(unified_path), "sha256": sha256_file(unified_path)},
            "api_catalog": {"path": str(catalog_path.relative_to(ROOT)), "sha256": CATALOG_SHA256},
        },
        "implementation_sha256": {
            "scripts/hierarchical_api_selection/common_cv/build_masked_inputs.py": sha256_file(Path(__file__)),
            "scripts/baselines/mask_test_api_names.py": sha256_file(MASK_MODULE_PATH),
        },
        "fixed336_reproduction": fixed,
        "summary": summary,
        "git_commit": git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return {"masked": masked, "log_rows": log_rows, "manifest": manifest}


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    require(not output_dir.exists(), f"Output already exists; refusing to overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Hidden staging dir created with mode 0o755 (no chmod), filled, then renamed into place.
    staging = output_dir.parent / f".{output_dir.name}.tmp.{secrets.token_hex(8)}"
    os.mkdir(staging, 0o755)
    try:
        masked_path = staging / "mashup_masked_texts.json"
        masked_path.write_text(json.dumps(result["masked"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        log_path = staging / "masking_log.csv"
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=mask.MASK_LOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["log_rows"])
        log_path.write_text(buffer.getvalue(), encoding="utf-8")
        manifest = dict(result["manifest"])
        manifest["outputs_sha256"] = {
            "mashup_masked_texts.json": sha256_file(masked_path),
            "masking_log.csv": sha256_file(log_path),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
        # Checked above that output_dir does not exist. rename(2) would replace an *empty* directory
        # created in between, but never a non-empty one, so existing outputs cannot be lost.
        os.rename(staging, output_dir)
    except BaseException:
        for child in staging.iterdir() if staging.exists() else []:
            child.unlink()
        if staging.exists():
            staging.rmdir()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--write", action="store_true",
                        help="Write outputs (default: dry-run, checks and summary only).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = build()
    print(json.dumps({"fixed336_reproduction": result["manifest"]["fixed336_reproduction"],
                      "summary": result["manifest"]["summary"],
                      "output_dir": str(args.output_dir), "write": args.write}, ensure_ascii=False))
    if args.write:
        write_outputs(result, args.output_dir)
        print(f"Wrote {args.output_dir}")
    else:
        print("Dry-run: nothing written. Use --write to create the output directory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

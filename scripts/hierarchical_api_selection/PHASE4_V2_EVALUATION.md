# Phase 4 v2 fixed evaluation

This workflow keeps the trained Phase 4 v2 artifacts unchanged. It first evaluates all
16 fixed hierarchy patterns on Validation100, selects one pattern by mean per-sample API
F1, and then evaluates only that selected pattern on Test236.

The evaluator defaults to a read-only dry-run. `--run` is required to perform inference.
The threshold is fixed at 0.5. Test mode does not accept a manual pattern override and
requires a selection record produced from the Phase 4 v2 model root.

## 1. Environment

```bash
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate
```

The production output below must be new. If it already exists, use a new versioned root;
do not delete or overwrite the prior result.

```bash
EVAL_ROOT=results/hierarchy/phase4_v2_fixed_eval_v1
```

## 2. Validation100 dry-run

This verifies the 805-model registry, all 16 hierarchy definitions, and all fixed
Validation100 datasets without loading models onto the GPU or writing the output.

```bash
python scripts/inference/run_phase4_v2_hierarchy_evaluation.py \
  --split validation \
  --output "$EVAL_ROOT/validation" \
  --device cuda:0
```

The expected summary contains `"mode": "dry-run"`, `"patterns": 16`,
`"samples": 100`, and `"models": 805`.

## 3. Validation100 inference

```bash
python scripts/inference/run_phase4_v2_hierarchy_evaluation.py \
  --split validation \
  --output "$EVAL_ROOT/validation" \
  --device cuda:0 \
  --batch-size 8 \
  --run
```

If this run is interrupted, rerun the identical command with `--resume`. Resume is
accepted only when the saved run identity, model root, split, patterns, samples,
threshold, batch size, device, and evaluator hash still match.

## 4. Select one hierarchy from Validation100

Run this only after the Validation run reports `state: complete`.

```bash
python scripts/analysis/select_hierarchy_from_validation.py \
  --results-dir "$EVAL_ROOT/validation"
```

This writes `$EVAL_ROOT/validation/selection.json`. It ranks all 16 fixed patterns by
the arithmetic mean of per-sample final API F1. The selected hierarchy and threshold
must not be changed after Test236 is inspected.

## 5. Test236 dry-run

```bash
python scripts/inference/run_phase4_v2_hierarchy_evaluation.py \
  --split test \
  --selection "$EVAL_ROOT/validation/selection.json" \
  --output "$EVAL_ROOT/test" \
  --device cuda:0
```

The expected summary contains `"mode": "dry-run"`, `"patterns": 1`,
`"samples": 236`, and `"models": 805`. The evaluator rejects a selection made by an
old experiment, a different model root, a changed task manifest, or fewer than all 16
Validation candidates.

## 6. One-time Test236 inference

Run this only after the Validation selection is final and recorded.

```bash
python scripts/inference/run_phase4_v2_hierarchy_evaluation.py \
  --split test \
  --selection "$EVAL_ROOT/validation/selection.json" \
  --output "$EVAL_ROOT/test" \
  --device cuda:0 \
  --batch-size 8 \
  --run
```

Use the resulting selected-hierarchy Test236 metrics for the final comparison with
baselines evaluated on the same fixed Test236 records. Do not use Test236 to reselect a
hierarchy, tune the 0.5 threshold, change preprocessing, or choose among model variants.

## Smoke output

The preparation smoke run is isolated at
`reports/hierarchical_api_selection/phase4_v2_evaluation_smoke_v1`. It contains one
Validation sample for one pattern and writes `smoke_task_manifest.json`, not the
`test_data_manifest.json` consumed by the hierarchy selector. It is diagnostic only and
must not be used for hierarchy selection or reported performance.

## All 16 structures on Test236 (comparison)

Explicitly authorized on 2026-11-18. This compares final API recommendations for
all structures and preserves the Validation-selected structure and threshold 0.5.
Use a new output, and do not reselect a structure from these Test results.

```bash
python scripts/inference/run_phase4_v2_hierarchy_evaluation.py \
  --split test --all-test-patterns \
  --selection results/hierarchy/phase4_v2_fixed_eval_v1/validation/selection.json \
  --output results/hierarchy/v2_test_all_patterns_v1 \
  --device cuda:0 --batch-size 8 --run
```

Omit `--run` for a dry-run (16 structures, 236 records, 805 registered models).
For an interrupted matching run add `--resume`. The run manifest records
`evaluation_purpose=all_patterns_test_comparison` and the Validation-selected pattern.

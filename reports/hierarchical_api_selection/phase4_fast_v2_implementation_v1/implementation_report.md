# Phase 4 fast v2 implementation and verification report

## Overall result

**PASS WITH WARNINGS.** The separate v2 experiment is implemented and can be dry-run with
805 unique classifiers. No full training was started. The existing v1 experiment and Phase
1--3 inputs were not changed.

Warnings:

- The NVIDIA GB10 (compute capability 12.1) is one minor capability above the maximum 12.0
  reported by the installed PyTorch build. Both representative GPU smoke tests succeeded,
  but this is not a guarantee for every full-data fit.
- The existing checkpoint policy is preserved. The dry-run estimate is
  922,041,577,136 bytes before the 10% margin and 20 GiB reserve. Available storage at the
  final dry-run was 2,972,391,235,584 bytes and the launcher's computed requirement was
  1,035,720,571,330 bytes.
- A separate-session independent code review was not available in this execution session;
  it is recorded as **not performed**, not as passed. Self-review, automated tests, data
  validation, dry-run, and GPU smoke were performed.

## Files and reasons

- `scripts/hierarchical_api_selection/build_fast_validation_v2.py`: creates a new,
  deterministic API Validation overlay from the official Phase 3 artifacts.
- `scripts/hierarchical_api_selection/validate_fast_validation_v2.py`: independently
  reproduces the selection and checks group/entity separation and fixed-evaluation exclusion.
- `scripts/hierarchical_api_selection/api_negative_sampling/training_fast_v2.py`: thin
  adapter over the existing training module. It changes only the learning-rate candidate and
  API internal Validation IDs.
- `scripts/hierarchical_api_selection/run_all_training_fast_v2.py`: separate v2 launcher and
  fingerprint/output identity. It reuses v1 atomic JSON, interruption, child-reaping,
  completion-validation, logging, and resume machinery.
- `scripts/hierarchical_api_selection/tests/test_fast_training_v2.py`: seven no-BERT tests
  for inventory, policy, data preservation, completion validation, and management reuse.
- `scripts/hierarchical_api_selection/RUN_ALL_TRAINING_FAST_V2.md`: user run/resume commands.
- `data/hierarchical_api_selection/api_validation_half_v1/`: new overlay, manifest, per-Fold
  selected IDs, summary, and complete per-classifier CSV.
- This report directory: dry-run plans and isolated smoke artifacts. The first
  `dry_run_plan.json` predates the final expansion of the read-only validator; use
  `dry_run_plan_final.json` as authoritative.

## Existing implementation reuse

The existing BERT class, pretrained initialization, tokenizer, optimizer, BCEWithLogitsLoss,
Train-derived `pos_weight`, seed, batching, max length, Early Stopping, best-weight restore,
epoch selection, ratio selection, final fresh initialization/refit, checkpoint format,
ordered label JSON, strict reload, and legacy inference compatibility code are reused. The
existing v1 launcher is loaded privately and its tested execution-management functions are
reused. Neither `training.py` nor `run_all_training.py` was modified by this work.

Preserved v1 hashes match the prior saved records:

- `run_all_training.py`: `437b43888cb3f28e2fe5a87fcd35ccab24a4c2c8d582d3644e2dba43c18134a9`
- `test_run_all_training.py`: `804dbaa81fea0abce60c2a22ce531a19a0244ccab48ecd2fb8a01b4a53cc262c`
- `test_run_all_training_interrupts.py`: `ee33b63c46677a454fb5b9040c7bf0f3dcb3033dc7a55b8fca0f6aacbbc8fc91`
- `test_phase3.py`: `cd908e539f82601676cd74d4d5c7624592a7df027c18394d045d84baa046f35d`

## Validation selection rule and counts

For each of 152 API classifiers and 268 Fold/holdout Validation sets:

1. Group the official Validation entities by saved `group_id`.
2. Retain every record from every group containing at least one positive target.
3. Sort negative-only groups by SHA-256 of
   `42|classifier_uid|fold_id|validation_negative_group|group_id`.
4. Take whole groups until reaching `ceil(negative-only records * 0.5)`; if negative groups
   exist, retain at least one.
5. Preserve the original entity ordering. Excluded negatives are not moved to Train.

Totals: positives 1,286 → 1,286; negatives 276,536 → 138,340; records 277,822 → 139,626.
Per-Fold negative retention ranged from 50.0000% to 50.1911% (mean 50.0290%). The maximum
whole-group overshoot was one record. The smallest original negative set was 457 records, so
the special very-small-negative rule was not exercised by current data.

Every classifier/Fold count is in
`data/hierarchical_api_selection/api_validation_half_v1/reports/validation_reduction.csv`.
For `category_bitcoin`, Fold 1 changed from 1 positive + 1,974 negatives to 1 + 987, and
Fold 2 from 1 + 1,970 to 1 + 985.

## Data verification

The independent validator passed 3,368 core checks:

- all 1,284 positive-bearing groups and all 1,286 positive records remained;
- no group was partially retained;
- selected IDs are a subset of the official Validation in original order;
- no Train/Validation entity or group overlap exists;
- ratio 1/3/5 use exactly the same Validation IDs;
- selection reproduces from seed 42 without Python `hash()`;
- the overlay contains no Train or final-refit IDs;
- all Phase 3 Train/final sets remain authoritative;
- all 653 category development sets remain direct Phase 2 inputs and have no overlay;
- 2,181 API/category development sets were checked against the fixed 336 records by entity
  ID and normalized-text hash, with zero overlaps.

The complete saved result is `validation_result.json`.

## Learning counts

Manifest-derived counts match the requested expectation:

| Stage | API | Category | Total |
|---|---:|---:|---:|
| Condition selection | 639 | 661 | 1,300 |
| Final refit | 152 | 653 | 805 |
| Total | 791 | 1,314 | 2,105 |

The structure remains API 50 k-fold, 47 holdout, 55 fixed-config; category 2 five-fold and
651 holdout. Fixed API classifiers retain ratio 1, learning rate 2e-5, 10 epochs, with no
diagnostic Validation selection.

The final dry-run fingerprint is recorded in `dry_run_plan_final.json`. It includes the
fixed LR, selection rule, fraction, seed, all overlay/source/code hashes, and separate v2
output path. v1 completions are not reused.

## Verification results

- Independent data validator: **PASS** (152 API, 268 sets, 653 categories unchanged).
- Existing Phase 3 tests: **PASS 19/19**.
- Existing launcher/interruption/resume tests: **PASS 25/25**. This includes atomic JSON,
  corrupt JSON stop, SIGINT after spawn, terminate/kill/wait, and resume.
- New v2 tests: **PASS 7/7**.
- Final dry-run: **PASS**, 805 unique classifiers, 2,105 fits, no model construction/training.
- API GPU smoke: **PASS**, `category_advertising`, three ratios, lr2e-5, one bounded Fold,
  2 epochs plus final refit; wall time about 26 seconds.
- Category GPU smoke: **PASS**, `layer2_12_13/layer_01_parent_root`, unchanged Validation,
  lr2e-5, one bounded Fold, 2 epochs plus final refit; wall time about 19 seconds.
- Both smoke outputs: finite loss, checkpoint save, strict state-dict reload, identical
  roundtrip logits, identical legacy inference logits, and correct output dimensions.

Smoke uses at most four records per Train/Validation set and is not a performance result.
The `UNEXPECTED` pretrained-head notices are the normal existing `BertModel` load behavior
when reading a pretraining checkpoint; no missing BERT encoder keys were reported.

## Separation and remaining risks

- v1 output remains `results/hierarchical_api_selection/phase4_all_training_v1/`.
- v2 full output will be `results/hierarchical_api_selection/phase4_all_training_v2/` and
  did not exist at completion of this work.
- Smoke artifacts are isolated below this report directory and are marked `smoke_only=true`;
  the production completion validator cannot accept them.
- Phase 1--3 JSON and fixed evaluation data were not regenerated or modified.
- The short smoke does not prove that all full-data classifiers fit in memory, finish without
  data-specific errors, or achieve acceptable recommendation performance.
- No full-data wall-time speedup was measured, so no speedup percentage is claimed.
- Full production training retains every selection checkpoint and may consume roughly the
  estimated 922 GB. This is inherited behavior, not changed silently in v2.

## User command

```bash
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate
python scripts/hierarchical_api_selection/run_all_training_fast_v2.py --run --device cuda:0
```

Re-running the identical command resumes after validating completed artifacts. The launcher
refuses the v1 output. Full training was deliberately not started during this implementation.

## Experimental Setup wording

All category and API classifiers use `bert-base-uncased`, learning rate 2e-5, batch size 8,
maximum sequence length 512, seed 42, BCEWithLogitsLoss with Train-derived `pos_weight`, and
Early Stopping with patience 3 up to 50 epochs. API negative ratios 1:1, 1:3, and 1:5 are
compared under the existing CV/holdout policy. For API internal development evaluation, all
positive-bearing normalized-text groups are retained and a deterministic seed-42 SHA-256
ordering selects whole negative-only groups until approximately 50% of negative records are
retained; the same Validation subset is used across all three ratios. Category Validation is
unchanged. Excluded API Validation negatives are not moved to Train. Fixed Validation100 is
reserved for hierarchy selection and Test236 for final evaluation; neither is used for
classifier fitting, Early Stopping, or condition selection.

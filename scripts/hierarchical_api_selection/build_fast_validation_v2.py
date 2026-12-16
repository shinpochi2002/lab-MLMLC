"""Build the Phase 4 v2 API-validation overlay without changing Phase 1--3 data."""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2'
DEFAULT_OUTPUT = ROOT / 'data/hierarchical_api_selection/api_validation_half_v1'
EXPERIMENT_ID = 'phase4_lr2e5_api_validation_negative_half_v1'
SEED = 42
NEGATIVE_FRACTION = 0.5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def group_order(uid, fold_id, group_id):
    text = f'{SEED}|{uid}|{fold_id}|validation_negative_group|{group_id}'
    return hashlib.sha256(text.encode()).hexdigest(), group_id


def select_fold(uid, fold, lookup):
    original = fold['validation_entity_ids']
    require(len(original) == len(set(original)), f'Duplicate Validation entity: {uid}/{fold["fold_id"]}')
    grouped = collections.defaultdict(list)
    for entity_id in original:
        require(entity_id in lookup, f'Unknown Validation entity: {uid}/{entity_id}')
        grouped[lookup[entity_id]['group_id']].append(entity_id)
    positive_groups = {group_id for group_id, ids in grouped.items()
                       if any(lookup[entity_id]['target_labels'] for entity_id in ids)}
    negative_groups = set(grouped) - positive_groups
    require(all(not lookup[entity_id]['target_labels']
                for group_id in negative_groups for entity_id in grouped[group_id]),
            f'Negative-only group contains a positive: {uid}/{fold["fold_id"]}')
    negative_only_records = sum(len(grouped[group_id]) for group_id in negative_groups)
    target = math.ceil(negative_only_records * NEGATIVE_FRACTION)
    selected_negative_groups = []
    selected_negative_records = 0
    for group_id in sorted(negative_groups, key=lambda value: group_order(uid, fold['fold_id'], value)):
        if selected_negative_records >= target:
            break
        selected_negative_groups.append(group_id)
        selected_negative_records += len(grouped[group_id])
    if negative_groups:
        require(selected_negative_groups, f'No negative group retained: {uid}/{fold["fold_id"]}')
    retained_groups = positive_groups | set(selected_negative_groups)
    selected = [entity_id for entity_id in original if lookup[entity_id]['group_id'] in retained_groups]
    before_positive = sum(bool(lookup[entity_id]['target_labels']) for entity_id in original)
    after_positive = sum(bool(lookup[entity_id]['target_labels']) for entity_id in selected)
    before_negative = len(original) - before_positive
    after_negative = len(selected) - after_positive
    require(after_positive == before_positive, f'Validation positive lost: {uid}/{fold["fold_id"]}')
    require(selected and len(selected) == len(set(selected)), f'Empty/duplicate selected Validation: {uid}/{fold["fold_id"]}')
    return {
        'fold_id': fold['fold_id'],
        'selected_validation_entity_ids': selected,
        'retained_positive_group_ids': sorted(positive_groups),
        'selected_negative_group_ids': selected_negative_groups,
        'counts': {
            'before_records': len(original),
            'before_positive_records': before_positive,
            'before_negative_records': before_negative,
            'before_groups': len(grouped),
            'positive_groups_retained': len(positive_groups),
            'negative_only_groups_before': len(negative_groups),
            'negative_only_records_before': negative_only_records,
            'negative_only_record_target': target,
            'negative_only_groups_selected': len(selected_negative_groups),
            'negative_only_records_selected': selected_negative_records,
            'after_records': len(selected),
            'after_positive_records': after_positive,
            'after_negative_records': after_negative,
            'after_groups': len(retained_groups),
        },
    }


def create(output=DEFAULT_OUTPUT):
    output = Path(output).resolve()
    require(not output.exists(), f'Refuse existing output: {output}')
    manifest = read(P3 / 'manifests/classifier_manifest.json')
    entries = sorted(manifest['classifiers'], key=lambda row: row['classifier_uid'])
    require(len(entries) == 152, 'Expected 152 API classifiers')
    source_hashes = {}
    index = []
    totals = collections.Counter()
    report_rows = []
    output.mkdir(parents=True, exist_ok=False)
    for entry in entries:
        uid = entry['classifier_uid']
        split_path = P3 / entry['path']
        source_hashes[str(split_path.relative_to(ROOT))] = sha(split_path)
        obj = read(split_path)
        lookup = {row['entity_id']: row for row in obj['members']}
        require(len(lookup) == len(obj['members']), f'Duplicate classifier member: {uid}')
        ratio_objects = {}
        for ratio, ratio_entry in entry['ratios'].items():
            ratio_path = P3 / ratio_entry['path']
            source_hashes[str(ratio_path.relative_to(ROOT))] = sha(ratio_path)
            ratio_objects[int(ratio)] = read(ratio_path)
        require(set(ratio_objects) == {1, 3, 5}, f'Ratio set differs: {uid}')
        reference = ratio_objects[1]['folds']
        require([row['fold_id'] for row in reference] == [row['fold_id'] for row in obj['partition']['folds']],
                f'Fold definitions differ: {uid}')
        for ratio, ratio_obj in ratio_objects.items():
            require([row['validation_entity_ids'] for row in ratio_obj['folds']] ==
                    [row['validation_entity_ids'] for row in reference],
                    f'Original Validation differs across ratios: {uid}/{ratio}')
        folds = [select_fold(uid, fold, lookup) for fold in reference]
        record = {
            'schema': 1,
            'experiment_id': EXPERIMENT_ID,
            'classifier_uid': uid,
            'source_split': str(split_path.relative_to(ROOT)),
            'source_split_sha256': source_hashes[str(split_path.relative_to(ROOT))],
            'seed': SEED,
            'negative_fraction': NEGATIVE_FRACTION,
            'selection_rule': 'retain every positive-bearing Validation group; order negative-only groups by SHA-256 of seed|classifier|fold|purpose|group and take whole groups until ceil(50% of negative-only records), retaining at least one group when available',
            'folds': folds,
        }
        relative = Path('validation_subsets') / 'api_classification' / f'{uid.split("/")[-1]}.json'
        write_new(output / relative, record)
        index.append({'classifier_uid': uid, 'path': str(relative), 'sha256': sha(output / relative)})
        for fold in folds:
            counts = fold['counts']
            totals.update(counts)
            report_rows.append({'classifier_uid': uid, 'method': obj['partition']['method'],
                                'selection_enabled': obj['partition'].get('selection_enabled', True),
                                'fold_id': fold['fold_id'], **counts})
    source_hashes[str((P3 / 'manifests/classifier_manifest.json').relative_to(ROOT))] = sha(P3 / 'manifests/classifier_manifest.json')
    policy = {
        'experiment_id': EXPERIMENT_ID,
        'learning_rates': [2e-5],
        'api_validation_negative_fraction': NEGATIVE_FRACTION,
        'seed': SEED,
        'positive_group_policy': 'retain all records in every positive-bearing Validation group',
        'negative_group_policy': 'deterministic whole-group prefix targeting ceil(50% of records in negative-only groups); retain at least one negative group when available',
        'excluded_negative_policy': 'do not move excluded Validation negatives to Train',
        'train_negative_sampling': 'unchanged Phase 3 ratio 1/3/5 artifacts',
        'category_validation': 'unchanged Phase 2 artifacts',
        'fixed_evaluation': 'Validation100/Test236 excluded and never used for fitting or condition selection',
    }
    write_new(output / 'manifests/validation_subset_manifest.json', {
        'schema': 1,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'experiment_id': EXPERIMENT_ID,
        'policy': policy,
        'source_hashes': dict(sorted(source_hashes.items())),
        'generator': str(Path(__file__).resolve().relative_to(ROOT)),
        'generator_sha256': sha(__file__),
        'classifiers': index,
    })
    write_new(output / 'reports/summary.json', {
        'experiment_id': EXPERIMENT_ID,
        'api_classifiers': len(index),
        'folds': len(report_rows),
        'totals': dict(sorted(totals.items())),
    })
    csv_path = output / 'reports/validation_reduction.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with csv_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    print(json.dumps({'output': str(output), 'api_classifiers': len(index),
                      'folds': len(report_rows), 'totals': dict(totals)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    create(args.output)


if __name__ == '__main__':
    main()

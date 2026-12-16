"""Read-only independent validation of the Phase 4 v2 API-validation overlay."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / 'data/hierarchical_api_selection/group_5fold_v1'
P2 = ROOT / 'data/hierarchical_api_selection/classifier_cv_v1'
P3 = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2'
DEFAULT_INPUT = ROOT / 'data/hierarchical_api_selection/api_validation_half_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(root=DEFAULT_INPUT):
    root = Path(root).resolve()
    manifest = read(root / 'manifests/validation_subset_manifest.json')
    policy = manifest['policy']
    require(policy['learning_rates'] == [2e-5] and policy['seed'] == 42
            and policy['api_validation_negative_fraction'] == .5, 'Policy differs')
    for relative, expected in manifest['source_hashes'].items():
        require(sha(ROOT / relative) == expected, f'Source changed: {relative}')
    exclusion = read(P1 / 'manifests/exclusion_manifest.json')
    fixed_ids = set(exclusion['fixed_evaluation_entity_ids'])
    fixed_texts = set(exclusion['fixed_evaluation_text_sha256'])
    unified = read(P1 / 'source_records/unified_services.json')
    source_lookup = {row['entity_id']: row for row in unified}
    fixed_sets_checked = 0

    def require_fixed_free(entity_ids, context):
        ids = set(entity_ids)
        require(not ids & fixed_ids, f'Fixed evaluation entity: {context}')
        require(not {source_lookup[entity_id]['normalized_text_sha256'] for entity_id in ids} & fixed_texts,
                f'Fixed evaluation text: {context}')
    classifier_manifest = read(P3 / 'manifests/classifier_manifest.json')['classifiers']
    entries = {row['classifier_uid']: row for row in classifier_manifest}
    require(len(entries) == len(manifest['classifiers']) == 152, 'Classifier coverage differs')
    checks = 0
    totals = collections.Counter()
    for index in manifest['classifiers']:
        uid = index['classifier_uid']
        artifact = root / index['path']
        require(sha(artifact) == index['sha256'], f'Overlay hash differs: {uid}')
        overlay = read(artifact)
        entry = entries[uid]
        split = read(P3 / entry['path'])
        lookup = {row['entity_id']: row for row in split['members']}
        ratios = {int(ratio): read(P3 / value['path']) for ratio, value in entry['ratios'].items()}
        originals = ratios[1]['folds']
        require(all([row['validation_entity_ids'] for row in value['folds']] ==
                    [row['validation_entity_ids'] for row in originals] for value in ratios.values()),
                f'Original ratio Validation mismatch: {uid}')
        require([row['fold_id'] for row in overlay['folds']] == [row['fold_id'] for row in originals],
                f'Overlay Fold mismatch: {uid}')
        for fold_index, (original, reduced) in enumerate(zip(originals, overlay['folds'])):
            original_ids = original['validation_entity_ids']
            selected = reduced['selected_validation_entity_ids']
            require(selected == [entity_id for entity_id in original_ids if entity_id in set(selected)],
                    f'Original ordering/subset differs: {uid}/{original["fold_id"]}')
            groups = collections.defaultdict(list)
            for entity_id in original_ids:
                groups[lookup[entity_id]['group_id']].append(entity_id)
            positive_groups = {group_id for group_id, ids in groups.items()
                               if any(lookup[entity_id]['target_labels'] for entity_id in ids)}
            negative_groups = set(groups) - positive_groups
            ordered = sorted(negative_groups, key=lambda group_id: (
                hashlib.sha256(f'42|{uid}|{original["fold_id"]}|validation_negative_group|{group_id}'.encode()).hexdigest(),
                group_id))
            target = math.ceil(sum(len(groups[group_id]) for group_id in negative_groups) * .5)
            expected_negative = []
            count = 0
            for group_id in ordered:
                if count >= target:
                    break
                expected_negative.append(group_id)
                count += len(groups[group_id])
            expected_groups = positive_groups | set(expected_negative)
            expected_ids = [entity_id for entity_id in original_ids if lookup[entity_id]['group_id'] in expected_groups]
            require(selected == expected_ids, f'Nonreproducible reduction: {uid}/{original["fold_id"]}')
            require(set(reduced['retained_positive_group_ids']) == positive_groups,
                    f'Positive group lost: {uid}/{original["fold_id"]}')
            require(reduced['selected_negative_group_ids'] == expected_negative,
                    f'Negative group selection differs: {uid}/{original["fold_id"]}')
            selected_groups = {lookup[entity_id]['group_id'] for entity_id in selected}
            for group_id in selected_groups:
                require(set(groups[group_id]) <= set(selected), f'Partial group: {uid}/{original["fold_id"]}')
            train_sets = [set(value['folds'][fold_index]['train_entity_ids']) for value in ratios.values()]
            require(all(not set(selected) & train for train in train_sets), f'Entity leakage: {uid}/{original["fold_id"]}')
            train_groups = [{lookup[entity_id]['group_id'] for entity_id in train} for train in train_sets]
            require(all(not selected_groups & group_set for group_set in train_groups), f'Group leakage: {uid}/{original["fold_id"]}')
            require(not set(selected) & fixed_ids, f'Fixed evaluation entity: {uid}/{original["fold_id"]}')
            require(not {source_lookup[entity_id]['normalized_text_sha256'] for entity_id in selected} & fixed_texts,
                    f'Fixed evaluation text: {uid}/{original["fold_id"]}')
            require_fixed_free(selected, f'{uid}/{original["fold_id"]}/reduced_validation')
            fixed_sets_checked += 1
            before_positive = sum(bool(lookup[entity_id]['target_labels']) for entity_id in original_ids)
            after_positive = sum(bool(lookup[entity_id]['target_labels']) for entity_id in selected)
            require(before_positive == after_positive, f'Positive count differs: {uid}/{original["fold_id"]}')
            totals['before_positive'] += before_positive
            totals['after_positive'] += after_positive
            totals['before_negative'] += len(original_ids) - before_positive
            totals['after_negative'] += len(selected) - after_positive
            totals['folds'] += 1
            checks += 12
        # The overlay has no Train/final fields: all three original ratio artifacts remain authoritative.
        require(all('train_entity_ids' not in fold for fold in overlay['folds']), f'Overlay contains Train IDs: {uid}')
        for ratio, ratio_obj in ratios.items():
            for fold in ratio_obj['folds']:
                require_fixed_free(fold['train_entity_ids'], f'{uid}/ratio_{ratio}/{fold["fold_id"]}/train')
                fixed_sets_checked += 1
            require_fixed_free(ratio_obj['final_training']['train_entity_ids'],
                               f'{uid}/ratio_{ratio}/final_training')
            fixed_sets_checked += 1
        checks += 1
    # Categories remain direct Phase 2 inputs and have no overlay artifacts.
    categories = [row for row in read(P2 / 'manifests/classifier_manifest.json')['classifiers']
                  if row['task'] == 'category_classification']
    require(len(categories) == 653, 'Category classifier count differs')
    require(not any(Path(row['path']).parts[:2] == ('validation_subsets', 'category_classification')
                    for row in manifest['classifiers']),
            'Category overlay unexpectedly present')
    for entry in categories:
        obj = read(P2 / entry['artifact_path'])
        require_fixed_free([row['entity_id'] for row in obj['members']],
                           f'{entry["classifier_uid"]}/all_development_members')
        fixed_sets_checked += 1
    result = {'passed': True, 'checks': checks, 'api_classifiers': len(entries),
              'category_classifiers_unchanged': len(categories), **dict(totals),
              'fixed_evaluation_entity_overlaps': 0, 'fixed_evaluation_text_overlaps': 0,
              'fixed_evaluation_sets_checked': fixed_sets_checked,
              'train_or_final_ids_present_in_overlay': False,
              'same_validation_for_ratios': True, 'seed42_reproduced': True}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    validate(args.input)


if __name__ == '__main__':
    main()

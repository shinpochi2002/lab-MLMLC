"""Thin Phase 4 v2 adapter: fixed LR and reduced API Validation, legacy loop unchanged."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P3 = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2'
VALIDATION_ROOT = ROOT / 'data/hierarchical_api_selection/api_validation_half_v1'
EXPERIMENT_ID = 'phase4_lr2e5_api_validation_negative_half_v1'

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('phase4_v2_private_base_training', HERE / 'training.py')
_base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_base)

_original_verify_inputs = _base.verify_inputs
_original_load_classifier = _base.load_classifier
_original_write = _base.write

POLICY = copy.deepcopy(_base.POLICY)
POLICY['learning_rates'] = [2e-5]
POLICY['phase4_experiment_id'] = EXPERIMENT_ID
POLICY['api_validation_reduction'] = {
    'artifact_root': str(VALIDATION_ROOT.relative_to(ROOT)),
    'negative_fraction': 0.5,
    'seed': 42,
    'positive_groups': 'retain all records',
    'negative_only_groups': 'deterministic whole-group prefix targeting ceil(50% of records); at least one group when available',
    'excluded_validation_negatives': 'not moved to Train',
    'same_subset_for_ratios': [1, 3, 5],
}
_base.POLICY = POLICY


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return _base.sha(Path(path))


def validation_manifest():
    return _read(VALIDATION_ROOT / 'manifests/validation_subset_manifest.json')


def validation_record(uid):
    manifest = validation_manifest()
    entry = next(row for row in manifest['classifiers'] if row['classifier_uid'] == uid)
    path = VALIDATION_ROOT / entry['path']
    _base.require(_sha(path) == entry['sha256'], f'Validation overlay hash changed: {uid}')
    return path, _read(path)


def verify_fast_inputs():
    manifest = validation_manifest()
    policy = manifest['policy']
    _base.require(manifest['experiment_id'] == EXPERIMENT_ID, 'Validation experiment ID differs')
    _base.require(policy['learning_rates'] == [2e-5] and policy['seed'] == 42
                  and policy['api_validation_negative_fraction'] == .5, 'Validation policy differs')
    _base.require(len(manifest['classifiers']) == 152, 'Validation classifier coverage differs')
    for relative, expected in manifest['source_hashes'].items():
        _base.require(_sha(ROOT / relative) == expected, 'Validation source changed: ' + relative)
    for entry in manifest['classifiers']:
        _base.require(_sha(VALIDATION_ROOT / entry['path']) == entry['sha256'],
                      'Validation artifact changed: ' + entry['classifier_uid'])
    return manifest


def verify_inputs(dataset=P3):
    _original_verify_inputs(dataset)
    verify_fast_inputs()


def load_classifier(uid, dataset=P3):
    obj, ratios, lookup, targets = _original_load_classifier(uid, dataset)
    if not uid.startswith('api_classification/'):
        return obj, ratios, lookup, targets
    _, overlay = validation_record(uid)
    selected = {fold['fold_id']: fold['selected_validation_entity_ids'] for fold in overlay['folds']}
    _base.require(set(selected) == {fold['fold_id'] for fold in obj['partition']['folds']},
                  f'Validation overlay Fold mismatch: {uid}')
    reduced = copy.deepcopy(ratios)
    for ratio, ratio_obj in reduced.items():
        for fold in ratio_obj['folds']:
            _base.require(set(selected[fold['fold_id']]) <= set(fold['validation_entity_ids']),
                          f'Validation overlay not a subset: {uid}/{ratio}/{fold["fold_id"]}')
            fold['validation_entity_ids'] = list(selected[fold['fold_id']])
    reference = [fold['validation_entity_ids'] for fold in reduced[1]['folds']]
    _base.require(all([fold['validation_entity_ids'] for fold in ratio_obj['folds']] == reference
                      for ratio_obj in reduced.values()), f'Validation differs across ratios: {uid}')
    return obj, reduced, lookup, targets


_base.verify_inputs = verify_inputs
_base.load_classifier = load_classifier

# Public functions are the existing implementation bound to the private v2 policy/module.
choose_config = _base.choose_config
train_one = _base.train_one
imports = _base.imports
legacy_inference_class = _base.legacy_inference_class


def run(uid, out, dataset=P3, model_name='bert-base-uncased', device='cpu', smoke=False,
        ratios_requested=None):
    verify_fast_inputs()
    overlay_path = None
    overlay_hash = None
    if uid.startswith('api_classification/'):
        overlay_path, _ = validation_record(uid)
        overlay_hash = _sha(overlay_path)

    def write_with_experiment(path, value):
        value = copy.deepcopy(value)
        if Path(path).name in {'run_manifest.json', 'training_results.json'}:
            value['phase4_experiment_id'] = EXPERIMENT_ID
            value['learning_rate_candidates'] = [2e-5]
            value['api_validation_reduction_applied'] = uid.startswith('api_classification/')
            value['validation_overlay_path'] = (str(overlay_path.relative_to(ROOT))
                                                if overlay_path is not None else None)
            value['validation_overlay_sha256'] = overlay_hash
        return _original_write(path, value)

    _base.write = write_with_experiment
    try:
        return _base.run(uid, out, dataset=dataset, model_name=model_name, device=device,
                         smoke=smoke, ratios_requested=ratios_requested)
    finally:
        _base.write = _original_write


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classifier', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=P3)
    parser.add_argument('--model', default='bert-base-uncased')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--ratio', type=int, choices=[1, 3, 5])
    args = parser.parse_args()
    run(args.classifier, args.output, args.dataset, args.model, args.device, args.smoke,
        [args.ratio] if args.ratio else None)


if __name__ == '__main__':
    main()

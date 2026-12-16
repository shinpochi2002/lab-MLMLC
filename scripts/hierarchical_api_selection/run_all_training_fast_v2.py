"""Phase 4 v2 sequential launcher. Default dry-run; --run starts the separate v2 experiment."""
from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / 'data/hierarchical_api_selection/group_5fold_v1'
P2 = ROOT / 'data/hierarchical_api_selection/classifier_cv_v1'
P3 = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2'
VALIDATION_ROOT = ROOT / 'data/hierarchical_api_selection/api_validation_half_v1'
DEFAULT_OUTPUT = ROOT / 'results/hierarchical_api_selection/phase4_all_training_v2'
EXPERIMENT_ID = 'phase4_lr2e5_api_validation_negative_half_v1'
SCHEMA = 2

V1_SCRIPT = Path(__file__).with_name('run_all_training.py')
spec = importlib.util.spec_from_file_location('phase4_v2_private_base_launcher', V1_SCRIPT)
_base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_base)
_v1_enumerate_jobs = _base.enumerate_jobs
_base.__file__ = str(Path(__file__).resolve())  # Child commands and self-hash must identify v2.
_base.DEFAULT_OUTPUT = DEFAULT_OUTPUT
_base.SCHEMA = SCHEMA


def engine():
    directory = str(ROOT / 'scripts/hierarchical_api_selection/api_negative_sampling')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module('training_fast_v2')


def enumerate_jobs():
    jobs = copy.deepcopy(_v1_enumerate_jobs())
    for job in jobs:
        if not job['selection_enabled']:
            job['selection_runs'] = 0
        elif job['task'] == 'api_classification':
            job['selection_runs'] = len(job['fold_ids']) * 3  # 3 ratios × fixed LR.
        else:
            job['selection_runs'] = len(job['fold_ids'])      # fixed LR only.
    _base.require(sum(job['selection_runs'] for job in jobs if job['task'] == 'api_classification') == 639,
                  'API v2 selection count differs')
    _base.require(sum(job['selection_runs'] for job in jobs if job['task'] == 'category_classification') == 661,
                  'Category v2 selection count differs')
    return jobs


def build_plan(output, device):
    for key, value in _base.runtime_env().items():
        if key in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONDONTWRITEBYTECODE']:
            os.environ[key] = value
    eng = engine()
    eng.verify_inputs(P3)
    jobs = enumerate_jobs()
    state = _base.probe(device)
    hashes = {}
    source = _base.read(P3 / 'manifests/source_manifest.json')
    for relative, expected in {**source['input_sha256'], **source['implementation_sha256']}.items():
        actual = _base.sha(ROOT / relative)
        _base.require(actual == expected, 'Protected input/code changed: ' + relative)
        hashes[relative] = actual
    for relative in ['manifests/source_manifest.json', 'manifests/classifier_manifest.json',
                     'checks/data_validation_results.json']:
        path = P3 / relative
        if path.exists():
            hashes[str(path.relative_to(ROOT))] = _base.sha(path)
    for job in jobs:
        for relative in [job['input_path'], *job['ratio_files'].values()]:
            hashes[relative] = _base.sha(ROOT / relative)
    for path in sorted(VALIDATION_ROOT.rglob('*')):
        if path.is_file():
            hashes[str(path.relative_to(ROOT))] = _base.sha(path)
    for path in [V1_SCRIPT, Path(__file__),
                 ROOT / 'scripts/hierarchical_api_selection/api_negative_sampling/training.py',
                 ROOT / 'scripts/hierarchical_api_selection/api_negative_sampling/training_fast_v2.py',
                 ROOT / 'scripts/hierarchical_api_selection/build_fast_validation_v2.py',
                 ROOT / 'scripts/hierarchical_api_selection/validate_fast_validation_v2.py']:
        hashes[str(path.relative_to(ROOT))] = _base.sha(path)
    experiment = {
        'id': EXPERIMENT_ID,
        'learning_rates': [2e-5],
        'api_validation_negative_fraction': .5,
        'api_validation_seed': 42,
        'api_validation_group_rule': 'retain positive-bearing groups; deterministic whole negative-only groups to ceil(50% records)',
        'category_validation_reduced': False,
        'phase1_phase2_phase3_mutated': False,
        'v1_completion_reuse': False,
    }
    identity = {
        'schema': SCHEMA,
        'experiment': experiment,
        'policy': eng.POLICY,
        'device': device,
        'output': str(output),
        'jobs': jobs,
        'input_code_hashes': hashes,
        'numeric_environment': {key: os.environ.get(key) for key in [
            'CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']},
        'runtime': {key: state[key] for key in [
            'python', 'executable', 'versions', 'cuda_runtime', 'cache_path', 'cache_hashes']},
    }
    estimated = sum(job['estimated_model_bytes'] * (job['selection_runs'] + 1) for job in jobs)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    api_selection = sum(job['selection_runs'] for job in jobs if job['task'] == 'api_classification')
    category_selection = sum(job['selection_runs'] for job in jobs if job['task'] == 'category_classification')
    learning_runs = {'api_selection': api_selection, 'category_selection': category_selection,
                     'api_final_refit': 152, 'category_final_refit': 653,
                     'final_refit': 805, 'api_total': api_selection + 152,
                     'category_total': category_selection + 653,
                     'total': api_selection + category_selection + 805}
    _base.require(learning_runs == {'api_selection': 639, 'category_selection': 661,
                  'api_final_refit': 152, 'category_final_refit': 653, 'final_refit': 805,
                  'api_total': 791, 'category_total': 1314, 'total': 2105},
                  'v2 learning run count differs')
    return {
        'schema': SCHEMA,
        'fingerprint': _base.digest(identity),
        'identity': identity,
        'jobs': jobs,
        'environment': state,
        'output': str(output),
        'estimated_all_checkpoint_bytes': estimated,
        'git_head': head.stdout.strip(),
        'launcher_command': [sys.executable, *sys.argv],
        'learning_runs': learning_runs,
        'disk_reserve_bytes': _base.RESERVE_BYTES,
        'gpu_warning': 'GB10/PyTorch capability warning remains; see GPU recheck report.',
    }


def source_sets(job):
    _, ratios, _, _ = engine().load_classifier(job['uid'], P3)
    return ratios


def validate_result(attempt, job, chooser=None):
    """v2 completion validation: fixed LR and reduced API Validation are mandatory."""
    attempt = Path(attempt)
    names = ['model_weights.pth', 'run_manifest.json', 'training_results.json',
             'api_labels.json' if job['task'] == 'api_classification' else 'category_labels.json']
    _base.require(all((attempt / name).is_file() and not (attempt / name).is_symlink() for name in names),
                  'Final artifact missing/linked.')
    manifest = _base.read(attempt / 'run_manifest.json')
    results = _base.read(attempt / 'training_results.json')
    _base.require(manifest['classifier_uid'] == results['classifier_uid'] == job['uid'], 'Completion UID differs.')
    _base.require(_base.read(attempt / names[-1]) == manifest['output_labels'] == job['output_labels'],
                  'Final label order differs.')
    _base.require(manifest['production_training'] is True and manifest['smoke_only'] is False
                  and manifest['selection_complete'] is True and manifest['maximum_length'] == 512
                  and manifest['batch_size'] == 8 and manifest['maximum_epochs'] == 50
                  and manifest['fixed_evaluation_used'] is False, 'Nonproduction/mismatched run manifest.')
    _base.require(manifest['phase4_experiment_id'] == EXPERIMENT_ID
                  and manifest['learning_rate_candidates'] == [2e-5], 'v2 experiment metadata differs.')
    _base.require(manifest['api_validation_reduction_applied'] == (job['task'] == 'api_classification'),
                  'Validation reduction task differs.')
    if job['task'] == 'api_classification':
        overlay = ROOT / manifest['validation_overlay_path']
        _base.require(overlay.is_file() and _base.sha(overlay) == manifest['validation_overlay_sha256'],
                      'Validation overlay missing/changed.')
    else:
        _base.require(manifest['validation_overlay_path'] is None
                      and manifest['validation_overlay_sha256'] is None, 'Category overlay must be absent.')
    if chooser is not None:
        _base.require(manifest['policy'] == chooser.__globals__['POLICY'], 'Saved training policy differs.')
    _base.require(results['phase4_experiment_id'] == EXPERIMENT_ID
                  and results['learning_rate_candidates'] == [2e-5]
                  and results['smoke_only'] is False and results['complete_production_selection'] is True
                  and results['fixed_evaluation_used'] is False
                  and results['roundtrip_predictions_equal'] is True
                  and results['legacy_inference_strict_load_and_logits_equal'] is True
                  and results['single_output_sigmoid_shape'] == [1, len(job['output_labels'])],
                  'Final verification incomplete.')
    _base.require(results['selection_performed'] == job['selection_enabled'],
                  'Wrong selection/fixed-config branch.')
    selected = results['selected']
    _base.require(selected['learning_rate'] == 2e-5 and 1 <= selected['epochs'] <= 50
                  and selected['ratio'] in job['ratios'], 'Invalid selected conditions.')
    sources = source_sets(job)
    if job['selection_enabled']:
        _base.require(results['folds_tested'] == job['fold_ids'], 'Incomplete folds.')
        expected = {(ratio, 2e-5, fold_id) for ratio in job['ratios'] for fold_id in job['fold_ids']}
        keys = [(row['ratio'], row['learning_rate'], row['fold_id']) for row in results['results']]
        _base.require(len(keys) == len(expected) and set(keys) == expected,
                      'Incomplete/duplicate ratio × fixed-LR × Fold results.')
        _base.require(chooser is not None and chooser(results['results'], job['fold_ids'], job['task']) == selected,
                      'Saved selection differs from v2 choose_config.')
        runkeys = [(row['ratio'], row['learning_rate'], row['fold_id']) for row in results['runs']]
        _base.require(len(runkeys) == len(expected) and set(runkeys) == expected,
                      'Incomplete fitted run details.')
        for row in results['runs']:
            fold = next(value for value in sources[row['ratio']]['folds'] if value['fold_id'] == row['fold_id'])
            _base.require(row['train_entity_ids'] == fold['train_entity_ids']
                          and row['validation_entity_ids'] == fold['validation_entity_ids'],
                          'Fit used different/smoke Train/Validation IDs.')
    else:
        _base.require(selected['ratio'] == 1 and selected['learning_rate'] == 2e-5
                      and selected['epochs'] == 10 and results['results'] == []
                      and results['runs'] == [] and results['folds_tested'] == [], 'Fixed config differs.')
    final = results['final_training']
    final_ids = sources[selected['ratio']]['final_training']['train_entity_ids']
    _base.require(final['train_entity_ids'] == final_ids and len(set(final_ids)) == len(final_ids)
                  and final['actual_epochs'] == selected['epochs'] and final['fresh_initialization'] is True
                  and final['uses_previous_fold_weights'] is False, 'Final refit incomplete/different data.')
    hashes = {name: _base.sha(attempt / name) for name in names}
    _base.require(hashes['model_weights.pth'] == results['model_sha256'], 'Model content hash differs.')
    return {'files': hashes, 'selected': selected,
            'model_bytes': (attempt / 'model_weights.pth').stat().st_size}


# Reuse the tested v1 management implementation with v2-specific policy hooks.
_base.engine = engine
_base.enumerate_jobs = enumerate_jobs
_base.build_plan = build_plan
_base.source_sets = source_sets
_base.validate_result = validate_result

for _name in ['read', 'sha', 'exclusive', 'atomic', 'runtime_env', 'digest', 'require', 'probe',
              'managed_directory', 'completion', 'required_space', 'check_space', 'run_lock', 'initialize',
              'next_attempt', 'emit', 'write_progress', 'defer_sigint', 'stop_child', 'launch_child',
              'worker', 'run_plan']:
    globals()[_name] = getattr(_base, _name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Explicitly start/resume all 805 v2 classifiers.')
    mode.add_argument('--dry-run', action='store_true', help='Default; validate/print v2 plan without BERT training.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--plan-output', type=Path, help='Exclusively create a dry-run JSON plan.')
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--_worker', help=argparse.SUPPRESS)
    parser.add_argument('--_attempt', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(args.max_attempts >= 1, '--max-attempts must be positive.')
    if args._worker:
        require(args.run and args._attempt is not None,
                'Internal worker requires explicit --run and an existing managed attempt.')
        worker(args)
        return
    output = args.output.resolve()
    require(output.is_relative_to(ROOT / 'results/hierarchical_api_selection')
            and output != ROOT / 'results/hierarchical_api_selection',
            'Use a dedicated output below results/hierarchical_api_selection/.')
    require(output != ROOT / 'results/hierarchical_api_selection/phase4_all_training_v1',
            'v1 output is protected; use the v2 output.')
    plan = build_plan(output, args.device)
    if output.exists():
        require((output / 'run_manifest.json').is_file(),
                'Existing non-launcher output preserved; select a new --output.')
        require(read(output / 'run_manifest.json')['fingerprint'] == plan['fingerprint'],
                'Resume fingerprint differs; use a new --output.')
    verified = {}
    if output.exists() and not args.run:
        for job in plan['jobs']:
            record = completion(output, job, plan['fingerprint'], engine().choose_config)
            if record:
                verified[job['uid']] = record
    remaining = [job for job in plan['jobs'] if job['uid'] not in verified]
    space = None if output.exists() and args.run else check_space(output, remaining)
    if args.plan_output:
        exclusive(args.plan_output, {**plan, 'initial_disk_check': space,
                                    'verified_completed_uids': list(verified)})
    runs = plan['learning_runs']
    print(f'Total=805 API=152 category=653; selection fits={runs["api_selection"] + runs["category_selection"]} '
          f'final fits=805 total fits={runs["total"]}; output={output}', flush=True)
    print(f'GPU={plan["environment"]["gpu_name"]} available={plan["environment"]["available"]}; '
          f'checkpoint estimate={plan["estimated_all_checkpoint_bytes"]:,} bytes + 10% + 20GiB reserve', flush=True)
    print(plan['gpu_warning'], flush=True)
    if not args.run:
        for index, job in enumerate(plan['jobs'], 1):
            print(f'{index:03d}/805 {job["uid"]} {job["method"]} folds={len(job["fold_ids"])} '
                  f'ratios={job["ratios"]} lr=[2e-05] input={job["input_path"]}')
        require(plan['environment']['available'], 'CUDA unavailable; dry-run inventory printed but run is blocked.')
        print('DRY-RUN complete; no BERT model was constructed or trained.', flush=True)
        return
    require(plan['environment']['available'], 'CUDA unavailable; no training started.')
    run_plan(plan, args.max_attempts)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. v2 models/attempts preserved; run the SAME v2 command to resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

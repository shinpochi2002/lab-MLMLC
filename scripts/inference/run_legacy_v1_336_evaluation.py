"""Evaluate the existing masked336 directly on all 16 new-v1 hierarchies.

Descriptive comparison only; no split changes or hierarchy selection.
Default: read-only preflight. --run starts inference.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'results/hierarchy/legacy_v1_336_eval_v1'
SUFFIX = '_drop_unknown_samples_categories_from_collaboration_api_name_masked.json'


def load_driver():
    path = Path(__file__).with_name('run_legacy_v1_group_hierarchy_evaluation.py')
    spec = importlib.util.spec_from_file_location('legacy336_private', path)
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy
    spec.loader.exec_module(legacy)
    return legacy


def load_full_records(legacy, patterns, manifest):
    """Read full336 sources with the hashes pinned by the existing manifest."""
    require, read, sha = legacy.require, legacy.read, legacy.sha
    ev = legacy.evaluation
    expected = set(manifest['splits']['validation']['keys']) | set(manifest['splits']['test']['keys'])
    require(len(expected) == manifest['source_count'] == 336, 'Expected the existing336 samples')
    canonical = None
    datasets = {}
    for pattern in patterns:
        parent = Path(pattern['definition_path']).parent.relative_to('results/hierarchy/output').as_posix()
        candidates = [p for p in manifest['datasets'] if str(Path(p).parent) == parent and p.endswith(SUFFIX)]
        require(len(candidates) == 1, 'Ambiguous masked dataset: ' + pattern['pattern'])
        relative = candidates[0]
        path = ev.SOURCE_ROOT / relative
        require(sha(path) == manifest['datasets'][relative]['source_sha256'], 'Source changed: ' + relative)
        data = read(path)
        require(isinstance(data, dict) and set(data) == expected, 'Full336 membership differs: ' + relative)
        records = [(key, *ev.extract_record(entry)) for key, entry in data.items()]
        if canonical is None:
            canonical = records
        else:
            require(records == canonical, 'Full336 text/API ground truth/order differs across patterns')
        datasets[pattern['pattern']] = {'path': str(path.resolve()), 'sha256': sha(path)}
    require(canonical is not None and len(canonical) == 336, 'Missing full336 records')
    return canonical, datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.device != 'cpu' and not (args.device.startswith('cuda:') and args.device[5:].isascii()
                                    and args.device[5:].isdigit()):
        parser.error('device must be cpu or cuda:N; separate --run with an ASCII space')
    if args.batch_size <= 0 or (args.resume and not args.run):
        parser.error('positive batch size required; --resume requires --run')
    output = args.output.resolve()
    if output == ROOT or output in ROOT.parents:
        parser.error('output must be a separate new evaluation directory')
    if output.exists() and not args.resume:
        parser.error('output already exists; preserve it and use a new directory or --resume')
    legacy = load_driver()
    ev = legacy.evaluation
    require, read, sha = legacy.require, legacy.read, legacy.sha
    try:
        manifest = legacy.load_fixed_split(ev.DEFAULT_SPLIT_DIR)
        patterns = ev.load_patterns()
        require(len(patterns) == 16, 'Expected all 16 hierarchies')
        records, datasets = load_full_records(legacy, patterns, manifest)
        registry = legacy.load_registry(legacy.DEFAULT_MODEL_ROOT)
        category_index, api_index = ev.category_indexes(registry)
        identity = {
            'schema_version': 1, 'experiment_id': legacy.EXPERIMENT_ID,
            'evaluation_purpose': 'descriptive_all336_comparison', 'split': 'all336',
            'model_root': str(legacy.DEFAULT_MODEL_ROOT.resolve()),
            'training_fingerprint': registry['training_fingerprint'],
            'split_manifest_sha256': sha(ev.DEFAULT_SPLIT_DIR / 'manifest.json'),
            'datasets': datasets, 'sample_keys': [r[0] for r in records],
            'patterns': [p['pattern'] for p in patterns], 'threshold': .5,
            'threshold_comparison': '>=', 'batch_size': args.batch_size,
            'device': args.device, 'smoke_only': False,
            'implementation_sha256': {**legacy.dependency_hashes(),
                                      str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__))},
            'evaluation_runtime': legacy.evaluation_runtime(args.device),
        }
        fingerprint = legacy.original_digest(identity)
        print(json.dumps({'mode': 'run' if args.run else 'dry-run', 'samples': 336,
                          'patterns': 16, 'output': str(output), 'fingerprint': fingerprint}), flush=True)
        if not args.run:
            return 0
        if output.exists():
            saved = read(output / 'run_manifest.json')
            require(saved['fingerprint'] == fingerprint and saved['identity'] == identity
                    and saved['state'] in {'running', 'interrupted'}, 'Resume identity/state differs')
        else:
            output.mkdir(parents=True, exist_ok=False)
            ev.atomic_json(output / 'run_manifest.json', {'fingerprint': fingerprint, 'identity': identity,
                                                         'state': 'running'})
        predictor = legacy.VerifiedPredictor(registry, [r[1] for r in records], [r[0] for r in records],
                                             output, args.device, args.batch_size, fingerprint)
        results = ev.evaluate(patterns, records, predictor, category_index, api_index)
        summaries = []
        for pattern in patterns:
            pid = pattern['pattern']
            rows = results[pid]
            require(len(rows) == 336, 'Incomplete prediction rows: ' + pid)
            path = output / (pid + '_results.csv')
            ev.write_csv(path, rows)
            summaries.append({'pattern': pid, 'samples': 336,
                              **{'sample_mean_' + k: statistics.fmean(r[k] for r in rows)
                                 for k in ('precision', 'recall', 'f1')}, 'csv_sha256': sha(path)})
        ev.atomic_json(output / 'run_summary.json', {'state': 'complete', 'split': 'all336',
            'evaluation_purpose': 'descriptive_all336_comparison', 'smoke_only': False, 'summaries': summaries})
        ev.atomic_json(output / 'run_manifest.json', {'fingerprint': fingerprint, 'identity': identity,
                                                     'state': 'complete'})
        print(json.dumps({'state': 'complete', 'summary': str(output / 'run_summary.json')}), flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('Full336 evaluation failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

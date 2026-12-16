"""Sequential Phase 3 orchestration. Default: dry-run; BERT runs only with --run."""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / 'data/hierarchical_api_selection/group_5fold_v1'
P2 = ROOT / 'data/hierarchical_api_selection/classifier_cv_v1'
P3 = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2'
DEFAULT_OUTPUT = ROOT / 'results/hierarchical_api_selection/phase4_all_training_v1'
RESERVE_BYTES = 20 * 2**30
SCHEMA = 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read(path):
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f'Invalid JSON in {path}. File preserved; manual inspection/recovery required: {exc}') from exc


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def exclusive(path, value):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refuse existing JSON: {path}')
    atomic(path, value)


def atomic(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)  # Only this function's own temporary metadata file.
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f'WARNING: could not remove temporary JSON {temporary}: {exc}', file=sys.stderr)


def runtime_env():
    result = os.environ.copy()
    result.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    require(result.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8') == ':4096:8',
            'CUBLAS_WORKSPACE_CONFIG must be :4096:8; existing environment was not changed.')
    result['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return result


def engine():
    directory = str(ROOT / 'scripts/hierarchical_api_selection/api_negative_sampling')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module('training')


def enumerate_jobs():
    """Verify the two official manifests against the saved fixed hierarchy/catalog."""
    schema = read(P1 / 'manifests/label_schema.json')
    counts = read(P1 / 'manifests/dataset_manifest.json')['counts']
    require(counts['category_services'] == 21907 and counts['api_positive_services'] == 4855,
            'Phase 1 service counts changed.')
    require(len(schema['patterns']) == 16 and len(schema['categories']) == 152
            and len(schema['api_candidates']) == 909, 'Fixed catalog sizes differ.')
    cats = [e for e in read(P2 / 'manifests/classifier_manifest.json')['classifiers']
            if e['task'] == 'category_classification']
    apis = read(P3 / 'manifests/classifier_manifest.json')['classifiers']
    expected = {}
    for pattern in schema['patterns']:
        grouped = {}
        for cat, path in pattern['category_paths'].items():
            for depth in range(pattern['category_layers']):
                prefix = tuple(path[:depth])
                label = cat if depth == pattern['category_layers'] - 1 else '-'.join(map(str, path[:depth + 1]))
                grouped.setdefault((depth + 1, prefix), set()).add(label)
        for (layer, prefix), labels in grouped.items():
            uid = f'category_classification/{pattern["pattern"]}/layer_{layer:02d}_parent_' + ('_'.join(map(str, prefix)) or 'root')
            require(uid not in expected, 'Duplicate hierarchy classifier: ' + uid)
            expected[uid] = sorted(labels)
    api_labels = {}
    for api, cat in schema['api_categories'].items():
        uid = 'api_classification/category_' + re.sub('[^a-z0-9]+', '_', cat.lower()).strip('_')
        api_labels.setdefault(uid, []).append(api)
    expected.update({uid: sorted(labels) for uid, labels in api_labels.items()})
    require(len(cats) == 653 and len(apis) == 152 and len(expected) == 805, 'Expected 653 + 152 classifiers.')
    jobs = []
    seen = set()
    # There is no cross-model training dependency. API first, then categories, each UID sorted.
    for task, entries, base, pathkey in [('api_classification', apis, P3, 'path'),
                                          ('category_classification', cats, P2, 'artifact_path')]:
        for e in sorted(entries, key=lambda x: x['classifier_uid']):
            uid = e['classifier_uid']
            require(uid in expected and uid not in seen, 'Missing/duplicate/unknown UID: ' + uid)
            seen.add(uid)
            path = (base / e[pathkey]).resolve()
            require(path.is_relative_to(base) and path.is_file(), 'Unsafe or missing input: ' + str(path))
            obj = read(path)
            require(obj['classifier_uid'] == uid and obj['output_labels'] == e['output_labels'] == expected[uid],
                    'Output definition/order differs: ' + uid)
            part = obj['partition']
            enabled = part.get('selection_enabled', True)
            jobs.append({'uid': uid, 'task': task, 'method': part['method'],
                         'selection_enabled': enabled, 'fold_ids': [f['fold_id'] for f in part['folds']],
                         'output_labels': expected[uid], 'input_path': str(path.relative_to(ROOT)),
                         'ratio_files': {r: str((base / v['path']).relative_to(ROOT)) for r, v in e.get('ratios', {}).items()},
                         'ratios': [1, 3, 5] if task == 'api_classification' else [0],
                         'selection_runs': len(part['folds']) * (6 if task == 'api_classification' else 2) if enabled else 0,
                         'estimated_model_bytes': 437928960 + 3076 * len(expected[uid]) + 80000})
    require(seen == set(expected), 'Classifier inventory is incomplete.')
    require(sum(j['method'] == 'kfold' for j in jobs if j['task'] == 'category_classification') == 2
            and sum(j['method'] == 'holdout' for j in jobs if j['task'] == 'category_classification') == 651,
            'Category split methods changed.')
    require({m: sum(j['method'] == m for j in jobs if j['task'] == 'api_classification')
             for m in ['kfold', 'holdout', 'fixed_config']} == {'kfold': 50, 'holdout': 47, 'fixed_config': 55},
            'API split methods changed.')
    require(sum(j['selection_runs'] for j in jobs) == 2600, 'Selection run count differs.')
    return jobs


def probe(device):
    """Import/check only. No model construction or training, including in dry-run."""
    import torch
    import transformers
    import pytorch_lightning
    import numpy
    import tokenizers
    import safetensors
    import huggingface_hub
    from huggingface_hub import snapshot_download
    require(re.fullmatch(r'cuda:\d+', device) is not None, 'Use a single CUDA device, e.g. cuda:0.')
    index = int(device.split(':')[1])
    available = torch.cuda.is_available() and index < torch.cuda.device_count()
    cached = Path(snapshot_download('bert-base-uncased', local_files_only=True)).resolve()
    return {'available': available, 'device': device,
            'gpu_name': torch.cuda.get_device_name(index) if available else None,
            'cuda_runtime': torch.version.cuda, 'python': sys.version,
            'executable': str(Path(sys.executable).resolve()),
            'versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                         'pytorch_lightning': pytorch_lightning.__version__, 'numpy': numpy.__version__,
                         'tokenizers': tokenizers.__version__, 'safetensors': safetensors.__version__,
                         'huggingface_hub': huggingface_hub.__version__},
            'cache_path': str(cached),
            'cache_hashes': {p.name: sha(p) for p in sorted(cached.iterdir()) if p.is_file()}}


def build_plan(output, device):
    for k, v in runtime_env().items():
        if k in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONDONTWRITEBYTECODE']:
            os.environ[k] = v
    eng = engine()
    eng.verify_inputs(P3)  # Existing read-only integrity checker; no split generation.
    jobs = enumerate_jobs()
    state = probe(device)
    hashes = {}
    source = read(P3 / 'manifests/source_manifest.json')
    for rel, expected in {**source['input_sha256'], **source['implementation_sha256']}.items():
        actual = sha(ROOT / rel)
        require(actual == expected, 'Protected input/code changed: ' + rel)
        hashes[rel] = actual
    for rel in ['manifests/source_manifest.json', 'manifests/classifier_manifest.json', 'checks/data_validation_results.json']:
        p = P3 / rel
        if p.exists():
            hashes[str(p.relative_to(ROOT))] = sha(p)
    for job in jobs:
        for rel in [job['input_path'], *job['ratio_files'].values()]:
            hashes[rel] = sha(ROOT / rel)
    hashes[str(Path(__file__).resolve().relative_to(ROOT))] = sha(__file__)
    identity = {'schema': SCHEMA, 'policy': eng.POLICY, 'device': device, 'output': str(output),
                'jobs': jobs, 'input_code_hashes': hashes,
                'numeric_environment': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG',
                    'NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']},
                'runtime': {k: state[k] for k in ['python', 'executable', 'versions', 'cuda_runtime', 'cache_path', 'cache_hashes']}}
    estimated = sum(j['estimated_model_bytes'] * (j['selection_runs'] + 1) for j in jobs)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return {'schema': SCHEMA, 'fingerprint': digest(identity), 'identity': identity, 'jobs': jobs,
            'environment': state, 'output': str(output), 'estimated_all_checkpoint_bytes': estimated,
            'git_head': head.stdout.strip(), 'launcher_command': [sys.executable, *sys.argv],
            'learning_runs': {'api_selection': 1278, 'category_selection': 1322, 'final_refit': 805, 'total': 3405},
            'disk_reserve_bytes': RESERVE_BYTES, 'gpu_warning': 'GB10/PyTorch capability warning remains; see GPU recheck report.'}


def source_sets(job):
    obj = read(ROOT / job['input_path'])
    if job['task'] == 'api_classification':
        sources = {int(r): read(ROOT / rel) for r, rel in job['ratio_files'].items()}
    else:
        sources = {0: {'folds': obj['partition']['folds'],
                       'final_training': {'train_entity_ids': [r['entity_id'] for r in obj['members']]}}}
    return sources


def validate_result(attempt, job, chooser=None):
    """Validate full final artifacts and selection inputs, never infer success from a .pth alone."""
    attempt = Path(attempt)
    names = ['model_weights.pth', 'run_manifest.json', 'training_results.json',
             'api_labels.json' if job['task'] == 'api_classification' else 'category_labels.json']
    require(all((attempt / n).is_file() and not (attempt / n).is_symlink() for n in names), 'Final artifact missing/linked.')
    m = read(attempt / 'run_manifest.json')
    r = read(attempt / 'training_results.json')
    require(m['classifier_uid'] == r['classifier_uid'] == job['uid'], 'Completion UID differs.')
    require(read(attempt / names[-1]) == m['output_labels'] == job['output_labels'], 'Final label order differs.')
    require(m['production_training'] is True and m['smoke_only'] is False and m['selection_complete'] is True
            and m['maximum_length'] == 512 and m['batch_size'] == 8 and m['maximum_epochs'] == 50
            and m['fixed_evaluation_used'] is False, 'Nonproduction/mismatched run manifest.')
    if chooser is not None:
        require(m['policy'] == chooser.__globals__['POLICY'], 'Saved training policy differs.')
    require(r['smoke_only'] is False and r['complete_production_selection'] is True
            and r['fixed_evaluation_used'] is False and r['roundtrip_predictions_equal'] is True
            and r['legacy_inference_strict_load_and_logits_equal'] is True
            and r['single_output_sigmoid_shape'] == [1, len(job['output_labels'])], 'Final verification incomplete.')
    require(r['selection_performed'] == job['selection_enabled'], 'Wrong selection/fixed-config branch.')
    selected = r['selected']
    require(selected['learning_rate'] in [2e-5, 3e-5] and 1 <= selected['epochs'] <= 50
            and selected['ratio'] in job['ratios'], 'Invalid selected conditions.')
    sources = source_sets(job)
    if job['selection_enabled']:
        require(r['folds_tested'] == job['fold_ids'], 'Incomplete folds.')
        expected = {(ratio, lr, fid) for ratio in job['ratios'] for lr in [2e-5, 3e-5] for fid in job['fold_ids']}
        keys = [(v['ratio'], v['learning_rate'], v['fold_id']) for v in r['results']]
        require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete/duplicate ratio × lr × Fold results.')
        require(chooser is not None and chooser(r['results'], job['fold_ids'], job['task']) == selected,
                'Saved selection differs from existing choose_config.')
        runkeys = [(v['ratio'], v['learning_rate'], v['fold_id']) for v in r['runs']]
        require(len(runkeys) == len(expected) and set(runkeys) == expected, 'Incomplete fitted run details.')
        for v in r['runs']:
            fold = next(f for f in sources[v['ratio']]['folds'] if f['fold_id'] == v['fold_id'])
            require(v['train_entity_ids'] == fold['train_entity_ids'] and v['validation_entity_ids'] == fold['validation_entity_ids'],
                    'Fit used different/smoke Train/Validation IDs.')
    else:
        require(selected['ratio'] == 1 and selected['learning_rate'] == 2e-5 and selected['epochs'] == 10
                and r['results'] == [] and r['runs'] == [] and r['folds_tested'] == [], 'Fixed config differs.')
    final = r['final_training']
    ids = sources[selected['ratio']]['final_training']['train_entity_ids']
    require(final['train_entity_ids'] == ids and len(set(ids)) == len(ids)
            and final['actual_epochs'] == selected['epochs'] and final['fresh_initialization'] is True
            and final['uses_previous_fold_weights'] is False, 'Final refit incomplete/different data.')
    hashes = {n: sha(attempt / n) for n in names}
    require(hashes['model_weights.pth'] == r['model_sha256'], 'Model content hash differs.')
    return {'files': hashes, 'selected': selected, 'model_bytes': (attempt / 'model_weights.pth').stat().st_size}


def managed_directory(root, uid):
    directory = Path(root) / 'classifiers'
    for part in ['classifiers', *uid.split('/')]:
        candidate = Path(root) / 'classifiers' if part == 'classifiers' else directory / part
        require(not candidate.is_symlink(), 'Symlink in managed classifier directory: ' + str(candidate))
        directory = candidate
    require(directory.resolve().is_relative_to(Path(root).resolve()), 'Classifier output escapes run directory.')
    return directory


def completion(root, job, fingerprint, chooser):
    directory = managed_directory(root, job['uid'])
    marker = directory / 'completed.json'
    require(not marker.is_symlink(), 'Symlink completion marker is not accepted.')
    if not marker.exists():
        return None
    c = read(marker)
    require(c['fingerprint'] == fingerprint and c['uid'] == job['uid'], 'Completion experiment identity differs.')
    attempt = (directory / c['attempt']).resolve()
    require(attempt.parent == directory.resolve() and re.fullmatch(r'attempt_\d{4}', attempt.name), 'Unsafe completion path.')
    try:
        observed = validate_result(attempt / 'artifacts', job, chooser)
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f'Invalid completion for {job["uid"]}: {exc}') from exc
    require(observed == c['verification'], 'Completed artifacts or selected conditions changed. Preserved; refusing overwrite.')
    return c


def required_space(jobs):
    return math.ceil(sum(j['estimated_model_bytes'] * (j['selection_runs'] + 1) for j in jobs) * 1.10) + RESERVE_BYTES


def check_space(path, jobs):
    path = Path(path)
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    need = required_space(jobs)
    require(free >= need, f'Disk capacity insufficient: free={free:,}, required={need:,} bytes. No checkpoint deletion performed.')
    return {'free_bytes': free, 'required_bytes': need}


@contextlib.contextmanager
def run_lock(root):
    with (root / '.launcher.lock').open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another launcher is using this output directory.') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def initialize(root, plan):
    if root.exists():
        require((root / 'run_manifest.json').is_file(), 'Existing output is not managed by this launcher; preserved.')
        require(read(root / 'run_manifest.json')['fingerprint'] == plan['fingerprint'],
                'Code/data/environment/settings changed. Use a NEW --output; old models preserved.')
    else:
        root.mkdir(parents=True, exist_ok=False)
        exclusive(root / 'run_manifest.json', {'created_at': now(), **plan})


def next_attempt(directory, maximum):
    directory.mkdir(parents=True, exist_ok=True)
    existing = [p for p in directory.iterdir() if re.fullmatch(r'attempt_\d{4}', p.name)]
    number = max([int(p.name[-4:]) for p in existing], default=0) + 1
    require(number <= maximum, f'Attempt limit {maximum} reached for {directory.name}. All attempts preserved; inspect logs before explicitly increasing --max-attempts.')
    result = directory / f'attempt_{number:04d}'
    result.mkdir(exist_ok=False)
    return result


def emit(root, message):
    print(message, flush=True)
    with (root / 'launcher.log').open('a') as stream:
        stream.write(message + '\n')


def write_progress(root, plan, done, state, current=None, error=None):
    atomic(root / 'progress.json', {'updated_at': now(), 'fingerprint': plan['fingerprint'],
                                  'state': state, 'completed': len(done), 'total': len(plan['jobs']),
                                  'current': current, 'error': error, 'completed_uids': list(done)})
    rows = [{'uid': j['uid'], 'task': j['task'], 'method': j['method'],
             'status': 'completed' if j['uid'] in done else 'pending',
             'learning_rate': done.get(j['uid'], {}).get('verification', {}).get('selected', {}).get('learning_rate'),
             'epochs': done.get(j['uid'], {}).get('verification', {}).get('selected', {}).get('epochs'),
             'ratio': done.get(j['uid'], {}).get('verification', {}).get('selected', {}).get('ratio'),
             'mean_validation_loss': done.get(j['uid'], {}).get('verification', {}).get('selected', {}).get('mean_metrics', {}).get('validation_loss'),
             'mean_micro_f1': done.get(j['uid'], {}).get('verification', {}).get('selected', {}).get('mean_metrics', {}).get('micro_f1'),
             'model_bytes': done.get(j['uid'], {}).get('verification', {}).get('model_bytes'),
             'model': str(Path('classifiers') / j['uid'] / done[j['uid']]['attempt'] / 'artifacts/model_weights.pth') if j['uid'] in done else ''}
            for j in plan['jobs']]
    atomic(root / 'summary.json', {'state': state, 'completed': len(done), 'total': len(rows), 'classifiers': rows})
    # CSV is derived launcher metadata; final model files are never replaced.
    with (root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextlib.contextmanager
def defer_sigint(replay=True):
    """Keep a process handle reachable before dispatching Ctrl+C; main-thread CLI only."""
    previous = signal.getsignal(signal.SIGINT)
    pending = None
    def remember(signum, frame):
        nonlocal pending
        pending = (signum, frame)
    signal.signal(signal.SIGINT, remember)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if replay and pending is not None and previous != signal.SIG_IGN:
        if callable(previous):
            previous(*pending)
        else:
            raise KeyboardInterrupt


def stop_child(process, timeout=10):
    if process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()
    else:
        process.wait()


def launch_child(root, job, attempt, plan):
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--run', '--_worker', job['uid'],
               '--output', str(root), '--_attempt', str(attempt), '--device', plan['environment']['device']]
    exclusive(attempt / 'invocation.json', {'command': command, 'started_at': now(), 'fingerprint': plan['fingerprint']})
    with (attempt / 'stdout.log').open('x') as log:
        process = None
        try:
            with defer_sigint():
                process = subprocess.Popen(command, cwd=ROOT, env=runtime_env(), stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            for line in process.stdout:
                log.write(line)
                log.flush()
                emit(root, line.rstrip('\n'))
            return process.wait()
        except BaseException as exc:
            if process is not None:
                try:
                    with defer_sigint(replay=False):
                        stop_child(process)
                except Exception as cleanup:
                    exc.add_note(f'Child cleanup failed for PID {process.pid}: {cleanup}')
            raise
        finally:
            if process is not None and process.stdout is not None:
                process.stdout.close()


def worker(args):
    root = args.output.resolve()
    plan = read(root / 'run_manifest.json')
    job = next(j for j in plan['jobs'] if j['uid'] == args._worker)
    expected_parent = managed_directory(root, job['uid']).resolve()
    attempt = args._attempt.resolve()
    require(attempt.parent == expected_parent and re.fullmatch(r'attempt_\d{4}', attempt.name), 'Invalid worker attempt.')
    require(args.device == plan['environment']['device'], 'Worker device differs.')
    require(sha(__file__) == plan['identity']['input_code_hashes'][str(Path(__file__).resolve().relative_to(ROOT))], 'Launcher code changed mid-run.')
    eng = engine()
    require({k: sha(Path(plan['environment']['cache_path']) / k)
             for k in plan['environment']['cache_hashes']} == plan['environment']['cache_hashes'],
            'Local BERT cache changed mid-run.')
    original = eng.train_one
    def contextual_train_one(*values, **options):
        call = inspect.currentframe().f_back.f_locals
        bound = inspect.signature(original).bind(*values, **options)
        selecting = bool(bound.arguments['val_ids'])
        ratio = call.get('ratio') if selecting else call.get('selected', {}).get('ratio')
        fold = call.get('f', {}).get('fold_id', '?') if selecting else 'all_development'
        print(f'[FIT] {job["uid"]} phase={"selection" if selecting else "final"} ratio={ratio} fold={fold} lr={bound.arguments["lr"]} epochs_max={bound.arguments["epochs"]}', flush=True)
        return original(*values, **options)
    eng.train_one = contextual_train_one  # Logging only; original training loop and arguments remain unchanged.
    try:
        eng.run(job['uid'], attempt / 'artifacts', dataset=P3, device=args.device,
                smoke=False, ratios_requested=None)
    finally:
        eng.train_one = original


def run_plan(plan, maximum):
    root = Path(plan['output'])
    initialize(root, plan)
    with run_lock(root):
        eng = engine()
        done = {}
        for job in plan['jobs']:
            record = completion(root, job, plan['fingerprint'], eng.choose_config)
            if record:
                done[job['uid']] = record
                emit(root, f'[SKIP] verified completed {len(done)}/{len(plan["jobs"])} {job["uid"]}')
        pending = [j for j in plan['jobs'] if j['uid'] not in done]
        check_space(root, pending)
        write_progress(root, plan, done, 'running')
        for index, job in enumerate(pending):
            attempt = None
            try:
                check_space(root, pending[index:])
                attempt = next_attempt(managed_directory(root, job['uid']), maximum)
                write_progress(root, plan, done, 'running', job['uid'])
                emit(root, f'[START] completed={len(done)}/{len(plan["jobs"])} {job["uid"]} method={job["method"]} attempt={attempt.name}')
                code = launch_child(root, job, attempt, plan)
                require(code == 0, f'Training child exit code {code}. See {attempt / "stdout.log"}')
                verification = validate_result(attempt / 'artifacts', job, eng.choose_config)
                record = {'uid': job['uid'], 'fingerprint': plan['fingerprint'], 'attempt': attempt.name,
                          'completed_at': now(), 'verification': verification}
                exclusive(attempt.parent / 'completed.json', record)
                done[job['uid']] = record
                write_progress(root, plan, done, 'running')
                emit(root, f'[DONE] {len(done)}/{len(plan["jobs"])} {job["uid"]}')
            except BaseException as exc:
                interrupted = isinstance(exc, KeyboardInterrupt)
                failure = {'uid': job['uid'], 'time': now(), 'interrupted': interrupted,
                           'error': repr(exc), 'traceback': traceback.format_exc(), 'attempt': attempt.name if attempt else None}
                if attempt:
                    exclusive(attempt / 'failure.json', failure)
                else:
                    with (root / 'pre_attempt_failures.jsonl').open('a') as stream:
                        stream.write(canonical(failure) + '\n')
                write_progress(root, plan, done, 'interrupted' if interrupted else 'failed', job['uid'], repr(exc))
                emit(root, f'[{"INTERRUPTED" if interrupted else "FAILED"}] {job["uid"]}: {exc}')
                raise
        write_progress(root, plan, done, 'complete')
        atomic(root / 'all_completed.json', {'completed_at': now(), 'fingerprint': plan['fingerprint'], 'count': len(done)})
        emit(root, f'[COMPLETE] {len(done)}/{len(plan["jobs"])}. Summary: {root / "summary.csv"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Explicitly start/resume all 805 production classifiers.')
    mode.add_argument('--dry-run', action='store_true', help='Default; validate/print plan without BERT training.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--plan-output', type=Path, help='Exclusively create a dry-run JSON plan.')
    parser.add_argument('--max-attempts', type=int, default=3, help='Per classifier, including interrupted/failed attempts; never delete old attempts.')
    parser.add_argument('--_worker', help=argparse.SUPPRESS)
    parser.add_argument('--_attempt', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(args.max_attempts >= 1, '--max-attempts must be positive.')
    if args._worker:
        require(args.run and args._attempt is not None, 'Internal worker requires explicit --run and an existing managed attempt.')
        worker(args)
        return
    output = args.output.resolve()
    require(output.is_relative_to(ROOT / 'results/hierarchical_api_selection')
            and output != ROOT / 'results/hierarchical_api_selection', 'Use a dedicated output below results/hierarchical_api_selection/.')
    plan = build_plan(output, args.device)
    if output.exists():
        require((output / 'run_manifest.json').is_file(), 'Existing non-launcher output preserved; select a new --output.')
        require(read(output / 'run_manifest.json')['fingerprint'] == plan['fingerprint'], 'Resume fingerprint differs; use a new --output.')
    verified = {}
    if output.exists() and not args.run:
        for job in plan['jobs']:
            record = completion(output, job, plan['fingerprint'], engine().choose_config)
            if record:
                verified[job['uid']] = record
    remaining = [j for j in plan['jobs'] if j['uid'] not in verified]
    space = None if output.exists() and args.run else check_space(output, remaining)
    if args.plan_output:
        exclusive(args.plan_output, {**plan, 'initial_disk_check': space, 'verified_completed_uids': list(verified)})
    print(f'Total=805 API=152 category=653; selection fits=2600 final fits=805; output={output}', flush=True)
    print(f'GPU={plan["environment"]["gpu_name"]} available={plan["environment"]["available"]}; checkpoint estimate={plan["estimated_all_checkpoint_bytes"]:,} bytes + 10% + 20GiB reserve', flush=True)
    print(plan['gpu_warning'], flush=True)
    if not args.run:
        for i, j in enumerate(plan['jobs'], 1):
            print(f'{i:03d}/805 {j["uid"]} {j["method"]} folds={len(j["fold_ids"])} ratios={j["ratios"]} input={j["input_path"]}')
        require(plan['environment']['available'], 'CUDA unavailable; dry-run inventory printed but run is blocked.')
        print('DRY-RUN complete; no BERT model was constructed or trained.', flush=True)
        return
    require(plan['environment']['available'], 'CUDA unavailable; no training started.')
    run_plan(plan, args.max_attempts)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Models/attempts preserved; run the SAME command to resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

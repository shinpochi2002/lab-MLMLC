"""Fixed Validation100 -> hierarchy selection -> selected Test236 for the v1/group experiment."""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TRAINER_PATH = ROOT/'scripts/hierarchical_api_selection/run_legacy_v1_on_v2_data.py'
EVALUATOR_PATH = Path(__file__).with_name('run_phase4_v2_hierarchy_evaluation.py')
SELECTOR_PATH = ROOT/'scripts/analysis/select_hierarchy_from_validation.py'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trainer = load_module('legacy_group_evaluation_training', TRAINER_PATH)
evaluation = load_module('legacy_group_evaluation_driver', EVALUATOR_PATH)
selector = load_module('legacy_group_evaluation_selector', SELECTOR_PATH)
EXPERIMENT_ID = trainer.EXPERIMENT
DEFAULT_MODEL_ROOT = trainer.DEFAULT_OUTPUT
DEFAULT_EVAL_ROOT = ROOT/'results/hierarchy/legacy_v1_group_fixed_eval_v1'
require, read, sha = evaluation.require, evaluation.read, evaluation.sha256_file
original_digest = evaluation.digest
original_selection_validation = evaluation.validate_selection
original_fixed_split = evaluation.load_fixed_split
_active_device = None


def load_registry(model_root):
    """Accept only all 805 verified completions of this training experiment."""
    model_root = Path(model_root).resolve()
    require((model_root/'all_completed.json').is_file(), 'New experiment training is not complete: all_completed.json missing')
    plan = read(model_root/'run_manifest.json')
    progress, summary = read(model_root/'progress.json'), read(model_root/'summary.json')
    completed = read(model_root/'all_completed.json')
    fingerprint = plan['fingerprint']
    require(plan['policy'] == plan['identity']['policy'] == trainer.POLICY,
            'Wrong training experiment/policy')
    require(trainer.base.digest(plan['identity']) == fingerprint, 'Training plan fingerprint differs')
    require(Path(plan['identity']['output']).resolve() == model_root, 'Training output identity differs')
    require(progress['state'] == summary['state'] == 'complete'
            and progress['completed'] == summary['completed'] == completed['count'] == 805
            and progress.get('error') is None, 'Expected all 805 completed classifiers')
    require(progress['fingerprint'] == completed['fingerprint'] == fingerprint, 'Completion fingerprint differs')
    definitions_list = read(evaluation.P2/'manifests/classifier_manifest.json')['classifiers']
    definitions = {d['classifier_uid']: d for d in definitions_list}
    jobs, rows = {j['uid']: j for j in plan['jobs']}, {r['uid']: r for r in summary['classifiers']}
    require(len(plan['jobs']) == len(summary['classifiers']) == len(definitions_list) ==
            len(jobs) == len(rows) == len(definitions) == 805 and set(jobs) == set(rows) == set(definitions),
            'Classifier inventory differs')
    for relative, expected in plan['identity']['input_code_hashes'].items():
        require(sha(ROOT/relative) == expected, 'Training source/code changed: '+relative)
    runtime = trainer.bound_runtime(plan)
    pretrained = Path(runtime['cache_path']).resolve()
    for name, expected in runtime['cache_hashes'].items():
        require(sha(pretrained/name) == expected, 'Pretrained cache changed: '+name)
    artifacts = {}
    for uid, job in jobs.items():
        require(rows[uid]['status'] == 'completed', 'Incomplete summary entry: '+uid)
        require(job['output_labels'] == definitions[uid]['output_labels'] and
                job['task'] == definitions[uid]['task'], 'Classifier definition differs: '+uid)
        marker = trainer.base.completion(model_root, job, fingerprint, trainer.choose_config)
        require(marker is not None, 'Missing verified completion: '+uid)
        directory = trainer.base.managed_directory(model_root, uid)/marker['attempt']/'artifacts'
        model = directory/'model_weights.pth'
        summary_model = Path(rows[uid]['model'])
        require(not summary_model.is_absolute() and (model_root/summary_model).resolve() == model.resolve(),
                'Summary checkpoint path differs: '+uid)
        result = read(directory/'training_results.json')
        require(result['experiment'] == EXPERIMENT_ID, 'Wrong model experiment: '+uid)
        artifacts[uid] = {'model': model.resolve(), 'labels': job['output_labels'],
                          'model_sha256': result['model_sha256'], 'pretrained': pretrained, 'task': job['task']}
    return {'jobs': jobs, 'rows': rows, 'definitions': definitions,
            'artifacts': artifacts, 'training_fingerprint': fingerprint}


def dependency_hashes():
    return {str(p.relative_to(ROOT)): sha(p) for p in
            [Path(__file__).resolve(), EVALUATOR_PATH, TRAINER_PATH, SELECTOR_PATH,
             ROOT/'scripts/common/evaluation_split.py']}


def load_fixed_split(split_dir):
    split_dir = Path(split_dir).resolve()
    require(sha(split_dir/'manifest.json') == sha(evaluation.DEFAULT_SPLIT_DIR/'manifest.json'),
            'Fixed split manifest differs from the approved Validation100/Test236 split')
    return original_fixed_split(split_dir)


class VerifiedPredictor(evaluation.Predictor):
    """Validate resume payloads as well as the existing cache identity metadata."""
    def predict(self, uid, indices):
        indices = sorted(set(indices))
        path = self._cache_path(uid)
        if path.exists():
            cached = read(path)
            labels = self.registry['artifacts'][uid]['labels']
            keys = {str(i) for i in indices}
            require(cached.get('schema_version') == 1 and cached.get('threshold') == .5
                    and cached.get('threshold_comparison') == '>=', 'Prediction cache threshold/schema differs')
            require(cached.get('entity_keys') == [self.keys[i] for i in indices], 'Prediction cache sample keys differ')
            probabilities, predictions = cached.get('probabilities'), cached.get('predictions')
            require(isinstance(probabilities, dict) and isinstance(predictions, dict)
                    and set(probabilities) == set(predictions) == keys, 'Prediction cache coverage differs')
            for key in keys:
                values = probabilities[key]
                require(isinstance(values, list) and len(values) == len(labels)
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                and math.isfinite(v) and 0 <= v <= 1 for v in values),
                        'Prediction cache probability values differ')
                require(predictions[key] == [label for label, value in zip(labels, values) if value >= .5],
                        'Prediction cache labels disagree with probabilities/threshold')
        return super().predict(uid, indices)


def evaluation_runtime(device):
    """Read numeric runtime metadata; never construct a model or CUDA tensor."""
    import torch
    import transformers
    import numpy
    import tokenizers
    import safetensors
    import huggingface_hub
    gpu_inventory = None
    if device.startswith('cuda:'):
        try:
            observed = subprocess.run(
                ['nvidia-smi', '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError('Cannot read CUDA driver/device metadata') from exc
        require(observed.returncode == 0 and observed.stdout.strip(), 'Cannot read CUDA driver/device metadata')
        gpu_inventory = sorted(line.strip() for line in observed.stdout.splitlines() if line.strip())
    modules = {'torch': torch, 'transformers': transformers, 'numpy': numpy,
               'tokenizers': tokenizers, 'safetensors': safetensors, 'huggingface_hub': huggingface_hub}
    return {
        'python': sys.version, 'executable': str(Path(sys.executable).resolve()), 'device': device,
        'versions': {name: str(module.__version__) for name, module in modules.items()},
        'cuda_runtime': torch.version.cuda, 'gpu_inventory': gpu_inventory,
        'environment': {key: os.environ.get(key) for key in [
            'CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TOKENIZERS_PARALLELISM']},
        'numeric_settings': {
            'matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads(),
        },
    }


def require_evaluation_runtime(recorded, device):
    require(recorded == evaluation_runtime(device),
            'Evaluation runtime changed; restore the recorded environment or use a new output directory')


def bind_evaluation_identity(value):
    # The existing driver owns the identity dict; bind every reused implementation
    # before it saves or compares that dict for prediction-cache/resume identity.
    if isinstance(value, dict) and 'evaluator_sha256' in value and value.get('experiment_id') == EXPERIMENT_ID:
        value['implementation_sha256'] = dependency_hashes()
        value['evaluation_runtime'] = evaluation_runtime(value.get('device', 'cpu'))
    return original_digest(value)


def validate_selection(path, split_dir, patterns, model_root):
    load_fixed_split(split_dir)
    selected = original_selection_validation(path, split_dir, patterns, model_root)
    selection = read(path)
    validation_root = Path(selection['task_manifest_path']).resolve().parent
    run, summary = read(validation_root/'run_manifest.json'), read(validation_root/'run_summary.json')
    identity = run['identity']
    require(run['state'] == summary['state'] == 'complete' and summary['split'] == 'validation'
            and summary['smoke_only'] is False, 'Validation must be a completed full run')
    require(identity['experiment_id'] == EXPERIMENT_ID and identity['split'] == 'validation'
            and identity['smoke_only'] is False and len(identity['sample_keys']) == 100,
            'Wrong Validation run identity')
    require(Path(identity['model_root']).resolve() == model_root
            and identity['training_fingerprint'] == read(model_root/'run_manifest.json')['fingerprint'],
            'Validation training identity differs')
    require(identity['threshold'] == .5 and identity['threshold_comparison'] == '>=', 'Validation threshold differs')
    require(set(identity['patterns']) == {p['pattern'] for p in patterns}
            and len(identity['patterns']) == 16, 'Validation must evaluate all 16 patterns')
    require(identity['implementation_sha256'] == dependency_hashes()
            and original_digest(identity) == run['fingerprint'], 'Validation implementation/identity changed')
    require_evaluation_runtime(identity.get('evaluation_runtime'), _active_device or identity['device'])
    summaries = {row['pattern']: row for row in summary['summaries']}
    require(len(summary['summaries']) == len(summaries) == 16, 'Validation summaries incomplete')
    for row in selection['rankings']:
        saved = summaries[row['pattern']]
        require(saved['samples'] == 100 and saved['csv_sha256'] == row['csv_sha256']
                and abs(saved['sample_mean_f1']-row['sample_mean_f1']) <= 1e-12,
                'Selection differs from the saved Validation summary')
    # Reuse the original selector to recheck all 16 CSVs, fixed data/order,
    # sample-wise F1 means and alphabetical tie-breaking. Do not trust edited rankings.
    require(selection == selector.select_hierarchy(validation_root, split_dir), 'Selection differs from verified Validation CSVs')
    return selected


def only_selected_test(patterns, selected, all_test_patterns):
    require(not all_test_patterns, 'Only the Validation-selected hierarchy is allowed on Test236')
    require(selected in {p['pattern'] for p in patterns}, 'Unknown selected hierarchy')
    return [p for p in patterns if p['pattern'] == selected]


# Private driver instance: existing v1/v2 results, evaluators and selector stay untouched.
evaluation.__file__ = str(Path(__file__).resolve())
evaluation.__doc__ = __doc__
evaluation.EXPERIMENT_ID = EXPERIMENT_ID
evaluation.DEFAULT_MODEL_ROOT = DEFAULT_MODEL_ROOT
evaluation.load_registry = load_registry
evaluation.load_fixed_split = load_fixed_split
evaluation.Predictor = VerifiedPredictor
evaluation.validate_selection = validate_selection
evaluation.test_patterns = only_selected_test
evaluation.digest = bind_evaluation_identity


def main(argv=None):
    global _active_device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=['validation', 'test'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument('--split-dir', type=Path, default=evaluation.DEFAULT_SPLIT_DIR)
    parser.add_argument('--selection', type=Path, help='Recorded full Validation100 selection; required for Test236')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--run', action='store_true', help='Execute inference; default is read-only preflight')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    arguments = [str(__file__), '--split', args.split, '--output', str(args.output),
                 '--model-root', str(args.model_root), '--split-dir', str(args.split_dir),
                 '--device', args.device, '--batch-size', str(args.batch_size)]
    if args.selection:
        arguments += ['--selection', str(args.selection)]
    if args.run:
        arguments.append('--run')
    if args.resume:
        arguments.append('--resume')
    previous, previous_device = sys.argv, _active_device
    try:
        _active_device = args.device
        sys.argv = arguments
        return evaluation.main()
    finally:
        sys.argv = previous
        _active_device = previous_device


if __name__ == '__main__':
    raise SystemExit(main())

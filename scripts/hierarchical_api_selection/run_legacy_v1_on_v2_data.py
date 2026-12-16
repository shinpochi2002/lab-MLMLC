"""Legacy v1 learning recipe with approved group/source-balanced splits on v2 pools.

No legacy module top-level code is executed. Default is read-only planning.
The approved singleton exception trains all one record for three epochs.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import importlib.metadata
import importlib.util
import heapq
import math
import os
from pathlib import Path
import random
import statistics
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'results/hierarchical_api_selection/legacy_v1_recipe_group_split_on_v2_data_v1'
EXPERIMENT = 'legacy_v1_recipe_group_split_on_v2_data_v1'
OLD_API = ROOT / 'scripts/create_study_data_and_model/mashup_clu_mlc_nosp_nostop_category_kfold.py'
OLD_CATEGORY = ROOT / 'scripts/create_study_data_and_model/mashup_clu_mlc_nosp_nostop_layer1.py'
RECORDS = ROOT / 'data/hierarchical_api_selection/group_5fold_v1/source_records/unified_services.json'
GROUP_ALLOCATOR = HERE / 'pipeline.py'
SOURCE_MANIFEST = ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2/manifests/source_manifest.json'
RUNTIME_FIELDS = ['python', 'executable', 'versions', 'cuda_runtime', 'cache_path', 'cache_hashes']
spec = importlib.util.spec_from_file_location('legacy_v1_private_launcher', HERE / 'run_all_training.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require, read, sha = base.require, base.read, base.sha
original_inventory = base.enumerate_jobs
POLICY = {
    'experiment': EXPERIMENT, 'source_data': 'v2 classifier member pools, existing member order',
    'fixed_evaluation_used': False, 'hierarchies': 16, 'api_candidates': 909,
    'api_extra_negatives': 'exclude empty target_labels and blank descriptions before splitting',
    'category_split': 'group Holdout, approximately 80/20, multilabel/source balance, seed42',
    'api_split': 'group Holdout, approximately 80/20, multilabel/source balance, seed42; no post-split moves',
    'api_cv': 'n<20 and output_labels>1: group CV min(5, independent groups), multilabel/source balance, seed42',
    'group_priority': 'strict isolation; positive label and source balance are soft objectives; disclose scarce supports',
    'learning_rates': {'category': [2e-5], 'api_holdout': [2e-5], 'api_cv': [2e-5, 3e-5]},
    'batch_size': 8, 'maximum_length': 512, 'maximum_epochs': 50,
    'early_stopping': {'monitor': 'val_loss', 'mode': 'min', 'patience': 3, 'min_delta': 0.0},
    'saved_weights': 'terminal weights; no best-epoch restoration',
    'cv_selection': 'mean terminal validation loss ascending, mean terminal micro-F1 descending',
    'api_cv_final': 'fresh pretrained BERT, all positive rows, selected LR, 50 epochs, no Validation',
    'other_final': 'save the Holdout fit directly, no all-development refit',
    'pos_weight': {'category': 'all input rows: neg/(pos+1e-6)',
                   'api': 'Train only: clamp(neg/(pos+1e-6), max=100)',
                   'zero_negative': 'preserve zero weight; do not repair degenerate objectives'},
    'optimizer': {'name': 'legacy Hugging Face AdamW update', 'eps': 1e-6,
                  'betas': [0.9, 0.999], 'weight_decay': 0.0, 'correct_bias': True},
    'randomness': 'group split seed42 only; torch initialization/shuffle/dropout NOT seeded',
    'singleton_exception': 'approved: full one positive row, 3 epochs, no Validation; preserve legacy weights',
    'runtime_adaptations': ['current local BERT cache, offline', 'DataLoader num_workers=0',
                            'reimplemented removed transformers.AdamW with legacy update and defaults',
                            'fresh process per classifier, integrity-checked resume, epoch history'],
    'not_historical_reproduction': 'v2 source pools/order and current runtime differ from historical v1',
}


def legacy_definitions(path, names, namespace):
    """Load selected definitions only; never run legacy mkdir/training/main code."""
    namespace.setdefault('__name__', __name__)
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    require({n.name for n in nodes} == set(names), 'Missing legacy definition')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def vectors_for(ids, targets, labels):
    return [[int(label in targets[eid]) for label in labels] for eid in ids]


def group_folds(members, lookup, labels, cv):
    """Use the existing pure group allocator; never split or move a group afterward."""
    namespace = legacy_definitions(GROUP_ALLOCATOR, ['stratify'],
                                   {'collections': collections, 'random': random, 'math': math,
                                    'heapq': heapq, 'require': require})
    features = collections.defaultdict(collections.Counter)
    for member in members:
        row = lookup[member['entity_id']]
        require(member['group_id'] == row['group_id'], 'Member/source group mismatch')
        feature = features[row['group_id']]
        feature.update('positive:'+z for z in member['target_labels'])
        feature['source:'+row['source_type']] += 1
        if len(labels) == 1 and labels[0] not in member['target_labels']:
            feature['binary_negative:'+labels[0]] += 1
    count = len(features)
    require(count >= 2, 'At least two independent groups required; no silent singleton fallback')
    k = min(5, count) if cv else 1
    validation_groups = max(1, min(count-1, math.floor(.2*count+.5)))
    fractions = [1/k]*k if cv else [(count-validation_groups)/count, validation_groups/count]
    assigned = namespace['stratify'](dict(features), fractions, seed=42)
    folds = []
    for index in range(k):
        val_index = index if cv else 1
        tr = [m['entity_id'] for m in members if assigned[m['group_id']] != val_index]
        va = [m['entity_id'] for m in members if assigned[m['group_id']] == val_index]
        folds.append({'fold_id': f'fold_{index+1}' if cv else 'holdout',
                      'train_entity_ids': tr, 'validation_entity_ids': va,
                      'train_source_counts': dict(collections.Counter(lookup[e]['source_type'] for e in tr)),
                      'validation_source_counts': dict(collections.Counter(lookup[e]['source_type'] for e in va)),
                      'validation_fraction': len(va)/len(members)})
    return folds


def prepare_job(source_job, lookup):
    """Project the approved v2 pool to the legacy recipe, without changing its files."""
    job = copy.deepcopy(source_job)
    obj = read(ROOT / job['input_path'])
    members = obj['members']
    api = job['task'] == 'api_classification'
    effective = sorted([m for m in members if not api or
                        (m['target_labels'] and lookup[m['entity_id']]['description'].strip())],
                       key=lambda m: m['entity_id'])
    ids = [m['entity_id'] for m in effective]
    require(ids and len(ids) == len(set(ids)), 'Empty/duplicate member pool: ' + job['uid'])
    targets = {m['entity_id']: m['target_labels'] for m in effective}
    labels = job['output_labels']
    require(set(labels) == {v for m in effective for v in m['target_labels']}, 'Effective labels differ')
    folds = []
    if api and len(ids) == 1:
        method = 'singleton_3epoch'
    elif api and len(ids) < 20 and len(labels) > 1:
        method = 'group_api_cv'
        folds = group_folds(effective, lookup, labels, cv=True)
    else:
        method = 'group_api_holdout' if api else 'group_category_holdout'
        folds = group_folds(effective, lookup, labels, cv=False)
    for f in folds:
        require(f['train_entity_ids'] and f['validation_entity_ids'], 'Empty legacy partition: ' + job['uid'])
        require(not set(f['train_entity_ids']) & set(f['validation_entity_ids']), 'Entity overlap')
        require(set(f['train_entity_ids']) | set(f['validation_entity_ids']) == set(ids), 'Incomplete partition')
        tr_groups = {lookup[e]['group_id'] for e in f['train_entity_ids']}
        va_groups = {lookup[e]['group_id'] for e in f['validation_entity_ids']}
        f['overlapping_group_count'] = len(tr_groups & va_groups)
        require(f['overlapping_group_count'] == 0, 'Group leakage')
        f['train_missing_labels'] = sorted(set(labels)-{z for e in f['train_entity_ids'] for z in targets[e]})
    if method == 'group_api_cv':
        require(collections.Counter(e for f in folds for e in f['validation_entity_ids']) == collections.Counter(ids),
                'CV validation coverage differs')
    final_ids = ids if method in ['group_api_cv', 'singleton_3epoch'] else folds[0]['train_entity_ids']
    weight_ids = ids if not api else final_ids
    weight_targets = [targets[e] for e in weight_ids]
    zero_labels = [z for z in labels if all(z in t for t in weight_targets)]
    job.update(method=method, selection_enabled=method == 'group_api_cv',
               fold_ids=[f['fold_id'] for f in folds], folds=folds, input_entity_ids=ids,
               excluded_empty_target_or_description=len(members)-len(ids),
               final_train_entity_ids=final_ids, zero_weight_labels=zero_labels,
               learning_rates=[2e-5, 3e-5] if method == 'group_api_cv' else [2e-5],
               selection_runs=2 * len(folds) if method == 'group_api_cv' else 0,
               planned_fits=2 * len(folds) + 1 if method == 'group_api_cv' else 1,
               ratios=[0], ratio_files={})
    return job


def choose_cv(rows):
    candidates = []
    for lr in [2e-5, 3e-5]:
        group = [r for r in rows if r['learning_rate'] == lr]
        require(group and all(math.isfinite(r[k]) for r in group for k in ['validation_loss', 'micro_f1']),
                'Incomplete/nonfinite CV results')
        candidates.append({'learning_rate': lr,
                           'mean_metrics': {k: statistics.mean(r[k] for r in group)
                                            for k in ['validation_loss', 'micro_f1']}})
    return sorted(candidates, key=lambda r: (r['mean_metrics']['validation_loss'], -r['mean_metrics']['micro_f1']))[0]


def source_hashes(jobs):
    paths = {Path(__file__).resolve(), HERE / 'run_all_training.py', OLD_API, OLD_CATEGORY, RECORDS, GROUP_ALLOCATOR, SOURCE_MANIFEST,
             ROOT / 'data/hierarchical_api_selection/classifier_cv_v1/manifests/classifier_manifest.json',
             ROOT / 'data/hierarchical_api_selection/api_negative_sampling_v2/manifests/classifier_manifest.json'}
    paths.update(ROOT / 'data/hierarchical_api_selection/group_5fold_v1/manifests' / name
                 for name in ['label_schema.json', 'dataset_manifest.json', 'exclusion_manifest.json'])
    paths.update(ROOT / j['input_path'] for j in jobs)
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def required_space(jobs):
    # Legacy CV weights are transient. Only one final checkpoint per classifier is saved.
    return math.ceil(sum(j['estimated_model_bytes'] for j in jobs) * 1.10) + base.RESERVE_BYTES


def verify_shared_records():
    expected = read(SOURCE_MANIFEST)['input_sha256'][str(RECORDS.relative_to(ROOT))]
    require(sha(RECORDS) == expected, 'Shared source records differ from the formal source manifest')


def runtime_snapshot(device):
    state = base.probe(device)
    state['versions']['iterative-stratification'] = importlib.metadata.version('iterative-stratification')
    return state


def bound_runtime(plan):
    """Outer display metadata must agree with the runtime bound by the fingerprint."""
    expected = plan['identity']['runtime']
    require({k: plan['environment'][k] for k in RUNTIME_FIELDS} == expected,
            'Environment differs from the fingerprint-bound runtime')
    return expected


def build_plan(output, device):
    for k in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONDONTWRITEBYTECODE']:
        os.environ[k] = base.runtime_env()[k]
    for directory, path_key, hash_key in [
        ('classifier_cv_v1', 'artifact_path', 'artifact_sha256'),
        ('api_negative_sampling_v2', 'path', 'sha256'),
    ]:
        data_root = ROOT / 'data/hierarchical_api_selection' / directory
        for entry in read(data_root/'manifests/classifier_manifest.json')['classifiers']:
            if directory == 'classifier_cv_v1' and entry['task'] != 'category_classification':
                continue
            require(sha(data_root/entry[path_key]) == entry[hash_key], 'Source manifest hash differs')
    verify_shared_records()
    lookup = {r['entity_id']: r for r in read(RECORDS)}
    jobs = [prepare_job(j, lookup) for j in original_inventory()]
    state = runtime_snapshot(device)
    exclusion = read(ROOT/'data/hierarchical_api_selection/group_5fold_v1/manifests/exclusion_manifest.json')
    used = {e for j in jobs for e in j['input_entity_ids']}
    require(not used & set(exclusion['fixed_evaluation_entity_ids']), 'Fixed evaluation entities in input')
    require(not {lookup[e]['normalized_text_sha256'] for e in used} & set(exclusion['fixed_evaluation_text_sha256']),
            'Fixed evaluation texts in input')
    identity = {'schema': 4, 'policy': POLICY, 'jobs': jobs, 'device': device, 'output': str(output),
                'input_code_hashes': source_hashes(jobs),
                'numeric_environment': {k: os.environ.get(k) for k in [
                    'CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE',
                    'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']},
                'runtime': {k: state[k] for k in RUNTIME_FIELDS}}
    return {'schema': 4, 'fingerprint': base.digest(identity), 'identity': identity, 'policy': POLICY,
            'jobs': jobs, 'environment': state, 'output': str(output),
            'estimated_all_checkpoint_bytes': sum(j['estimated_model_bytes'] for j in jobs),
            'learning_runs': sum(j['planned_fits'] for j in jobs),
            'method_counts': dict(collections.Counter(j['method'] for j in jobs)),
            'zero_weight_classifier_count': sum(bool(j['zero_weight_labels']) for j in jobs),
            'all_zero_weight_classifier_count': sum(len(j['zero_weight_labels']) == len(j['output_labels']) for j in jobs),
            'overlapping_group_folds': sum(f['overlapping_group_count'] > 0 for j in jobs for f in j['folds']),
            'gpu_warning': 'GB10 capability warning remains; no new full-run/GPU validation yet.'}


def legacy_adamw_class(torch):
    """HF AdamW's original non-fused update, including epsilon before bias correction.

    torch.optim.AdamW with matching eps is not algebraically equivalent here.
    Legacy HF defaults: betas=(.9,.999), eps=1e-6, weight_decay=0, correct_bias=True.
    """
    class LegacyAdamW(torch.optim.Optimizer):
        def __init__(self, params, lr=2e-5):
            super().__init__(params, dict(lr=lr, betas=(.9, .999), eps=1e-6, weight_decay=0., correct_bias=True))

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    require(not grad.is_sparse, 'Legacy AdamW does not support sparse gradients')
                    state = self.state[p]
                    if not state:
                        state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                    avg, sq = state['exp_avg'], state['exp_avg_sq']
                    b1, b2 = group['betas']
                    state['step'] += 1
                    avg.mul_(b1).add_(grad, alpha=1-b1)
                    sq.mul_(b2).addcmul_(grad, grad, value=1-b2)
                    denom = sq.sqrt().add_(group['eps'])
                    step_size = group['lr']
                    if group['correct_bias']:
                        step_size *= math.sqrt(1-b2**state['step']) / (1-b1**state['step'])
                    p.addcdiv_(avg, denom, value=-step_size)
                    if group['weight_decay']:
                        p.add_(p, alpha=-group['lr']*group['weight_decay'])
            return loss
    return LegacyAdamW


def runtime_symbols(api):
    import torch
    import pytorch_lightning as pl
    from transformers import BertModel
    path = OLD_API if api else OLD_CATEGORY
    return legacy_definitions(path, ['TextDataset', 'BertForMultilabelClassification'],
                              {'torch': torch, 'pl': pl, 'Dataset': torch.utils.data.Dataset,
                               'BertModel': BertModel, 'AdamW': legacy_adamw_class(torch)})


def label_weights(ids, targets, labels, api):
    import torch
    vectors = vectors_for(ids, targets, labels)
    counts = torch.tensor(vectors, dtype=torch.float).sum(dim=0)
    weights = (len(ids)-counts) / (counts+1e-6)
    return torch.clamp(weights, max=100.) if api else weights


class LegacyTokenizerCompatibility:
    """Map the removed encode_plus entrypoint to the same modern tokenizer call."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def encode_plus(self, *args, **kwargs):
        if hasattr(self.tokenizer, 'encode_plus'):
            return self.tokenizer.encode_plus(*args, **kwargs)
        return self.tokenizer(*args, **kwargs)


def fit(job, lookup, targets, train_ids, val_ids, weight_ids, lr, epochs, cache, device,
        measure_micro_f1=False):
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping
    from transformers import BertTokenizer
    api = job['task'] == 'api_classification'
    if not api and any(f'/layer_{depth:02d}_' in job['uid'] for depth in [3, 4]):
        torch.set_float32_matmul_precision('high')
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
    symbols = runtime_symbols(api)
    tokenizer = LegacyTokenizerCompatibility(BertTokenizer.from_pretrained(cache, local_files_only=True))
    labels = job['output_labels']
    def dataset(ids):
        return symbols['TextDataset']([lookup[e]['description'].strip() if api else lookup[e]['description'] for e in ids],
                                      vectors_for(ids, targets, labels), tokenizer, max_length=512)
    train_loader = torch.utils.data.DataLoader(dataset(train_ids), batch_size=8, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(dataset(val_ids), batch_size=8, shuffle=False, num_workers=0) if val_ids else None
    weights = label_weights(weight_ids, targets, labels, api)
    model = symbols['BertForMultilabelClassification'](cache, len(labels), weights, lr=lr)
    history = []
    class RecordEpoch(pl.Callback):
        def on_train_epoch_end(self, trainer, module):
            row = {'epoch': int(trainer.current_epoch)+1}
            for key in ['train_loss', 'val_loss']:
                value = trainer.callback_metrics.get(key)
                if value is not None:
                    row[key] = float(value.detach().cpu())
                    require(math.isfinite(row[key]), 'Nonfinite ' + key)
            history.append(row)
            print(base.canonical({'uid': job['uid'], 'lr': lr, **row}), flush=True)
    callbacks = [RecordEpoch()]
    if val_ids:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=3, mode='min', min_delta=0.0))
    print(f'[FIT] {job["uid"]} train={len(train_ids)} validation={len(val_ids)} lr={lr} max_epochs={epochs}', flush=True)
    sanity_steps = 2 if api or '/layer_01_' in job['uid'] or '/layer_02_' in job['uid'] else 0
    trainer = pl.Trainer(max_epochs=epochs, accelerator='gpu', devices=[int(device.split(':')[1])],
                         callbacks=callbacks, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=sanity_steps if val_ids else 0)
    trainer.fit(model, train_loader, val_loader)
    require(1 <= len(history) <= epochs, 'Incomplete fit history')
    result = {'learning_rate': lr, 'actual_epochs': len(history), 'history': history,
              'train_entity_ids': train_ids, 'validation_entity_ids': val_ids,
              'weight_entity_ids': weight_ids, 'pos_weight': weights.tolist(),
              'best_weights_restored': False}
    if val_ids:
        result['validation_loss'] = float(trainer.callback_metrics['val_loss'].detach().cpu())
    if val_ids and measure_micro_f1:
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch['input_ids'].to(model.device), batch['attention_mask'].to(model.device))
                pred, true = torch.sigmoid(logits).cpu() >= .5, batch['labels'].bool()
                tp += int((pred & true).sum()); fp += int((pred & ~true).sum()); fn += int((~pred & true).sum())
        result['micro_f1'] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    model = model.cpu().eval()
    return model, result, tokenizer


def verify_fit_record(info, job, targets, train_ids, val_ids, weight_ids, lr, epochs):
    import torch
    require(info['train_entity_ids'] == train_ids and info['validation_entity_ids'] == val_ids,
            'Fit partition differs')
    require(info['weight_entity_ids'] == weight_ids, 'Loss-weight entity IDs differ')
    expected = label_weights(weight_ids, targets, job['output_labels'], job['task'] == 'api_classification')
    actual = torch.tensor(info['pos_weight'], dtype=torch.float32)
    require(actual.shape == expected.shape and torch.equal(actual, expected), 'Loss-weight values differ')
    require(info['learning_rate'] == lr and info['best_weights_restored'] is False, 'Fit settings differ')
    count, history = info['actual_epochs'], info['history']
    require(1 <= count <= epochs and len(history) == count and
            [r['epoch'] for r in history] == list(range(1, count+1)), 'Fit epoch history incomplete')
    best, stale = math.inf, 0
    for index, row in enumerate(history, 1):
        require('train_loss' in row and math.isfinite(row['train_loss']), 'Missing/nonfinite training loss')
        if val_ids:
            require('val_loss' in row and math.isfinite(row['val_loss']), 'Missing/nonfinite validation loss')
            if row['val_loss'] < best:
                best, stale = row['val_loss'], 0
            else:
                stale += 1
            require(stale < 3 or index == count, 'Training continued after Early Stopping')
    if val_ids:
        require(count == epochs or stale >= 3, 'Fit stopped without the declared Early Stopping condition')
        require(info['validation_loss'] == history[-1]['val_loss'], 'Terminal validation loss differs')
    else:
        require(count == epochs, 'Fixed-epoch fit is incomplete')


def validate_result(artifacts, job, chooser=None):
    artifacts = Path(artifacts)
    filenames = ['model_weights.pth', 'run_manifest.json', 'training_results.json',
                 'api_labels.json' if job['task'] == 'api_classification' else 'category_labels.json']
    require(all((artifacts/n).is_file() and not (artifacts/n).is_symlink() for n in filenames), 'Missing/linked artifact')
    manifest, report = read(artifacts / filenames[1]), read(artifacts / filenames[2])
    require(manifest['experiment'] == EXPERIMENT and manifest['policy'] == POLICY, 'Recipe identity differs')
    require(manifest['job'] == job and report['classifier_uid'] == job['uid'], 'Job differs')
    require(read(artifacts / filenames[3]) == job['output_labels'], 'Labels differ')
    require(report['roundtrip_predictions_equal'] is True and report['fixed_evaluation_used'] is False,
            'Missing verification')
    require(report['model_sha256'] == sha(artifacts / filenames[0]), 'Model hash differs')
    final = report['final_training']
    targets = {m['entity_id']: m['target_labels'] for m in read(ROOT/job['input_path'])['members']}
    final_val_ids = job['folds'][0]['validation_entity_ids'] if job['method'] in ['group_api_holdout', 'group_category_holdout'] else []
    final_weight_ids = job['input_entity_ids'] if job['task'] == 'category_classification' else job['final_train_entity_ids']
    verify_fit_record(final, job, targets, job['final_train_entity_ids'], final_val_ids, final_weight_ids,
                      report['selected']['learning_rate'], 3 if job['method'] == 'singleton_3epoch' else 50)
    require(report['zero_weight_labels'] == job['zero_weight_labels'], 'Zero-weight label metadata differs')
    require(final['train_entity_ids'] == job['final_train_entity_ids'] and final['best_weights_restored'] is False,
            'Final training differs')
    require(1 <= final['actual_epochs'] <= 50, 'Invalid epoch count')
    if job['method'] == 'singleton_3epoch':
        require(final['actual_epochs'] == 3 and not final['validation_entity_ids'], 'Singleton exception differs')
    if job['method'] == 'group_api_cv':
        runs = report['cv_runs']
        require(len(runs) == 2*len(job['folds']), 'Incomplete CV')
        for lr in job['learning_rates']:
            require(sorted(r['fold_id'] for r in runs if r['learning_rate'] == lr) == sorted(job['fold_ids']), 'CV coverage differs')
        for row in runs:
            fold = next(f for f in job['folds'] if f['fold_id'] == row['fold_id'])
            require(row['train_entity_ids'] == fold['train_entity_ids'] and row['validation_entity_ids'] == fold['validation_entity_ids'], 'CV partition differs')
            verify_fit_record(row, job, targets, fold['train_entity_ids'], fold['validation_entity_ids'],
                              fold['train_entity_ids'], row['learning_rate'], 50)
            require(math.isfinite(row['micro_f1']) and 0 <= row['micro_f1'] <= 1, 'Invalid CV F1')
        require(final['actual_epochs'] == 50 and not final['validation_entity_ids'], 'CV final fit differs')
        require(report['selected']['learning_rate'] == choose_cv(runs)['learning_rate'], 'CV selection differs')
    elif job['folds']:
        require(final['validation_entity_ids'] == job['folds'][0]['validation_entity_ids'], 'Holdout differs')
    require(report['selected']['epochs'] == final['actual_epochs'], 'Selected epochs differ')
    require(report['selected']['learning_rate'] in job['learning_rates'], 'Learning rate differs')
    require(len(final['history']) == final['actual_epochs'] and
            [r['epoch'] for r in final['history']] == list(range(1, final['actual_epochs']+1)),
            'Epoch history incomplete')
    for row in final['history']:
        require(all(math.isfinite(v) for k, v in row.items() if k != 'epoch'), 'Nonfinite history')
    return {'selected': report['selected'], 'model_bytes': (artifacts/filenames[0]).stat().st_size,
            'artifact_hashes': {n: sha(artifacts/n) for n in filenames}}


def worker(args):
    root = args.output.resolve()
    manifest = read(root / 'run_manifest.json')
    require(manifest['policy'] == POLICY and args.device == manifest['environment']['device'], 'Worker recipe/device differs')
    require({k: os.environ.get(k) for k in manifest['identity']['numeric_environment']} ==
            manifest['identity']['numeric_environment'], 'Worker numeric environment differs')
    job = next(j for j in manifest['jobs'] if j['uid'] == args._worker)
    attempt = args._attempt.resolve()
    require(attempt.parent == base.managed_directory(root, job['uid']).resolve()
            and attempt.name.startswith('attempt_') and attempt.is_dir(), 'Unsafe worker path')
    for relative, digest in manifest['identity']['input_code_hashes'].items():
        require(sha(ROOT/relative) == digest, 'Input/code changed mid-run: ' + relative)
    expected_runtime = bound_runtime(manifest)
    current_runtime = runtime_snapshot(args.device)
    require({k: current_runtime[k] for k in RUNTIME_FIELDS} == expected_runtime,
            'Worker Python/dependencies/pretrained runtime changed')
    cache = expected_runtime['cache_path']
    artifacts = attempt / 'artifacts'
    artifacts.mkdir(exist_ok=False)
    base.exclusive(artifacts/'run_manifest.json', {'experiment': EXPERIMENT, 'policy': POLICY, 'job': job})
    lookup = {r['entity_id']: r for r in read(RECORDS)}
    obj = read(ROOT/job['input_path'])
    targets = {m['entity_id']: m['target_labels'] for m in obj['members']}
    runs = []
    method = job['method']
    lr = 2e-5
    if method == 'group_api_cv':
        for rate in job['learning_rates']:
            for fold in job['folds']:
                model, info, _ = fit(job, lookup, targets, fold['train_entity_ids'], fold['validation_entity_ids'],
                                     fold['train_entity_ids'], rate, 50, cache, args.device, measure_micro_f1=True)
                runs.append({'fold_id': fold['fold_id'], **info})
                del model
        lr = choose_cv(runs)['learning_rate']
    final_ids = job['final_train_entity_ids']
    val_ids = job['folds'][0]['validation_entity_ids'] if method in ['group_api_holdout', 'group_category_holdout'] else []
    weight_ids = job['input_entity_ids'] if job['task'] == 'category_classification' else final_ids
    model, info, tokenizer = fit(job, lookup, targets, final_ids, val_ids, weight_ids, lr,
                                 3 if method == 'singleton_3epoch' else 50, cache, args.device)
    import torch
    state = {k: v for k, v in model.state_dict().items() if 'loss_fn' not in k}
    with (artifacts/'model_weights.pth').open('xb') as stream:
        torch.save(state, stream)
    label_name = 'api_labels.json' if job['task'] == 'api_classification' else 'category_labels.json'
    base.exclusive(artifacts/label_name, job['output_labels'])
    symbols = runtime_symbols(job['task'] == 'api_classification')
    reloaded = symbols['BertForMultilabelClassification'](cache, len(job['output_labels']), None, lr=lr)
    # pos_weight=None registers no loss buffer, so bare bert/classifier weights load strictly.
    reloaded.load_state_dict(torch.load(artifacts/'model_weights.pth', map_location='cpu', weights_only=True), strict=True)
    reloaded.eval()
    encoded = tokenizer(lookup[final_ids[0]]['description'], return_tensors='pt', max_length=32,
                        truncation=True, return_token_type_ids=False)
    with torch.no_grad():
        before = model(encoded['input_ids'], encoded['attention_mask'])
        after = reloaded(encoded['input_ids'], encoded['attention_mask'])
    require(torch.equal(before, after), 'Saved/reloaded logits differ')
    selected = {'learning_rate': lr, 'epochs': info['actual_epochs'], 'ratio': 0,
                'origin': 'group CV terminal loss selection' if method == 'group_api_cv' else method}
    report = {'classifier_uid': job['uid'], 'experiment': EXPERIMENT, 'fixed_evaluation_used': False,
              'cv_runs': runs, 'selected': selected, 'final_training': info,
              'zero_weight_labels': job['zero_weight_labels'], 'roundtrip_predictions_equal': True,
              'model_sha256': sha(artifacts/'model_weights.pth')}
    base.exclusive(artifacts/'training_results.json', report)
    validate_result(artifacts, job)


# Use the existing lock, subprocess, interruption, attempt and completion lifecycle.
# This is a private module instance: the v1/v2 launchers and sources are untouched.
base.__file__ = str(Path(__file__).resolve())
base.engine = lambda: sys.modules[__name__]
base.validate_result = validate_result
base.required_space = required_space
choose_config = choose_cv  # Existing lifecycle passes this through; our validator uses choose_cv directly.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--plan-output', type=Path)
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--_worker', help=argparse.SUPPRESS)
    parser.add_argument('--_attempt', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(args.max_attempts > 0, 'Attempt count must be positive')
    if args._worker:
        require(args.run and args._attempt is not None, 'Invalid worker invocation')
        worker(args)
        return
    output = args.output.resolve()
    require(output.is_relative_to(ROOT/'results/hierarchical_api_selection') and output != ROOT/'results/hierarchical_api_selection', 'Dedicated output required')
    require(output not in [base.DEFAULT_OUTPUT, ROOT/'results/hierarchical_api_selection/phase4_all_training_v2'], 'Existing v1/v2 output forbidden')
    plan = build_plan(output, args.device)
    done = {}
    if output.exists():
        require((output/'run_manifest.json').is_file() and read(output/'run_manifest.json')['fingerprint'] == plan['fingerprint'], 'Existing output differs; use a new directory')
        for job in plan['jobs']:
            c = base.completion(output, job, plan['fingerprint'], choose_cv)
            if c:
                done[job['uid']] = c
    space = base.check_space(output, [j for j in plan['jobs'] if j['uid'] not in done])
    if args.plan_output:
        base.exclusive(args.plan_output, {**plan, 'initial_disk_check': space})
    print(base.canonical({'experiment': EXPERIMENT, 'classifiers': len(plan['jobs']),
                          'fits': plan['learning_runs'], 'methods': plan['method_counts'],
                          'zero_weight_classifiers': plan['zero_weight_classifier_count'],
                          'all_zero_weight_classifiers': plan['all_zero_weight_classifier_count'],
                          'overlapping_group_folds': plan['overlapping_group_folds'],
                          'checkpoint_bytes': plan['estimated_all_checkpoint_bytes'],
                          'disk': space, 'output': str(output), 'verified_completed': len(done),
                          'gpu': plan['environment']['gpu_name']}), flush=True)
    require(plan['environment']['available'], 'CUDA unavailable')
    if not args.run:
        print('DRY-RUN: no model constructed, training or output directory creation.', flush=True)
        return
    base.run_plan(plan, args.max_attempts)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted; artifacts retained. Resume with the identical command.', file=sys.stderr)
        sys.exit(130)

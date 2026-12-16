"""Phase 4 v2 policy/data/launcher tests. No BERT model is constructed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'scripts/hierarchical_api_selection/run_all_training_fast_v2.py'
spec = importlib.util.spec_from_file_location('phase4_fast_v2_launcher_test', SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
engine = launcher.engine()


class FastV2DataAndPolicyTests(unittest.TestCase):
    def test_inventory_and_learning_run_counts(self):
        jobs = launcher.enumerate_jobs()
        self.assertEqual(len(jobs), 805)
        self.assertEqual(len({job['uid'] for job in jobs}), 805)
        api = [job for job in jobs if job['task'] == 'api_classification']
        category = [job for job in jobs if job['task'] == 'category_classification']
        self.assertEqual(len(api), 152)
        self.assertEqual(len(category), 653)
        self.assertEqual(sum(job['selection_runs'] for job in api), 639)
        self.assertEqual(sum(job['selection_runs'] for job in category), 661)
        self.assertEqual(639 + 661 + 805, 2105)
        self.assertEqual({method: sum(job['method'] == method for job in api)
                          for method in ['kfold', 'holdout', 'fixed_config']},
                         {'kfold': 50, 'holdout': 47, 'fixed_config': 55})

    def test_api_overlay_changes_only_validation_and_is_shared_by_ratios(self):
        uid = 'api_classification/category_bitcoin'
        _, actual, _, _ = engine.load_classifier(uid, launcher.P3)
        entry = next(row for row in launcher.read(launcher.P3 / 'manifests/classifier_manifest.json')['classifiers']
                     if row['classifier_uid'] == uid)
        original = {int(ratio): launcher.read(launcher.P3 / value['path'])
                    for ratio, value in entry['ratios'].items()}
        _, overlay = engine.validation_record(uid)
        selected = {fold['fold_id']: fold['selected_validation_entity_ids'] for fold in overlay['folds']}
        reference_validation = None
        for ratio in [1, 3, 5]:
            self.assertEqual(actual[ratio]['final_training'], original[ratio]['final_training'])
            self.assertEqual([fold['train_entity_ids'] for fold in actual[ratio]['folds']],
                             [fold['train_entity_ids'] for fold in original[ratio]['folds']])
            validation = [fold['validation_entity_ids'] for fold in actual[ratio]['folds']]
            self.assertEqual(validation,
                             [selected[fold['fold_id']] for fold in original[ratio]['folds']])
            if reference_validation is None:
                reference_validation = validation
            self.assertEqual(validation, reference_validation)

    def test_category_split_is_not_reduced(self):
        job = next(job for job in launcher.enumerate_jobs()
                   if job['task'] == 'category_classification')
        obj, ratios, _, _ = engine.load_classifier(job['uid'], launcher.P3)
        self.assertEqual(ratios[0]['folds'], [
            {'fold_id': fold['fold_id'], 'train_entity_ids': fold['train_entity_ids'],
             'validation_entity_ids': fold['validation_entity_ids']}
            for fold in obj['partition']['folds']])
        self.assertEqual(ratios[0]['final_training']['train_entity_ids'],
                         [row['entity_id'] for row in obj['members']])

    def test_only_fixed_learning_rate_is_accepted(self):
        self.assertEqual(engine.POLICY['learning_rates'], [2e-5])
        rows = [{'ratio': 1, 'learning_rate': 2e-5, 'fold_id': 'fold_01',
                 'best_epoch': 3, 'validation_loss': .2, 'precision': .5,
                 'recall': .5, 'micro_f1': .5}]
        self.assertEqual(engine.choose_config(rows, ['fold_01'])['learning_rate'], 2e-5)
        bad = [dict(rows[0], learning_rate=3e-5)]
        with self.assertRaisesRegex(ValueError, 'learning rate'):
            engine.choose_config(bad, ['fold_01'])


class FastV2CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def artifacts(self, learning_rate=2e-5):
        job = {'uid': 'category_classification/example/root',
               'task': 'category_classification', 'method': 'holdout',
               'selection_enabled': True, 'fold_ids': ['fold_01'],
               'output_labels': ['x', 'y'], 'ratios': [0]}
        directory = self.root / 'artifacts'
        directory.mkdir()
        (directory / 'model_weights.pth').write_bytes(b'v2 synthetic model fixture')
        launcher.exclusive(directory / 'category_labels.json', job['output_labels'])
        manifest = {
            'classifier_uid': job['uid'], 'output_labels': job['output_labels'],
            'policy': engine.POLICY, 'production_training': True, 'smoke_only': False,
            'selection_complete': True, 'maximum_length': 512, 'batch_size': 8,
            'maximum_epochs': 50, 'fixed_evaluation_used': False,
            'phase4_experiment_id': launcher.EXPERIMENT_ID,
            'learning_rate_candidates': [2e-5],
            'api_validation_reduction_applied': False,
            'validation_overlay_path': None, 'validation_overlay_sha256': None,
        }
        launcher.exclusive(directory / 'run_manifest.json', manifest)
        row = {'ratio': 0, 'learning_rate': learning_rate, 'fold_id': 'fold_01',
               'best_epoch': 3, 'validation_loss': .2, 'precision': .5,
               'recall': .5, 'micro_f1': .5}
        selected = ({'ratio': 0, 'learning_rate': learning_rate, 'epochs': 3}
                    if learning_rate != 2e-5 else engine.choose_config([row], ['fold_01'], job['task']))
        report = {
            'classifier_uid': job['uid'], 'phase4_experiment_id': launcher.EXPERIMENT_ID,
            'learning_rate_candidates': [2e-5], 'smoke_only': False,
            'complete_production_selection': True, 'fixed_evaluation_used': False,
            'roundtrip_predictions_equal': True,
            'legacy_inference_strict_load_and_logits_equal': True,
            'single_output_sigmoid_shape': [1, 2], 'selection_performed': True,
            'selected': selected, 'folds_tested': ['fold_01'], 'results': [row],
            'runs': [{**row, 'train_entity_ids': ['a', 'b'],
                      'validation_entity_ids': ['c']}],
            'final_training': {'train_entity_ids': ['a', 'b', 'c'],
                               'actual_epochs': 3, 'fresh_initialization': True,
                               'uses_previous_fold_weights': False},
            'model_sha256': launcher.sha(directory / 'model_weights.pth'),
        }
        launcher.exclusive(directory / 'training_results.json', report)
        source = {0: {'folds': [{'fold_id': 'fold_01', 'train_entity_ids': ['a', 'b'],
                                'validation_entity_ids': ['c']}],
                      'final_training': {'train_entity_ids': ['a', 'b', 'c']}}}
        return directory, job, source

    def test_v2_completion_accepts_fixed_lr_artifact(self):
        directory, job, source = self.artifacts()
        with patch.object(launcher, 'source_sets', return_value=source):
            verified = launcher.validate_result(directory, job, engine.choose_config)
        self.assertEqual(verified['selected']['learning_rate'], 2e-5)

    def test_v2_completion_rejects_other_lr(self):
        directory, job, source = self.artifacts(3e-5)
        with patch.object(launcher, 'source_sets', return_value=source):
            with self.assertRaises(ValueError):
                launcher.validate_result(directory, job, engine.choose_config)

    def test_v1_management_implementation_is_reused(self):
        for name in ['atomic', 'completion', 'launch_child', 'stop_child', 'run_plan']:
            self.assertIs(getattr(launcher, name), getattr(launcher._base, name))
        self.assertNotEqual(launcher.DEFAULT_OUTPUT, launcher._base.ROOT /
                            'results/hierarchical_api_selection/phase4_all_training_v1')


if __name__ == '__main__':
    unittest.main()

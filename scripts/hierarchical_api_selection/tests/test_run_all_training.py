"""Orchestration/resume tests with synthetic files. No BERT training is invoked."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'run_all_training.py'
spec = importlib.util.spec_from_file_location('all_training_launcher', SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
eng = launcher.engine()


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.root_patch = patch.object(launcher, 'ROOT', self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def fixture(self, uid='category_classification/example/root', fixed=False):
        kind = 'api_classification' if fixed else 'category_classification'
        if fixed:
            uid = 'api_classification/example'
        source = self.root / (uid.replace('/', '_') + '.json')
        fold = {'fold_id': 'fold_01', 'train_entity_ids': ['a', 'b'], 'validation_entity_ids': ['c']}
        launcher.exclusive(source, {'members': [{'entity_id': x} for x in ['a', 'b', 'c']], 'partition': {'folds': [fold]}})
        ratio_files = {}
        if fixed:
            for ratio in [1, 3, 5]:
                p = self.root / f'ratio_{ratio}.json'
                launcher.exclusive(p, {'folds': [fold], 'final_training': {'train_entity_ids': ['a', 'b', 'c']}})
                ratio_files[str(ratio)] = p.name
        job = {'uid': uid, 'task': kind, 'method': 'fixed_config' if fixed else 'holdout',
               'selection_enabled': not fixed, 'fold_ids': ['fold_01'], 'output_labels': ['x', 'y'],
               'input_path': source.name, 'ratio_files': ratio_files,
               'ratios': [1, 3, 5] if fixed else [0], 'selection_runs': 0 if fixed else 2,
               'estimated_model_bytes': 100}
        return job

    def artifacts(self, directory, job):
        directory.mkdir(parents=True)
        launcher.exclusive(directory / 'run_manifest.json', {
            'classifier_uid': job['uid'], 'output_labels': job['output_labels'], 'policy': eng.POLICY,
            'production_training': True, 'smoke_only': False, 'selection_complete': True,
            'maximum_length': 512, 'batch_size': 8, 'maximum_epochs': 50, 'fixed_evaluation_used': False})
        (directory / 'model_weights.pth').write_bytes(b'synthetic completion-integrity fixture, not a trained model')
        labels_name = 'api_labels.json' if job['task'] == 'api_classification' else 'category_labels.json'
        launcher.exclusive(directory / labels_name, job['output_labels'])
        results = [{'ratio': 0, 'learning_rate': lr, 'fold_id': 'fold_01', 'best_epoch': 2,
                    'validation_loss': loss, 'precision': .5, 'recall': .5, 'micro_f1': .5}
                   for lr, loss in [(2e-5, .2), (3e-5, .3)]] if job['selection_enabled'] else []
        selected = eng.choose_config(results, job['fold_ids'], job['task']) if results else {'ratio': 1, 'learning_rate': 2e-5, 'epochs': 10}
        report = {'classifier_uid': job['uid'], 'smoke_only': False, 'complete_production_selection': True,
                  'fixed_evaluation_used': False, 'roundtrip_predictions_equal': True,
                  'legacy_inference_strict_load_and_logits_equal': True, 'single_output_sigmoid_shape': [1, 2],
                  'selection_performed': job['selection_enabled'], 'selected': selected, 'results': results,
                  'runs': [dict(x, train_entity_ids=['a', 'b'], validation_entity_ids=['c']) for x in results],
                  'folds_tested': job['fold_ids'] if results else [],
                  'final_training': {'train_entity_ids': ['a', 'b', 'c'], 'actual_epochs': selected['epochs'],
                                     'fresh_initialization': True, 'uses_previous_fold_weights': False},
                  'model_sha256': launcher.sha(directory / 'model_weights.pth')}
        launcher.exclusive(directory / 'training_results.json', report)
        return report

    def complete(self, job, fingerprint='version1'):
        root = self.root / 'run'
        attempt = root / 'classifiers' / job['uid'] / 'attempt_0001'
        self.artifacts(attempt / 'artifacts', job)
        check = launcher.validate_result(attempt / 'artifacts', job, eng.choose_config)
        marker = {'uid': job['uid'], 'fingerprint': fingerprint, 'attempt': attempt.name, 'verification': check}
        launcher.exclusive(attempt.parent / 'completed.json', marker)
        return root, attempt, marker

    def test_complete_and_fixed_config_are_verified(self):
        for fixed in [False, True]:
            with self.subTest(fixed=fixed):
                job = self.fixture(fixed=fixed)
                root, attempt, marker = self.complete(job)
                self.assertEqual(launcher.completion(root, job, 'version1', eng.choose_config), marker)

    def test_checkpoint_alone_and_missing_marker_are_not_complete(self):
        job = self.fixture()
        root = self.root / 'run'
        directory = root / 'classifiers' / job['uid']
        attempt = launcher.next_attempt(directory, 3)
        (attempt / 'model_weights.pth').write_bytes(b'partial')
        self.assertIsNone(launcher.completion(root, job, 'version1', eng.choose_config))
        self.assertEqual(launcher.next_attempt(directory, 3).name, 'attempt_0002')
        self.assertEqual((attempt / 'model_weights.pth').read_bytes(), b'partial')

    def test_tampered_model_is_rejected_without_overwrite(self):
        job = self.fixture()
        root, attempt, _ = self.complete(job)
        model = attempt / 'artifacts/model_weights.pth'
        model.write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'hash'):
            launcher.completion(root, job, 'version1', eng.choose_config)
        self.assertEqual(model.read_bytes(), b'corrupted')

    def test_wrong_label_order_is_rejected(self):
        job = self.fixture()
        root, attempt, _ = self.complete(job)
        (attempt / 'artifacts/category_labels.json').write_text('["y", "x"]')
        with self.assertRaisesRegex(ValueError, 'label'):
            launcher.completion(root, job, 'version1', eng.choose_config)

    def test_changed_fingerprint_is_rejected(self):
        job = self.fixture()
        root, _, _ = self.complete(job)
        with self.assertRaisesRegex(ValueError, 'identity'):
            launcher.completion(root, job, 'version2', eng.choose_config)

    def test_invalid_selection_or_final_data_is_rejected(self):
        job = self.fixture()
        for name in ['missing_fold', 'wrong_lr', 'partial_final', 'smoke']:
            with self.subTest(name=name):
                out = self.root / name
                report = self.artifacts(out, job)
                if name == 'missing_fold':
                    report['results'].pop()
                elif name == 'wrong_lr':
                    report['selected']['learning_rate'] = 3e-5
                elif name == 'partial_final':
                    report['final_training']['train_entity_ids'] = ['a', 'b']
                else:
                    report['smoke_only'] = True
                (out / 'training_results.json').write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    launcher.validate_result(out, job, eng.choose_config)

    def test_capacity_and_attempt_limits(self):
        job = self.fixture()
        with patch.object(launcher.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=1)):
            with self.assertRaisesRegex(ValueError, 'capacity'):
                launcher.check_space(self.root, [job])
        self.assertGreater(launcher.required_space([job]), launcher.RESERVE_BYTES)
        directory = self.root / 'attempts'
        launcher.next_attempt(directory, 1)
        with self.assertRaisesRegex(ValueError, 'Attempt limit'):
            launcher.next_attempt(directory, 1)

    def test_existing_unmanaged_output_and_changed_manifest_are_preserved(self):
        root = self.root / 'run'
        root.mkdir()
        (root / 'existing').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'not managed'):
            launcher.initialize(root, {'fingerprint': 'a'})
        launcher.exclusive(root / 'run_manifest.json', {'fingerprint': 'a'})
        with self.assertRaisesRegex(ValueError, 'changed'):
            launcher.initialize(root, {'fingerprint': 'b'})
        self.assertEqual((root / 'existing').read_text(), 'keep')

    def test_lock_prevents_concurrent_launchers(self):
        with launcher.run_lock(self.root):
            with self.assertRaisesRegex(ValueError, 'Another launcher'):
                with launcher.run_lock(self.root):
                    pass

    def test_symlink_classifier_directory_is_rejected(self):
        root = self.root / 'run'
        root.mkdir()
        (root / 'classifiers').symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            launcher.managed_directory(root, 'category_classification/example/root')

    def test_worker_delegates_both_tasks_without_changing_training_arguments(self):
        for fixed in [False, True]:
            with self.subTest(fixed=fixed):
                job = self.fixture(fixed=fixed)
                root = self.root / ('worker_api' if fixed else 'worker_category')
                attempt = root / 'classifiers' / job['uid'] / 'attempt_0001'
                attempt.mkdir(parents=True)
                script = self.root / 'fake_launcher.py'
                script.write_text('synthetic worker test')
                manifest = {'jobs': [job], 'environment': {'device': 'cuda:0', 'cache_path': str(self.root), 'cache_hashes': {}},
                            'identity': {'input_code_hashes': {script.name: launcher.sha(script)}}}
                launcher.exclusive(root / 'run_manifest.json', manifest)
                original = lambda *a, **k: None
                fake = types.SimpleNamespace(train_one=original, run=unittest.mock.Mock())
                args = types.SimpleNamespace(output=root, _worker=job['uid'], _attempt=attempt, device='cuda:0')
                with patch.object(launcher, 'engine', return_value=fake), patch.object(launcher, '__file__', str(script)):
                    launcher.worker(args)
                fake.run.assert_called_once_with(job['uid'], attempt / 'artifacts', dataset=launcher.P3,
                                                 device='cuda:0', smoke=False, ratios_requested=None)
                self.assertIs(fake.train_one, original)
                self.assertFalse((attempt / 'artifacts').exists())

    def test_failure_then_resume_skips_success_and_keeps_partial_attempt(self):
        first = self.fixture('category_classification/a/root')
        second = self.fixture('category_classification/b/root')
        root = self.root / 'run'
        plan = {'fingerprint': 'version1', 'jobs': [first, second], 'output': str(root)}
        calls = []
        def child(root, job, attempt, plan):
            calls.append(job['uid'])
            if job is second and attempt.name == 'attempt_0001':
                return 1
            self.artifacts(attempt / 'artifacts', job)
            return 0
        with patch.object(launcher, 'launch_child', side_effect=child), patch.object(launcher, 'check_space'), patch('sys.stdout', new=io.StringIO()):
            with self.assertRaises(ValueError):
                launcher.run_plan(plan, 3)
            self.assertEqual(launcher.read(root / 'progress.json')['completed'], 1)
            success = root / 'classifiers' / first['uid'] / 'completed.json'
            old = success.read_bytes()
            launcher.run_plan(plan, 3)
            self.assertEqual(success.read_bytes(), old)
        self.assertEqual(calls, [first['uid'], second['uid'], second['uid']])
        self.assertTrue((root / 'classifiers' / second['uid'] / 'attempt_0001/failure.json').exists())
        self.assertEqual(launcher.read(root / 'progress.json')['state'], 'complete')

    def test_keyboard_interrupt_retains_attempt_and_progress(self):
        job = self.fixture()
        root = self.root / 'run'
        plan = {'fingerprint': 'version1', 'jobs': [job], 'output': str(root)}
        with patch.object(launcher, 'launch_child', side_effect=KeyboardInterrupt), patch.object(launcher, 'check_space'), patch('sys.stdout', new=io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                launcher.run_plan(plan, 3)
        self.assertEqual(launcher.read(root / 'progress.json')['state'], 'interrupted')
        self.assertTrue((root / 'classifiers' / job['uid'] / 'attempt_0001/failure.json').exists())

    def test_default_mode_never_calls_run(self):
        job = self.fixture()
        plan = {'fingerprint': 'version1', 'jobs': [job], 'environment': {'gpu_name': 'test', 'available': True},
                'estimated_all_checkpoint_bytes': 1, 'gpu_warning': 'test warning'}
        target = self.root / 'results/hierarchical_api_selection/new_run'
        with patch.object(launcher, 'build_plan', return_value=plan), patch.object(launcher, 'check_space'), patch.object(launcher, 'run_plan') as run, patch('sys.stdout', new=io.StringIO()):
            launcher.main(['--output', str(target)])
            run.assert_not_called()

    def test_internal_worker_requires_explicit_run(self):
        with self.assertRaisesRegex(ValueError, 'explicit --run'):
            launcher.main(['--_worker', 'example'])


class ActualInventoryTests(unittest.TestCase):
    def test_official_805_inventory_and_3405_fits_without_training(self):
        jobs = launcher.enumerate_jobs()
        self.assertEqual(len(jobs), 805)
        self.assertEqual(len({j['uid'] for j in jobs}), 805)
        self.assertEqual(sum(j['selection_runs'] for j in jobs), 2600)
        self.assertEqual([j['uid'] for j in jobs[:152]], sorted(j['uid'] for j in jobs[:152]))


if __name__ == '__main__':
    unittest.main()

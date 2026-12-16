"""Registry checks and synthetic fixed-evaluation workflow; no GPU/model inference."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT/'scripts/inference/run_legacy_v1_group_hierarchy_evaluation.py'
spec = importlib.util.spec_from_file_location('legacy_group_eval_tests_target', SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class EmptyPredictor:
    """Deliberately synthetic predictions; scores are not model performance."""
    def __init__(self, *args, **kwargs):
        pass
    def predict(self, uid, indices):
        return {index: [] for index in indices}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        entries = module.read(module.evaluation.P2/'manifests/classifier_manifest.json')['classifiers']
        self.definitions = {r['classifier_uid']: r for r in entries}

    def registry_fixture(self):
        root = self.root/'models'
        root.mkdir()
        jobs, rows = [], []
        for uid, definition in self.definitions.items():
            job = {'uid':uid,'task':definition['task'],'output_labels':definition['output_labels']}
            relative = Path('classifiers')/uid/'attempt_0001/artifacts/model_weights.pth'
            path = root/relative
            path.parent.mkdir(parents=True)
            path.write_bytes(b'synthetic-checkpoint')
            (path.parent/'training_results.json').write_text(json.dumps(
                {'experiment':module.EXPERIMENT_ID,'model_sha256':module.sha(path)}))
            jobs.append(job)
            rows.append({'uid':uid,'status':'completed','model':str(relative)})
        runtime={'python':'fixture-python','executable':'fixture-executable','versions':{},
                 'cuda_runtime':None,'cache_path':str(root),'cache_hashes':{}}
        identity = {'policy':module.trainer.POLICY,'output':str(root),'input_code_hashes':{},'runtime':runtime}
        fingerprint = module.trainer.base.digest(identity)
        plan = {'identity':identity,'fingerprint':fingerprint,'policy':module.trainer.POLICY,
                'jobs':jobs,'environment':runtime}
        for name, data in [('run_manifest.json',plan),
                           ('progress.json',{'state':'complete','completed':805,'error':None,'fingerprint':fingerprint}),
                           ('summary.json',{'state':'complete','completed':805,'classifiers':rows}),
                           ('all_completed.json',{'count':805,'fingerprint':fingerprint})]:
            (root/name).write_text(json.dumps(data))
        return root

    def test_registry_delegates_semantic_checks_for_every_model_and_binds_paths(self):
        root = self.registry_fixture()
        with patch.object(module.trainer.base,'completion',return_value={'attempt':'attempt_0001'}) as complete:
            registry = module.load_registry(root)
            self.assertEqual(complete.call_count,805)
            self.assertEqual(len(registry['artifacts']),805)
            module.evaluation.category_indexes(registry)
            summary = module.read(root/'summary.json')
            summary['classifiers'][0]['model'] = 'wrong/model_weights.pth'
            (root/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError,'checkpoint path'):
                module.load_registry(root)

    def test_registry_rejects_incomplete_training_and_wrong_policy(self):
        root = self.registry_fixture()
        progress = module.read(root/'progress.json');progress['state']='running'
        (root/'progress.json').write_text(json.dumps(progress))
        with self.assertRaisesRegex(ValueError,'completed'):
            module.load_registry(root)
        progress['state']='complete';(root/'progress.json').write_text(json.dumps(progress))
        plan = module.read(root/'run_manifest.json');plan['policy']={'experiment':'old-v2'}
        (root/'run_manifest.json').write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,'experiment/policy'):
            module.load_registry(root)

    def test_registry_rejects_cache_metadata_not_bound_to_training_identity(self):
        root=self.registry_fixture()
        alternative=self.root/'different-cache';alternative.mkdir()
        (alternative/'vocab.txt').write_text('different vocabulary')
        plan=module.read(root/'run_manifest.json')
        plan['environment']['cache_path']=str(alternative)
        plan['environment']['cache_hashes']={'vocab.txt':module.sha(alternative/'vocab.txt')}
        (root/'run_manifest.json').write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,'fingerprint-bound runtime'):
            module.load_registry(root)

    def test_fixed_split_rejects_membership_changes_but_allows_an_identical_copy(self):
        copied=self.root/'split';copied.mkdir()
        source=module.evaluation.DEFAULT_SPLIT_DIR/'manifest.json'
        target=copied/'manifest.json';target.write_bytes(source.read_bytes())
        self.assertEqual(module.load_fixed_split(copied),module.read(source))
        manifest=module.read(target)
        va,te=manifest['splits']['validation']['keys'],manifest['splits']['test']['keys']
        va[0],te[0]=te[0],va[0]
        target.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'approved Validation100/Test236'):
            module.load_fixed_split(copied)

    def test_prediction_cache_checks_payload_without_loading_a_model(self):
        uid='api_classification/cache'
        predictor=module.VerifiedPredictor({'artifacts':{uid:{'labels':['api-a'],'model_sha256':'model'}}},
                                           ['text'],['key'],self.root,'cpu',8,'run')
        path=predictor._cache_path(uid);path.parent.mkdir(parents=True)
        valid={'schema_version':1,'fingerprint':'run','classifier_uid':uid,'model_sha256':'model',
               'output_labels':['api-a'],'threshold':.5,'threshold_comparison':'>=',
               'entity_indices':[0],'entity_keys':['key'],'probabilities':{'0':[.9]},'predictions':{'0':['api-a']}}
        path.write_text(json.dumps(valid))
        with patch.object(predictor,'_imports',side_effect=AssertionError('No model import allowed')):
            self.assertEqual(predictor.predict(uid,[0]),{0:['api-a']})
            cases=[('predictions',{'0':['api-b']}),('predictions',{'0':[]}),
                   ('probabilities',{'0':[float('nan')]}),('probabilities',{'0':[1.1]}),
                   ('probabilities',{'0':[]}),('probabilities',{'1':[.9]}),
                   ('entity_keys',['other']),('threshold',.7),('model_sha256','other')]
            for field,value in cases:
                broken={**valid,field:value};path.write_text(json.dumps(broken));before=path.read_bytes()
                with self.assertRaises(ValueError):predictor.predict(uid,[0])
                self.assertEqual(path.read_bytes(),before)
    def test_missing_training_is_read_only_and_all_test_override_is_rejected(self):
        output = self.root/'no-output'
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            status = module.main(['--split','validation','--model-root',str(self.root/'missing'),'--output',str(output)])
        self.assertEqual(status,1)
        self.assertFalse(output.exists())
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            module.main(['--split','test','--output',str(output),'--all-test-patterns'])
        with self.assertRaisesRegex(ValueError,'Only the Validation-selected'):
            module.only_selected_test(module.evaluation.load_patterns(),'unused',True)

    def test_identity_binds_reused_implementation_files(self):
        identity = {'experiment_id':module.EXPERIMENT_ID,'evaluator_sha256':module.sha(SCRIPT)}
        fingerprint = module.bind_evaluation_identity(identity)
        self.assertEqual(identity['implementation_sha256'],module.dependency_hashes())
        self.assertEqual(fingerprint,module.original_digest(identity))

    def test_runtime_changes_change_the_resume_fingerprint(self):
        prototype={'experiment_id':module.EXPERIMENT_ID,'evaluator_sha256':module.sha(SCRIPT),'device':'cpu'}
        runtime={'python':'A','versions':{'torch':'A'},'cuda_runtime':'A','gpu_inventory':['driver-A'],
                 'environment':{'CUBLAS_WORKSPACE_CONFIG':None},'numeric_settings':{'matmul_precision':'highest'}}
        initial=copy.deepcopy(prototype)
        with patch.object(module,'evaluation_runtime',return_value=runtime):
            original=module.bind_evaluation_identity(initial)
            module.require_evaluation_runtime(runtime,'cpu')
        changes=[('python','B'),('versions',{'torch':'B'}),('cuda_runtime','B'),
                 ('gpu_inventory',['driver-B']),('environment',{'CUBLAS_WORKSPACE_CONFIG':':4096:8'}),
                 ('numeric_settings',{'matmul_precision':'high'})]
        for key,value in changes:
            current={**runtime,key:value}
            with patch.object(module,'evaluation_runtime',return_value=current):
                changed=module.bind_evaluation_identity(copy.deepcopy(prototype))
                self.assertNotEqual(original,changed)
                with self.assertRaisesRegex(ValueError,'Evaluation runtime changed'):
                    module.require_evaluation_runtime(runtime,'cpu')
        self.assertEqual(initial['evaluation_runtime'],runtime)

    def test_runtime_snapshot_reads_metadata_without_cuda_initialization(self):
        import torch
        with patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('CUDA must not initialize')), \
             patch.object(module.subprocess,'run',side_effect=AssertionError('CPU needs no GPU query')):
            observed=module.evaluation_runtime('cpu')
        self.assertEqual(observed['python'],sys.version)
        self.assertEqual(observed['versions']['torch'],str(torch.__version__))
        self.assertIsNone(observed['gpu_inventory'])
        self.assertEqual(observed,json.loads(json.dumps(observed)))

    def test_cuda_runtime_snapshot_only_queries_driver_metadata(self):
        import torch
        result=module.subprocess.CompletedProcess([],0,'GPU-test, NVIDIA GB10, driver-test\n','')
        with patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('CUDA must not initialize')), \
             patch.object(module.subprocess,'run',return_value=result) as query:
            observed=module.evaluation_runtime('cuda:0')
        self.assertEqual(observed['gpu_inventory'],['GPU-test, NVIDIA GB10, driver-test'])
        self.assertIn('--query-gpu=uuid,name,driver_version',query.call_args.args[0])
        with patch.object(module.subprocess,'run',side_effect=module.subprocess.TimeoutExpired('nvidia-smi',10)):
            with self.assertRaisesRegex(ValueError,'CUDA driver/device metadata'):
                module.evaluation_runtime('cuda:0')

    def test_validation_selection_test_workflow_and_rejects_tampering(self):
        models = self.root/'models'
        models.mkdir()
        (models/'run_manifest.json').write_text(json.dumps({'fingerprint':'synthetic-training'}))
        registry = {'definitions':self.definitions,'artifacts':{},'training_fingerprint':'synthetic-training'}
        validation, test = self.root/'validation', self.root/'test'
        def run(arguments):
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                return module.main(arguments)
        with patch.object(module.evaluation,'load_registry',return_value=registry), \
             patch.object(module.evaluation,'Predictor',EmptyPredictor):
            self.assertEqual(run(['--split','validation','--model-root',str(models),'--output',str(validation),'--run']),0)
            summary = module.read(validation/'run_summary.json')
            self.assertEqual(len(summary['summaries']),16)
            self.assertTrue(all(r['samples']==100 for r in summary['summaries']))
            selection = module.selector.select_hierarchy(validation,module.evaluation.DEFAULT_SPLIT_DIR)
            path = validation/'selection.json';path.write_text(json.dumps(selection))
            self.assertEqual(selection['candidate_count'],16)
            self.assertEqual(selection['metric'],'sample_mean_f1')
            expected = min(self.definitions[u]['pattern'] for u in self.definitions
                           if self.definitions[u]['task']=='category_classification')
            self.assertEqual(selection['selected_pattern'],expected)  # Existing alphabetical tie rule.
            test_args = ['--split','test','--model-root',str(models),'--output',str(test),'--selection',str(path)]
            self.assertEqual(run(test_args),0)
            self.assertFalse(test.exists())
            self.assertEqual(run(test_args+['--run']),0)
            result = module.read(test/'run_summary.json')
            self.assertEqual(len(result['summaries']),1)
            self.assertEqual(result['summaries'][0]['samples'],236)
            self.assertEqual(result['summaries'][0]['pattern'],selection['selected_pattern'])
            tasks = module.read(validation/'test_data_manifest.json')
            self.assertTrue(all(t['phase4_experiment_id']==module.EXPERIMENT_ID for t in tasks))
            identity = module.read(validation/'run_manifest.json')['identity']
            self.assertEqual(identity['threshold'],.5)
            self.assertFalse(identity['smoke_only'])
            original = path.read_bytes()
            selection['rankings'][0]['sample_mean_f1'] = .99
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError,'Selection differs'):
                module.validate_selection(path,module.evaluation.DEFAULT_SPLIT_DIR,module.evaluation.load_patterns(),models)
            path.write_bytes(original)
            tasks[0]['phase4_experiment_id']='old-experiment'
            task_path=validation/'test_data_manifest.json';task_path.write_text(json.dumps(tasks))
            selection = module.read(path);selection['task_manifest_sha256']=module.sha(task_path)
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError,'not produced'):
                module.validate_selection(path,module.evaluation.DEFAULT_SPLIT_DIR,module.evaluation.load_patterns(),models)


if __name__=='__main__':
    unittest.main()

"""Meaningful CPU checks for the legacy recipe, not production GPU training."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'run_legacy_v1_on_v2_data.py'
spec = importlib.util.spec_from_file_location('legacy_recipe_test_module', SCRIPT)
recipe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = recipe
spec.loader.exec_module(recipe)


class RecipeTests(unittest.TestCase):
    def test_shared_text_must_match_the_formal_source_manifest(self):
        recipe.verify_shared_records()
        original_sha = recipe.sha
        with patch.object(recipe, 'sha', side_effect=lambda p: 'changed-text' if Path(p) == recipe.RECORDS else original_sha(p)):
            with self.assertRaisesRegex(ValueError, 'formal source manifest'):
                recipe.verify_shared_records()

    def test_worker_rejects_changed_python_or_dependencies_before_fit(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);uid='api_classification/toy'
            attempt=root/'classifiers'/uid/'attempt_0001';attempt.mkdir(parents=True)
            runtime={'python':'recorded-python','executable':'recorded-executable','versions':{'torch':'recorded'},
                     'cuda_runtime':'recorded-cuda','cache_path':str(root),'cache_hashes':{}}
            manifest={'policy':recipe.POLICY,'identity':{'runtime':runtime,'numeric_environment':{},'input_code_hashes':{}},
                      'environment':{**runtime,'device':'cuda:0'},'jobs':[{'uid':uid}]}
            (root/'run_manifest.json').write_text(json.dumps(manifest))
            for key,value in [('python','changed-python'),('versions',{'torch':'changed'})]:
                current={**runtime,key:value}
                with patch.object(recipe,'runtime_snapshot',return_value=current),patch.object(recipe,'fit') as fit:
                    with self.assertRaisesRegex(ValueError,'runtime changed'):
                        recipe.worker(SimpleNamespace(output=root,device='cuda:0',_worker=uid,_attempt=attempt))
                    fit.assert_not_called()
                    self.assertFalse((attempt/'artifacts').exists())

    def test_group_partition_preserves_sources_and_prevents_group_overlap(self):
        labels = ['a', 'b']
        members = [{'entity_id': str(i), 'group_id': str(i//2), 'target_labels': labels if i == 0 else ['a']}
                   for i in range(20)]
        members.append({'entity_id': 'negative', 'group_id': 'negative', 'target_labels': []})
        lookup = {m['entity_id']: {'description': 'text', 'group_id': m['group_id'],
                                  'source_type': 'api' if i%2 else 'mashup'} for i,m in enumerate(members)}
        job = {'uid': 'api_classification/test', 'task': 'api_classification',
               'input_path': 'not-read', 'output_labels': labels}
        with patch.object(recipe, 'read', return_value={'members': members}):
            result = recipe.prepare_job(job, lookup)
        self.assertEqual(result['method'], 'group_api_holdout')
        self.assertEqual(result['excluded_empty_target_or_description'], 1)
        self.assertNotIn('negative', result['input_entity_ids'])
        fold = result['folds'][0]
        self.assertIn('0', fold['train_entity_ids'])
        self.assertFalse(set(fold['train_entity_ids']) & set(fold['validation_entity_ids']))
        self.assertEqual(fold['overlapping_group_count'], 0)
        self.assertEqual(set(fold['train_source_counts']), {'api','mashup'})
        self.assertEqual(set(fold['validation_source_counts']), {'api','mashup'})

    def test_group_cv_reduces_folds_and_validates_every_entity_once(self):
        import collections
        rows = [{'entity_id': str(i), 'group_id': str(i//2), 'target_labels': ['a' if i%2 else 'b']} for i in range(6)]
        lookup = {r['entity_id']: {'description':'text','group_id':r['group_id'],
                                  'source_type':'api' if i%2 else 'mashup'} for i,r in enumerate(rows)}
        job = {'uid':'api_classification/cv','task':'api_classification','input_path':'unused','output_labels':['a','b']}
        with patch.object(recipe,'read',return_value={'members':rows}):
            a = recipe.prepare_job(job,lookup)
        with patch.object(recipe,'read',return_value={'members':list(reversed(rows))}):
            b = recipe.prepare_job(job,lookup)
        self.assertEqual(a,b)
        self.assertEqual(a['method'],'group_api_cv')
        self.assertEqual(len(a['folds']),3)
        self.assertEqual(collections.Counter(e for f in a['folds'] for e in f['validation_entity_ids']),
                         collections.Counter(r['entity_id'] for r in rows))
        self.assertTrue(all(f['overlapping_group_count']==0 for f in a['folds']))

    def test_real_tokenizer_works_with_both_old_datasets(self):
        import torch
        from transformers import BertTokenizer
        from huggingface_hub import snapshot_download
        backend = BertTokenizer.from_pretrained(snapshot_download('bert-base-uncased',local_files_only=True),local_files_only=True)
        tokenizer = recipe.LegacyTokenizerCompatibility(backend)
        for api in [True,False]:
            symbols = recipe.runtime_symbols(api)
            for text in [' Weather, MAPS & café! ', 'very long text '*700]:
                actual = symbols['TextDataset']([text],[[1]],tokenizer,max_length=512)[0]
                expected = backend(text,add_special_tokens=True,max_length=512,return_token_type_ids=False,
                                   padding='max_length',truncation=True,return_attention_mask=True,return_tensors='pt')
                self.assertTrue(torch.equal(actual['input_ids'],expected['input_ids'].flatten()))
                self.assertTrue(torch.equal(actual['attention_mask'],expected['attention_mask'].flatten()))

    def test_singleton_is_approved_exception_not_empty_training(self):
        job = {'uid': 'api_classification/test', 'task': 'api_classification',
               'input_path': 'none', 'output_labels': ['a']}
        with patch.object(recipe, 'read', return_value={'members': [{'entity_id': 'x', 'target_labels': ['a']}]}):
            result = recipe.prepare_job(job, {'x': {'description': 'text', 'group_id': 'g'}})
        self.assertEqual(result['method'], 'singleton_3epoch')
        self.assertEqual(result['final_train_entity_ids'], ['x'])
        self.assertEqual(result['zero_weight_labels'], ['a'])
        self.assertEqual(result['folds'], [])

    def test_weight_scope_clip_and_zero_weight_are_legacy(self):
        targets = {'p': ['a'], 'n': [], **{str(i): [] for i in range(110)}}
        self.assertEqual(recipe.label_weights(['p'], targets, ['a'], True).tolist(), [0.])
        self.assertAlmostEqual(recipe.label_weights(['p', 'n'], targets, ['a'], True).item(), 1., places=5)
        self.assertEqual(recipe.label_weights(list(targets), targets, ['a'], True).item(), 100.)
        self.assertGreater(recipe.label_weights(list(targets), targets, ['a'], False).item(), 100.)

    def test_legacy_adamw_epsilon_position(self):
        import torch
        parameter = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64))
        optimizer = recipe.legacy_adamw_class(torch)([parameter], lr=.01)
        gradient = 1e-8  # Tiny gradient exposes the legacy epsilon/bias-correction distinction.
        parameter.grad = torch.tensor([gradient], dtype=torch.float64)
        optimizer.step()
        expected = 1. - .01*math.sqrt(.001)/.1*(.1*gradient)/(math.sqrt(.001*gradient**2)+1e-6)
        self.assertAlmostEqual(parameter.item(), expected, places=14)
        self.assertNotAlmostEqual(parameter.item(), 1.-.01*gradient/(gradient+1e-6), places=8)

    def test_early_stopping_saves_terminal_weights_on_cpu(self):
        import torch
        import pytorch_lightning as pl
        original_trainer = pl.Trainer
        class TinyDataset(torch.utils.data.Dataset):
            def __init__(self, texts, labels, tokenizer, max_length):
                self.labels = labels
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, index):
                return {'input_ids': torch.ones(1, dtype=torch.long),
                        'attention_mask': torch.ones(1, dtype=torch.long),
                        'labels': torch.tensor(self.labels[index], dtype=torch.float)}
        class TinyModel(pl.LightningModule):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
            def forward(self, ids, mask):
                return self.weight.expand(len(ids), 1)
            def training_step(self, batch, index):
                loss = (self.weight-1).square().sum()
                self.log('train_loss', loss, on_epoch=True)
                return loss
            def validation_step(self, batch, index):
                value = [.1, .5, .6, .7][min(self.current_epoch, 3)]
                self.log('val_loss', self.weight.detach()*0+value)
            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=.1)
        def cpu_trainer(**kwargs):
            return original_trainer(**{**kwargs, 'accelerator': 'cpu', 'devices': 1})
        job = {'uid': 'api_classification/toy', 'task': 'api_classification', 'output_labels': ['a']}
        with patch.object(recipe, 'runtime_symbols', return_value={'TextDataset': TinyDataset, 'BertForMultilabelClassification': TinyModel}), \
             patch('transformers.BertTokenizer.from_pretrained', return_value=object()), \
             patch.object(pl, 'Trainer', side_effect=cpu_trainer):
            model, info, _ = recipe.fit(job, {'x': {'description': 'x'}, 'v': {'description': 'v'}},
                                        {'x': ['a'], 'v': ['a']}, ['x'], ['v'], ['x'], 2e-5, 50, 'unused', 'cuda:0')
        self.assertEqual(info['actual_epochs'], 4)
        self.assertFalse(info['best_weights_restored'])
        self.assertAlmostEqual(model.weight.item(), 1-.8**4, places=6)
        self.assertAlmostEqual(info['validation_loss'], .7, places=6)

    def test_completion_rejects_changed_checkpoint_and_partition(self):
        job = {'uid': 'api_classification/toy', 'task': 'api_classification',
               'method': 'singleton_3epoch', 'output_labels': ['a'], 'folds': [],
               'final_train_entity_ids': ['x'], 'input_entity_ids': ['x'],
               'zero_weight_labels': ['a'], 'learning_rates': [2e-5]}
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source = p/'input.json'
            source.write_text(json.dumps({'members':[{'entity_id':'x','target_labels':['a']}]}))
            job['input_path'] = str(source)
            (p/'model_weights.pth').write_bytes(b'checkpoint')
            manifest = {'experiment': recipe.EXPERIMENT, 'policy': recipe.POLICY, 'job': job}
            report = {'classifier_uid': job['uid'], 'roundtrip_predictions_equal': True,
                      'fixed_evaluation_used': False, 'model_sha256': recipe.sha(p/'model_weights.pth'),
                      'zero_weight_labels': ['a'],
                      'final_training': {'train_entity_ids': ['x'], 'validation_entity_ids': [],
                                         'actual_epochs': 3, 'best_weights_restored': False,
                                         'weight_entity_ids': ['x'], 'pos_weight': [0.], 'learning_rate': 2e-5,
                                         'history': [{'epoch': n, 'train_loss': 0.} for n in [1, 2, 3]]},
                      'selected': {'epochs': 3, 'learning_rate': 2e-5}}
            (p/'run_manifest.json').write_text(json.dumps(manifest))
            (p/'training_results.json').write_text(json.dumps(report))
            (p/'api_labels.json').write_text('["a"]')
            recipe.validate_result(p, job)
            for field,value in [('weight_entity_ids',['wrong']),('pos_weight',[999.]),('learning_rate',3e-5)]:
                bad = copy.deepcopy(report);bad['final_training'][field] = value
                (p/'training_results.json').write_text(json.dumps(bad))
                with self.assertRaises(ValueError):recipe.validate_result(p,job)
            (p/'training_results.json').write_text(json.dumps(report))
            changed = copy.deepcopy(job); changed['final_train_entity_ids'] = ['wrong']
            with self.assertRaises(ValueError):
                recipe.validate_result(p, changed)
            (p/'model_weights.pth').write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError, 'hash'):
                recipe.validate_result(p, job)

    def test_worker_trains_and_reloads_actual_legacy_class_with_tiny_bert_on_cpu(self):
        import torch
        import pytorch_lightning as pl
        from transformers import BertConfig, BertModel
        from types import SimpleNamespace
        original_trainer = pl.Trainer
        class TinyTokenizer:
            def encode_plus(self, text, **kwargs):
                length = kwargs.get('max_length', 512)
                return {'input_ids': torch.ones((1, length), dtype=torch.long),
                        'attention_mask': torch.ones((1, length), dtype=torch.long)}
            __call__ = encode_plus
        def fresh_bert(*args, **kwargs):
            return BertModel(BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=16))
        def cpu_trainer(**kwargs):
            return original_trainer(**{**kwargs, 'accelerator': 'cpu', 'devices': 1})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uid = 'api_classification/single'
            attempt = root/'classifiers'/uid/'attempt_0001'
            attempt.mkdir(parents=True)
            source = root/'input.json'
            source.write_text(json.dumps({'members': [{'entity_id': 'x', 'target_labels': ['a']}]}))
            records = root/'records.json'
            records.write_text(json.dumps([{'entity_id': 'x', 'description': 'example'}]))
            job = {'uid': uid, 'task': 'api_classification', 'method': 'singleton_3epoch',
                   'input_path': str(source), 'output_labels': ['a'], 'folds': [],
                   'input_entity_ids': ['x'], 'final_train_entity_ids': ['x'],
                   'zero_weight_labels': ['a'], 'learning_rates': [2e-5]}
            runtime={'python':'fixture-python','executable':'fixture-executable','versions':{},
                     'cuda_runtime':None,'cache_path':str(root),'cache_hashes':{}}
            manifest = {'policy': recipe.POLICY, 'jobs': [job], 'identity': {'runtime':runtime,'input_code_hashes': {}, 'numeric_environment': {}},
                        'environment': {**runtime,'device':'cuda:0'}}
            (root/'run_manifest.json').write_text(json.dumps(manifest))
            with patch.object(recipe, 'RECORDS', records), patch.object(recipe,'runtime_snapshot',return_value=runtime), \
                 patch('transformers.BertModel.from_pretrained', side_effect=fresh_bert), \
                 patch('transformers.BertTokenizer.from_pretrained', return_value=TinyTokenizer()), \
                 patch.object(pl, 'Trainer', side_effect=cpu_trainer):
                recipe.worker(SimpleNamespace(output=root, device='cuda:0', _worker=uid, _attempt=attempt))
            report = json.loads((attempt/'artifacts/training_results.json').read_text())
            self.assertEqual(report['final_training']['actual_epochs'], 3)
            self.assertEqual(report['final_training']['pos_weight'], [0.])
            self.assertTrue(report['roundtrip_predictions_equal'])
            self.assertEqual(len(report['final_training']['history']), 3)

            # Exercise the distinct legacy category class and its all-input weight scope.
            category_uid = 'category_classification/toy/layer_01_parent_root'
            category_attempt = root/'classifiers'/category_uid/'attempt_0001'
            category_attempt.mkdir(parents=True)
            job.update(uid=category_uid, task='category_classification', method='group_category_holdout',
                       input_entity_ids=['x', 'v'], folds=[{'fold_id': 'holdout', 'train_entity_ids': ['x'],
                       'validation_entity_ids': ['v']}])
            source.write_text(json.dumps({'members': [{'entity_id': x, 'target_labels': ['a']} for x in ['x', 'v']]}))
            records.write_text(json.dumps([{'entity_id': x, 'description': x} for x in ['x', 'v']]))
            (root/'run_manifest.json').write_text(json.dumps(manifest))
            with patch.object(recipe, 'RECORDS', records), patch.object(recipe,'runtime_snapshot',return_value=runtime), \
                 patch('transformers.BertModel.from_pretrained', side_effect=fresh_bert), \
                 patch('transformers.BertTokenizer.from_pretrained', return_value=TinyTokenizer()), \
                 patch.object(pl, 'Trainer', side_effect=cpu_trainer):
                recipe.worker(SimpleNamespace(output=root, device='cuda:0', _worker=category_uid, _attempt=category_attempt))
            category_report = json.loads((category_attempt/'artifacts/training_results.json').read_text())
            self.assertEqual(category_report['final_training']['weight_entity_ids'], ['x', 'v'])
            self.assertEqual(category_report['final_training']['validation_entity_ids'], ['v'])
            self.assertEqual(category_report['final_training']['actual_epochs'], 4)
            self.assertTrue(category_report['roundtrip_predictions_equal'])

            # Exercise the entire group-CV orchestration and the 50-epoch final refit.
            cv_uid = 'api_classification/cv'
            cv_attempt = root/'classifiers'/cv_uid/'attempt_0001'
            cv_attempt.mkdir(parents=True)
            job.update(uid=cv_uid,task='api_classification',method='group_api_cv',output_labels=['a','b'],
                       input_entity_ids=['x','v'],final_train_entity_ids=['x','v'],zero_weight_labels=[],
                       learning_rates=[2e-5,3e-5],fold_ids=['f1','f2'],folds=[
                           {'fold_id':'f1','train_entity_ids':['x'],'validation_entity_ids':['v']},
                           {'fold_id':'f2','train_entity_ids':['v'],'validation_entity_ids':['x']}])
            source.write_text(json.dumps({'members':[{'entity_id':'x','target_labels':['a']},
                                                      {'entity_id':'v','target_labels':['b']}]}))
            (root/'run_manifest.json').write_text(json.dumps(manifest))
            with patch.object(recipe,'RECORDS',records), patch.object(recipe,'runtime_snapshot',return_value=runtime), \
                 patch('transformers.BertModel.from_pretrained',side_effect=fresh_bert), \
                 patch('transformers.BertTokenizer.from_pretrained',return_value=TinyTokenizer()), \
                 patch.object(pl,'Trainer',side_effect=cpu_trainer):
                recipe.worker(SimpleNamespace(output=root,device='cuda:0',_worker=cv_uid,_attempt=cv_attempt))
            cv_report = json.loads((cv_attempt/'artifacts/training_results.json').read_text())
            self.assertEqual(len(cv_report['cv_runs']),4)
            self.assertEqual(cv_report['final_training']['actual_epochs'],50)
            self.assertEqual(cv_report['final_training']['validation_entity_ids'],[])
            self.assertTrue(cv_report['roundtrip_predictions_equal'])


if __name__ == '__main__':
    unittest.main()

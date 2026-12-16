"""CPU-only checks for reading the original336 without altering any split."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('direct336', ROOT / 'scripts/inference/run_legacy_v1_336_evaluation.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Full336Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patterns = [{'pattern': 'one', 'definition_path': 'results/hierarchy/output/one/definition.json'},
                         {'pattern': 'two', 'definition_path': 'results/hierarchy/output/two/definition.json'}]
        self.data = {str(i): {'description': f'text {i}', 'apis': ['api'], 'id': i} for i in range(336)}
        self.manifest = {'source_count': 336,
                         'splits': {'validation': {'keys': list(self.data)[:100]},
                                    'test': {'keys': list(self.data)[100:]}}, 'datasets': {}}
        self.sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for pattern in self.patterns:
            relative = pattern['pattern'] + '/data' + evaluation.SUFFIX
            path = self.root / relative
            path.parent.mkdir()
            path.write_text(json.dumps(self.data))
            self.manifest['datasets'][relative] = {'source_sha256': self.sha(path)}
        self.legacy = types.SimpleNamespace(
            require=require, read=lambda p: json.loads(Path(p).read_text()), sha=self.sha,
            evaluation=types.SimpleNamespace(SOURCE_ROOT=self.root,
                extract_record=lambda r: (r['description'], r['apis'], r['id'])))

    def test_reads_original336_in_source_order_without_writing(self):
        before = {str(p): self.sha(p) for p in self.root.rglob('*.json')}
        records, datasets = evaluation.load_full_records(self.legacy, self.patterns, self.manifest)
        self.assertEqual(len(records), 336)
        self.assertEqual([r[0] for r in records], list(self.data))
        self.assertEqual(len(datasets), 2)
        self.assertEqual(before, {str(p): self.sha(p) for p in self.root.rglob('*.json')})

    def test_changed_source_hash_is_rejected(self):
        path = self.root / next(iter(self.manifest['datasets']))
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            evaluation.load_full_records(self.legacy, self.patterns, self.manifest)

    def test_different_pattern_ground_truth_is_rejected_even_with_valid_hash(self):
        relative = list(self.manifest['datasets'])[1]
        self.data['0']['apis'] = ['different']
        path = self.root / relative
        path.write_text(json.dumps(self.data))
        self.manifest['datasets'][relative]['source_sha256'] = self.sha(path)
        with self.assertRaisesRegex(ValueError, 'ground truth/order'):
            evaluation.load_full_records(self.legacy, self.patterns, self.manifest)

    def test_changed_membership_is_rejected_even_with_valid_hash(self):
        relative = next(iter(self.manifest['datasets']))
        self.data['replacement'] = self.data.pop('0')
        path = self.root / relative
        path.write_text(json.dumps(self.data))
        self.manifest['datasets'][relative]['source_sha256'] = self.sha(path)
        with self.assertRaisesRegex(ValueError, 'membership'):
            evaluation.load_full_records(self.legacy, self.patterns, self.manifest)

    def test_full_width_device_separator_is_rejected_before_driver_import(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                evaluation.main(['--device', 'cuda:0\u3000--run'])


if __name__ == '__main__':
    unittest.main()

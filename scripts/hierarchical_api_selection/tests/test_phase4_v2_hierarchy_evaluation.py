"""Safety and compatibility tests for the Phase 4 v2 hierarchy evaluator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import contextlib
import io
import sys


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/inference/run_phase4_v2_hierarchy_evaluation.py"
SPEC = importlib.util.spec_from_file_location("phase4_v2_hierarchy_evaluation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class FakePredictor:
    def predict(self, uid, indices):
        values = {
            "root": {0: ["0", "1"], 1: []},
            "leaf0": {0: ["cat-a"]},
            "leaf1": {0: ["cat-b"]},
            "api-a": {0: ["api-1", "api-shared"]},
            "api-b": {0: ["api-2", "api-shared"]},
        }[uid]
        return {index: values[index] for index in indices}


def make_selection(tmp_path: Path, model_root: Path, experiment_id: str | None = None):
    patterns = MODULE.load_patterns()
    tasks = [
        {
            "name": item["pattern"],
            "phase4_experiment_id": experiment_id or MODULE.EXPERIMENT_ID,
            "model_root": str(model_root),
        }
        for item in patterns
    ]
    task_manifest = tmp_path / "test_data_manifest.json"
    task_manifest.write_text(json.dumps(tasks), encoding="utf-8")
    selection = {
        "selection_split": "validation",
        "metric": "sample_mean_f1",
        "validation_count": 100,
        "candidate_count": 16,
        "split_manifest_sha256": MODULE.sha256_file(MODULE.DEFAULT_SPLIT_DIR / "manifest.json"),
        "task_manifest_path": str(task_manifest),
        "task_manifest_sha256": MODULE.sha256_file(task_manifest),
        "selected_pattern": patterns[0]["pattern"],
        "rankings": [{"pattern": item["pattern"]} for item in patterns],
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection), encoding="utf-8")
    return path, patterns


class Phase4V2HierarchyEvaluationTest(unittest.TestCase):
    def test_full_reads_pinned336_source_and_rejects_changed_source_or_membership(self):
        with tempfile.TemporaryDirectory() as directory:
            source_root = Path(directory) / "source"
            relative = "pattern/data" + MODULE.MASKED_SUFFIX
            source = source_root / relative
            source.parent.mkdir(parents=True)
            data = {str(i): {"description": f"text {i}", "apis": ["api"]} for i in range(336)}
            source.write_text(json.dumps(data))
            manifest = {"splits": {"validation": {"keys": list(data)[:100]},
                                   "test": {"keys": list(data)[100:]}},
                        "datasets": {relative: {"source_sha256": MODULE.sha256_file(source)}}}
            pattern = {"pattern": "p", "definition_path": "results/hierarchy/output/pattern/definition.json"}
            with mock.patch.object(MODULE, "SOURCE_ROOT", source_root):
                self.assertEqual(MODULE.resolve_pattern_dataset(pattern, "full", Path(directory), manifest),
                                 source.resolve())
                data["other"] = data.pop("0")
                source.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "source changed"):
                    MODULE.resolve_pattern_dataset(pattern, "full", Path(directory), manifest)
                manifest["datasets"][relative]["source_sha256"] = MODULE.sha256_file(source)
                with self.assertRaisesRegex(ValueError, "membership differs"):
                    MODULE.resolve_pattern_dataset(pattern, "full", Path(directory), manifest)

    def test_full_preflight_uses_all16_and336_without_selection_or_inference(self):
        patterns = [{"pattern": f"p{i}"} for i in range(16)]
        data = {str(i): {"description": f"text {i}", "apis": ["api"], "id": i} for i in range(336)}
        manifest = {"source_count": 336}
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            output = Path(directory) / "output"
            args = [str(SCRIPT), "--split", "full", "--output", str(output)]
            stack.enter_context(mock.patch.object(sys, "argv", args))
            stack.enter_context(mock.patch.object(MODULE, "load_fixed_split", return_value=manifest))
            stack.enter_context(mock.patch.object(MODULE, "load_patterns", return_value=patterns))
            stack.enter_context(mock.patch.object(MODULE, "load_registry", return_value={"training_fingerprint": "fp"}))
            stack.enter_context(mock.patch.object(MODULE, "category_indexes", return_value=({}, {})))
            stack.enter_context(mock.patch.object(MODULE, "resolve_pattern_dataset", return_value=Path("unused")))
            stack.enter_context(mock.patch.object(MODULE, "read", return_value=data))
            digest = stack.enter_context(mock.patch.object(MODULE, "digest", return_value="fingerprint"))
            predictor = stack.enter_context(mock.patch.object(MODULE, "Predictor", side_effect=AssertionError("No inference")))
            text = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(MODULE.main(), 0)
            identity = digest.call_args.args[0]
            self.assertEqual(identity["evaluation_purpose"], "all_patterns_full336_comparison")
            self.assertEqual(len(identity["sample_keys"]), 336)
            self.assertEqual(len(identity["patterns"]), 16)
            self.assertIsNone(identity["selection"])
            self.assertEqual(json.loads(text.getvalue())["samples"], 336)
            predictor.assert_not_called()
            self.assertFalse(output.exists())
            with mock.patch.object(sys, "argv", args + ["--selection", "unexpected.json"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(MODULE.main(), 1)

    def test_all_test_patterns_preserves_validation_selection_and_default(self):
        patterns = MODULE.load_patterns()
        selected = patterns[5]["pattern"]
        original = json.dumps(patterns, sort_keys=True)
        self.assertEqual(MODULE.test_patterns(patterns, selected, False), [patterns[5]])
        self.assertEqual(MODULE.test_patterns(patterns, selected, True), patterns)
        self.assertEqual(len(MODULE.test_patterns(patterns, selected, True)), 16)
        self.assertEqual(json.dumps(patterns, sort_keys=True), original)
        with self.assertRaisesRegex(ValueError, "Unknown Validation-selected"):
            MODULE.test_patterns(patterns, "missing", True)

    def test_child_path_requires_exact_parent_extension(self):
        self.assertEqual(MODULE.child_path("3-1", (3,), 2), (3, 1))
        with self.assertRaisesRegex(ValueError, "does not extend"):
            MODULE.child_path("2-1", (3,), 2)
        with self.assertRaisesRegex(ValueError, "Non-numeric"):
            MODULE.child_path("leaf", (3,), 2)

    def test_f_metrics_use_deduplicated_api_sets(self):
        result = MODULE.f_metrics(["a", "a", "b"], ["a", "c", "c"])
        self.assertEqual(result, {
            "precision": 0.5, "recall": 0.5, "f1": 0.5, "tp": 1, "fp": 1, "fn": 1,
        })

    def test_evaluate_traverses_multiple_paths_and_deduplicates_apis(self):
        pattern = {"pattern": "p", "category_layers": 2}
        categories = {
            ("p", 1, ()): "root",
            ("p", 2, (0,)): "leaf0",
            ("p", 2, (1,)): "leaf1",
        }
        apis = {"cat-a": "api-a", "cat-b": "api-b"}
        records = [
            ("k0", "text 0", ["api-1", "api-2", "api-shared"], 10),
            ("k1", "text 1", ["api-x"], 11),
        ]
        rows = MODULE.evaluate([pattern], records, FakePredictor(), categories, apis)["p"]
        self.assertEqual(rows[0]["pred_apis"], ["api-1", "api-2", "api-shared"])
        self.assertEqual(rows[0]["f1"], 1.0)
        self.assertEqual(rows[1]["pred_apis"], [])
        self.assertEqual(rows[1]["f1"], 0.0)

    def test_test_selection_is_bound_to_v2_model_root_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            model_root = tmp_path / "models"
            selection, patterns = make_selection(tmp_path, model_root)
            self.assertEqual(MODULE.validate_selection(
                selection, MODULE.DEFAULT_SPLIT_DIR, patterns, model_root.resolve()
            ), patterns[0]["pattern"])

    def test_test_selection_rejects_an_old_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            model_root = tmp_path / "models"
            selection, patterns = make_selection(tmp_path, model_root, experiment_id="old-experiment")
            with self.assertRaisesRegex(ValueError, "not produced by the Phase 4 v2"):
                MODULE.validate_selection(
                    selection, MODULE.DEFAULT_SPLIT_DIR, patterns, model_root.resolve()
                )

    def test_test_selection_rejects_a_different_model_root(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            model_root = tmp_path / "models"
            selection, patterns = make_selection(tmp_path, model_root)
            with self.assertRaisesRegex(ValueError, "different model root"):
                MODULE.validate_selection(
                    selection, MODULE.DEFAULT_SPLIT_DIR, patterns,
                    (tmp_path / "other-models").resolve()
                )

    def test_result_csv_is_resume_safe_but_never_replaced_with_different_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            row = {
                "idx": 0, "key": "k", "entity_id": 1, "text": "text",
                "true_apis": ["a"], "pred_apis": ["a"], "predicted_leaf_categories": ["cat"],
                "precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 1, "fp": 0, "fn": 0,
            }
            MODULE.write_csv(path, [row])
            original = path.read_bytes()
            MODULE.write_csv(path, [row])
            self.assertEqual(path.read_bytes(), original)
            changed = dict(row, f1=0.0)
            with self.assertRaisesRegex(ValueError, "differs during resume"):
                MODULE.write_csv(path, [changed])
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()


"""CPU-only checks for legacy threshold propagation and safe sweep resume."""
import ast
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/inference"))
import run_v1_threshold_sweep as sweep
from common.inference_threshold import inference_threshold


def write_csv(path, *, prediction="api"):
    row = {"idx": 0, "text": "text", "true_apis": '["api"]',
           "pred_apis": json.dumps([prediction]),
           "precision": int(prediction == "api"), "recall": int(prediction == "api"),
           "f1": int(prediction == "api")}
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


DATA = {"key": {"description": "text", "apis": ["api"]}}


class ThresholdSweepTests(unittest.TestCase):
    def test_default_and_all_thresholds_and_invalid_values(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(inference_threshold(), 0.5)
        for value in sweep.THRESHOLDS:
            with patch.dict(os.environ, {"INFERENCE_THRESHOLD": str(value)}):
                self.assertEqual(inference_threshold(), value)
        for value in ["nan", "inf", "-0.1", "1.1", "invalid"]:
            with self.subTest(value=value), patch.dict(os.environ, {"INFERENCE_THRESHOLD": value}):
                with self.assertRaises(ValueError):
                    inference_threshold()

    def test_legacy_functions_use_threshold_for_all_probability_outputs(self):
        # Extract only the pure filtering function: importing legacy scripts loads models.
        for layer in [2, 3, 4]:
            path = ROOT / f"scripts/inference/mashup_dis_nosp_{layer}layer_api.py"
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_model_and_get_results":
                    self.assertFalse(any(k.arg == "threshold" for k in node.keywords))
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == "run_model_and_get_results")
            for threshold in sweep.THRESHOLDS:
                namespace = {"INFERENCE_THRESHOLD": threshold,
                             "predict": lambda *a, **kw: ([], [0.09, 0.1, 0.5, 0.9, 0.99]),
                             "print": lambda *a: None}
                exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
                labels = dict(enumerate(["a", "b", "c", "d", "e"]))
                result = namespace["run_model_and_get_results"]("text", None, None, labels)
                expected = [(labels[i], v) for i, v in enumerate([0.09, 0.1, 0.5, 0.9, 0.99]) if v >= threshold]
                self.assertEqual(result, expected)

    def test_csv_requires_full_identity_and_correct_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            write_csv(path)
            self.assertEqual(sweep.validate_csv(path, DATA)["sample_mean_f1"], 1.0)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                sweep.validate_csv(path, {**DATA, "another": DATA["key"]})
            with self.assertRaisesRegex(ValueError, "identity"):
                sweep.validate_csv(path, {"key": {"description": "changed", "apis": ["api"]}})
            path.write_text(path.read_text().replace(',1,1,1', ',0,1,1'))
            with self.assertRaisesRegex(ValueError, "precision"):
                sweep.validate_csv(path, DATA)

    def test_retry_preserves_partial_output_and_completion_is_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "condition"
            partial = directory / "attempt_0001"
            partial.mkdir(parents=True)
            (partial / "results.csv").write_text("partial output")
            task = sweep.discover_tasks(Path(temp), dataset=sweep.MASKED_DATASET)[0]
            captured = {}
            class FakeProcess:
                def __init__(self, command, **kwargs):
                    captured.update(kwargs["env"])
                    write_csv(kwargs["env"]["OUT_CSV_PATH"])
                def wait(self):
                    return 0
            with patch.object(sweep.subprocess, "Popen", FakeProcess):
                result = sweep.run_attempt(task, 0.2, directory, DATA, "identity")
            self.assertEqual(captured["INFERENCE_THRESHOLD"], "0.2")
            self.assertEqual((partial / "results.csv").read_text(), "partial output")
            self.assertIn("attempt_0002", result["csv_path"])
            self.assertEqual(sweep.completed_attempt(directory, "identity", DATA), result)
            with self.assertRaisesRegex(ValueError, "identity"):
                sweep.completed_attempt(directory, "different", DATA)
            Path(result["csv_path"]).write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "changed"):
                sweep.completed_attempt(directory, "identity", DATA)

    def test_failed_child_never_marks_condition_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            task = sweep.discover_tasks(Path(temp), dataset=sweep.MASKED_DATASET)[0]
            directory = Path(temp) / "condition"
            class FailedProcess:
                def __init__(self, *args, **kwargs):
                    pass
                def wait(self):
                    return 7
            with patch.object(sweep.subprocess, "Popen", FailedProcess):
                with self.assertRaisesRegex(ValueError, "rc=7"):
                    sweep.run_attempt(task, 0.1, directory, DATA, "identity")
            self.assertEqual(list(directory.glob("attempt_*/completion.json")), [])

    def test_dry_run_does_not_write_or_launch_models(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "output"
            with patch.object(sweep, "run_attempt", side_effect=AssertionError("GPU must not run")):
                self.assertEqual(sweep.main(["--output", str(output)]), 0)
            self.assertFalse(output.exists())

    def test_existing_output_is_rejected_without_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            sentinel = Path(temp) / "preserve.txt"
            sentinel.write_text("preserve")
            self.assertEqual(sweep.main(["--output", temp, "--run"]), 1)
            self.assertEqual(sentinel.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()

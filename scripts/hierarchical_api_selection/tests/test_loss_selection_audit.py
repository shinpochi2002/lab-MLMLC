import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "scripts/hierarchical_api_selection/run_loss_selection_audit.py"
SPEC = importlib.util.spec_from_file_location("loss_selection_audit_tested", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LossSelectionAuditTests(unittest.TestCase):
    def test_sample_metrics(self):
        metrics = MODULE.sample_metrics_from_boolean_rows(
            [[True, False], [True, True], [False, False]],
            [[True, False], [False, True], [True, False]],
        )
        self.assertAlmostEqual(metrics["sample_f1"], (1.0 + 2.0 / 3.0 + 0.0) / 3.0)
        self.assertAlmostEqual(metrics["mean_predicted_labels"], 1.0)
        self.assertEqual(metrics["zero_prediction_samples"], 1)

    def test_only_three_classifiers_are_allowed(self):
        self.assertEqual(len(MODULE.ALLOWED_CLASSIFIERS), 3)
        self.assertNotIn("api_classification/category_advertising", MODULE.ALLOWED_CLASSIFIERS)

    def test_output_must_be_new_child_of_audit_root(self):
        classifier = next(iter(MODULE.ALLOWED_CLASSIFIERS))
        with self.assertRaises(ValueError):
            MODULE.validate_request(classifier, MODULE.DEFAULT_OUTPUT_ROOT)
        with tempfile.TemporaryDirectory(dir=MODULE.DEFAULT_OUTPUT_ROOT.parent) as directory:
            with self.assertRaises(ValueError):
                MODULE.validate_request(classifier, Path(directory) / "outside")

    def test_existing_output_is_rejected(self):
        classifier = next(iter(MODULE.ALLOWED_CLASSIFIERS))
        MODULE.DEFAULT_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=MODULE.DEFAULT_OUTPUT_ROOT) as directory:
            with self.assertRaises(ValueError):
                MODULE.validate_request(classifier, Path(directory))

    def test_source_has_no_fixed_test_or_threshold_tuning(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertNotIn("model_selection/test", source)
        self.assertNotIn("fixed_test236", source)
        self.assertEqual(MODULE.THRESHOLD, 0.5)


if __name__ == "__main__":
    unittest.main()

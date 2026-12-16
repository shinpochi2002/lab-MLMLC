"""Safety tests for the validation-only loss-selection Phase 2 evaluator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/inference/run_phase4_loss_selection_phase2.py"
SPEC = importlib.util.spec_from_file_location("loss_selection_phase2", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class ExplodingTestRecord:
    def __getattribute__(self, name):
        raise AssertionError("Test236 membership was accessed")


class LossSelectionPhase2Test(unittest.TestCase):
    def test_cli_has_no_test_or_split_switch(self):
        with self.assertRaises(SystemExit):
            MODULE.parse_args([
                "--pattern", "p", "--output", "/tmp/out", "--split", "test",
            ])

    def test_validation_manifest_does_not_access_test_membership(self):
        manifest = {
            "schema_version": 1,
            "splits": {
                "validation": {"count": 100, "keys": [f"v{i}" for i in range(100)]},
                "test": ExplodingTestRecord(),
            },
        }
        with mock.patch.object(MODULE.BASE, "read", return_value=manifest):
            loaded = MODULE.load_validation_manifest(Path("unused"))
        self.assertIs(loaded, manifest)

    def _fixture(self, root: Path, *, evaluation_split="validation", epoch=2,
                 selection_view="micro_f1_max"):
        run = root / "phase1_target_A_attempt_0001"
        checkpoints = run / "checkpoints"
        checkpoints.mkdir(parents=True)
        checkpoint = checkpoints / "epoch_002.pth"
        checkpoint.write_bytes(b"checkpoint")
        checkpoint_sha = MODULE.BASE.sha256_file(checkpoint)
        uid = "category_classification/p/layer_01_parent_root"
        config = {
            "classifier_uid": uid, "output_labels": ["0", "1"], "threshold": 0.5,
        }
        config_path = run / "experiment_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        results = {
            "status": "complete", "classifier_uid": uid,
            "fixed_validation_used": False, "fixed_test_used": False,
            "history": [
                {"epoch": 1, "validation_loss": 0.7, "micro_f1": 0.4,
                 "sample_f1": 0.4, "recall": 0.8,
                 "checkpoint_path": "checkpoints/epoch_001.pth", "checkpoint_sha256": "unused"},
                {"epoch": 2, "validation_loss": 0.6, "micro_f1": 0.6,
                 "sample_f1": 0.5, "recall": 0.7,
                 "checkpoint_path": "checkpoints/epoch_002.pth",
                 "checkpoint_sha256": checkpoint_sha},
            ],
        }
        results_path = run / "training_results.json"
        results_path.write_text(json.dumps(results), encoding="utf-8")
        manifest = {
            "schema_version": 1, "experiment_id": MODULE.EXPERIMENT_ID,
            "evaluation_split": evaluation_split, "pattern": "p",
            "overrides": [{
                "classifier_uid": uid, "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "source_training_results": str(results_path),
                "source_training_results_sha256": MODULE.BASE.sha256_file(results_path),
                "source_experiment_config": str(config_path),
                "source_experiment_config_sha256": MODULE.BASE.sha256_file(config_path),
                "epoch": epoch, "selection_view": selection_view,
            }],
        }
        manifest_path = root / "override.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        registry = {
            "definitions": {
                uid: {"task": "category_classification", "pattern": "p",
                      "layer": 1, "parent_path": []},
                "api_classification/c": {"task": "api_classification", "parent_path": ["c"]},
            },
            "artifacts": {
                uid: {"model": Path("base.pth"), "model_sha256": "base", "labels": ["0", "1"]},
                "api_classification/c": {"model": Path("api.pth"), "model_sha256": "api",
                                         "labels": ["a"]},
            },
        }
        return manifest_path, registry, uid, checkpoint_sha

    def test_override_changes_exactly_one_root_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, registry, uid, checkpoint_sha = self._fixture(root)
            with mock.patch.object(MODULE, "AUDIT_ROOT", root):
                updated, identity = MODULE.apply_override(registry, manifest, "p")
            self.assertEqual(updated["artifacts"][uid]["model_sha256"], checkpoint_sha)
            self.assertEqual(identity["epoch"], 2)
            self.assertEqual(registry["artifacts"][uid]["model_sha256"], "base")
            self.assertEqual(updated["artifacts"]["api_classification/c"],
                             registry["artifacts"]["api_classification/c"])

    def test_override_rejects_test_and_wrong_declared_best_epoch(self):
        for evaluation_split, epoch, message in [
            ("test", 2, "Validation-only"),
            ("validation", 1, "selection_view"),
        ]:
            with self.subTest(evaluation_split=evaluation_split, epoch=epoch):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    manifest, registry, _uid, _sha = self._fixture(
                        root, evaluation_split=evaluation_split, epoch=epoch)
                    with mock.patch.object(MODULE, "AUDIT_ROOT", root):
                        with self.assertRaisesRegex(ValueError, message):
                            MODULE.apply_override(registry, manifest, "p")

    def test_root_path_metrics_count_reachable_and_pruned_candidate_apis(self):
        registry = {
            "definitions": {
                "root": {"task": "category_classification", "pattern": "p", "layer": 1,
                         "parent_path": [], "semantic_label_map": {"cat-a": "0-0", "cat-b": "1-0"}},
            },
            "artifacts": {
                "api0": {"labels": ["a", "shared"]},
                "api1": {"labels": ["b", "shared"]},
            },
        }
        rows = MODULE.root_path_rows(
            {"pattern": "p"},
            [("k", "text", ["a", "b", "outside"], 1)],
            {0: ["0"]}, registry, {"cat-a": "api0", "cat-b": "api1"})
        self.assertEqual(rows[0]["candidate_true_api_count"], 2)
        self.assertEqual(rows[0]["non_candidate_true_api_count"], 1)
        self.assertEqual(rows[0]["root_reachable_true_api_count"], 1)
        self.assertEqual(rows[0]["root_pruned_true_api_count"], 1)
        self.assertEqual(rows[0]["root_true_api_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()

"""CPU checks for v1-CV ⑥ evaluate_v1_cv.py (no GPU, no model; writes only to temp dirs)."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "inference" / "evaluate_v1_cv.py"
spec = importlib.util.spec_from_file_location("v1_cv_evaluation_test_module", SCRIPT)
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)

NEW_V1_EVAL = ev.ROOT / "results/hierarchy/legacy_v1_group_fixed_eval_v1"

# Toy hierarchy "toy2": layer 1 -> groups 0 / 1; group 0 -> categories A, B; group 1 -> category C.
ROOT_UID, G0, G1 = "category/root", "category/g0", "category/g1"
API_A, API_B, API_C = "api/A", "api/B", "api/C"
LABELS = {ROOT_UID: ["0", "1"], G0: ["A", "B"], G1: ["C"], API_A: ["a1", "a2"], API_B: ["b1"], API_C: ["c1"]}
PATTERN = {"pattern": "toy2", "category_layers": 2}
CATEGORY_INDEX = {("toy2", 1, ()): ROOT_UID, ("toy2", 2, (0,)): G0, ("toy2", 2, (1,)): G1}
API_INDEX = {"A": API_A, "B": API_B, "C": API_C}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ScoringTests(unittest.TestCase):
    def evaluate(self, probabilities, truth):
        records = [(f"mashup:{i}", "text", t, None) for i, t in enumerate(truth)]
        with patch.object(ev.driver, "category_indexes", return_value=(CATEGORY_INDEX, API_INDEX)):
            return ev.evaluate_fold([PATTERN], records, LABELS, probabilities, {})["toy2"]

    def test_hand_computed_hierarchy(self):
        # m0: root -> 0 and 1 -> A, C -> {a1, a2, c1}; truth {a1, b1}: P=1/3 R=1/2 F1=0.4
        # m1: root exactly 0.5 -> selected (>=); B -> b1; truth {b1}: F1=1. A/C say yes but are not reached.
        # m2: nothing at the root -> empty recommendation -> 0
        probabilities = {ROOT_UID: [[0.9, 0.8], [0.5, 0.49], [0.1, 0.2]], G0: [[0.7, 0.2], [0.1, 0.6], [0.9, 0.9]],
                         G1: [[0.6], [0.9], [0.9]], API_A: [[0.8, 0.5], [0.9, 0.9], [0.9, 0.9]],
                         API_B: [[0.9], [0.7], [0.9]], API_C: [[0.9], [0.9], [0.9]]}
        rows = self.evaluate(probabilities, [["a1", "b1"], ["b1"], ["c1"]])
        self.assertEqual([r["pred_apis"] for r in rows], [["a1", "a2", "c1"], ["b1"], []])
        score = ev.score_rows(rows)
        self.assertAlmostEqual(score["f1"], (0.4 + 1 + 0) / 3)
        self.assertAlmostEqual(score["precision"], (1 / 3 + 1) / 3)
        self.assertAlmostEqual(score["recall"], (1 / 2 + 1) / 3)
        self.assertAlmostEqual(score["micro_f1"], 2 * 2 / (2 * 2 + 2 + 2))  # tp=2 fp=2 fn=2
        self.assertEqual((score["samples"], score["empty_recommendations"]), (3, 1))

    def test_untrained_api_classifier_recommends_nothing(self):
        probabilities = {ROOT_UID: [[0.9, 0.9]], G0: [[0.9, 0.1]], G1: [[0.9]], API_A: [[0.9, 0.1]], API_B: [[0.1]],
                         API_C: None}
        self.assertEqual(self.evaluate(probabilities, [["a1"]])[0]["pred_apis"], ["a1"])

    def test_cv_score_uses_sample_std_and_keeps_definition_order(self):
        f1 = {"p1": [0.40, 0.41, 0.39, 0.40, 0.41], "p2": [0.55, 0.30, 0.45, 0.25, 0.50]}
        scores = {f: {p: {"f1": f1[p][i], "precision": 0.0, "recall": 0.0, "micro_f1": 0.0, "empty_recommendations": i,
                          "mean_recommended_apis": 1.0} for p in f1} for i, f in enumerate(ev.FOLDS)}
        summary = ev.cv_summary(["p1", "p2"], scores)
        self.assertEqual([s["pattern"] for s in summary], ["p1", "p2"])  # not sorted by score
        for s in summary:
            values, mean = f1[s["pattern"]], sum(f1[s["pattern"]]) / 5
            self.assertAlmostEqual(s["f1"]["mean"], mean)
            self.assertAlmostEqual(s["f1"]["std"], (sum((v - mean) ** 2 for v in values) / 4) ** 0.5)
            self.assertEqual((s["f1"]["min"], s["f1"]["max"]), (min(values), max(values)))
        self.assertEqual(list(summary[1]["f1_rank_by_fold"].values()), [1, 2, 1, 2, 1])

    def test_tied_hierarchies_share_the_better_rank(self):
        base = {"precision": 0.0, "recall": 0.0, "micro_f1": 0.0, "empty_recommendations": 0, "mean_recommended_apis": 0.0}
        scores = {f: {p: {**base, "f1": v} for p, v in [("a", 0.5), ("b", 0.5), ("c", 0.4)]} for f in ev.FOLDS}
        self.assertEqual([s["f1_rank_by_fold"]["fold_01"] for s in ev.cv_summary(["a", "b", "c"], scores)], [1, 1, 3])


class InputCheckTests(unittest.TestCase):
    """A two-classifier run on disk: every difference from the plan must stop the evaluation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name) / "run"
        patcher = patch.object(ev, "EXPECTED_CLASSIFIERS", 2)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cv_ids = ["mashup:1", "mashup:2"]
        self.uids = {"api/A": ["a1", "a2"], "api/C": ["c1"]}
        outputs = {"classifiers.json": "c" * 64, **{f"partitions/{f}.json": f * 8 for f in ev.FOLDS}}
        self.tasks = {"manifest_sha256": "m" * 64, "manifest": {"outputs_sha256": outputs},
                      "classifiers": {u: {"output_labels": z} for u, z in self.uids.items()}}
        self.task = {"api/A": {"stopping": "early_stopping", "fixed_epochs": None},
                     "api/C": {"stopping": "not_trained", "fixed_epochs": None}}
        identities = {f: {"tasks_manifest_sha256": "m" * 64, "partition_sha256": f * 8, "classifiers_sha256": "c" * 64,
                          "masked_texts_sha256": "x"} for f in ev.FOLDS}
        jobs = [{"partition": f, "uid": u} for f in ev.FOLDS for u in self.uids]
        self.identity = {"format_version": ev.LAUNCHER_FORMAT, "worker_format_version": ev.WORKER_FORMAT, "stage": "folds",
                         "partitions": ev.FOLDS, "pilot": None, "pilot_jobs": None, "tasks_manifest_sha256": "m" * 64,
                         "input_identities": identities,
                         "jobs_sha256": ev.digest([[j["partition"], j["uid"]] for j in jobs])}
        self.jobs = jobs
        self.save_plan()
        for j in jobs:
            self.save_job(j["partition"], j["uid"])
        write_json(self.run_dir / "all_completed.json", {"fingerprint": self.plan["fingerprint"], "count": 10})

    def save_plan(self):
        self.plan = {"identity": self.identity, "fingerprint": ev.digest(self.identity), "jobs": self.jobs}
        write_json(self.run_dir / "run_manifest.json", self.plan)

    def result_dir(self, fold, uid):
        return self.run_dir / "classifiers" / fold / uid / "attempt_0002" / "result"

    def save_job(self, fold, uid, **changes):
        """Consistent job; `changes` replace prediction fields (the hashes are updated, as a worker bug would do)."""
        task, result = self.task[uid], self.result_dir(fold, uid)
        trained = task["stopping"] != "not_trained"
        verification = {"trained": trained, "stopping": task["stopping"]}
        report = {"format_version": ev.WORKER_FORMAT, "classifier_uid": uid, "partition": fold, "trained": trained,
                  "inputs": self.identity["input_identities"][fold], **task}
        if trained:
            write_json(result / "predictions.json", {
                "format_version": ev.WORKER_FORMAT, "classifier_uid": uid, "partition": fold, "weights_sha256": "w",
                "entity_ids": self.cv_ids, "output_labels": self.uids[uid], "threshold": 0.5, "threshold_comparison": ">=",
                "probabilities": [[0.5] * len(self.uids[uid])] * len(self.cv_ids), **changes})
            hashes = {"weights_sha256": "w", "predictions_sha256": ev.sha(result / "predictions.json")}
            report.update(hashes)
            verification.update(hashes, actual_epochs=7)
        write_json(result / "training_results.json", report)
        write_json(result.parent.parent / "completed.json", {"partition": fold, "uid": uid, "attempt": "attempt_0002",
                                                             "fingerprint": self.plan["fingerprint"],
                                                             "verification": verification})

    def load(self, uid="api/A", fold="fold_01"):
        return ev.load_job(self.run_dir, self.plan, fold, uid, self.task[uid], self.uids[uid], self.cv_ids)

    def test_complete_run_is_accepted(self):
        self.assertEqual(ev.load_plan(self.run_dir, self.tasks)["fingerprint"], self.plan["fingerprint"])
        job = self.load()
        self.assertEqual((job["trained"], job["actual_epochs"], len(job["probabilities"])), (True, 7, 2))
        self.assertEqual(self.load("api/C"), {"trained": False, "actual_epochs": None, "probabilities": None})

    def test_incomplete_run_gives_no_score(self):
        (self.run_dir / "classifiers/fold_05/api/A/completed.json").unlink()
        with self.assertRaisesRegex(ValueError, r"Training is not complete \(9/10\)"):
            ev.load_plan(self.run_dir, self.tasks)

    def test_pilot_final_other_tasks_or_edited_plan_are_rejected(self):
        original = copy.deepcopy(self.identity)
        for change, message in [({"pilot": 3}, "Not the full folds run"), ({"pilot_jobs": ["x"]}, "Not the full folds run"),
                                ({"stage": "final"}, "Not the full folds run"),
                                ({"tasks_manifest_sha256": "z"}, "other task definitions"),
                                ({"jobs_sha256": "z"}, "job list was edited")]:
            self.identity = {**copy.deepcopy(original), **change}
            self.save_plan()
            with self.assertRaisesRegex(ValueError, message):
                ev.load_plan(self.run_dir, self.tasks)
        self.identity = original
        self.save_plan()
        write_json(self.run_dir / "run_manifest.json", {**self.plan, "fingerprint": "0" * 64})
        with self.assertRaisesRegex(ValueError, "fingerprint does not match"):
            ev.load_plan(self.run_dir, self.tasks)

    def test_prediction_content_must_match_the_plan(self):
        for change, message in [
                ({"entity_ids": ["mashup:2", "mashup:1"]}, "entities differ"),  # same mashups, other order
                ({"output_labels": ["a2", "a1"]}, "label order differs"),
                ({"threshold": 0.4}, "Threshold differs"), ({"threshold_comparison": ">"}, "Threshold differs"),
                ({"partition": "fold_02"}, "Prediction identity differs"),
                ({"weights_sha256": "other"}, "Prediction identity differs"),
                ({"probabilities": [[0.5, 0.5]]}, "Invalid probabilities"),
                ({"probabilities": [[0.5], [0.5]]}, "Invalid probabilities"),
                ({"probabilities": [[0.5, 1.5], [0.5, 0.5]]}, "Invalid probabilities"),
                ({"probabilities": [[0.5, float("nan")], [0.5, 0.5]]}, "Invalid probabilities")]:
            with self.subTest(change=change):
                self.save_job("fold_01", "api/A", **change)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_tampered_or_foreign_results_are_rejected(self):
        path = self.result_dir("fold_01", "api/A") / "predictions.json"
        path.write_text(path.read_text().replace("0.5,", "0.6,", 1))
        with self.assertRaisesRegex(ValueError, "Predictions changed"):
            self.load()
        marker = self.run_dir / "classifiers/fold_02/api/A/completed.json"
        write_json(marker, {**json.loads(marker.read_text()), "fingerprint": "other"})
        with self.assertRaisesRegex(ValueError, "Completion identity differs"):
            self.load(fold="fold_02")
        write_json(self.result_dir("fold_03", "api/C") / "predictions.json", {})
        with self.assertRaisesRegex(ValueError, "Untrained classifier has predictions"):
            self.load("api/C", "fold_03")

    def test_ground_truth_must_be_covered_once_nonempty_and_in_the_candidates(self):
        partitions = {f: {"cv_validation_mashup_ids": [f"mashup:{i}"]} for i, f in enumerate(ev.FOLDS)}
        truth = {f"mashup:{i}": ["a1"] for i in range(5)}
        classifiers = {"api/A": {"task": "api_classification", "output_labels": ["a1"]}}
        ev.check_ground_truth(partitions, truth, classifiers)
        for bad, message in [({**truth, "mashup:0": []}, "Empty or non-candidate"),
                             ({**truth, "mashup:0": ["zz"]}, "Empty or non-candidate"),
                             ({**truth, "mashup:9": ["a1"]}, "exactly once")]:
            with self.assertRaisesRegex(ValueError, message):
                ev.check_ground_truth(partitions, bad, classifiers)
        partitions["fold_02"]["cv_validation_mashup_ids"] = ["mashup:0"]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            ev.check_ground_truth(partitions, truth, classifiers)


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_write_new_and_refuse_existing(self):
        output = self.root / "eval" / "cv_score"
        ev.write_outputs(output, {"a.json": b"1", "fold_01/x.csv": b"2"})
        self.assertEqual((output / "fold_01/x.csv").read_bytes(), b"2")
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            ev.write_outputs(output, {"a.json": b"9"})
        self.assertEqual((output / "a.json").read_bytes(), b"1")
        self.assertEqual([p.name for p in output.parent.iterdir()], ["cv_score"])

    def test_failed_write_leaves_nothing(self):
        with self.assertRaises(TypeError):
            ev.write_outputs(self.root / "out", {"fold_01/a": b"1", "b": "not bytes"})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_dry_run_computes_no_score(self):
        loaded = {"tasks": {"partitions": {f: {"tasks": {"u": {"stopping": "early_stopping"}}} for f in ev.FOLDS}},
                  "plan": {"fingerprint": "f"}, "jobs": {f: {"u": {}} for f in ev.FOLDS}}
        out = io.StringIO()
        with patch.object(ev, "load_all", return_value=loaded), patch.object(ev, "compute") as compute, \
                contextlib.redirect_stdout(out):
            self.assertEqual(ev.main(["--output", str(self.root / "out")]), 0)
        compute.assert_not_called()
        self.assertIn("No score computed", out.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_failed_check_returns_nonzero_and_writes_nothing(self):
        err = io.StringIO()
        with patch.object(ev, "load_all", side_effect=ValueError("Training is not complete (1/10)")), \
                contextlib.redirect_stderr(err):
            self.assertEqual(ev.main(["--write", "--output", str(self.root / "out")]), 1)
        self.assertIn("not complete", err.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])


@unittest.skipUnless((NEW_V1_EVAL / "validation/run_summary.json").is_file(), "new v1 evaluation results not available")
class NewV1ReproductionTests(unittest.TestCase):
    """Real data, read-only: saved new v1 predictions scored by ⑥ must equal the existing evaluation exactly."""

    def reproduce(self, split, expected_patterns):
        directory = NEW_V1_EVAL / split
        records = []
        identity = json.loads((directory / "run_manifest.json").read_text())["identity"]
        for key, entry in json.loads(Path(next(iter(identity["datasets"].values()))).read_text()).items():
            text, apis, number = ev.driver.extract_record(entry)
            records.append((key, text, apis, number))
        self.assertEqual([r[0] for r in records], identity["sample_keys"])
        definitions = {d["classifier_uid"]: d for d in json.loads((ev.ROOT / ev.DEFINITIONS).read_text())["classifiers"]}
        labels, probabilities = {}, {}
        for path in (directory / "classifier_predictions").rglob("*.json"):
            saved = json.loads(path.read_text())
            labels[saved["classifier_uid"]] = saved["output_labels"]
            probabilities[saved["classifier_uid"]] = {int(i): v for i, v in saved["probabilities"].items()}
        patterns = [p for p in ev.driver.load_patterns() if p["pattern"] in identity["patterns"]]
        summaries = {s["pattern"]: s for s in json.loads((directory / "run_summary.json").read_text())["summaries"]}
        self.assertEqual(len(patterns), expected_patterns)
        results = ev.evaluate_fold(patterns, records, labels, probabilities, definitions)
        for p in patterns:
            name = p["pattern"]
            score = ev.score_rows(results[name])
            self.assertEqual(ev.driver.hashlib.sha256(ev.driver.csv_bytes(results[name])).hexdigest(),
                             summaries[name]["csv_sha256"], name)
            for ours, theirs in [("f1", "sample_mean_f1"), ("precision", "sample_mean_precision"),
                                 ("recall", "sample_mean_recall")]:
                self.assertEqual(score[ours], summaries[name][theirs], name)

    def test_all_16_hierarchies_on_the_fixed_100(self):
        self.reproduce("validation", 16)

    def test_selected_hierarchy_on_the_fixed_236(self):
        self.reproduce("test", 1)


if __name__ == "__main__":
    unittest.main()

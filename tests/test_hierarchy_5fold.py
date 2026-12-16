"""Five-fold coverage, validation-only selection, and held-out aggregation."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import evaluation_split
from data_prep.create_hierarchy_5fold_split import create_folds, fold_keys
from data_prep.create_validation_test_split import create_split
from analysis.summarize_hierarchy_5fold import load_folds, summarize
from inference import run_hierarchy_5fold as cv


class HierarchyFiveFoldTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source_root = self.root / "source"
        self.source = self.source_root / "layer1_direct_api" / "test_drop_unknown_samples_api_name_masked.json"
        self.train = self.root / "train.json"
        self.split_dir = self.root / "splits"
        self.results = self.root / "results"
        self.data = {f"sample-{i:02d}": [["category"], f"text {i} <API_NAME>", ["api"], i]
                     for i in range(11)}
        self.write(self.source, self.data)
        self.write(self.train, {"training-only": [["category"], "train", ["api"], 100]})
        self.candidates = []
        for i in range(16):
            path = self.source_root / "by_pattern" / f"p{i}" / self.source.name
            self.write(path, dict(reversed(list(self.data.items()))))
            task = cv.runner.make_task(layer=2, target=f"p{i}", layer1_category_num="2",
                                       script_name="mashup_dis_nosp_2layer_api.py", eval_path=path,
                                       results_dir=self.results)
            self.candidates.append(task)
        source_patch = patch.object(evaluation_split, "SOURCE_ROOT", self.source_root)
        source_patch.start()
        self.addCleanup(source_patch.stop)
        discover = patch.object(cv.runner, "discover_tasks", return_value=self.candidates)
        discover.start()
        self.addCleanup(discover.stop)
        self.executed = []

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def create(self, **kwargs):
        return create_folds(self.source_root, self.source, self.train, self.split_dir, **kwargs)

    def fake_run(self, task, python_cmd, skip_existing):
        self.executed.append(task)
        path = Path(task.evaluation_data_path)
        data = json.loads(path.read_text())
        fold_name = next(p.name for p in path.parents if p.name.startswith("fold_"))
        fold_index = int(fold_name.split("_")[1])
        split = "test" if "test" in path.parts else "validation"
        # Winner changes each fold. Test scores differ from validation scores.
        winner = self.candidates[fold_index - 1].name
        f1 = (0.9 if task.name == winner else 0.1) if split == "validation" else fold_index / 10
        output = Path(task.out_csv_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["idx", "text", "f1", "prediction"], escapechar="\\")
            writer.writeheader()
            writer.writerows({"idx": i, "text": entry[1], "f1": f1, "prediction": "api"}
                             for i, entry in enumerate(data.values()))
        return {"name": task.name, "status": "ok", "returncode": 0}

    def run_cli(self, extra=(), fake=None):
        with (patch.object(sys, "argv", ["run_hierarchy_5fold.py", "--split-dir", str(self.split_dir),
                                        "--results-dir", str(self.results), *extra]),
              patch.object(cv.runner, "run_task", side_effect=fake or self.fake_run),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            return cv.main()

    def test_coverage_reproducibility_variants_and_preservation(self):
        before = self.source.read_bytes()
        manifest = self.create()
        self.assertEqual(manifest, self.create())
        self.assertEqual(fold_keys(list(self.data)), fold_keys(list(reversed(self.data))))
        _, folds = load_folds(self.split_dir)
        self.assertEqual([m["splits"]["test"]["count"] for _, m in folds], [3, 2, 2, 2, 2])
        held_out = []
        for root, record in folds:
            held_out.extend(record["splits"]["test"]["keys"])
            for task in self.candidates:
                for split in ("validation", "test"):
                    path = evaluation_split.resolve_split_path(Path(task.evaluation_data_path), split, root)
                    actual = json.loads(path.read_text())
                    full = json.loads(Path(task.evaluation_data_path).read_text())
                    keys = set(record["splits"][split]["keys"])
                    self.assertEqual(list(actual), [k for k in full if k in keys])
                    self.assertEqual(actual, {k: v for k, v in full.items() if k in keys})
        self.assertCountEqual(held_out, self.data)
        self.assertEqual(len(set(held_out)), 11)
        self.assertEqual(self.source.read_bytes(), before)

    def test_existing_split_cannot_be_repartitioned(self):
        self.create()
        before = {p: p.read_bytes() for p in self.split_dir.rglob("*.json")}
        with self.assertRaises(FileExistsError):
            self.create(seed=7)
        self.assertEqual(before, {p: p.read_bytes() for p in self.split_dir.rglob("*.json")})

    def test_invalid_variant_or_train_overlap_leaves_no_output(self):
        self.write(self.train, {"sample-00": self.data["sample-00"]})
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.create()
        self.assertFalse(self.split_dir.exists())
        self.write(self.train, {"train-only": self.data["sample-00"]})
        self.write(Path(self.candidates[-1].evaluation_data_path), {"bad": self.data["sample-00"]})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.create()
        self.assertFalse(self.split_dir.exists())

    def test_manifest_and_source_tampering_rejected(self):
        self.create()
        fold_manifest = self.split_dir / "fold_1" / "manifest.json"
        original = fold_manifest.read_bytes()
        fold_manifest.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_folds(self.split_dir)
        fold_manifest.write_bytes(original)
        self.source.write_bytes(self.source.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Source has changed"):
            evaluation_split.resolve_split_path(self.source, "test", self.split_dir / "fold_1")

    def test_dry_run_is_read_only(self):
        self.create()
        self.assertEqual(self.run_cli(["--dry-run"]), 0)
        self.assertFalse(self.results.exists())
        self.assertEqual(self.executed, [])

    def test_missing_candidate_or_corrupt_subset_fails_before_runs(self):
        self.create()
        with patch.object(cv.runner, "discover_tasks", return_value=self.candidates[:-1]):
            self.assertEqual(self.run_cli(), 1)
        data = self.split_dir / "fold_5" / "test" / Path(self.candidates[-1].evaluation_data_path).relative_to(self.source_root)
        data.write_bytes(data.read_bytes() + b"\n")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.results.exists())
        self.assertEqual(self.executed, [])

    def test_end_to_end_selection_and_weighted_aggregation(self):
        self.create()
        self.assertEqual(self.run_cli(), 0)
        summary = json.loads((self.results / "summary.json").read_text())
        self.assertEqual(len(self.executed), 85)
        self.assertAlmostEqual(summary["fold_mean_f1"], 0.3)
        self.assertAlmostEqual(summary["fold_std_f1"], statistics.stdev([.1, .2, .3, .4, .5]))
        self.assertAlmostEqual(summary["pooled_sample_mean_f1"], (3 * .1 + 2 * (.2 + .3 + .4 + .5)) / 11)
        self.assertEqual([f["pattern"] for f in summary["folds"]], [t.name for t in self.candidates[:5]])
        predictions = json.loads((self.results / "oof_predictions.json").read_text())
        self.assertCountEqual([p["sample_key"] for p in predictions], self.data)
        self.assertTrue(all(p["prediction"]["prediction"] == "api" for p in predictions))
        self.assertEqual(summary, summarize(self.split_dir, self.results))
        # A rerun cannot overwrite the completed experiment.
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(len(self.executed), 85)

    def test_failed_validation_never_runs_test_or_aggregates(self):
        self.create()
        self.assertEqual(self.run_cli(fake=lambda *a, **kw: {"returncode": 1}), 1)
        self.assertFalse((self.results / "fold_1" / "test").exists())
        self.assertFalse((self.results / "summary.json").exists())

    def test_summary_rejects_changed_selection_and_test_rows(self):
        self.create()
        self.assertEqual(self.run_cli(), 0)
        selection_path = self.results / "fold_1" / "validation" / "selection.json"
        saved = selection_path.read_bytes()
        value = json.loads(saved)
        value["selected_pattern"] = self.candidates[10].name
        self.write(selection_path, value)
        with self.assertRaisesRegex(ValueError, "Selection changed"):
            summarize(self.split_dir, self.results)
        selection_path.write_bytes(saved)
        csv_path = self.results / "fold_1" / "test" / f"{self.candidates[0].name}_results.csv"
        csv_path.write_text("idx,text,f1\n0,wrong,0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "CSV count"):
            summarize(self.split_dir, self.results)

    def test_fixed_100_236_sampler_is_unchanged(self):
        output = self.root / "legacy-split"
        manifest = create_split(self.source_root, self.source, self.train, output, 3, 42)
        self.assertEqual(manifest["sampling"], "random.Random(seed).sample(sorted(mashup_keys), validation_size)")
        self.assertEqual(manifest["splits"]["validation"]["count"], 3)


if __name__ == "__main__":
    unittest.main()

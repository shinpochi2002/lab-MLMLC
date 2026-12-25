"""CPU checks for the v1-CV launcher run_v1_cv.py (no torch, no GPU; a fake worker subprocess; temp dirs only)."""
import contextlib
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "run_v1_cv.py"
spec = importlib.util.spec_from_file_location("v1_cv_launcher_test_module", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)
tf = launcher.tf
tasks_mod = launcher.tasks_mod

FAKE_WORKER = r'''
import hashlib, json, os, sys
from pathlib import Path
out, payload_path, key = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
payload = json.loads(payload_path.read_text())
print('{"epoch": 1, "train_loss": 0.5}', flush=True)
if key in payload["fail"]:
    print("Traceback (most recent call last):\nRuntimeError: simulated failure", flush=True)
    sys.exit(3)
out.mkdir(parents=True)
report = payload["reports"][key]
if report["partition"] != "final" and report["trained"]:
    (out / "predictions.json").write_text(json.dumps({"probabilities": [[0.5]]}))
    report["predictions_sha256"] = hashlib.sha256((out / "predictions.json").read_bytes()).hexdigest()
if key not in payload["skip_results"]:
    (out / "training_results.json").write_text(json.dumps(report))
'''


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class LauncherCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        uids = ["api_classification/category_a", "category_classification/x/layer_01_parent_root"]
        classifiers = {}
        for uid in uids:
            pool = write_json(self.root / "pools" / (uid.replace("/", "_") + ".json"), {"classifier_uid": uid})
            classifiers[uid] = {"task": uid.split("/")[0], "output_labels": ["a"], "input_path": str(pool.relative_to(self.root)),
                                "input_sha256": tf.recipe.sha(pool), "m2_negatives": False}
        self.tasks_dir = self.root / "tasks"
        files = {"classifiers.json": classifiers}
        for name in tasks_mod.FOLDS + [tasks_mod.FINAL]:
            tasks = {}
            for uid in uids:
                not_trained = name == "fold_02" and uid == uids[0]
                tasks[uid] = {"stopping": "not_trained" if not_trained else "fixed_epochs",
                              "fixed_epochs": None if not_trained else 3,
                              "train_entity_ids": [] if not_trained else ["mashup:1"], "early_stopping_entity_ids": []}
            files[f"partitions/{name}.json"] = {"partition": name, "tasks": tasks,
                                                "cv_validation_mashup_ids": [] if name == tasks_mod.FINAL else ["mashup:9"]}
        hashes = {n: tf.recipe.sha(write_json(self.tasks_dir / n, v)) for n, v in files.items()}
        write_json(self.tasks_dir / "manifest.json", {"format_version": tasks_mod.FORMAT_VERSION, "outputs_sha256": hashes})
        self.masked_dir = self.root / "masked"
        masked = write_json(self.masked_dir / "mashup_masked_texts.json", {"mashup:9": {"masked_text": "x"}})
        write_json(self.masked_dir / "manifest.json", {
            "format_version": tf.MASKED_FORMAT_VERSION, "inputs": {"unified_records": {"sha256": tasks_mod.RECORDS_SHA256}},
            "fixed336_reproduction": {"records": 336, "mismatches": 0},
            "outputs_sha256": {"mashup_masked_texts.json": tf.recipe.sha(masked)}})
        self.cache = self.root / "cache"
        write_json(self.cache / "config.json", {"hidden_size": 32})
        (self.cache / "vocab.txt").write_text("[PAD]\n", encoding="utf-8")
        self.fake = self.root / "fake_worker.py"
        self.fake.write_text(FAKE_WORKER, encoding="utf-8")
        self.payload = self.root / "payload.json"
        self.output = self.root / "out"
        self.patches = [patch.object(tf, "DATA_ROOT", self.root), patch.object(launcher, "EXPECTED_CLASSIFIERS", 2),
                        patch.object(launcher, "worker_command", self.command)]
        for p in self.patches:
            p.start()
        self.uids = uids

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def command(self, plan, job, attempt):
        return [sys.executable, "-I", str(self.fake), str(attempt / "result"), str(self.payload),
                f"{job['partition']}/{job['uid']}"]

    def plan(self, stage="folds"):
        return launcher.build_plan(stage=stage, tasks_dir=self.tasks_dir, masked_dir=self.masked_dir,
                                   output=self.output, device="cpu", cache=self.cache)

    def reports(self, plan):
        identity = plan["identity"]
        impl = {k: v for k, v in identity["implementation_sha256"].items()
                if k != str(Path(launcher.__file__).resolve().relative_to(launcher.ROOT))}
        env = identity["environment"]
        out = {}
        for job in plan["jobs"]:
            report = {"format_version": tf.FORMAT_VERSION, "classifier_uid": job["uid"], "partition": job["partition"],
                      "inputs": identity["input_identities"][job["partition"]], "implementation_sha256": impl,
                      "stopping": job["stopping"], "fixed_epochs": job["fixed_epochs"],
                      "trained": job["stopping"] != "not_trained"}
            if report["trained"]:
                report.update(
                    environment={"torch": env["packages"]["torch"], "transformers": env["packages"]["transformers"],
                                 "pytorch_lightning": env["packages"]["pytorch_lightning"], "device": "cpu",
                                 "gpu_name": None, "nvidia_driver": None},
                    pretrained={"files_sha256": env["cache_files_sha256"]},
                    determinism={"use_deterministic_algorithms": True, "cudnn_benchmark": False, "USE_HUB_KERNELS": "0"},
                    fit={"actual_epochs": 3, "dropout_active_in_training": True, "train_mode_checked_batches": 3},
                    weights_sha256="w" * 64, weights_saved=False)
            out[f"{job['partition']}/{job['uid']}"] = report
        return out

    def set_payload(self, plan, fail=(), skip_results=()):
        write_json(self.payload, {"reports": self.reports(plan), "fail": list(fail), "skip_results": list(skip_results)})

    def progress(self):
        return json.loads((self.output / "progress.json").read_text(encoding="utf-8"))

    def run_quiet(self, plan):
        with contextlib.redirect_stdout(io.StringIO()):
            launcher.run_plan(plan, 3)


class PlanTests(LauncherCase):
    def test_plan_lists_all_jobs_and_dry_run_writes_nothing(self):
        plan = self.plan()
        self.assertEqual(len(plan["jobs"]), 10)
        self.assertEqual([j["partition"] for j in plan["jobs"][:2]], ["fold_01", "fold_01"])  # fold by fold
        report = launcher.dry_run_report(plan)
        self.assertEqual(report["output_state"], "new")
        self.assertEqual(report["estimate"]["stopping_counts"]["not_trained"], 1)
        self.assertFalse(self.output.exists())
        self.assertNotIn("PYTHONHASHSEED", launcher.WORKER_ENV)
        self.assertEqual(launcher.WORKER_ENV["USE_HUB_KERNELS"], "0")

    def test_pilot_takes_first_jobs_and_never_the_production_output(self):
        plan = launcher.build_plan(stage="folds", tasks_dir=self.tasks_dir, masked_dir=self.masked_dir,
                                   output=self.output, device="cpu", cache=self.cache, pilot=3)
        self.assertEqual(len(plan["jobs"]), 3)
        self.assertNotEqual(plan["fingerprint"], self.plan()["fingerprint"])
        with self.assertRaisesRegex(ValueError, "--pilot needs an explicit --output"):
            launcher.main(["--dry-run", "--stage", "folds", "--pilot", "3", "--tasks-dir", str(self.tasks_dir),
                           "--masked-dir", str(self.masked_dir), "--cache", str(self.cache)])

    def test_pilot_jobs_by_name_keep_production_order(self):
        keys = [f"fold_02/{self.uids[1]}", f"fold_01/{self.uids[0]}"]
        plan = launcher.build_plan(stage="folds", tasks_dir=self.tasks_dir, masked_dir=self.masked_dir,
                                   output=self.output, device="cpu", cache=self.cache, pilot_jobs=keys)
        self.assertEqual([f"{j['partition']}/{j['uid']}" for j in plan["jobs"]], sorted(keys))
        with self.assertRaisesRegex(ValueError, "Unknown --pilot-job"):
            launcher.build_plan(stage="folds", tasks_dir=self.tasks_dir, masked_dir=self.masked_dir,
                                output=self.output, device="cpu", cache=self.cache, pilot_jobs=["fold_09/x"])
        with self.assertRaisesRegex(ValueError, "--pilot needs an explicit --output"):
            launcher.main(["--dry-run", "--stage", "folds", "--pilot-job", keys[0], "--tasks-dir", str(self.tasks_dir),
                           "--masked-dir", str(self.masked_dir), "--cache", str(self.cache)])

    def test_pilot_output_inside_or_containing_production_is_refused(self):
        production = {"folds": self.root / "prod" / "v1_cv_folds_v1", "final": self.root / "prod" / "v1_cv_final_v1"}
        common = ["--dry-run", "--stage", "folds", "--pilot", "3", "--tasks-dir", str(self.tasks_dir),
                  "--masked-dir", str(self.masked_dir), "--cache", str(self.cache), "--device", "cpu"]
        with patch.object(launcher, "DEFAULT_OUTPUT", production):
            for bad in [production["folds"], production["folds"] / "pilot", production["final"] / "x" / "y",
                        self.root / "prod", self.root]:
                with self.assertRaisesRegex(ValueError, "--pilot needs an explicit --output outside"):
                    launcher.main(common + ["--output", str(bad)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launcher.main(common + ["--output", str(self.root / "prod" / "pilot_x")]), 0)
        self.assertFalse((self.root / "prod").exists())

    def test_fingerprint_covers_all_distributions_and_cuda_environment(self):
        env = self.plan()["identity"]["environment"]
        for name, version in env["packages"].items():
            if version is not None:
                self.assertIn(f"{name.replace('_', '-')}=={version}", env["distributions"])
        self.assertIsNone(env["cudnn"])  # CPU plan: cuDNN is not used
        base_fp = self.plan()["fingerprint"]
        with patch.object(launcher, "installed_distributions", return_value=["triton==0.0.0"]):
            self.assertNotEqual(self.plan()["fingerprint"], base_fp)
        with patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "7"}):
            plan = self.plan()
            self.assertEqual(plan["identity"]["environment"]["inherited_env"]["CUDA_VISIBLE_DEVICES"], "7")
            self.assertNotEqual(plan["fingerprint"], base_fp)
        with patch.dict(launcher.os.environ, {"UNRELATED_VARIABLE_FOR_TEST": "1"}):
            self.assertEqual(self.plan()["fingerprint"], base_fp)

    def test_final_stage_needs_no_masked_inputs(self):
        plan = launcher.build_plan(stage="final", tasks_dir=self.tasks_dir, masked_dir=None, output=self.output,
                                   device="cpu", cache=self.cache)
        self.assertEqual([j["partition"] for j in plan["jobs"]], ["final", "final"])

    def test_changed_inputs_are_rejected(self):
        write_json(self.root / "pools" / "api_classification_category_a.json", {"classifier_uid": "changed"})
        with self.assertRaisesRegex(ValueError, "Pool hash differs"):
            self.plan()


class RunTests(LauncherCase):
    def test_full_run_then_resume_skips_verified_jobs(self):
        plan = self.plan()
        self.set_payload(plan)
        self.run_quiet(plan)
        progress = self.progress()
        self.assertEqual((progress["state"], progress["completed"], progress["total"]), ("complete", 10, 10))
        self.assertEqual(progress["per_partition"]["fold_02"], {"completed": 2, "total": 2})
        job = self.output / "classifiers/fold_01" / self.uids[1]
        self.assertTrue((job / "attempt_0001/stdout.log").read_text().startswith('{"epoch": 1'))
        self.assertTrue((job / "completed.json").is_file())
        with (self.output / "summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 10)
        self.run_quiet(self.plan())  # resume: nothing re-trained
        self.assertFalse((job / "attempt_0002").exists())
        self.assertEqual(self.progress()["state"], "complete")

    def test_failure_stops_and_resume_uses_a_new_attempt(self):
        plan = self.plan()
        key = f"fold_01/{self.uids[1]}"
        self.set_payload(plan, fail=[key])
        with self.assertRaisesRegex(ValueError, "Worker exit code 3"):
            self.run_quiet(plan)
        progress = self.progress()
        self.assertEqual((progress["state"], progress["current"], progress["completed"]), ("failed", key, 1))
        job = self.output / "classifiers/fold_01" / self.uids[1]
        self.assertIn("simulated failure", (job / "attempt_0001/stdout.log").read_text())
        self.assertTrue((job / "attempt_0001/failure.json").is_file())
        self.set_payload(plan)
        self.run_quiet(self.plan())
        self.assertTrue((job / "attempt_0001").is_dir())  # failed attempt preserved
        self.assertEqual(json.loads((job / "completed.json").read_text())["attempt"], "attempt_0002")
        self.assertEqual(self.progress()["state"], "complete")

    def test_missing_training_results_is_not_completion(self):
        plan = self.plan()
        self.set_payload(plan, skip_results=[f"fold_01/{self.uids[0]}"])
        with self.assertRaisesRegex(ValueError, "incomplete attempt"):
            self.run_quiet(plan)
        self.assertEqual(self.progress()["state"], "failed")

    def test_wrong_result_is_rejected(self):
        plan = self.plan()
        payload_plan = copy.deepcopy(plan)
        for job in payload_plan["jobs"]:
            job["fixed_epochs"] = 50
        self.set_payload(payload_plan)
        with self.assertRaisesRegex(ValueError, "Stopping differs"):
            self.run_quiet(plan)

    def cuda_plan_and_reports(self, report_cudnn):
        plan = copy.deepcopy(self.plan())
        plan["identity"]["environment"].update(device="cuda:0", cudnn=91300)
        reports = self.reports(plan)
        for report in reports.values():
            if report["trained"]:
                report["environment"].update(device="cuda:0", cudnn=report_cudnn)
        write_json(self.payload, {"reports": reports, "fail": [], "skip_results": []})
        return plan

    def test_cudnn_mismatch_on_cuda_is_rejected(self):
        plan = self.cuda_plan_and_reports(91000)
        with self.assertRaisesRegex(ValueError, "cuDNN version differs"):
            self.run_quiet(plan)

    def test_cudnn_match_on_cuda_completes(self):
        plan = self.cuda_plan_and_reports(91300)
        self.run_quiet(plan)
        self.assertEqual(self.progress()["state"], "complete")

    def test_unreadable_cudnn_gives_a_clear_error(self):
        self.assertIsNone(launcher.cudnn_version("cpu"))
        with patch.object(launcher.subprocess, "run", side_effect=launcher.subprocess.CalledProcessError(1, "x")):
            with self.assertRaisesRegex(ValueError, "Could not read the cuDNN version"):
                launcher.cudnn_version("cuda:0")

    def test_tampered_completed_result_stops_resume(self):
        plan = self.plan()
        self.set_payload(plan)
        self.run_quiet(plan)
        prediction = self.output / "classifiers/fold_03" / self.uids[0] / "attempt_0001/result/predictions.json"
        prediction.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Predictions hash differs"):
            self.run_quiet(self.plan())

    def test_environment_change_refuses_resume(self):
        plan = self.plan()
        self.set_payload(plan)
        self.run_quiet(plan)
        (self.cache / "vocab.txt").write_text("[PAD]\n[UNK]\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"changed since this run started \(environment\)\. Resume refused"
                                                r".*Changes: environment\.cache_files_sha256\.vocab\.txt: "):
            launcher.initialize(self.output, self.plan())
        report = launcher.dry_run_report(self.plan())
        self.assertEqual(report["output_state"], "fingerprint differs (refused by --run)")
        self.assertTrue(report["fingerprint_changes"][0].startswith("environment.cache_files_sha256.vocab.txt: "))
        self.assertEqual(launcher.identity_changes({"d": ["a==1", "b==1"]}, {"d": ["a==2", "b==1"]}),
                         ["d: removed ['a==1'] added ['a==2']"])

    def test_unmanaged_output_and_concurrent_launcher_are_refused(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "not managed"):
            launcher.initialize(self.output, self.plan())
        self.output.rmdir()
        plan = self.plan()
        launcher.initialize(self.output, plan)
        with launcher.run_lock(self.output):
            with self.assertRaisesRegex(ValueError, "Another launcher"):
                with launcher.run_lock(self.output):
                    pass


if __name__ == "__main__":
    unittest.main()

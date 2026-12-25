"""CPU checks for v1-CV ② build_fold_tasks.py (no GPU, writes only to temp dirs)."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

SCRIPT = Path(__file__).resolve().parents[1] / "common_cv" / "build_fold_tasks.py"
spec = importlib.util.spec_from_file_location("v1_cv_build_fold_tasks_test_module", SCRIPT)
tasks = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tasks
spec.loader.exec_module(tasks)


def member(eid, group, targets=()):
    return {"entity_id": eid, "group_id": group, "target_labels": list(targets)}


def record(eid, group, source="mashup", apis=()):
    return {"entity_id": eid, "group_id": group, "source_type": source, "api_labels": list(apis),
            "normalized_text_sha256": "text-" + eid}


# Groups: t* = inner train, e* = inner ES, v* = CV validation fold.
ROLE = {"t1": "train", "t2": "train", "t3": "train", "t4": "train", "t5": "train", "t6": "train", "t7": "train",
        "e1": "early_stopping", "e2": "early_stopping", "e3": "early_stopping", "e4": "early_stopping",
        "v1": "validation", "v2": "validation"}


def single_output_classifier():
    positives = [member("mashup:1", "t1", ["a"]), member("api:9", "t2", ["a"]), member("mashup:2", "e1", ["a"]),
                 member("mashup:3", "v1", ["a"])]
    negatives = [member("mashup:10", "t1"), member("mashup:11", "t3"), member("mashup:12", "t4"),
                 member("mashup:13", "t5"), member("mashup:14", "t6"), member("mashup:15", "t7"),
                 member("mashup:20", "e2"), member("mashup:21", "e3"), member("mashup:22", "e4"),
                 member("mashup:30", "v1"), member("mashup:31", "v2")]
    return {"uid": "api_classification/category_toy", "task": "api_classification", "output_labels": ["a"],
            "m2_negatives": True, "positives": positives, "negative_candidates": negatives}


def lookup_for(c):
    out = {}
    for m in c["positives"]:
        source = "api" if m["entity_id"].startswith("api:") else "mashup"
        out[m["entity_id"]] = record(m["entity_id"], m["group_id"], source, m["target_labels"])
    for m in c["negative_candidates"]:
        out[m["entity_id"]] = record(m["entity_id"], m["group_id"], "mashup", ["other"])
    return out


EMPTY_EXCLUSION = {"fixed_evaluation_entity_ids": [], "fixed_evaluation_text_sha256": []}


class StoppingRuleTests(unittest.TestCase):
    def test_rule_matches_design(self):
        self.assertEqual(tasks.stopping_rule(0, 5)["stopping"], "not_trained")
        self.assertEqual(tasks.stopping_rule(4, 1), {"stopping": "early_stopping", "fixed_epochs": None})
        self.assertEqual(tasks.stopping_rule(1, 0), {"stopping": "fixed_epochs", "fixed_epochs": 3})
        self.assertEqual(tasks.stopping_rule(2, 0), {"stopping": "fixed_epochs", "fixed_epochs": 50})


class M2NegativeTests(unittest.TestCase):
    def setUp(self):
        self.c = single_output_classifier()
        self.task = tasks.build_task(self.c, ROLE)

    def test_negatives_come_only_from_the_same_partition_and_never_from_cv_fold(self):
        train = set(self.task["train_entity_ids"])
        es = set(self.task["early_stopping_entity_ids"])
        self.assertTrue({"mashup:1", "api:9"} <= train)
        self.assertEqual(es & {"mashup:30", "mashup:31", "mashup:3"}, set())
        self.assertEqual(train & {"mashup:30", "mashup:31", "mashup:3"}, set())
        self.assertTrue(all(ROLE[g] == "train" for g in
                            self.task["negative_sampling"]["train"]["group_ids"]))
        self.assertTrue(all(ROLE[g] == "early_stopping" for g in
                            self.task["negative_sampling"]["early_stopping"]["group_ids"]))

    def test_ratio_is_one_to_three_with_positive_group_negatives_first(self):
        train_neg = self.task["negative_sampling"]["train"]
        self.assertEqual(train_neg["requested_negatives"], 6)  # 2 train positives x 3
        self.assertEqual(train_neg["actual_negatives"], 6)
        self.assertIn("mashup:10", train_neg["entity_ids"])  # shares group t1 with a positive
        es_neg = self.task["negative_sampling"]["early_stopping"]
        self.assertEqual(es_neg["actual_negatives"], 3)
        self.assertEqual(self.task["stopping"], "early_stopping")
        self.assertEqual(self.task["cv_validation_positive"], 1)

    def test_sampling_is_deterministic(self):
        self.assertEqual(self.task, tasks.build_task(copy.deepcopy(self.c), ROLE))

    def test_no_es_positive_gives_fixed_epochs_and_no_es_data(self):
        c = single_output_classifier()
        c["positives"] = [m for m in c["positives"] if m["group_id"] != "e1"]
        task = tasks.build_task(c, ROLE)
        self.assertEqual((task["stopping"], task["fixed_epochs"]), ("fixed_epochs", 50))
        self.assertEqual(task["early_stopping_entity_ids"], [])
        c["positives"] = [m for m in c["positives"] if m["entity_id"] != "api:9"]
        self.assertEqual(tasks.build_task(c, ROLE)["fixed_epochs"], 3)

    def test_empty_inner_train_is_not_trained(self):
        c = single_output_classifier()
        c["positives"] = [m for m in c["positives"] if ROLE[m["group_id"]] != "train"]
        task = tasks.build_task(c, ROLE)
        self.assertEqual(task["stopping"], "not_trained")
        self.assertEqual((task["train_entity_ids"], task["early_stopping_entity_ids"]), ([], []))


class MultiOutputAndCategoryTests(unittest.TestCase):
    def test_multi_output_api_and_category_use_positives_only_split_by_shared_roles(self):
        c = {"uid": "category_classification/x/layer_01_parent_root", "task": "category_classification",
             "output_labels": ["1", "2"], "m2_negatives": False, "negative_candidates": [],
             "positives": [member("mashup:1", "t1", ["1"]), member("api:2", "e1", ["2"]),
                           member("mashup:3", "v1", ["1", "2"])]}
        task = tasks.build_task(c, ROLE)
        self.assertEqual(task["train_entity_ids"], ["mashup:1"])
        self.assertEqual(task["early_stopping_entity_ids"], ["api:2"])
        self.assertNotIn("negative_sampling", task)


def multi_output_api_classifier():
    """Two-label API classifier: every inner-train positive uses "a" (no train negative for "a")."""
    c = single_output_classifier()
    c.update(uid="api_classification/category_multi", output_labels=["a", "b"], m2_negatives=False,
             positives=[member("mashup:1", "t1", ["a"]), member("api:9", "t2", ["a", "b"]),
                        member("mashup:2", "e1", ["b"]),  # ES lacks "a": must not affect the train-only decision
                        member("mashup:3", "v1", ["b"])])  # CV fold lacks "a": must not affect it either
    return c


class MultiOutputM2Tests(unittest.TestCase):
    """M2 extended (R1): a multi-output API label with no inner-train negative gets M2 negatives."""

    def test_label_without_train_negative_triggers_m2_from_train_ids_only(self):
        c = multi_output_api_classifier()
        task = tasks.build_task(c, ROLE)
        self.assertEqual(task["negative_sampling"]["reason"], {"labels_without_train_negative": ["a"]})
        train_neg = task["negative_sampling"]["train"]["entity_ids"]
        es_neg = task["negative_sampling"]["early_stopping"]["entity_ids"]
        self.assertEqual(len(train_neg), 6)  # 2 train positives x 3
        self.assertEqual(len(es_neg), 3)
        groups = {m["entity_id"]: m["group_id"] for m in c["negative_candidates"]}
        self.assertTrue(all(ROLE[groups[e]] == "train" for e in train_neg))
        self.assertTrue(all(ROLE[groups[e]] == "early_stopping" for e in es_neg))
        self.assertEqual(task["train_entity_ids"], sorted(["mashup:1", "api:9"] + train_neg))
        self.assertEqual(tasks.labels_without_train_negative(c, task), [])
        lookup = lookup_for(c)
        part = {"partition": "fold_01", "cv_validation_mashup_ids": ["mashup:3", "mashup:30", "mashup:31"],
                "tasks": {c["uid"]: task}}
        tasks.check_partition(part, [c], ROLE, lookup, EMPTY_EXCLUSION)
        summary = tasks.summarize(part, [c])
        self.assertEqual(summary["m2_multi_output_tasks"], {c["uid"]: ["a"]})
        self.assertEqual(summary["m2_single_output_tasks"], 0)
        self.assertEqual(summary["labels_without_train_negative"], 0)

    def test_every_label_with_a_train_negative_keeps_positives_only(self):
        c = multi_output_api_classifier()
        c["positives"].append(member("mashup:4", "t3", ["b"]))  # now "a" has a train negative
        task = tasks.build_task(c, ROLE)
        self.assertNotIn("negative_sampling", task)
        self.assertEqual(task["train_entity_ids"], ["api:9", "mashup:1", "mashup:4"])

    def test_single_output_reason_is_recorded(self):
        task = tasks.build_task(single_output_classifier(), ROLE)
        self.assertEqual(task["negative_sampling"]["reason"], "single_output")

    def test_label_without_train_negative_left_in_a_trained_task_is_rejected(self):
        for c in [multi_output_api_classifier(),
                  {"uid": "category_classification/toy", "task": "category_classification", "output_labels": ["x", "y"],
                   "m2_negatives": False, "negative_candidates": [],
                   "positives": [member("mashup:1", "t1", ["x", "y"]), member("mashup:2", "t2", ["x"]),
                                 member("mashup:5", "e1", ["y"])]}]:
            lookup = lookup_for(c)
            task = tasks.build_task(c, ROLE)
            task.pop("negative_sampling", None)
            for key, part_role in [("train_entity_ids", "train"), ("early_stopping_entity_ids", "early_stopping")]:
                task[key] = sorted(m["entity_id"] for m in c["positives"] if ROLE[m["group_id"]] == part_role)
            part = {"partition": "fold_01", "cv_validation_mashup_ids": [], "tasks": {c["uid"]: task}}
            self.assertTrue(tasks.labels_without_train_negative(c, task))
            with self.assertRaisesRegex(ValueError, "Label without train negative"):
                tasks.check_partition(part, [c], ROLE, lookup, EMPTY_EXCLUSION)


class CheckPartitionTests(unittest.TestCase):
    def setUp(self):
        self.c = single_output_classifier()
        self.lookup = lookup_for(self.c)
        self.part = {"partition": "fold_01", "cv_validation_mashup_ids": ["mashup:3", "mashup:30", "mashup:31"],
                     "tasks": {self.c["uid"]: tasks.build_task(self.c, ROLE)}}

    def test_valid_partition_passes(self):
        tasks.check_partition(self.part, [self.c], ROLE, self.lookup, EMPTY_EXCLUSION)

    def test_cv_fold_entity_in_training_is_rejected(self):
        self.part["tasks"][self.c["uid"]]["train_entity_ids"].append("mashup:30")
        with self.assertRaisesRegex(ValueError, "Role leakage"):
            tasks.check_partition(self.part, [self.c], ROLE, self.lookup, EMPTY_EXCLUSION)

    def test_fixed_evaluation_entity_or_text_is_rejected(self):
        exclusion = {"fixed_evaluation_entity_ids": [], "fixed_evaluation_text_sha256": ["text-mashup:1"]}
        with self.assertRaisesRegex(ValueError, "Fixed evaluation"):
            tasks.check_partition(self.part, [self.c], ROLE, self.lookup, exclusion)

    def test_negative_that_uses_the_api_is_rejected(self):
        self.lookup["mashup:10"]["api_labels"] = ["a"]
        with self.assertRaisesRegex(ValueError, "Invalid negative"):
            tasks.check_partition(self.part, [self.c], ROLE, self.lookup, EMPTY_EXCLUSION)

    def test_final_split_must_not_have_cv_fold(self):
        self.part["partition"] = tasks.FINAL
        with self.assertRaisesRegex(ValueError, "Final split"):
            tasks.check_partition(self.part, [self.c], ROLE, self.lookup, EMPTY_EXCLUSION)

    def test_fixed_evaluation_entity_in_cv_validation_fold_is_rejected(self):
        for exclusion in [{"fixed_evaluation_entity_ids": ["mashup:31"], "fixed_evaluation_text_sha256": []},
                          {"fixed_evaluation_entity_ids": [], "fixed_evaluation_text_sha256": ["text-mashup:31"]}]:
            with self.assertRaisesRegex(ValueError, "Fixed evaluation data in CV validation fold"):
                tasks.check_partition(self.part, [self.c], ROLE, self.lookup, exclusion)

    def test_category_label_without_train_positive_is_rejected(self):
        c = {"uid": "category_classification/toy", "task": "category_classification", "output_labels": ["x", "y"],
             "m2_negatives": False, "negative_candidates": [],
             "positives": [member("mashup:1", "t1", ["x"]), member("mashup:2", "e1", ["x", "y"])]}
        lookup = {"mashup:1": record("mashup:1", "t1"), "mashup:2": record("mashup:2", "e1")}
        part = {"partition": "fold_01", "cv_validation_mashup_ids": [], "tasks": {c["uid"]: tasks.build_task(c, ROLE)}}
        self.assertEqual(tasks.labels_without_train_positive(c, part["tasks"][c["uid"]]), ["y"])
        with self.assertRaisesRegex(ValueError, "Category label without train positive"):
            tasks.check_partition(part, [c], ROLE, lookup, EMPTY_EXCLUSION)
        c["positives"].append(member("mashup:3", "t2", ["y"]))
        lookup["mashup:3"] = record("mashup:3", "t2")
        part["tasks"][c["uid"]] = tasks.build_task(c, ROLE)
        tasks.check_partition(part, [c], ROLE, lookup, EMPTY_EXCLUSION)

    def test_final_summary_has_no_cv_validation_count(self):
        part = dict(self.part, partition=tasks.FINAL, cv_validation_mashup_ids=[])
        self.assertIsNone(tasks.summarize(part, [self.c])["api_without_cv_validation_positive"])
        self.assertEqual(tasks.summarize(self.part, [self.c])["api_without_cv_validation_positive"], 0)


class PinnedInputTests(unittest.TestCase):
    def test_changed_pinned_input_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "groups.json"
            path.write_text("[]", encoding="utf-8")
            with unittest.mock.patch.dict(tasks.PINNED_SHA256, {path: "0" * 64}), \
                    unittest.mock.patch.object(tasks, "ROOT", Path(directory).resolve()):
                with self.assertRaisesRegex(ValueError, "Pinned input changed"):
                    tasks.read_pinned(path)


class WriteTests(unittest.TestCase):
    def result(self):
        return {"classifiers": {"u": {}}, "final_split_groups": {"train_groups": [], "early_stopping_groups": []},
                "partitions": {"fold_01": {"partition": "fold_01", "cv_validation_mashup_ids": [], "tasks": {}}},
                "manifest": {"format_version": tasks.FORMAT_VERSION}}

    def test_write_new_and_refuse_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            tasks.write_outputs(self.result(), out)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["outputs_sha256"]["partitions/fold_01.json"],
                             tasks.sha256_file(out / "partitions/fold_01.json"))
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                tasks.write_outputs(self.result(), out)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["out"])

    def test_default_is_dry_run(self):
        self.assertFalse(tasks.parse_args([]).write)


@unittest.skipUnless(tasks.RECORDS.is_file() and tasks.GROUPS.is_file(), "group_5fold_v1 not available")
class RealSplitTests(unittest.TestCase):
    """Read-only: the reused split method reproduces group_5fold_v1; final split is a disjoint 80/20."""

    def test_folds_reproduced_and_final_split_covers_all_groups(self):
        lookup = tasks.load_records()
        roles, final = tasks.load_partitions(lookup)
        groups = {r["group_id"] for r in lookup.values()}
        self.assertEqual(set(final["train_groups"]) | set(final["early_stopping_groups"]), groups)
        self.assertFalse(set(final["train_groups"]) & set(final["early_stopping_groups"]))
        self.assertEqual(len(final["early_stopping_groups"]), round(0.2 * len(groups)))
        for fold in tasks.FOLDS:
            self.assertEqual(set(roles[fold]), groups)


@unittest.skipUnless(all(p.is_file() for p in list(tasks.PINNED_SHA256) + [tasks.NEW_V1_MANIFEST]),
                     "real inputs or new v1 run manifest not available")
class RealBuildTests(unittest.TestCase):
    """Read-only full dry-run build on real data (about 15 s, 1.3 GB RAM): nothing is written."""

    def test_full_build_matches_new_v1_and_design_counts(self):
        result = tasks.build()
        manifest = result["manifest"]
        self.assertEqual(manifest["new_v1_consistency"]["classifiers"], 805)
        self.assertEqual(len(result["classifiers"]), 805)
        self.assertEqual(sum(c["task"] == "category_classification" for c in result["classifiers"].values()), 653)
        self.assertEqual(sum(c["m2_negatives"] for c in result["classifiers"].values()), 68)
        self.assertEqual(sorted(result["partitions"]), sorted(tasks.FOLDS + [tasks.FINAL]))
        self.assertEqual(sum(manifest["summary"][f]["cv_validation_mashups"] for f in tasks.FOLDS), 3946)
        for name, summary in manifest["summary"].items():
            self.assertEqual(summary["m2_negative_shortage"], 0, name)
            self.assertEqual(summary["category_labels_without_train_positive"], 0, name)
            self.assertEqual(summary["labels_without_train_negative"], 0, name)
            self.assertEqual(summary["m2_single_output_tasks"], 68, name)
        # R1: on group_5fold_v1, 6 multi-output tasks in folds 02/04/05 need M2 negatives; none in final
        multi = {f: manifest["summary"][f]["m2_multi_output_tasks"] for f in tasks.FOLDS + [tasks.FINAL]}
        self.assertEqual(sum(len(v) for v in multi.values()), 6)
        self.assertEqual(multi[tasks.FINAL], {})
        self.assertEqual(manifest["summary"][tasks.FINAL]["stopping_counts"].get("not_trained", 0), 0)
        # deterministic: a second build gives identical partitions
        again = tasks.build()
        self.assertEqual(tasks.sha256_json(again["partitions"]), tasks.sha256_json(result["partitions"]))


if __name__ == "__main__":
    unittest.main()

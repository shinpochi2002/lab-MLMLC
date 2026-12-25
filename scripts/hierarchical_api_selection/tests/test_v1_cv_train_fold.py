"""CPU checks for v1-CV ③ train_fold.py with a tiny randomly initialised BERT (no GPU, temp dirs only).

Requires torch / transformers / pytorch_lightning (.venv) and a local bert-base-uncased vocab.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

try:
    import torch  # noqa: F401
    import pytorch_lightning  # noqa: F401
    from transformers import BertConfig, BertModel
    from huggingface_hub import snapshot_download
    VOCAB = Path(snapshot_download("bert-base-uncased", local_files_only=True)) / "vocab.txt"
    HAVE_TORCH = VOCAB.is_file()
except Exception:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

SCRIPT = Path(__file__).resolve().parents[1] / "common_cv" / "train_fold.py"
if HAVE_TORCH:
    spec = importlib.util.spec_from_file_location("v1_cv_train_fold_test_module", SCRIPT)
    train = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = train
    spec.loader.exec_module(train)

TEXTS = {
    "mashup:1": "map of local restaurants with reviews", "mashup:2": "weather forecast on a map",
    "mashup:3": "send text messages to friends", "mashup:4": "music playlist sharing site",
    "mashup:5": "photo gallery with maps", "mashup:6": "sms alerts for weather",
    "api:7": "mapping api for developers", "mashup:8": "video search engine",
}
TARGETS = {"mashup:1": ["maps"], "mashup:2": ["maps", "weather"], "mashup:3": ["sms"], "mashup:4": [],
           "mashup:5": ["maps"], "mashup:6": ["sms", "weather"], "api:7": ["maps"], "mashup:8": []}
LABELS = ["maps", "sms", "weather"]


def lookup():
    return {e: {"entity_id": e, "description": t, "group_id": "g" + e} for e, t in TEXTS.items()}


def es_task():
    return {"stopping": "early_stopping", "fixed_epochs": None,
            "train_entity_ids": ["api:7", "mashup:1", "mashup:3", "mashup:4"],
            "early_stopping_entity_ids": ["mashup:2", "mashup:6"]}


@unittest.skipUnless(HAVE_TORCH, "torch stack or local BERT vocab not available")
class TinyBertCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache = Path(cls.tmp.name) / "tiny_bert"
        torch.manual_seed(0)
        config = BertConfig(vocab_size=30522, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                            intermediate_size=37, max_position_embeddings=512)
        BertModel(config).save_pretrained(cls.cache)
        shutil.copy(VOCAB, cls.cache / "vocab.txt")
        (cls.cache / "tokenizer_config.json").write_text(json.dumps({"do_lower_case": True}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fit(self, task, task_kind="category_classification", uid="category_classification/x/layer_01_parent_root"):
        classifier = {"task": task_kind, "output_labels": LABELS}
        return train.fit_v1cv(uid, classifier, task, TARGETS, lookup(), str(self.cache), "cpu")


class DeterminismTests(TinyBertCase):
    def test_environment_check(self):
        ok = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "USE_HUB_KERNELS": "0"}
        self.assertEqual(train.determinism_environment_problems(ok), [])
        self.assertTrue(train.determinism_environment_problems({}))
        self.assertTrue(train.determinism_environment_problems({"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}))  # kernels default on
        self.assertTrue(train.determinism_environment_problems(dict(ok, USE_HUB_KERNELS="1")))
        self.assertTrue(train.determinism_environment_problems(
            {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NVIDIA_TF32_OVERRIDE": "1"}))

    def test_two_runs_give_identical_weights_history_and_probabilities(self):
        model_a, info_a, det = self.fit(es_task())
        model_b, info_b, _ = self.fit(es_task())
        self.assertTrue(det["use_deterministic_algorithms"])
        self.assertFalse(det["cuda_matmul_allow_tf32"] or det["cudnn_allow_tf32"] or det["cudnn_benchmark"])
        self.assertEqual(info_a["history"], info_b["history"])
        self.assertEqual(train.state_sha256(train.model_state(model_a)), train.state_sha256(train.model_state(model_b)))
        texts = [TEXTS["mashup:5"], TEXTS["mashup:8"]]
        self.assertEqual(train.predict(model_a, texts, str(self.cache), "cpu", LABELS),
                         train.predict(model_b, texts, str(self.cache), "cpu", LABELS))

    def test_state_hash_detects_any_change(self):
        model, _, _ = self.fit(dict(es_task(), stopping="fixed_epochs", fixed_epochs=1, early_stopping_entity_ids=[]))
        state = train.model_state(model)
        before = train.state_sha256(state)
        changed = {k: v.clone() for k, v in state.items()}
        key = sorted(changed)[0]
        changed[key].view(-1)[0] += 1e-6
        self.assertNotEqual(before, train.state_sha256(changed))
        self.assertFalse(any("loss_fn" in k for k in state))


class RecipeTests(TinyBertCase):
    def test_fixed_epochs_run_exactly_and_use_no_es_data(self):
        task = dict(es_task(), stopping="fixed_epochs", fixed_epochs=3, early_stopping_entity_ids=[])
        _, info, _ = self.fit(task)
        self.assertEqual(info["actual_epochs"], 3)
        self.assertEqual(info["validation_entity_ids"], [])
        self.assertTrue(all("val_loss" not in row for row in info["history"]))

    def test_m3_pos_weight_uses_train_ids_only(self):
        _, info, _ = self.fit(dict(es_task(), stopping="fixed_epochs", fixed_epochs=1, early_stopping_entity_ids=[]))
        train_only = train.recipe.label_weights(es_task()["train_entity_ids"], TARGETS, LABELS, False).tolist()
        all_ids = train.recipe.label_weights(list(TARGETS), TARGETS, LABELS, False).tolist()
        self.assertEqual(info["pos_weight"], train_only)
        self.assertNotEqual(info["pos_weight"], all_ids)
        self.assertEqual(info["weight_entity_ids"], es_task()["train_entity_ids"])

    def test_api_pos_weight_is_clamped_and_terminal_weights_are_kept(self):
        _, info, _ = self.fit(es_task(), "api_classification", "api_classification/category_toy")
        self.assertTrue(all(w <= 100 for w in info["pos_weight"]))
        self.assertFalse(info["best_weights_restored"])
        self.assertEqual(info["validation_loss"], info["history"][-1]["val_loss"])

    def test_m4_dropout_is_active_in_every_training_batch_including_after_es_validation(self):
        _, info, _ = self.fit(es_task())  # ES: Lightning switches to eval for val_loss and back
        self.assertTrue(info["dropout_active_in_training"])
        self.assertEqual(os.environ.get("USE_HUB_KERNELS"), "0")
        self.assertEqual(info["train_mode_checked_batches"], info["actual_epochs"])  # 4 ids, batch 8 -> 1 batch/epoch

    def test_m4_training_in_eval_mode_is_rejected(self):
        real = train.recipe.runtime_symbols

        def stuck_symbols(api):
            symbols = dict(real(api))
            base = symbols["BertForMultilabelClassification"]

            class StuckInEval(base):  # simulates the new v1 behaviour: BERT stays in eval mode
                def train(self, mode=True):
                    super().train(mode)
                    self.bert.eval()
                    return self
            symbols["BertForMultilabelClassification"] = StuckInEval
            return symbols
        with patch.object(train.recipe, "runtime_symbols", stuck_symbols):
            with self.assertRaisesRegex(ValueError, "eval mode during training"):
                self.fit(dict(es_task(), stopping="fixed_epochs", fixed_epochs=1, early_stopping_entity_ids=[]))

    def test_label_without_train_negative_is_rejected_before_training(self):
        # every train row uses "maps" -> neg=0 -> pos_weight 0 (R1): ② must have added M2 negatives
        task = {"stopping": "fixed_epochs", "fixed_epochs": 1, "train_entity_ids": ["api:7", "mashup:1", "mashup:5"],
                "early_stopping_entity_ids": []}
        for kind, uid in [("api_classification", "api_classification/category_toy"),
                          ("category_classification", "category_classification/x/layer_01_parent_root")]:
            with self.assertRaisesRegex(ValueError, "Zero pos_weight"):
                self.fit(task, kind, uid)

    def test_es_flag_must_match_es_data(self):
        with self.assertRaisesRegex(ValueError, "ES data must exist"):
            self.fit(dict(es_task(), early_stopping_entity_ids=[]))


class RunOneTests(TinyBertCase):
    """run_one end-to-end with toy task/pool/record/masked files under a patched ROOT."""

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        root = Path(self.work.name)
        self.root = root
        uid = "category_classification/x/layer_01_parent_root"
        self.uid = uid
        pool = {"classifier_uid": uid, "output_labels": LABELS,
                "members": [{"entity_id": e, "group_id": "g" + e, "target_labels": t} for e, t in TARGETS.items()]}
        (root / "pool.json").write_text(json.dumps(pool), encoding="utf-8")
        records = [{"entity_id": e, "description": t, "group_id": "g" + e} for e, t in TEXTS.items()]
        (root / "records.json").write_text(json.dumps(records), encoding="utf-8")
        self.tasks_dir = root / "tasks"
        (self.tasks_dir / "partitions").mkdir(parents=True)
        # Single-output API classifier with M2 negatives (mashups that do not use the API).
        self.api_uid = "api_classification/category_toy"
        api_pool = {"classifier_uid": self.api_uid, "output_labels": ["maps"],
                    "members": [{"entity_id": e, "group_id": "g" + e, "target_labels": ["maps"] if "maps" in t else []}
                                for e, t in TARGETS.items()]}
        (root / "api_pool.json").write_text(json.dumps(api_pool), encoding="utf-8")
        classifiers = {uid: {"task": "category_classification", "output_labels": LABELS, "input_path": "pool.json",
                             "input_sha256": train.recipe.sha(root / "pool.json"), "m2_negatives": False},
                       self.api_uid: {"task": "api_classification", "output_labels": ["maps"],
                                      "input_path": "api_pool.json", "m2_negatives": True,
                                      "input_sha256": train.recipe.sha(root / "api_pool.json")}}
        quick = dict(es_task(), stopping="fixed_epochs", fixed_epochs=1, early_stopping_entity_ids=[])
        api_es = {"stopping": "early_stopping", "fixed_epochs": None,
                  "train_entity_ids": ["api:7", "mashup:1", "mashup:3", "mashup:4"],  # 2 positives + 2 negatives
                  "early_stopping_entity_ids": ["mashup:2", "mashup:6"]}             # 1 positive + 1 negative
        files = {"classifiers.json": classifiers,
                 "partitions/fold_01.json": {"partition": "fold_01", "cv_validation_mashup_ids": ["mashup:5", "mashup:8"],
                                             "tasks": {uid: quick, self.api_uid: api_es}},
                 "partitions/final.json": {"partition": "final", "cv_validation_mashup_ids": [], "tasks": {uid: quick}},
                 "partitions/fold_02.json": {"partition": "fold_02", "cv_validation_mashup_ids": ["mashup:5"],
                                             "tasks": {uid: {"stopping": "not_trained", "fixed_epochs": None,
                                                             "train_entity_ids": [], "early_stopping_entity_ids": []}}}}
        hashes = {}
        for name, value in files.items():
            (self.tasks_dir / name).write_text(json.dumps(value), encoding="utf-8")
            hashes[name] = train.recipe.sha(self.tasks_dir / name)
        (self.tasks_dir / "manifest.json").write_text(json.dumps({"format_version": train.tasks_mod.FORMAT_VERSION,
                                                                   "outputs_sha256": hashes}), encoding="utf-8")
        self.masked_dir = root / "masked"
        self.masked_dir.mkdir()
        masked = {e: {"masked_text": "<API_NAME> " + t} for e, t in TEXTS.items() if e.startswith("mashup:")}
        (self.masked_dir / "mashup_masked_texts.json").write_text(json.dumps(masked), encoding="utf-8")
        records_path = root / "records.json"
        self.masked_manifest = {
            "format_version": train.MASKED_FORMAT_VERSION,
            "inputs": {"unified_records": {"sha256": train.recipe.sha(records_path)}},
            "fixed336_reproduction": {"records": 336, "masked_records": 168, "mismatches": 0},
            "outputs_sha256": {"mashup_masked_texts.json": train.recipe.sha(self.masked_dir / "mashup_masked_texts.json")}}
        (self.masked_dir / "manifest.json").write_text(json.dumps(self.masked_manifest), encoding="utf-8")
        self.patches = [patch.object(train, "DATA_ROOT", root),
                        patch.object(train.tasks_mod, "RECORDS", records_path),
                        patch.object(train.tasks_mod, "RECORDS_SHA256", train.recipe.sha(records_path))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.work.cleanup()

    def run_one(self, partition, out, uid=None):
        return train.run_one(tasks_dir=self.tasks_dir, partition=partition, uid=uid or self.uid,
                             masked_dir=self.masked_dir, out_dir=out, cache=str(self.cache), device="cpu")

    def test_fold_saves_masked_predictions_and_hash_but_no_weights(self):
        out = self.root / "out_fold"
        report = self.run_one("fold_01", out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["predictions.json", "training_results.json"])
        predictions = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(predictions["entity_ids"], ["mashup:5", "mashup:8"])
        self.assertEqual(len(predictions["probabilities"]), 2)
        self.assertEqual(predictions["weights_sha256"], report["weights_sha256"])
        self.assertFalse(report["weights_saved"])
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            self.run_one("fold_01", out)
        again = self.run_one("fold_01", self.root / "out_fold_again")
        self.assertEqual(again["weights_sha256"], report["weights_sha256"])
        self.assertEqual(again["predictions_sha256"], report["predictions_sha256"])
        # Reproduction record: legacy scripts, launcher base and pretrained files are hashed; device is recorded.
        files = report["implementation_sha256"]
        for name in ["mashup_clu_mlc_nosp_nostop_category_kfold.py", "mashup_clu_mlc_nosp_nostop_layer1.py",
                     "run_all_training.py", "run_legacy_v1_on_v2_data.py", "train_fold.py", "build_fold_tasks.py"]:
            self.assertTrue(any(k.endswith("/" + name) for k in files), name)
        self.assertIn("model.safetensors", report["pretrained"]["files_sha256"])
        self.assertEqual(report["environment"]["device"], "cpu")

    def test_single_output_api_with_m2_negatives_runs_end_to_end(self):
        report = self.run_one("fold_01", self.root / "out_api", self.api_uid)
        fit = report["fit"]
        self.assertEqual(report["task"], "api_classification")
        self.assertEqual(fit["train_entity_ids"], ["api:7", "mashup:1", "mashup:3", "mashup:4"])
        self.assertEqual(fit["validation_entity_ids"], ["mashup:2", "mashup:6"])
        self.assertTrue(all(w <= 100 for w in fit["pos_weight"]))
        predictions = json.loads((self.root / "out_api/predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(predictions["output_labels"], ["maps"])
        self.assertEqual([len(row) for row in predictions["probabilities"]], [1, 1])

    def test_masked_inputs_from_other_records_are_rejected(self):
        bad = copy.deepcopy(self.masked_manifest)
        bad["inputs"]["unified_records"]["sha256"] = "0" * 64
        (self.masked_dir / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different unified records"):
            self.run_one("fold_01", self.root / "out_bad_masked")
        self.assertFalse((self.root / "out_bad_masked").exists())

    def test_final_saves_weights_that_reload_to_the_same_hash_and_logits(self):
        out = self.root / "out_final"
        report = self.run_one("final", out)
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["category_labels.json", "model_weights.pth", "training_results.json"])
        self.assertTrue(report["weights_saved"])
        self.assertEqual(report["model_sha256"], train.recipe.sha(out / "model_weights.pth"))

    def test_not_trained_writes_record_only(self):
        report = self.run_one("fold_02", self.root / "out_nt")
        self.assertFalse(report["trained"])
        self.assertEqual([p.name for p in (self.root / "out_nt").iterdir()], ["training_results.json"])

    def test_tampered_task_file_is_rejected(self):
        path = self.tasks_dir / "partitions/fold_01.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["tasks"][self.uid]["train_entity_ids"].append("mashup:5")
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Task file hash differs"):
            self.run_one("fold_01", self.root / "out_bad")
        self.assertFalse((self.root / "out_bad").exists())


if __name__ == "__main__":
    unittest.main()

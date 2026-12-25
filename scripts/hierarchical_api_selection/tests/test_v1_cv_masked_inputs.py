"""CPU checks for v1-CV ① build_masked_inputs.py (no GPU, writes only to temp dirs)."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "common_cv" / "build_masked_inputs.py"
spec = importlib.util.spec_from_file_location("v1_cv_build_masked_inputs_test_module", SCRIPT)
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)


def write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


# Shared toy fixture. Assigned per class (not a TestCase subclass) so that the fast
# profile can select test methods by AST.
def toy_setup(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = Path(self.tmp.name)
    catalog = write_json(self.root / "catalog.json",
                         [{"name": "Google Maps"}, {"name": "Google"}, {"name": "YouTube"}])
    self.masker = builder.Masker(catalog)


def toy_teardown(self):
    self.tmp.cleanup()


class MaskerTests(unittest.TestCase):
    setUp = toy_setup
    tearDown = toy_teardown

    def test_longest_official_name_wins_and_case_html_are_normalized(self):
        masked, matches = self.masker("Uses GOOGLE&nbsp;maps, Google and youtube.")
        self.assertEqual(masked, "Uses <API_NAME>, <API_NAME> and <API_NAME>.")
        self.assertEqual(len(matches), 3)

    def test_partial_token_is_not_masked(self):
        masked, matches = self.masker("Googled youtuber video")
        self.assertEqual(masked, "Googled youtuber video")
        self.assertEqual(matches, [])


class DevMashupTests(unittest.TestCase):
    setUp = toy_setup
    tearDown = toy_teardown

    def records(self):
        return [
            {"source_type": "api", "entity_id": "api:1", "group_id": "g0", "description": "YouTube API"},
            {"source_type": "mashup", "entity_id": "mashup:10", "group_id": "g2", "description": "Plain text"},
            {"source_type": "mashup", "entity_id": "mashup:2", "group_id": "g1", "description": "Google Maps app"},
        ]

    def test_only_mashups_are_masked_in_numeric_id_order_with_log(self):
        path = write_json(self.root / "unified.json", self.records())
        mashups = builder.load_dev_mashups(path, expected_sha=None)
        self.assertEqual([m["entity_id"] for m in mashups], ["mashup:2", "mashup:10"])
        masked, log_rows = builder.build_masked_mashups(mashups, self.masker)
        self.assertEqual(list(masked), ["mashup:2", "mashup:10"])
        self.assertEqual(masked["mashup:2"]["masked_text"], "<API_NAME> app")
        self.assertEqual(masked["mashup:2"]["group_id"], "g1")
        self.assertEqual(masked["mashup:10"]["num_masked_api_mentions"], 0)
        self.assertEqual(masked["mashup:2"]["original_text_sha256"], builder.sha256_text("Google Maps app"))
        self.assertEqual([(r["text_id"], r["matched_surface_form"]) for r in log_rows], [("mashup:2", "Google Maps")])

    def test_changed_source_hash_duplicate_id_and_empty_text_are_rejected(self):
        path = write_json(self.root / "unified.json", self.records())
        with self.assertRaisesRegex(ValueError, "changed"):
            builder.load_dev_mashups(path, expected_sha="0" * 64)
        bad = self.records() + [{"source_type": "mashup", "entity_id": "mashup:2", "group_id": "g", "description": "x"}]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            builder.load_dev_mashups(write_json(self.root / "dup.json", bad), expected_sha=None)
        empty = self.records() + [{"source_type": "mashup", "entity_id": "mashup:3", "group_id": "g", "description": " "}]
        with self.assertRaisesRegex(ValueError, "Empty"):
            builder.load_dev_mashups(write_json(self.root / "empty.json", empty), expected_sha=None)


class FixedReproductionTests(unittest.TestCase):
    setUp = toy_setup
    tearDown = toy_teardown

    def fixture(self, existing_masked_text: str):
        source_root = self.root / "src"
        layer1 = builder.FIXED_LAYER1_SOURCE
        layer1_masked = layer1.replace(".json", builder.MASKED_SUFFIX)
        pattern_masked = "by_pattern/p/x" + builder.MASKED_SUFFIX
        write_json(source_root / layer1, {"k": [["c"], "See YouTube", ["youtube"], 1]})
        write_json(source_root / layer1_masked, {"k": [["c"], "See <API_NAME>", ["youtube"], 1]})
        write_json(source_root / pattern_masked, {"k": {"description": existing_masked_text}})
        datasets = {rel: {"source_sha256": builder.sha256_file(source_root / rel)}
                    for rel in (layer1_masked, pattern_masked)}
        manifest = write_json(self.root / "manifest.json", {"datasets": datasets})
        hashes = {"FIXED_LAYER1_SOURCE_SHA256": builder.sha256_file(source_root / layer1),
                  "FIXED_LAYER1_MASKED_SHA256": builder.sha256_file(source_root / layer1_masked),
                  "EXPECTED_FIXED": 1}
        return source_root, manifest, hashes

    def test_reproduction_passes_when_all_existing_files_match(self):
        source_root, manifest, hashes = self.fixture("See <API_NAME>")
        with patch.multiple(builder, **hashes):
            result = builder.verify_fixed336(self.masker, source_root=source_root, split_manifest_path=manifest)
        self.assertEqual(result, {"checked_files": 2, "records": 1, "masked_records": 1, "mismatches": 0})

    def test_any_mismatch_in_any_existing_masked_file_stops(self):
        source_root, manifest, hashes = self.fixture("See YouTube")
        with patch.multiple(builder, **hashes):
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                builder.verify_fixed336(self.masker, source_root=source_root, split_manifest_path=manifest)


class WriteTests(unittest.TestCase):
    setUp = toy_setup
    tearDown = toy_teardown

    def result(self):
        return {"masked": {"mashup:1": {"masked_text": "<API_NAME>"}},
                "log_rows": [], "manifest": {"format_version": builder.OUTPUT_FORMAT_VERSION}}

    def test_writes_new_directory_with_output_hashes(self):
        output = self.root / "out"
        builder.write_outputs(self.result(), output)
        self.assertEqual(sorted(p.name for p in output.iterdir()),
                         ["manifest.json", "mashup_masked_texts.json", "masking_log.csv"])
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["outputs_sha256"]["mashup_masked_texts.json"],
                         builder.sha256_file(output / "mashup_masked_texts.json"))
        self.assertEqual([p.name for p in self.root.iterdir() if p.name.startswith(".out.tmp")], [])

    def test_existing_output_is_never_overwritten(self):
        output = self.root / "out"
        output.mkdir()
        (output / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            builder.write_outputs(self.result(), output)
        self.assertEqual([p.name for p in output.iterdir()], ["keep.txt"])

    def test_default_is_dry_run(self):
        self.assertFalse(builder.parse_args([]).write)


@unittest.skipUnless(builder.CATALOG.is_file() and builder.FIXED_SPLIT_MANIFEST.is_file(),
                     "real catalog / fixed split not available")
class RealFixed336Tests(unittest.TestCase):
    """Read-only check on real files: the rule reproduces all existing masked336 texts."""

    def test_real_masked336_is_reproduced_exactly(self):
        self.assertEqual(builder.sha256_file(builder.CATALOG), builder.CATALOG_SHA256)
        result = builder.verify_fixed336(builder.Masker(builder.CATALOG))
        self.assertEqual(result["records"], 336)
        self.assertEqual(result["masked_records"], 168)
        self.assertEqual(result["mismatches"], 0)
        self.assertGreaterEqual(result["checked_files"], 2)


if __name__ == "__main__":
    unittest.main()

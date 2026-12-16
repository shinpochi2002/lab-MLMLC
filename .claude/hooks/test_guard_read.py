"""Tests for guard_read.py (temporary files only; never touches research assets)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOK = Path(__file__).with_name("guard_read.py")
spec = importlib.util.spec_from_file_location("guard_read", HOOK)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class GuardReadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.small = self.root / "small.json"
        self.small.write_text("{}")
        self.big = self.root / "big.json"
        self.big.write_bytes(b"x" * (guard.MAX_BYTES + 1))

    def decide(self, **tool_input):
        return guard.decide(tool_input, self.root)

    def test_small_file_allowed(self):
        self.assertIsNone(self.decide(file_path=str(self.small)))

    def test_big_file_without_limit_denied(self):
        decision, reason = self.decide(file_path=str(self.big))
        self.assertEqual(decision, "deny")
        self.assertIn("jq", reason)

    def test_big_file_with_small_limit_allowed(self):
        self.assertIsNone(self.decide(file_path=str(self.big), offset=10, limit=100))
        self.assertIsNone(self.decide(file_path=str(self.big), limit=guard.MAX_LIMIT_LINES))

    def test_big_file_with_large_or_bad_limit_denied(self):
        for limit in [guard.MAX_LIMIT_LINES + 1, 0, -5, True, "100"]:
            self.assertEqual(self.decide(file_path=str(self.big), limit=limit)[0], "deny", limit)

    def test_relative_path_uses_cwd(self):
        self.assertEqual(self.decide(file_path="big.json")[0], "deny")

    def test_missing_images_and_pdfs_are_not_checked(self):
        self.assertIsNone(self.decide(file_path=str(self.root / "missing.json")))
        image = self.root / "big.png"
        image.write_bytes(b"x" * (guard.MAX_BYTES + 1))
        self.assertIsNone(self.decide(file_path=str(image)))

    def test_hook_protocol(self):
        payload = {"tool_name": "Read", "cwd": str(self.root), "tool_input": {"file_path": str(self.big)}}
        out = subprocess.run([sys.executable, "-I", str(HOOK)], input=json.dumps(payload),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out)["hookSpecificOutput"]["permissionDecision"], "deny")
        payload["tool_name"] = "Bash"
        out = subprocess.run([sys.executable, "-I", str(HOOK)], input=json.dumps(payload),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out, "")
        out = subprocess.run([sys.executable, "-I", str(HOOK)], input="not json",
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()

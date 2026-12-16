"""Tests for .claude/hooks/guard_bash.py (PreToolUse Bash guard).

Only exercises decide(); no command is executed and nothing is written.
Heavy-script detection (which inspects GPU/processes) is not covered here.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = Path(__file__).resolve().with_name("guard_bash.py")

_spec = importlib.util.spec_from_file_location("guard_bash", GUARD)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

try:
    HOME_REL = "$HOME/" + str(ROOT.relative_to(Path.home()))
    BRACE_HOME_REL = "${HOME}/" + str(ROOT.relative_to(Path.home()))
    TILDE_REL = "~/" + str(ROOT.relative_to(Path.home()))
except ValueError:  # repo not under $HOME
    HOME_REL = BRACE_HOME_REL = TILDE_REL = None


def verdict(cmd: str, cwd: Path = ROOT) -> str:
    result = guard.decide(cmd, cwd)
    return result[0] if result else "allow"


class DenyDestructive(unittest.TestCase):
    CASES = [
        "rm -rf results/hierarchy/old",
        "cd results && rm -rf hierarchy",
        "mv data /tmp/",
        "rm -rf .",
        "rm -rf *",
        'rm -rf "$(pwd)/results"',
        "rm -rf $(pwd)/results",
        "rm -rf `pwd`/models",
        "rm -rf $PWD/analysis",
        'bash -c "rm -rf results/x"',
        "sh -c 'cd results && rm -rf x'",
        'eval "rm -rf archive/old"',
        "python3 -c \"import shutil; shutil.rmtree('results/x')\"",
        "python -c \"import os; os.remove('data/a.json')\"",
        "find results -name '*.tmp' | xargs rm",
        "find results -name '*.tmp' -delete",
        "git checkout -- results/a.csv",
    ]

    def test_cases(self):
        for cmd in self.CASES:
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd), "deny")

    @unittest.skipIf(HOME_REL is None, "repo is not under $HOME")
    def test_home_expansion(self):
        for cmd in (f"rm -rf {HOME_REL}/results", f"rm -rf {BRACE_HOME_REL}/data",
                    f"rm -rf {TILDE_REL}/models", f'rm -rf "{HOME_REL}/archive"'):
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd, cwd=Path("/tmp")), "deny")


class AskWrites(unittest.TestCase):
    CASES = [
        "echo x > results/a.txt",
        "cp a.json data/",
        'bash -c "echo x > data/a"',
        "rm -rf $UNKNOWN_VAR/results",
        "python3 -c \"open('results/a.txt','w').write('x')\"",
        "python3 -c \"from pathlib import Path; Path('results/a').rename('results/b')\"",
    ]

    def test_cases(self):
        for cmd in self.CASES:
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd), "ask")


class AllowReadsAndOutside(unittest.TestCase):
    CASES = [
        "ls results",
        "cat results/hierarchy/run_summary.json",
        "grep -r foo data",
        "python3 -c \"import json; print(json.load(open('results/a.json')))\"",
        "rm -rf /tmp/scratch-xyz",
        "git status",
        "du -sh results",
        "python3 -c \"print('results/a.csv'.replace('a', 'b'))\"",
        "python3 -c \"import pandas as pd; print(pd.read_csv('results/a.csv').rename(columns={'a': 'b'}))\"",
        "python3 scripts/analysis_tool.py --input results/a.csv",
    ]

    def test_cases(self):
        for cmd in self.CASES:
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd), "allow")


class AskUnisolatedTests(unittest.TestCase):
    ASK = [
        "python3 -m unittest discover -s scripts/hierarchical_api_selection/tests",
        "python3 -I -m unittest scripts/hierarchical_api_selection/tests/test_loss_selection_audit.py",
        "pytest tests",
        "python3 scripts/hierarchical_api_selection/tests/test_loss_selection_audit.py",
        "cd scripts && python -m pytest -q",
        "python3 -m unittest discover -s scripts -p 'test_*.py' -k .claude/hooks",
        "python3 scripts/hierarchical_api_selection/tests/test_loss_selection_audit.py /x/lab-MLMLC-devtools/",
        "python3 -munittest discover -s scripts",
        "bash -c \"python3 -m unittest discover -s tests\"",
        "uv run pytest tests",
        "py.test",
        "python3 -c 'import unittest; unittest.main(module=None)'",
        "python3 -I -m unittest discover -s .claude/hooks && python3 -m unittest discover -s tests",
        "python3 -m unittest tests.test_project_paths",
        "python3 -m pytest tests; cd /home/nakagawa/lab-MLMLC/.claude/hooks",
        "timeout 60 python3 -m pytest tests",
        "nice -n 10 python3 -m pytest tests",
        "python3 -X dev -m pytest tests",
        "python3 -W ignore -m unittest discover -s tests",
        "find tests -name 'test_*.py' | xargs python3 -m pytest",
        "xargs -I {} python3 -m pytest {}",
        "env -i python3 -m unittest discover -s tests",
        "time -p python3 -m unittest discover -s tests",
        "env -i python3 -c \"import pytest; pytest.main()\"",
        "(cd .claude/hooks) && python3 -m pytest",
        "uv run --python 3.12 pytest tests",
        "uv run --with x pytest tests",
        "env -C /tmp python3 -m pytest",
        "env A=1 -- python3 -m pytest tests",
        "timeout -s KILL 5 python3 -m pytest tests",
        "xargs -0 python3 -m pytest",
        "python3 -m unittest discover -s '/tmp/a\x00b'",
    ]
    ALLOW = [
        "python3 -I -m unittest discover -s .claude/hooks -p 'test_guard_bash.py'",
        "python3 -I -m unittest discover -s .claude/hooks -p 'test_guard_read.py'",
        "/usr/bin/python3 -B -I -S /home/nakagawa/.local/share/lab-MLMLC-devtools/test_run_checks.py -v",
        "python3 /home/nakagawa/.local/share/lab-MLMLC-devtools/run_checks.py --profile fast",
        "grep -n unittest scripts/hierarchical_api_selection/tests/test_pipeline.py",
        "git commit -m \"fix pytest config\"",
        "git commit -m \"run python -m unittest later\"",
        "grep -rn \"pytest\" scripts",
        "echo pytest",
        "python3 -I -m unittest discover -s /home/nakagawa/lab-MLMLC/.claude/hooks -p 'test_guard_*.py'",
        "cd .claude/hooks && python3 -m unittest discover",
        "timeout 60 python3 -I -m unittest discover -s .claude/hooks -p 'test_guard_*.py'",
    ]

    def test_cases(self):
        for cmd in self.ASK:
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd), "ask")
        for cmd in self.ALLOW:
            with self.subTest(cmd=cmd):
                self.assertEqual(verdict(cmd), "allow")


class HookProtocol(unittest.TestCase):
    def run_hook(self, payload: dict) -> str:
        proc = subprocess.run([sys.executable, "-I", str(GUARD)], input=json.dumps(payload),
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_deny_json(self):
        out = self.run_hook({"tool_name": "Bash", "cwd": str(ROOT),
                             "tool_input": {"command": "rm -rf results/x"}})
        spec = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(spec["hookEventName"], "PreToolUse")
        self.assertEqual(spec["permissionDecision"], "deny")

    def test_allow_is_silent(self):
        self.assertEqual(self.run_hook({"tool_name": "Bash", "cwd": str(ROOT),
                                        "tool_input": {"command": "ls"}}), "")

    def test_bad_input_is_silent(self):
        proc = subprocess.run([sys.executable, "-I", str(GUARD)], input="not json",
                              capture_output=True, text=True, timeout=30)
        self.assertEqual((proc.returncode, proc.stdout), (0, ""))


if __name__ == "__main__":
    unittest.main()

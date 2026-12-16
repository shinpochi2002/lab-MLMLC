#!/usr/bin/env python3
"""PreToolUse(Bash) guard for lab-MLMLC.

- deny: destructive commands (rm/mv/rmdir/shred/truncate/find -delete, git checkout/restore)
        that target protected research assets.
- ask : other writes into protected assets (redirects, cp, tee, sed -i, ...).
- ask : launching GPU training / full-evaluation scripts.
Heuristic only: writes done inside Python scripts are not detectable here.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = ("data", "models", "results", "analysis", "archive")

DESTRUCTIVE = {"rm", "rmdir", "mv", "shred", "truncate", "unlink"}
WRITERS = {"cp", "tee", "rsync", "ln", "install", "dd", "touch", "mkdir", "chmod", "chown"}

HEAVY_PATTERNS = [
    r"scripts/inference/(run_|mashup_)[^/\s]*\.py",
    r"scripts/hierarchical_api_selection/(?!.*tests/)[^\s]*\.py",
    r"scripts/experiments/[^/\s]*\.py",
    r"scripts/create_study_data_and_model/mashup_[^/\s]*\.py",
    r"scripts/baselines/run_[^/\s]*\.py",
]
HEAVY_WORDS = re.compile(r"(^|[\s;&|(])(torchrun|accelerate\s+launch|deepspeed)\b")


def is_protected(token: str, cwd: Path) -> bool:
    token = token.strip("'\"")
    if not token or token.startswith("-"):
        return False
    token = token.split("=", 1)[-1] if token.startswith("--") else token
    token = re.split(r"[*?\[]", token, maxsplit=1)[0] or "."
    p = Path(os.path.expanduser(token))
    p = p if p.is_absolute() else cwd / p
    try:
        rel = Path(os.path.normpath(p)).relative_to(ROOT)
    except ValueError:
        return False
    parts = rel.parts
    if not parts:  # the repo root itself (e.g. rm -rf . / rm -rf *)
        return True
    return parts[0] in PROTECTED


def split_segments(cmd: str) -> list[list[str]]:
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=";&|()<>")
    lexer.whitespace_split = True
    segs, cur = [], []
    try:
        for tok in lexer:
            if tok and set(tok) <= set(";&|()"):
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(tok)
    except ValueError:
        return [cmd.split()]
    if cur:
        segs.append(cur)
    return segs


def decide(cmd: str, cwd: Path) -> tuple[str, str] | None:
    ask_reason = None
    for seg in split_segments(cmd):
        # strip leading wrappers
        while seg and (seg[0] in {"sudo", "env", "nohup", "time", "command", "xargs"} or "=" in seg[0] and not seg[0].startswith("-")):
            seg = seg[1:]
        if not seg:
            continue
        prog = os.path.basename(seg[0])
        args = seg[1:]
        if prog in {"cd", "pushd"}:
            target = Path(os.path.expanduser(args[0])) if args else Path.home()
            cwd = Path(os.path.normpath(target if target.is_absolute() else cwd / target))
            continue

        # redirects: tokens after > or >>
        for i, t in enumerate(seg):
            if t in {">", ">>"} and i + 1 < len(seg) and is_protected(seg[i + 1], cwd):
                ask_reason = ask_reason or f"保護ディレクトリへのリダイレクト書き込み: {seg[i + 1]}"

        hits = [a for a in args if is_protected(a, cwd)]
        if prog in DESTRUCTIVE and hits:
            return "deny", f"研究資産の削除・移動はブロックされています（AGENTS.md）: {prog} {' '.join(hits)}。人間が対象と操作を明示して自分で実行してください。"
        if prog == "find" and hits and any(a in {"-delete", "-exec", "-execdir"} for a in args):
            return "deny", f"保護ディレクトリでの find -delete/-exec はブロックされています: {' '.join(hits)}"
        if prog == "git" and args[:1] in (["checkout"], ["restore"], ["rm"], ["mv"], ["clean"], ["stash"]) and (hits or args[:1] == ["clean"]):
            return "deny", f"保護ディレクトリを変更する git {args[0]} はブロックされています。"
        if hits and (prog in WRITERS or (prog in {"sed", "perl"} and any(a.startswith("-i") or a == "-pi" for a in args))):
            ask_reason = ask_reason or f"保護ディレクトリへの書き込み: {prog} {' '.join(hits)}"

    if ask_reason:
        return "ask", ask_reason + "（既存成果物の上書きでないこと・許可された出力先であることを確認してください）"

    if "unittest" not in cmd and "pytest" not in cmd:
        for pat in HEAVY_PATTERNS:
            m = re.search(pat, cmd)
            if m and "/tests/" not in m.group(0) and not os.path.basename(m.group(0)).startswith("test_"):
                return "ask", f"GPU学習・全体評価の可能性がある処理です: {m.group(0)}。対象・出力先・計算コストを確認してから許可してください（AGENTS.md）。"
        if HEAVY_WORDS.search(cmd):
            return "ask", "分散/GPU学習ランチャーの実行です。対象・出力先・計算コストを確認してください。"
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    if data.get("tool_name") != "Bash":
        return 0
    cmd = (data.get("tool_input") or {}).get("command", "")
    cwd = Path(data.get("cwd") or os.getcwd())
    result = decide(cmd, cwd)
    if result:
        decision, reason = result
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

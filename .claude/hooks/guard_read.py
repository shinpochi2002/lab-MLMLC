#!/usr/bin/env python3
"""PreToolUse(Read) token guard for lab-MLMLC.

Denies reading a large text file without a small `limit`, so that a single Read
of a manifest / result JSON / log does not consume ~25k tokens. Claude is told to
extract only what it needs (head, jq, python -I -c, grep -m, or offset/limit).
Images, PDFs and notebooks are not checked (the Read tool pages them itself).
Read-only: never modifies files.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MAX_BYTES = 200_000          # larger files need an explicit small limit
MAX_LIMIT_LINES = 400        # largest `limit` allowed on such files
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".pdf", ".ipynb"}


def decide(tool_input: dict, cwd: Path):
    path = tool_input.get("file_path")
    if not isinstance(path, str) or not path:
        return None
    file = Path(path) if os.path.isabs(path) else cwd / path
    if file.suffix.lower() in SKIP_SUFFIXES:
        return None
    try:
        size = file.stat().st_size
    except OSError:
        return None
    if size <= MAX_BYTES:
        return None
    limit = tool_input.get("limit")
    if isinstance(limit, int) and not isinstance(limit, bool) and 0 < limit <= MAX_LIMIT_LINES:
        return None
    reason = (
        f"トークン節約ガード: {file} は {size / 1_000_000:.1f} MB あります。"
        f"全体を読まず、必要な部分だけ取り出してください。例: "
        f"`head -c 2000`、`jq 'keys'` / `jq '.field'`、"
        f"`python3 -I -c` でキー・件数・統計だけを表示、`grep -m 20`、"
        f"または Read に offset と limit（{MAX_LIMIT_LINES} 行以下）を指定。"
    )
    return "deny", reason


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    if data.get("tool_name") != "Read":
        return 0
    result = decide(data.get("tool_input") or {}, Path(data.get("cwd") or os.getcwd()))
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

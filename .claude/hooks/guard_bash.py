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
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = ("data", "models", "results", "analysis", "archive")

DESTRUCTIVE = {"rm", "rmdir", "mv", "shred", "truncate", "unlink"}
WRITERS = {"cp", "tee", "rsync", "ln", "install", "dd", "touch", "mkdir", "chmod", "chown"}

HEAVY_PATTERNS = [
    r"scripts/inference/(run_|mashup_)[^/\s]*\.py",
    r"scripts/hierarchical_api_selection/(?:[^\s/]+/)?(?:run_[^\s/]*|training|classifier_pipeline|pipeline)\.py",
    r"scripts/experiments/[^/\s]*\.py",
    r"scripts/create_study_data_and_model/mashup_[^/\s]*\.py",
    r"scripts/baselines/run_[^/\s]*\.py",
]
HEAVY_WORDS = re.compile(r"(^|[\s;&|(])(torchrun|accelerate\s+launch|deepspeed)\b")


SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
INTERPRETER = re.compile(r"^(python[0-9.]*|perl|ruby|node)$")
# Python/Perl/Ruby/Node calls that delete/move files, or that write them.
CODE_DESTRUCTIVE = re.compile(
    r"rmtree|os\.remove|os\.unlink|\.unlink\(|os\.rmdir|\.rmdir\(|os\.rename|os\.replace"
    r"|shutil\.move|unlink\s|rmdir\s|File\.delete|fs\.(rm|unlink|rename)")
CODE_WRITE = re.compile(
    r"open\([^)]*['\"][wax][+b]?['\"]|Path\([^)]*\)\.(?:rename|replace)\(|\.write_text\(|\.write_bytes\(|\.touch\(|\.mkdir\(|shutil\.copy"
    r"|\.to_csv\(|\.to_json\(|\.to_parquet\(|json\.dump\(|torch\.save\(|np\.save|\.savefig\(|writeFile")
STRING_LITERAL = re.compile(r"""(['"])(.*?)\1""")


def expand(token: str, cwd: Path) -> str:
    """Expand the variables a guard can know: $HOME and $PWD (also ${...})."""
    home = str(Path.home())
    for var, val in (("HOME", home), ("PWD", str(cwd))):
        token = re.sub(r"\$\{" + var + r"\}|\$" + var + r"(?![A-Za-z0-9_])", lambda _m, v=val: v, token)
    return token


def maybe_protected(token: str) -> bool:
    """A path with an unresolved $VAR / `cmd` that names a protected directory."""
    token = token.strip("'\"")
    if "$" not in token and "`" not in token:
        return False
    return any(part in PROTECTED for part in re.split(r"[/'\"]", token))


def is_protected(token: str, cwd: Path) -> bool:
    token = expand(token.strip("'\""), cwd)
    if not token or token.startswith("-") or "$" in token or "`" in token:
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


def check_inline_code(code: str, cwd: Path) -> tuple[str, str] | None:
    """Heuristic for `python -c` / heredoc code: a protected path in a string literal plus a delete/write call."""
    paths = [lit for _q, lit in STRING_LITERAL.findall(code) if is_protected(lit, cwd)]
    if not paths:
        return None
    if CODE_DESTRUCTIVE.search(code):
        return "deny", f"インラインコードで研究資産を削除・移動しようとしています（AGENTS.md）: {', '.join(paths[:3])}。人間が対象と操作を明示して自分で実行してください。"
    if CODE_WRITE.search(code):
        return "ask", f"インラインコードから保護ディレクトリへの書き込み: {', '.join(paths[:3])}"
    return None


def decide(cmd: str, cwd: Path, depth: int = 0) -> tuple[str, str] | None:
    if depth > 3:
        return "ask", "入れ子のシェル呼び出しが深すぎるため判定できません。"
    cmd = re.sub(r"\$\(\s*pwd\s*\)|`\s*pwd\s*`", "$PWD", cmd)
    start_cwd = cwd
    ask_reason = None
    segments = split_segments(cmd)
    any_protected = any(is_protected(t, cwd) or maybe_protected(t) for seg in segments for t in seg[1:])
    for seg in segments:
        # strip leading wrappers
        via_xargs = False
        while seg and (seg[0] in {"sudo", "env", "nohup", "time", "command", "xargs", "exec", "nice", "ionice", "timeout"} or "=" in seg[0] and not seg[0].startswith("-")):
            via_xargs = via_xargs or seg[0] == "xargs"
            seg = seg[1:]
            while via_xargs and seg and seg[0].startswith("-"):  # xargs options
                seg = seg[1:]
        if not seg:
            continue
        prog = os.path.basename(seg[0])
        args = seg[1:]
        if prog in {"cd", "pushd"}:
            target = Path(os.path.expanduser(expand(args[0].strip("'\""), cwd))) if args else Path.home()
            cwd = Path(os.path.normpath(target if target.is_absolute() else cwd / target))
            continue

        # nested shells: bash -c "...", eval "..."
        nested = None
        if prog in SHELLS and "-c" in args and args.index("-c") + 1 < len(args):
            nested = args[args.index("-c") + 1]
        elif prog == "eval":
            nested = " ".join(args)
        if nested is not None:
            sub = decide(nested, cwd, depth + 1)
            if sub and sub[0] == "deny":
                return sub
            if sub:
                ask_reason = ask_reason or sub[1]
            continue

        # inline interpreter code: python -c "...", perl -e "...", python - <<EOF
        if INTERPRETER.match(prog):
            code = None
            for flag in ("-c", "-e"):
                if flag in args and args.index(flag) + 1 < len(args):
                    code = args[args.index(flag) + 1]
            if code is None and "<<" in cmd:
                code = cmd
            if code is not None:
                sub = check_inline_code(code, cwd)
                if sub and sub[0] == "deny":
                    return sub
                if sub:
                    ask_reason = ask_reason or sub[1]

        if via_xargs and prog in DESTRUCTIVE and any_protected:
            return "deny", f"保護ディレクトリ由来の一覧を xargs {prog} に渡しています。人間が対象を確認して自分で実行してください。"
        if prog in DESTRUCTIVE and any(maybe_protected(a) for a in args):
            ask_reason = ask_reason or f"未展開の変数を含むパスで保護ディレクトリ名を {prog} しようとしています: {' '.join(a for a in args if maybe_protected(a))}。実際のパスを確認してください。"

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

    heavy = heavy_target(cmd)
    if heavy:
        return heavy_decision(heavy)
    test_run = unisolated_test_target(cmd, start_cwd)
    if test_run:
        return "ask", (f"隔離なしのテスト実行: {test_run}。一部のテストは results/ に書き込む"
                       "（例: test_loss_selection_audit）か実データを読む。通常は /fast-verify"
                       "（隔離環境）を使い、直接実行する場合は対象テストが保護資産に書き込まないことを確認してください。")
    return None


# Test runs that are safe without isolation: the guard's own tests and the
# isolated fast runner (its children run under Landlock). Judged by resolved path.
SAFE_TEST_DIRS = (ROOT / ".claude" / "hooks",
                  Path.home() / ".local" / "share" / "lab-MLMLC-devtools")
TEST_WRAPPERS = {"env", "time", "nohup", "nice", "ionice", "timeout", "command", "exec",
                 "uv", "poetry", "pipenv", "pdm", "hatch", "run", "conda", "xargs", "stdbuf"}
# Per-wrapper options that take a separate value (e.g. nice -n 10, xargs -I {}).
# Options not listed take no value (env -i, time -p, xargs -0).
WRAPPER_VALUE_OPTIONS = {
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "-t"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "xargs": {"-I", "-P", "-L", "-d", "-a", "-n", "-s", "-E", "--max-args", "--max-procs"},
    "env": {"-u", "-C", "-S", "--unset", "--chdir", "--split-string"},
    "stdbuf": {"-i", "-o", "-e"},
    "uv": {"-p", "--python", "--with", "--project", "--directory", "--group", "--extra"},
    "poetry": {"-C", "--directory"},
    "conda": {"-n", "-p", "--name", "--prefix"},
}
# Interpreter options that take a separate value (python -X dev, -W ignore).
INTERPRETER_VALUE_OPTIONS = {"-X", "-W", "-Q"}
VALUE_OPTIONS = {"-k", "-p", "-t", "-m", "-c", "--pattern", "--top-level-directory",
                 "--rootdir", "-o", "--deselect", "--ignore"}


def _is_safe_target(token: str, cwd: Path) -> bool:
    try:
        path = Path(expand(token, cwd))
        path = (path if path.is_absolute() else cwd / path).resolve()
    except (OSError, ValueError, RuntimeError):
        return False  # unresolvable target: treat as unsafe (ask)
    return any(path == d or d in path.parents for d in SAFE_TEST_DIRS)


def _strip_test_wrappers(seg: list[str]) -> list[str]:
    while seg:
        head = seg[0]
        if "=" in head and not head.startswith("-"):
            seg = seg[1:]
            continue
        if head not in TEST_WRAPPERS:
            break
        seg = seg[1:]
        if head == "run":
            continue
        if seg and seg[0] == "run":  # uv run / poetry run / conda run ...: options follow "run"
            seg = seg[1:]
        values = WRAPPER_VALUE_OPTIONS.get(head, set())
        while seg and (seg[0].startswith("-") or (head == "env" and "=" in seg[0])):
            if seg[0] == "--":
                seg = seg[1:]
                break
            seg = seg[2:] if seg[0] in values else seg[1:]
        if head == "timeout" and seg and re.fullmatch(r"[0-9.]+[smhd]?", seg[0]):
            seg = seg[1:]  # duration
    return seg


def unisolated_test_target(cmd: str, cwd: Path = ROOT) -> str | None:
    """Return a description of a unittest/pytest run outside isolation, or None.

    Only segments whose program is python/pytest are considered, so words such as
    "pytest" inside grep patterns or commit messages do not trigger. Safe only if
    every test target (discover -s value, test module/file paths, or cwd when none)
    resolves under SAFE_TEST_DIRS. Heuristic: `make test` etc. are not detected.
    """
    subshell = "(" in cmd  # cd inside ( ) does not change the outer cwd: don't track
    for seg in split_segments(cmd):
        seg = _strip_test_wrappers(seg)
        if not seg:
            continue
        if seg[0] == "cd" and not subshell:  # track the directory per segment, in order
            target = Path(os.path.expanduser(expand(seg[1].strip("'\""), cwd))) if len(seg) > 1 else Path.home()
            cwd = Path(os.path.normpath(target if target.is_absolute() else cwd / target))
            continue
        prog, args = os.path.basename(seg[0]), seg[1:]
        targets: list[str] = []
        runs_tests = False
        if prog in {"pytest", "py.test"}:
            runs_tests = True
            rest = args
        elif INTERPRETER.match(prog):
            rest = []
            i = 0
            while i < len(args):
                arg = args[i]
                module = None
                if arg == "-m" and i + 1 < len(args):
                    module, i = args[i + 1], i + 2
                elif arg.startswith("-m") and len(arg) > 2:
                    module, i = arg[2:], i + 1
                elif arg == "-c" and i + 1 < len(args):
                    if re.search(r"\b(unittest|pytest)\.main\b", args[i + 1]):
                        runs_tests = True
                    break
                elif arg in INTERPRETER_VALUE_OPTIONS:
                    i += 2
                    continue
                elif arg.startswith("-"):
                    i += 1
                    continue
                else:
                    if re.search(r"(^|/)test_[^/]*\.py$", arg):
                        runs_tests, targets = True, [arg]
                    break
                if module is not None:
                    if module in {"unittest", "pytest"}:
                        runs_tests, rest = True, args[i:]
                    break
        else:
            continue
        if not runs_tests:
            continue
        j = 0
        while j < len(rest):
            tok = rest[j]
            if tok in {"-s", "--start-directory"} and j + 1 < len(rest):
                targets.append(rest[j + 1]); j += 2; continue
            if tok in VALUE_OPTIONS:
                j += 2; continue
            if not tok.startswith("-") and tok != "discover":
                targets.append(tok.replace(".", "/") if "/" not in tok and not tok.endswith(".py")
                               and "." in tok else tok)
            j += 1
        if not targets:
            targets = ["."]
        if not all(_is_safe_target(t, cwd) for t in targets):
            return " ".join(seg)[:120]
    return None


SAFE_FLAGS = {"--dry-run", "--help", "-h"}


def heavy_target(cmd: str) -> str | None:
    """Return the heavy script/launcher a command would start, or None.

    A segment that carries --dry-run/--help is not heavy (launchers here only
    build/print a plan in that mode).
    """
    for seg in split_segments(cmd):
        text = " ".join(seg)
        if "unittest" in text or "pytest" in text:
            continue
        if SAFE_FLAGS & set(seg):
            continue
        for pat in HEAVY_PATTERNS:
            m = re.search(pat, text)
            if m and "/tests/" not in m.group(0) and not os.path.basename(m.group(0)).startswith("test_"):
                return m.group(0)
        if HEAVY_WORDS.search(text):
            return "torchrun/accelerate/deepspeed"
    return None


MIN_FREE_BYTES = 20 * 1024 ** 3  # same order as the launcher's 20GiB reserve


def gpu_processes() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8,
        ).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return ["(nvidia-smi 取得失敗)"]


def running_heavy_processes() -> list[str]:
    found = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        if not argv or not os.path.basename(argv[0]).startswith("python") or "guard_bash.py" in raw.decode(errors="replace"):
            continue  # only real python processes, not shells whose command text mentions a script
        cmdline = " ".join(argv)
        if any(re.search(p, cmdline) for p in HEAVY_PATTERNS) and not SAFE_FLAGS & set(cmdline.split()):
            found.append(f"pid {pid}: {cmdline[:160]}")
    return found


def heavy_decision(target: str) -> tuple[str, str]:
    procs = running_heavy_processes()
    gpu = gpu_processes()
    try:
        free = shutil.disk_usage(ROOT / "results").free
    except OSError:
        free = -1
    status = (f"GPU計算プロセス: {', '.join(gpu) if gpu else 'なし'} / "
              f"実行中の学習・推論スクリプト: {len(procs)}件 / results/ 空き容量: {free / 1024 ** 3:,.0f} GiB")
    if procs:
        return "deny", (f"{target} を起動しようとしていますが、既に学習・推論スクリプトが実行中です: "
                        + "; ".join(procs[:3]) + f"。{status}。終了を待つか、人間が判断して手動で起動してください。")
    if 0 <= free < MIN_FREE_BYTES:
        return "deny", f"ディスク空き容量が不足しています（20GiB未満）。{status}。チェックポイントの削除は行わず、人間に判断を仰いでください。"
    return "ask", (f"GPU学習・全体評価の可能性がある処理です: {target}。{status}。"
                   "対象・出力先・計算コストを確認してから許可してください（AGENTS.md）。"
                   "長時間の学習は /train-prep で準備し、人間が tmux で起動する運用を推奨。")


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

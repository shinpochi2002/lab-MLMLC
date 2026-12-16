#!/usr/bin/env python3
"""Read-only status/anomaly report for lab-MLMLC training launcher outputs.

Reads progress.json / launcher.log / classifiers/<uid>/attempt_NNNN/stdout.log
under results/hierarchical_api_selection/<run>/. Never writes, locks or deletes.

  train_status.py                     # runs that are not complete (or changed in 24h)
  train_status.py --run phase4_all_training_v2
  train_status.py --all --json
  train_status.py --watch             # block until state change / anomaly / stall, then print
Exit codes: 0 ok, 1 anomaly found, 2 nothing to report, 3 watch timeout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/hierarchical_api_selection"
ERROR_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|Traceback \(most recent call last\)|RuntimeError|"
                      r"\bnan\b|Killed|Segmentation fault|ERROR", re.IGNORECASE)
LAUNCHER_RE = re.compile(r"scripts/hierarchical_api_selection/(?:[^\s/]+/)?(?:run_[^\s/]*|training|classifier_pipeline)\.py")


def age_minutes(ts: float) -> float:
    return (time.time() - ts) / 60


def parse_iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def tail(path: Path, n: int = 4000) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n * 50))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def bad(x) -> bool:
    return isinstance(x, float) and (math.isnan(x) or math.isinf(x))


def epoch_lines(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and '"epoch"' in line:
            try:
                rows.append(json.loads(line.replace("NaN", '"NaN"').replace("Infinity", '"Infinity"')))
            except json.JSONDecodeError:
                pass
    for r in rows:
        for k in ("train_loss", "val_loss"):
            if r.get(k) in ("NaN", "Infinity", "-Infinity"):
                r[k] = float("nan")
    return rows


def running_launchers() -> list[str]:
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            argv = [a.decode(errors="replace") for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        cmd = " ".join(argv)
        if argv and os.path.basename(argv[0]).startswith("python") and LAUNCHER_RE.search(cmd) and "--dry-run" not in cmd and "_worker" not in cmd:
            out.append(f"{pid}: {cmd.strip()[:200]}")
    return out


def gpu_info() -> dict:
    info = {}
    try:
        info["utilization_percent"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8).stdout.strip()
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8).stdout
        info["compute_apps"] = [a.strip() for a in apps.splitlines() if a.strip()]
    except Exception as exc:  # noqa: BLE001
        info["error"] = repr(exc)
    return info


def attempts(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if re.fullmatch(r"attempt_\d{4}", p.name))


def inspect_run(run: Path, stall_min: float) -> dict:
    prog = json.loads((run / "progress.json").read_text())
    rep = {
        "run": str(run.relative_to(ROOT)),
        "state": prog.get("state"),
        "completed": prog.get("completed"),
        "total": prog.get("total"),
        "current": prog.get("current"),
        "error": prog.get("error"),
        "progress_updated_min_ago": None,
        "anomalies": [],
    }
    ts = parse_iso(prog.get("updated_at"))
    if ts:
        rep["progress_updated_min_ago"] = round(age_minutes(ts), 1)

    # retries across all classifiers
    clf = run / "classifiers"
    retried = []
    if clf.is_dir():
        for task in clf.iterdir():
            if not task.is_dir():
                continue
            for d in task.rglob("attempt_0002"):
                if d.is_dir():
                    uid = str(d.parent.relative_to(clf))
                    retried.append(f"{uid} ({len(attempts(d.parent))} attempts)")
    rep["retried_classifiers"] = sorted(retried)
    if retried:
        rep["anomalies"].append(f"再試行が発生した分類器 {len(retried)} 件")

    # current job details
    if prog.get("current"):
        cur = clf / prog["current"]
        att = attempts(cur)
        if att:
            log = att[-1] / "stdout.log"
            text = tail(log)
            ep = epoch_lines(text)
            cur_rep = {"attempt": att[-1].name, "attempts": len(att), "log": str(log.relative_to(ROOT))}
            if log.exists():
                cur_rep["log_updated_min_ago"] = round(age_minutes(log.stat().st_mtime), 1)
            if ep:
                last = ep[-1]
                cur_rep["last_epoch"] = {k: last.get(k) for k in ("epoch", "lr", "train_loss", "val_loss")}
                cur_rep["epochs_logged_in_tail"] = len(ep)
                if any(bad(r.get("train_loss")) or bad(r.get("val_loss")) for r in ep):
                    rep["anomalies"].append(f"{prog['current']}: loss に NaN/inf")
            errs = [line.strip() for line in text.splitlines() if ERROR_RE.search(line)
                    and "UserWarning" not in line and "can be ignored" not in line]
            if errs:
                cur_rep["error_lines"] = errs[-5:]
                if any(re.search(r"out of memory|OutOfMemory", e, re.I) for e in errs):
                    rep["anomalies"].append(f"{prog['current']}: CUDA OOM")
                elif any("Traceback" in e or "RuntimeError" in e for e in errs):
                    rep["anomalies"].append(f"{prog['current']}: 例外発生")
            if (rep["state"] == "running" and cur_rep.get("log_updated_min_ago") is not None
                    and cur_rep["log_updated_min_ago"] > stall_min):
                rep["anomalies"].append(
                    f"{prog['current']}: stdout.log が {cur_rep['log_updated_min_ago']:.0f} 分更新なし（停止の疑い）")
            rep["current_job"] = cur_rep

    if rep["state"] in ("failed", "interrupted"):
        rep["anomalies"].append(f"state={rep['state']}: {rep['error']}")

    lt = tail(run / "launcher.log", 200).splitlines()
    rep["launcher_log_tail"] = [line for line in lt if line.strip()][-3:]
    try:
        rep["disk_free_gib"] = round(shutil.disk_usage(run).free / 1024 ** 3, 1)
        if rep["disk_free_gib"] < 50:
            rep["anomalies"].append(f"ディスク空き {rep['disk_free_gib']} GiB")
    except OSError:
        pass
    return rep


def collect(args) -> dict:
    runs = []
    if args.run:
        candidates = [RESULTS / r if not Path(r).is_absolute() else Path(r) for r in args.run]
    else:
        candidates = sorted(p.parent for p in RESULTS.glob("*/progress.json"))
    for run in candidates:
        if not (run / "progress.json").is_file():
            runs.append({"run": str(run), "error": "progress.json がありません"})
            continue
        try:
            r = inspect_run(run, args.stall_minutes)
        except Exception as exc:  # noqa: BLE001
            runs.append({"run": str(run), "error": repr(exc)})
            continue
        recent = r["progress_updated_min_ago"] is not None and r["progress_updated_min_ago"] < 24 * 60
        if args.all or args.run or r["state"] != "complete" or recent:
            runs.append(r)
    launchers = running_launchers()
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "running_launcher_processes": launchers,
        "gpu": gpu_info(),
        "runs": runs,
    }
    for r in runs:
        if r.get("state") == "running" and not launchers:
            r.setdefault("anomalies", []).append("state=running だがランチャープロセスが見つからない（異常終了の疑い）")
    return report


def signature(rep: dict) -> str:
    # completed count is excluded on purpose: only state changes / new anomalies wake the watcher
    return json.dumps([(r.get("run"), r.get("state"), sorted(r.get("anomalies", [])))
                       for r in rep["runs"]], ensure_ascii=False)


def render(rep: dict) -> str:
    lines = [f"checked_at: {rep['checked_at']}",
             f"launcher processes: {len(rep['running_launcher_processes'])}",
             f"GPU: util={rep['gpu'].get('utilization_percent')}% apps={rep['gpu'].get('compute_apps')}"]
    if not rep["runs"]:
        lines.append("対象の run はありません（全て complete で 24 時間以内の更新なし）。--all で全件表示。")
    for r in rep["runs"]:
        lines.append("")
        if "state" not in r:
            lines.append(f"[{r['run']}] ERROR {r.get('error')}")
            continue
        pct = f"{100 * r['completed'] / r['total']:.1f}%" if r.get("total") else "?"
        lines.append(f"[{r['run']}] state={r['state']} {r['completed']}/{r['total']} ({pct}) "
                     f"progress更新={r['progress_updated_min_ago']}分前 disk_free={r.get('disk_free_gib')}GiB")
        if r.get("current_job"):
            c = r["current_job"]
            lines.append(f"  current={r['current']} {c.get('attempt')} log更新={c.get('log_updated_min_ago')}分前 "
                         f"last_epoch={c.get('last_epoch')}")
            for e in c.get("error_lines", []):
                lines.append(f"  ! {e[:200]}")
        if r.get("retried_classifiers"):
            lines.append(f"  retried: {r['retried_classifiers'][:5]}{' ...' if len(r['retried_classifiers']) > 5 else ''}")
        for a in r["anomalies"]:
            lines.append(f"  ANOMALY: {a}")
        for t in r.get("launcher_log_tail", []):
            lines.append(f"  log> {t[:200]}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", help="run dir name under results/hierarchical_api_selection (repeatable)")
    ap.add_argument("--all", action="store_true", help="include completed runs")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--stall-minutes", type=float, default=30)
    ap.add_argument("--watch", action="store_true", help="block until state/anomaly changes, then print once")
    ap.add_argument("--interval", type=float, default=120, help="watch poll seconds")
    ap.add_argument("--max-hours", type=float, default=24, help="watch timeout")
    args = ap.parse_args()

    rep = collect(args)
    if args.watch:
        base = signature(rep)
        deadline = time.time() + args.max_hours * 3600
        while signature(rep) == base:
            if time.time() > deadline:
                print(render(rep) if not args.json else json.dumps(rep, ensure_ascii=False, indent=2))
                print("\nWATCH TIMEOUT: 変化なし")
                return 3
            time.sleep(args.interval)
            rep = collect(args)
        print("WATCH: 変化を検出しました\n")
    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.json else render(rep))
    if any(r.get("anomalies") for r in rep["runs"]):
        return 1
    return 0 if rep["runs"] else 2


if __name__ == "__main__":
    sys.exit(main())

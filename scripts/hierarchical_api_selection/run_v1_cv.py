#!/usr/bin/env python3
"""v1-CV ④⑤ launcher: train every (partition, classifier) job with common_cv/train_fold.py, one subprocess each.

設計書: docs/common_outer_cv_design.md §3・§5・§7・§8・§10。
- --stage folds：fold_01〜05 × 805分類器（4,025 ジョブ）。予測確率と重みハッシュだけを保存。
- --stage final：final × 805分類器。重みを保存する（約352GB）。
- 既定は --dry-run（何も書かない。GPU も使わない）。--run は人間が tmux で起動する。
- 再開可能：完了したジョブ（completed.json があり、結果を再検証できたもの）は飛ばす。失敗・中断した
  attempt は消さずに残し、次の attempt_NNNN で学び直す。コード・入力・環境（ライブラリ・ドライバ・
  BERT ファイル）が1つでも変わっていたら再開を拒否する（設計書 §7-5）。
- 失敗したら次のジョブへ進まず停止する（state=failed）。原因を人間が確認してから再開する。
- 出力は /train-status と同じ形式：progress.json、launcher.log、classifiers/<partition>/<uid>/attempt_NNNN/stdout.log。
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Definition-only modules (no torch import at module level).
tf = _load("v1_cv_train_fold_for_launcher", HERE / "common_cv/train_fold.py")
tasks_mod = tf.tasks_mod
base = tf.recipe.base
require = tf.require

STAGES = {"folds": tasks_mod.FOLDS, "final": [tasks_mod.FINAL]}
DEFAULT_OUTPUT = {"folds": ROOT / "results/hierarchical_api_selection/v1_cv_folds_v1",
                  "final": ROOT / "results/hierarchical_api_selection/v1_cv_final_v1"}
DEFAULT_MASKED_DIR = ROOT / "data/hierarchical_api_selection/v1_cv_masked_inputs_v1"
WORKER = HERE / "common_cv/train_fold.py"
FORMAT_VERSION = "v1_cv_launcher_v1"
EXPECTED_CLASSIFIERS = 805
WORKER_ENV = {"CUBLAS_WORKSPACE_CONFIG": tf.CUBLAS, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "USE_HUB_KERNELS": "0"}  # worker runs with -I, so PYTHON* variables would be ignored anyway
WORKER_ENV_REMOVED = ["NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]
PACKAGES = ["torch", "transformers", "pytorch_lightning", "numpy", "tokenizers", "safetensors", "huggingface_hub",
            "kernels"]
# Inherited variables that can change CUDA/torch behaviour; recorded in the fingerprint (resume refused if changed).
INHERITED_ENV_PREFIXES = ("CUDA_", "CUDNN_", "CUBLAS_", "NVIDIA_", "NCCL_", "TORCH_", "PYTORCH_", "HF_",
                          "TRANSFORMERS_", "USE_HUB_KERNELS", "OMP_", "MKL_")
RESERVE_BYTES = 20 * 1024 ** 3
# Measured on GB10 (2026-12-17 GPU reproducibility test, M4): about 36 examples/s for train+ES passes
# per epoch, plus about 20 s per job for process start, model load and prediction. Rough estimate only.
EXAMPLES_PER_SECOND = 36.0
JOB_OVERHEAD_SECONDS = 20.0
ES_EPOCH_ASSUMPTIONS = {"low": 4, "typical": 10, "high": tasks_mod.MAX_EPOCHS}  # 4 = 1 + patience 3


# --------------------------------------------------------------------------- plan

def canonical_sha(value: Any) -> str:
    return hashlib.sha256(base.canonical(value).encode("utf-8")).hexdigest()


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def installed_distributions() -> list[str]:
    """Every installed distribution as name==version (pip freeze equivalent; includes triton, torchmetrics,
    lightning-utilities and the nvidia-* CUDA/cuDNN wheels)."""
    names = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").strip().lower().replace("_", "-")
        if name:
            names[name] = dist.version
    return [f"{n}=={v}" for n, v in sorted(names.items())]


def inherited_environment() -> dict[str, str]:
    env = worker_env()
    return {k: env[k] for k in sorted(env) if k.startswith(INHERITED_ENV_PREFIXES)}


def cudnn_version(device: str) -> int | None:
    """cuDNN as loaded by the worker interpreter (checked against every job report on CUDA)."""
    if not device.startswith("cuda:"):
        return None
    try:
        out = subprocess.run([sys.executable, "-I", "-c", "import torch; print(torch.backends.cudnn.version())"],
                             check=True, capture_output=True, text=True, timeout=300, env=worker_env()).stdout.strip()
        return int(out)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(f"Could not read the cuDNN version with {sys.executable} (torch with CUDA is required; "
                         f"start the launcher with the training venv, e.g. .venv/bin/python -I): {exc}") from exc


def gpu_identity(device: str) -> dict[str, Any]:
    if not device.startswith("cuda:"):
        return {"device": device, "gpu_name": None, "nvidia_driver": None}
    index = int(device.split(":")[1])
    try:
        out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             check=True, capture_output=True, text=True, timeout=30).stdout.strip()
        name, driver = [x.strip() for x in out.split(",", 1)]
    except (OSError, subprocess.SubprocessError, ValueError):
        name, driver = None, None
    return {"device": device, "gpu_name": name, "nvidia_driver": driver}


def default_cache() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("bert-base-uncased", local_files_only=True)).resolve()


def job_estimate(task: dict[str, Any], cv_count: int, labels: int, final: bool, model_bytes: int) -> dict[str, Any]:
    if task["stopping"] == "not_trained":
        return {"seconds": {k: 1.0 for k in ES_EPOCH_ASSUMPTIONS}, "bytes": 4096}
    examples = len(task["train_entity_ids"]) + len(task["early_stopping_entity_ids"])
    epochs = ({k: task["fixed_epochs"] for k in ES_EPOCH_ASSUMPTIONS} if task["stopping"] == "fixed_epochs"
              else ES_EPOCH_ASSUMPTIONS)
    seconds = {k: JOB_OVERHEAD_SECONDS + examples * e / EXAMPLES_PER_SECOND for k, e in epochs.items()}
    size = 65536 + 24 * examples + 24 * cv_count * labels + (model_bytes if final else 0)
    return {"seconds": seconds, "bytes": size}


def build_plan(*, stage: str, tasks_dir: Path, masked_dir: Path | None, output: Path, device: str,
               cache: Path, pilot: int | None = None, pilot_jobs: list[str] | None = None) -> dict[str, Any]:
    """Validate inputs once and list every job. Reads only; writes nothing."""
    tasks_dir, output, cache = tasks_dir.resolve(), output.resolve(), cache.resolve()
    manifest = tf.recipe.read(tasks_dir / "manifest.json")
    require(manifest.get("format_version") == tasks_mod.FORMAT_VERSION, "Task definition format differs")
    outputs = manifest["outputs_sha256"]
    require(tf.recipe.sha(tasks_dir / "classifiers.json") == outputs["classifiers.json"], "classifiers.json hash differs")
    classifiers = tf.recipe.read(tasks_dir / "classifiers.json")
    require(len(classifiers) == EXPECTED_CLASSIFIERS, f"Expected {EXPECTED_CLASSIFIERS} classifiers, got {len(classifiers)}")
    for uid, c in sorted(classifiers.items()):  # each pool once (train_fold re-checks per job)
        require(tf.recipe.sha(tf.DATA_ROOT / c["input_path"]) == c["input_sha256"], f"Pool hash differs: {uid}")
    partitions = STAGES[stage]
    masked = None
    if stage == "folds":
        require(masked_dir is not None, "--masked-dir is required for folds")
        masked_dir = masked_dir.resolve()
        masked_manifest = tf.recipe.read(masked_dir / "manifest.json")
        masked_sha = tf.recipe.sha(masked_dir / "mashup_masked_texts.json")
        require(masked_manifest.get("format_version") == tf.MASKED_FORMAT_VERSION, "Masked input format differs")
        require(masked_sha == masked_manifest["outputs_sha256"]["mashup_masked_texts.json"], "Masked text hash differs")
        require(masked_manifest["inputs"]["unified_records"]["sha256"] == tasks_mod.RECORDS_SHA256,
                "Masked inputs were built from different unified records")
        require(masked_manifest["fixed336_reproduction"]["mismatches"] == 0, "Masked inputs failed the 336 check")
        masked = {"dir": str(masked_dir), "manifest_sha256": tf.recipe.sha(masked_dir / "manifest.json"),
                  "masked_texts_sha256": masked_sha}
    cache_files = {p.name: tf.recipe.sha(p) for p in sorted(cache.iterdir()) if p.is_file()}
    model_bytes = (cache / "model.safetensors").stat().st_size if (cache / "model.safetensors").exists() else 440_000_000
    jobs, identities = [], {}
    for name in partitions:
        path = tasks_dir / f"partitions/{name}.json"
        require(tf.recipe.sha(path) == outputs[f"partitions/{name}.json"], f"Partition hash differs: {name}")
        part = tf.recipe.read(path)
        require(part["partition"] == name and set(part["tasks"]) == set(classifiers), f"Partition content differs: {name}")
        cv_count = len(part["cv_validation_mashup_ids"])
        require((cv_count > 0) == (name != tasks_mod.FINAL), f"CV validation ids inconsistent: {name}")
        identities[name] = {"tasks_manifest_sha256": tf.recipe.sha(tasks_dir / "manifest.json"),
                            "partition_sha256": outputs[f"partitions/{name}.json"],
                            "classifiers_sha256": outputs["classifiers.json"],
                            "masked_texts_sha256": masked["masked_texts_sha256"] if cv_count else None}
        for uid in sorted(part["tasks"]):
            task = part["tasks"][uid]
            est = job_estimate(task, cv_count, len(classifiers[uid]["output_labels"]), name == tasks_mod.FINAL,
                               model_bytes)
            jobs.append({"partition": name, "uid": uid, "stopping": task["stopping"],
                         "fixed_epochs": task["fixed_epochs"], "train": len(task["train_entity_ids"]),
                         "early_stopping": len(task["early_stopping_entity_ids"]),
                         "estimated_seconds": est["seconds"], "estimated_bytes": est["bytes"]})
    if pilot is not None:  # end-to-end check on the first N jobs; never the production output
        require(pilot > 0, "--pilot must be positive")
        jobs = jobs[:pilot]
    if pilot_jobs:  # end-to-end check on named "partition/uid" jobs, kept in production order
        keys = {f"{j['partition']}/{j['uid']}" for j in jobs}
        unknown = sorted(set(pilot_jobs) - keys)
        require(not unknown, f"Unknown --pilot-job: {unknown}")
        jobs = [j for j in jobs if f"{j['partition']}/{j['uid']}" in set(pilot_jobs)]
    implementation = {str(p.resolve().relative_to(ROOT)): tf.recipe.sha(p)
                      for p in [Path(__file__)] + tf.implementation_files()}
    environment = {"python": sys.version, "executable": sys.executable, "packages": package_versions(),
                   "distributions": installed_distributions(), "inherited_env": inherited_environment(),
                   "cudnn": cudnn_version(device), **gpu_identity(device), "worker_env": WORKER_ENV, "worker_env_removed": WORKER_ENV_REMOVED,
                   "cache_path": str(cache), "cache_files_sha256": cache_files}
    identity = {"format_version": FORMAT_VERSION, "stage": stage, "partitions": partitions, "pilot": pilot,
                "pilot_jobs": sorted(pilot_jobs) if pilot_jobs else None,
                "tasks_dir": str(tasks_dir), "tasks_manifest_sha256": tf.recipe.sha(tasks_dir / "manifest.json"),
                "masked": masked, "worker_format_version": tf.FORMAT_VERSION, "input_identities": identities,
                "implementation_sha256": implementation, "environment": environment,
                "jobs_sha256": canonical_sha([[j["partition"], j["uid"]] for j in jobs])}
    return {"output": str(output), "fingerprint": canonical_sha(identity), "identity": identity, "jobs": jobs}


def estimate(plan: dict[str, Any], pending: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    jobs = plan["jobs"] if pending is None else pending
    hours = {k: round(sum(j["estimated_seconds"][k] for j in jobs) / 3600, 1) for k in ES_EPOCH_ASSUMPTIONS}
    size = sum(j["estimated_bytes"] for j in jobs)
    return {"jobs": len(jobs), "gpu_hours_by_es_epochs": hours,
            "es_epoch_assumptions": ES_EPOCH_ASSUMPTIONS, "estimated_bytes": size,
            "required_free_bytes": math.ceil(size * 1.10) + RESERVE_BYTES,
            "stopping_counts": {s: sum(j["stopping"] == s for j in jobs)
                                for s in ["early_stopping", "fixed_epochs", "not_trained"]}}


def check_space(path: Path, plan: dict[str, Any], pending: list[dict[str, Any]]) -> dict[str, int]:
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    need = estimate(plan, pending)["required_free_bytes"]
    require(free >= need, f"Disk capacity insufficient: free={free:,}, required={need:,} bytes. Nothing deleted.")
    return {"free_bytes": free, "required_bytes": need}


# --------------------------------------------------------------------------- output directory

def job_dir(root: Path, job: dict[str, Any]) -> Path:
    directory = (root / "classifiers" / job["partition"] / job["uid"]).resolve()
    require(directory.is_relative_to(root.resolve() / "classifiers"), f"Unsafe job path: {job['uid']}")
    return directory


def identity_changes(old: Any, new: Any, path: str = "", limit: int = 20) -> list[str]:
    """Human-readable differences between two stored identities (nested keys; list items added/removed)."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(old) | set(new)):
            out += identity_changes(old.get(key), new.get(key), f"{path}.{key}" if path else str(key), limit)
        return out[:limit]
    if old == new:
        return []
    if isinstance(old, list) and isinstance(new, list) and all(isinstance(x, str) for x in old + new):
        removed, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
        if removed or added:
            return [f"{path}: removed {removed[:5]} added {added[:5]}"][:limit]
    text = lambda v: (json.dumps(v, sort_keys=True)[:80] if not isinstance(v, str) else v[:80])
    return [f"{path}: {text(old)} -> {text(new)}"]


def initialize(root: Path, plan: dict[str, Any]) -> None:
    if root.exists():
        require((root / "run_manifest.json").is_file(), "Existing output is not managed by this launcher; preserved.")
        stored = tf.recipe.read(root / "run_manifest.json")
        if stored["fingerprint"] != plan["fingerprint"]:
            changed = sorted(k for k in plan["identity"] if stored["identity"].get(k) != plan["identity"][k])
            details = "; ".join(identity_changes(stored["identity"], plan["identity"]))
            raise ValueError(f"Code/input/environment changed since this run started ({', '.join(changed)}). "
                             f"Resume refused; use a NEW --output. Existing results preserved. Changes: {details}")
    else:
        root.mkdir(parents=True, exist_ok=False)
        base.exclusive(root / "run_manifest.json", {"created_at": base.now(), **plan})


@contextlib.contextmanager
def run_lock(root: Path):
    with (root / ".launcher.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another launcher is using this output directory.") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def next_attempt(directory: Path, maximum: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[-4:]) for p in directory.iterdir() if re.fullmatch(r"attempt_\d{4}", p.name)]
    number = max(numbers, default=0) + 1
    require(number <= maximum, f"Attempt limit {maximum} reached for {directory}. All attempts preserved; "
                               "inspect logs before raising --max-attempts.")
    attempt = directory / f"attempt_{number:04d}"
    attempt.mkdir(exist_ok=False)
    return attempt


def emit(root: Path, message: str) -> None:
    print(message, flush=True)
    with (root / "launcher.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


# --------------------------------------------------------------------------- result verification

def verify_result(result_dir: Path, job: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """A job counts as done only if its training_results.json (written last by the worker) matches the plan."""
    identity = plan["identity"]
    path = result_dir / "training_results.json"
    require(path.is_file(), f"No training_results.json (incomplete attempt): {result_dir}")
    report = tf.recipe.read(path)
    require(report.get("format_version") == identity["worker_format_version"], "Worker format differs")
    require(report["classifier_uid"] == job["uid"] and report["partition"] == job["partition"], "Job identity differs")
    require(report["inputs"] == identity["input_identities"][job["partition"]], "Input identity differs")
    require(report["implementation_sha256"] == {k: v for k, v in identity["implementation_sha256"].items()
                                                if k != str(Path(__file__).resolve().relative_to(ROOT))},
            "Worker implementation hashes differ")
    require(report["stopping"] == job["stopping"] and report["fixed_epochs"] == job["fixed_epochs"], "Stopping differs")
    record = {"trained": report["trained"], "stopping": report["stopping"]}
    if job["stopping"] == "not_trained":
        require(report["trained"] is False, "not_trained job reports training")
        return record
    env = report["environment"]
    require(report["trained"] is True, "Trainable job did not train")
    require(env["torch"] == identity["environment"]["packages"]["torch"]
            and env["transformers"] == identity["environment"]["packages"]["transformers"]
            and env["pytorch_lightning"] == identity["environment"]["packages"]["pytorch_lightning"]
            and env["device"] == identity["environment"]["device"]
            and env["gpu_name"] == identity["environment"]["gpu_name"]
            and env["nvidia_driver"] == identity["environment"]["nvidia_driver"], "Runtime environment differs")
    if identity["environment"]["device"].startswith("cuda:"):
        require(env.get("cudnn") == identity["environment"]["cudnn"], "cuDNN version differs")
    require(report["pretrained"]["files_sha256"] == identity["environment"]["cache_files_sha256"], "BERT files differ")
    determinism = report["determinism"]
    require(determinism["use_deterministic_algorithms"] and not determinism["cudnn_benchmark"]
            and determinism["USE_HUB_KERNELS"] == "0", "Determinism settings differ")
    fit = report["fit"]
    require(fit["dropout_active_in_training"] is True and fit["train_mode_checked_batches"] > 0, "M4 not applied")
    record.update(actual_epochs=fit["actual_epochs"], weights_sha256=report["weights_sha256"],
                  validation_loss=fit.get("validation_loss"))
    if job["partition"] == tasks_mod.FINAL:
        require(report["weights_saved"] is True, "Final weights not saved")
        require(tf.recipe.sha(result_dir / "model_weights.pth") == report["model_sha256"], "Model file hash differs")
        record["model_sha256"] = report["model_sha256"]
    else:
        require(report["weights_saved"] is False and not (result_dir / "model_weights.pth").exists(),
                "Fold weights must not be saved")
        require(tf.recipe.sha(result_dir / "predictions.json") == report["predictions_sha256"], "Predictions hash differs")
        record["predictions_sha256"] = report["predictions_sha256"]
    return record


def completion(root: Path, job: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any] | None:
    marker = job_dir(root, job) / "completed.json"
    if not marker.is_file():
        return None
    record = tf.recipe.read(marker)
    require(record["fingerprint"] == plan["fingerprint"], f"Completed record from another plan: {marker}")
    attempt = job_dir(root, job) / record["attempt"]
    require(re.fullmatch(r"attempt_\d{4}", record["attempt"]) is not None, "Unsafe completion path")
    require(verify_result(attempt / "result", job, plan) == record["verification"],
            f"Completed result no longer verifies: {attempt}")
    return record


# --------------------------------------------------------------------------- running

class Interrupted(KeyboardInterrupt):
    pass


def worker_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in WORKER_ENV_REMOVED:
        env.pop(key, None)
    env.update(WORKER_ENV)
    return env


def worker_command(plan: dict[str, Any], job: dict[str, Any], attempt: Path) -> list[str]:
    identity = plan["identity"]
    command = [sys.executable, "-u", "-I", str(WORKER), "--tasks-dir", identity["tasks_dir"],
               "--partition", job["partition"], "--uid", job["uid"], "--out-dir", str(attempt / "result"),
               "--device", identity["environment"]["device"], "--cache", identity["environment"]["cache_path"]]
    if identity["masked"]:
        command += ["--masked-dir", identity["masked"]["dir"]]
    return command


def stop_child(process: subprocess.Popen, timeout: float = 30) -> None:
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            process.wait()


def launch_child(root: Path, plan: dict[str, Any], job: dict[str, Any], attempt: Path) -> int:
    command = worker_command(plan, job, attempt)
    base.exclusive(attempt / "invocation.json", {"command": command, "started_at": base.now(),
                                                 "fingerprint": plan["fingerprint"]})
    with (attempt / "stdout.log").open("x", encoding="utf-8") as log:
        # New session: Ctrl+C reaches only the launcher, which then stops the child and records the interruption.
        process = subprocess.Popen(command, cwd=ROOT, env=worker_env(), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
            return process.wait()
        except BaseException:
            stop_child(process)
            raise
        finally:
            process.stdout.close()


def write_progress(root: Path, plan: dict[str, Any], done: dict[str, Any], state: str,
                   current: str | None = None, error: str | None = None) -> None:
    per_partition = {p: {"completed": sum(k.startswith(p + "/") for k in done),
                         "total": sum(j["partition"] == p for j in plan["jobs"])}
                     for p in plan["identity"]["partitions"]}
    base.atomic(root / "progress.json", {"updated_at": base.now(), "fingerprint": plan["fingerprint"],
                                         "state": state, "completed": len(done), "total": len(plan["jobs"]),
                                         "current": current, "error": error, "per_partition": per_partition})
    rows = []
    for j in plan["jobs"]:
        key = f"{j['partition']}/{j['uid']}"
        record = done.get(key, {})
        verification = record.get("verification", {})
        rows.append({"partition": j["partition"], "uid": j["uid"], "status": "completed" if record else "pending",
                     "stopping": j["stopping"], "fixed_epochs": j["fixed_epochs"],
                     "actual_epochs": verification.get("actual_epochs"),
                     "validation_loss": verification.get("validation_loss"), "attempt": record.get("attempt", "")})
    with (root / ".summary.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(root / ".summary.csv.tmp", root / "summary.csv")  # derived metadata only


def run_plan(plan: dict[str, Any], maximum: int) -> None:
    root = Path(plan["output"])
    initialize(root, plan)
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}

    def interrupt(signum, frame):
        raise Interrupted(f"signal {signum}")
    for s in previous:
        signal.signal(s, interrupt)
    try:
        with run_lock(root):
            done: dict[str, Any] = {}
            for job in plan["jobs"]:
                record = completion(root, job, plan)
                if record:
                    done[f"{job['partition']}/{job['uid']}"] = record
            emit(root, f"[RESUME] verified completed {len(done)}/{len(plan['jobs'])}")
            pending = [j for j in plan["jobs"] if f"{j['partition']}/{j['uid']}" not in done]
            check_space(root, plan, pending)
            write_progress(root, plan, done, "running")
            for index, job in enumerate(pending):
                key = f"{job['partition']}/{job['uid']}"
                attempt = None
                try:
                    if index % 50 == 0:
                        check_space(root, plan, pending[index:])
                    attempt = next_attempt(job_dir(root, job), maximum)
                    write_progress(root, plan, done, "running", key)
                    emit(root, f"[START] {len(done)}/{len(plan['jobs'])} {key} stopping={job['stopping']} "
                               f"train={job['train']} es={job['early_stopping']} {attempt.name}")
                    code = launch_child(root, plan, job, attempt)
                    require(code == 0, f"Worker exit code {code}. See {attempt / 'stdout.log'}")
                    record = {"partition": job["partition"], "uid": job["uid"], "fingerprint": plan["fingerprint"],
                              "attempt": attempt.name, "completed_at": base.now(),
                              "verification": verify_result(attempt / "result", job, plan)}
                    base.exclusive(job_dir(root, job) / "completed.json", record)
                    done[key] = record
                    write_progress(root, plan, done, "running")
                    emit(root, f"[DONE] {len(done)}/{len(plan['jobs'])} {key} "
                               f"epochs={record['verification'].get('actual_epochs')}")
                except BaseException as exc:
                    interrupted = isinstance(exc, KeyboardInterrupt)
                    failure = {"partition": job["partition"], "uid": job["uid"], "time": base.now(),
                               "interrupted": interrupted, "error": repr(exc), "traceback": traceback.format_exc(),
                               "attempt": attempt.name if attempt else None}
                    if attempt:
                        base.exclusive(attempt / "failure.json", failure)
                    else:
                        with (root / "pre_attempt_failures.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(base.canonical(failure) + "\n")
                    write_progress(root, plan, done, "interrupted" if interrupted else "failed", key, repr(exc))
                    emit(root, f"[{'INTERRUPTED' if interrupted else 'FAILED'}] {key}: {exc}")
                    raise
            write_progress(root, plan, done, "complete")
            base.atomic(root / "all_completed.json", {"completed_at": base.now(), "fingerprint": plan["fingerprint"],
                                                      "count": len(done)})
            emit(root, f"[COMPLETE] {len(done)}/{len(plan['jobs'])}. Summary: {root / 'summary.csv'}")
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


# --------------------------------------------------------------------------- CLI

def dry_run_report(plan: dict[str, Any]) -> dict[str, Any]:
    root = Path(plan["output"])
    state = "new"
    completed = None
    changes: list[str] = []
    if root.exists():
        if not (root / "run_manifest.json").is_file():
            state = "unmanaged (refused by --run)"
        else:
            stored = tf.recipe.read(root / "run_manifest.json")
            state = "resume" if stored["fingerprint"] == plan["fingerprint"] else "fingerprint differs (refused by --run)"
            changes = identity_changes(stored["identity"], plan["identity"])
            completed = sum(1 for j in plan["jobs"] if (job_dir(root, j) / "completed.json").is_file())
    probe = root
    while not probe.exists():
        probe = probe.parent
    env = plan["identity"]["environment"]
    return {"output": str(root), "output_state": state, "completed_markers": completed,
            "fingerprint": plan["fingerprint"], "stage": plan["identity"]["stage"],
            "partitions": plan["identity"]["partitions"], "estimate": estimate(plan),
            "disk_free_bytes": shutil.disk_usage(probe).free,
            "environment": {**{k: env[k] for k in ["executable", "packages", "device", "gpu_name", "nvidia_driver",
                                                    "cudnn", "inherited_env", "cache_path"]},
                            "distributions_count": len(env["distributions"]),
                            "distributions_sha256": canonical_sha(env["distributions"])},
            "fingerprint_changes": changes,
            "torch_importable": importlib.util.find_spec("torch") is not None}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Start or resume training (human launches in tmux).")
    mode.add_argument("--dry-run", action="store_true", help="Default: validate inputs and print the plan; no writes.")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--tasks-dir", type=Path, default=tasks_mod.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--masked-dir", type=Path, default=DEFAULT_MASKED_DIR)
    parser.add_argument("--output", type=Path, help="Default: results/hierarchical_api_selection/v1_cv_{folds,final}_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", type=Path, help="Local bert-base-uncased snapshot (default: HF cache, offline).")
    parser.add_argument("--plan-output", type=Path, help="Dry-run only: exclusively create a JSON plan file.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Per job, counting failed/interrupted attempts.")
    parser.add_argument("--pilot", type=int, help="Only the first N jobs (end-to-end check). Requires an explicit "
                                                  "--output outside the production output directories.")
    parser.add_argument("--pilot-job", action="append", metavar="PARTITION/UID",
                        help="Only these jobs (repeatable; end-to-end check). Same --output rule as --pilot.")
    return parser.parse_args(argv)


def overlaps(a: Path, b: Path) -> bool:
    """True if a and b are the same path or one contains the other."""
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output or DEFAULT_OUTPUT[args.stage]
    if args.pilot is not None or args.pilot_job:
        require(args.output is not None and not any(overlaps(args.output, p) for p in DEFAULT_OUTPUT.values()),
                "--pilot needs an explicit --output outside (not inside, not containing) the production output directories")
    plan = build_plan(stage=args.stage, tasks_dir=args.tasks_dir,
                      masked_dir=args.masked_dir if args.stage == "folds" else None,
                      output=output, device=args.device, cache=args.cache or default_cache(), pilot=args.pilot,
                      pilot_jobs=args.pilot_job)
    if not args.run:
        report = dry_run_report(plan)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        if args.plan_output:
            base.exclusive(args.plan_output, {**plan, "dry_run_report": report})
        print("Dry-run: nothing written to the output. Use --run (in tmux) to train.")
        return 0
    require(args.plan_output is None, "--plan-output is for --dry-run only")
    require(importlib.util.find_spec("torch") is not None, "torch is not importable with this interpreter")
    run_plan(plan, args.max_attempts)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run one explicit job with hidden workers, durable progress and stop guards.

Use the psutil-capable base interpreter. This supervisor changes scheduling and
visibility only; it never retries, changes a learner, shrinks data or deletes
partial results. The current overnight authorization imposes an absolute ceiling.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import psutil

ROOT = Path(__file__).resolve().parents[2]
GIB = 2**30
HARD_STOP_UTC = datetime(2026, 12, 3, 20, 50, tzinfo=timezone.utc)
THREAD_KEYS = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
DEFAULT_LIMITS = dict(startup_available_gib=36, max_tree_rss_gib=28,
                      min_available_gib=8, wall_seconds=5400,
                      poll_seconds=0.1, progress_seconds=5)


def utc_now():
    return datetime.now(timezone.utc)


def utc_value(value):
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
        raise ValueError("Deadlines must explicitly use UTC")
    return result


def resolve_spec(document):
    """Validate without creating files, importing the worker or reading its data."""
    argv = document.get("argv")
    if not isinstance(argv, list) or not argv or any(not isinstance(a, str) or not a for a in argv):
        raise ValueError("argv must be a nonempty list of explicit nonempty strings")
    if not Path(argv[0]).is_absolute():
        raise ValueError("argv[0] must pin the absolute executable/interpreter")
    cwd, output = Path(document["cwd"]), Path(document["output_root"])
    if not cwd.is_absolute() or not output.is_absolute():
        raise ValueError("cwd and output_root must be absolute")
    cwd, output = cwd.resolve(), output.resolve()
    if not cwd.is_dir() or not cwd.is_relative_to(ROOT) or not output.is_relative_to(ROOT):
        raise ValueError("Job cwd and output_root must stay inside this checkout")
    due = utc_value(document["due_utc"])
    if due > HARD_STOP_UTC:
        raise ValueError("Job deadline exceeds the authorized overnight hard stop")
    start_before = utc_value(document.get("start_before_utc", document["due_utc"]))
    if start_before > due:
        raise ValueError("start_before_utc cannot be later than due_utc")
    limits = {**DEFAULT_LIMITS, **document.get("limits", {})}
    if set(limits) != set(DEFAULT_LIMITS):
        raise ValueError("Unknown resource limit")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError("Resource limits must be finite positive numbers")
    heavy = document.get("heavy", True)
    native = document.get("native_num_threads_zero", False)
    if type(heavy) is not bool or type(native) is not bool:
        raise ValueError("heavy/native_num_threads_zero must be booleans")
    if limits["max_tree_rss_gib"] > 28 or limits["min_available_gib"] < 8 or limits["wall_seconds"] > 5400:
        raise ValueError("Limits may tighten, but cannot weaken the 28/8-GiB/5400-second guards")
    if limits["startup_available_gib"] < (36 if heavy else limits["min_available_gib"]):
        raise ValueError("Insufficient startup memory threshold")
    if limits["poll_seconds"] > 1 or limits["progress_seconds"] > 60:
        raise ValueError("Resource sampling/progress interval is too slow")
    if native and not any(argv[i] in ("--num-threads", "--num_threads") and argv[i + 1] == "0"
                          for i in range(len(argv) - 1)):
        raise ValueError("Native-thread cleanup requires an explicit --num-threads 0 argument")
    guard = Path(document.get("guard_log", "supervisor_events.jsonl"))
    guard = (output / guard).resolve() if not guard.is_absolute() else guard.resolve()
    if not guard.is_relative_to(output):
        raise ValueError("guard_log must be inside output_root")
    if guard in {output / name for name in ("progress.json", "supervisor.started.json", "worker.stdout.log", "worker.stderr.log")}:
        raise ValueError("guard_log collides with a supervisor checkpoint or worker stream")
    return dict(job_id=str(document.get("job_id", "feature-workflow-job")), argv=list(argv), cwd=str(cwd),
                output_root=str(output), due_utc=due.isoformat(), start_before_utc=start_before.isoformat(),
                guard_log=str(guard), limits=limits, heavy=heavy, native_num_threads_zero=native)


def child_environment(parent, native_num_threads_zero):
    result = dict(parent)
    if native_num_threads_zero:
        for key in THREAD_KEYS:
            result.pop(key, None)
    result.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    return result


@contextmanager
def heavy_slot(path):
    """Nonblocking host-local lock shared by all heavy jobs in this checkout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b"0"); handle.flush()
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another guarded heavy worker owns the checkout slot") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another guarded heavy worker owns the checkout slot") from error
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class Progress:
    def __init__(self, output, log):
        self.output, self.log, self.sequence = Path(output), Path(log), 0
        self.errors = []

    def emit(self, kind, payload):
        self.sequence += 1
        event = dict(sequence=self.sequence, kind=kind, recorded_utc=utc_now().isoformat(), **payload)
        text = json.dumps(event, allow_nan=False, default=str) + "\n"
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(text); stream.flush(); os.fsync(stream.fileno())
        except OSError as error:
            self.errors.append(dict(kind=kind, operation="append_guard_log", error_type=type(error).__name__))
            # A locked administrative path must not stop a healthy worker. A
            # unique durable sidecar preserves the same event without replace.
            try:
                with (self.output / f"event_{self.sequence:06d}_{uuid4().hex}.json").open("x", encoding="utf-8") as stream:
                    stream.write(text); stream.flush(); os.fsync(stream.fileno())
            except OSError:
                return False
        temporary = self.output / f".progress_{uuid4().hex}.tmp"
        try:
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, self.output / "progress.json")
        except OSError as error:
            self.errors.append(dict(kind=kind, operation="progress_checkpoint", error_type=type(error).__name__))
            # The event is already durable. Leave the new temporary file for
            # inspection; do not turn a reader lock into a worker termination.
        return True


def verify_priority(pid):
    if os.name != "nt":
        return dict(status="not_windows", requested="below_normal")
    handle = psutil.Process(pid)
    if handle.nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS:
        handle.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    actual = handle.nice()
    if actual != psutil.BELOW_NORMAL_PRIORITY_CLASS:
        raise RuntimeError("Worker priority could not be verified below normal")
    return dict(status="verified", actual_priority=int(actual), requested="BELOW_NORMAL_PRIORITY_CLASS")


def sample_tree(pid):
    parent = psutil.Process(pid)
    members = [parent, *parent.children(recursive=True)]
    rss = 0
    for member in members:
        try:
            rss += member.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return rss, psutil.virtual_memory().available


def stop_owned_tree(process):
    """Resolve descendants only from this Popen child; never search by name."""
    try:
        parent = psutil.Process(process.pid)
        members = [*parent.children(recursive=True), parent]
    except psutil.Error:
        members = []
    # Popen retains its own process handle. Use it as well if a psutil query
    # became unreadable, so a monitor error cannot leave the root worker alive.
    if process.poll() is None:
        process.terminate()
    for member in reversed(members):
        try:
            member.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(members, timeout=5)
    for member in alive:
        try:
            member.kill()
        except psutil.Error:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    return [member.pid for member in members]


def monitor(process, spec, progress, *, sample=sample_tree, stop=stop_owned_tree,
            monotonic=time.monotonic, now=utc_now, sleeper=time.sleep):
    started, last = monotonic(), -math.inf
    peak, minimum, guard = 0, math.inf, None
    while process.poll() is None:
        elapsed = monotonic() - started
        if elapsed >= spec["limits"]["wall_seconds"] or now() >= utc_value(spec["due_utc"]):
            guard = "wall_or_absolute_deadline"
            rss, available = 0, None
        else:
            try:
                rss, available = sample(process.pid)
            except psutil.NoSuchProcess:
                sleeper(spec["limits"]["poll_seconds"])
                continue
            except (psutil.Error, OSError) as error:
                guard = "resource_accounting_unavailable"
                progress.emit("guard_detail", dict(error_type=type(error).__name__))
                rss, available = 0, None
            if available is not None:
                peak, minimum = max(peak, rss), min(minimum, available)
                if rss > spec["limits"]["max_tree_rss_gib"] * GIB:
                    guard = "maximum_tree_RSS"
                elif available < spec["limits"]["min_available_gib"] * GIB:
                    guard = "desktop_memory_reserve"
        if elapsed - last >= spec["limits"]["progress_seconds"] or guard:
            progress.emit("guard_stop" if guard else "resources", dict(
                supervisor_pid=os.getpid(), worker_pid=process.pid, elapsed_seconds=elapsed,
                tree_rss_gib=rss / GIB, available_gib=None if available is None else available / GIB,
                guard=guard, partial_outputs_preserved=True))
            last = elapsed
        if guard:
            stop(process)
            break
        sleeper(spec["limits"]["poll_seconds"])
    return dict(returncode=process.wait(), guard=guard, elapsed_seconds=monotonic() - started,
                peak_tree_rss_gib=peak / GIB,
                minimum_available_gib=None if not math.isfinite(minimum) else minimum / GIB)


def run_spec(spec, *, popen=subprocess.Popen, available=lambda: psutil.virtual_memory().available,
             priority=verify_priority, watcher=monitor, stop=stop_owned_tree,
             slot_path=None):
    output = Path(spec["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    # This receipt is exclusive even if the containing study directory exists.
    # Never restart a failed attempt or overwrite prior partial evidence.
    with (output / "supervisor.started.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(supervisor_pid=os.getpid(), created_utc=utc_now().isoformat(), spec=spec), stream, indent=2)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    progress = Progress(output, spec["guard_log"])
    pid_record = dict(supervisor_pid=os.getpid(), worker_pid=None, job_id=spec["job_id"])
    if not progress.emit("prepared", {**pid_record, "spec": spec}):
        raise RuntimeError("Cannot preserve first durable preparation record; no worker started")
    process = None
    try:
        slot = heavy_slot(slot_path or ROOT / "launch_runs/semantic_modules/.heavy_worker.lock") if spec["heavy"] else nullcontext()
        with slot:
            free = available()
            if utc_now() >= utc_value(spec["start_before_utc"]) or utc_now() >= utc_value(spec["due_utc"]):
                progress.emit("not_started", {**pid_record, "status": "deadline_deferred"})
                return 4
            if free < spec["limits"]["startup_available_gib"] * GIB:
                progress.emit("not_started", {**pid_record, "status": "resource_deferred", "available_gib": free / GIB})
                return 4
            environment = child_environment(os.environ, spec["native_num_threads_zero"])
            flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                     | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
            with (output / "worker.stdout.log").open("xb") as stdout, (output / "worker.stderr.log").open("xb") as stderr:
                process = popen(spec["argv"], cwd=spec["cwd"], env=environment,
                                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, creationflags=flags)
                pid_record["worker_pid"] = process.pid
                actual_priority = priority(process.pid)
                durable = progress.emit("worker_started", {**pid_record, "status": "running",
                    "priority": actual_priority, "CUDA_VISIBLE_DEVICES": environment["CUDA_VISIBLE_DEVICES"],
                    "native_num_threads_zero": spec["native_num_threads_zero"],
                    "thread_environment": {key: environment.get(key) for key in THREAD_KEYS}})
                if not durable:
                    raise RuntimeError("First worker progress record is not durable")
                outcome = watcher(process, spec, progress)
            outcome.update(pid_record, status="completed" if outcome["returncode"] == 0 and outcome["guard"] is None else "stopped_or_failed",
                           partial_outputs_preserved=True, administrative_errors=progress.errors)
            progress.emit("outcome", outcome)
            print(json.dumps(outcome, indent=2), flush=True)
            return 0 if outcome["status"] == "completed" else 1
    except BaseException as error:
        if process is not None and process.poll() is None:
            stop(process)
        progress.emit("supervisor_error", {**pid_record, "status": "failed", "error_type": type(error).__name__,
                                           "partial_outputs_preserved": True})
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        print(json.dumps(dict(status="failed", error_type=type(error).__name__, output_root=str(output))), flush=True)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-spec", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    spec = resolve_spec(json.loads(args.job_spec.read_text(encoding="utf-8-sig")))
    if not args.run:
        print(json.dumps(dict(status="plan_only", spec=spec,
                              job_spec_sha256=sha256(args.job_spec.read_bytes()).hexdigest()), indent=2))
        return 0
    return run_spec(spec)


if __name__ == "__main__":
    raise SystemExit(main())

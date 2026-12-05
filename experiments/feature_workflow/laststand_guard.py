"""Run a pinned command with durable logs and resource guards, without retries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
GIB = 2 ** 30


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def resolve_spec(raw):
    spec = dict(raw)
    argv = spec.get("argv")
    if not isinstance(argv, list) or not argv or any(not isinstance(v, str) or not v for v in argv):
        raise ValueError("argv must be a nonempty string list")
    if not Path(argv[0]).is_absolute():
        raise ValueError("Pin an absolute executable")
    for name in ("cwd", "output_root"):
        path = Path(spec[name]).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"{name} must remain in the new checkout")
        spec[name] = str(path)
    limits = {"max_tree_rss_gib": 28, "min_available_gib": 8,
              "startup_available_gib": 20, "min_free_disk_gib": 20,
              "wall_seconds": 18 * 3600, "poll_seconds": 1, "progress_seconds": 10}
    unknown = set(spec.get("limits", {})) - set(limits)
    if unknown:
        raise ValueError(f"Unknown limits: {sorted(unknown)}")
    limits.update(spec.get("limits", {}))
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError("Limits must be finite and positive")
    if limits["max_tree_rss_gib"] > 28 or limits["min_available_gib"] < 8:
        raise ValueError("Preserve the 28-GiB process and 8-GiB desktop guards")
    if limits["startup_available_gib"] < limits["min_available_gib"]:
        raise ValueError("Startup reserve is below the runtime reserve")
    if limits["poll_seconds"] > 2 or limits["progress_seconds"] > 60:
        raise ValueError("Resource observations are too sparse")
    spec["limits"] = limits
    return spec


def resources(process=None):
    rss = 0
    children = []
    if process is not None:
        try:
            children = [process, *process.children(recursive=True)]
        except psutil.Error:
            pass
    for child in children:
        try:
            rss += child.memory_info().rss
        except psutil.Error:
            pass
    return {"available_gib": psutil.virtual_memory().available / GIB,
            "tree_rss_gib": rss / GIB, "free_disk_gib": shutil.disk_usage(str(ROOT)).free / GIB,
            "host_cpu_percent": psutil.cpu_percent(), "processes": len(children)}


def stop_tree(process):
    try:
        children = process.children(recursive=True)
    except psutil.Error:
        children = []
    for child in reversed(children):
        try:
            child.terminate()
        except psutil.Error:
            pass
    try:
        process.terminate()
    except psutil.Error:
        pass
    _, alive = psutil.wait_procs([*children, process], timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass


def run(spec):
    spec = resolve_spec(spec)
    stop_file = Path(spec["stop_file"]) if spec.get("stop_file") else None
    if stop_file and stop_file.exists():
        raise RuntimeError("Graceful stop is pending; no new job started")
    initial = resources()
    limits = spec["limits"]
    if initial["available_gib"] < limits["startup_available_gib"]:
        raise RuntimeError("Insufficient startup memory; do not change the experiment")
    if initial["free_disk_gib"] < limits["min_free_disk_gib"]:
        raise RuntimeError("Insufficient disk reserve")
    output = Path(spec["output_root"])
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    record = {"schema": "laststand.guard.v1", "status": "starting", "started_utc": stamp(),
              "spec": spec, "initial_resources": initial,
              "guard_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": sys.version, "psutil": psutil.__version__}
    atomic_json(output / "guard.json", record)
    environment = dict(os.environ)
    environment.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    environment.update({str(k): str(v) for k, v in spec.get("env", {}).items()})
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    with (output / "worker.stdout.log").open("wb") as stdout, (output / "worker.stderr.log").open("wb") as stderr:
        child = subprocess.Popen(spec["argv"], cwd=spec["cwd"], env=environment,
                                 stdout=stdout, stderr=stderr, creationflags=creationflags)
        process = psutil.Process(child.pid)
        if os.name == "nt":
            try:
                process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except psutil.Error:
                pass
        record.update(status="running", pid=child.pid)
        atomic_json(output / "guard.json", record)
        print(json.dumps({"event": "started", "pid": child.pid, "job": spec.get("job_id"), "output": str(output)}), flush=True)
        last_progress = -math.inf
        low_memory = 0
        breach = None
        while child.poll() is None:
            snapshot = resources(process)
            elapsed = time.monotonic() - started
            low_memory = low_memory + 1 if snapshot["available_gib"] < limits["min_available_gib"] else 0
            if snapshot["tree_rss_gib"] > limits["max_tree_rss_gib"]:
                breach = "process_tree_memory"
            elif low_memory >= 3:
                breach = "desktop_memory_reserve"
            elif snapshot["free_disk_gib"] < limits["min_free_disk_gib"]:
                breach = "disk_reserve"
            elif elapsed > limits["wall_seconds"]:
                breach = "protective_job_wall_limit"
            if elapsed - last_progress >= limits["progress_seconds"]:
                atomic_json(output / "progress.json", {"observed_utc": stamp(), "elapsed_seconds": elapsed,
                            "status": "graceful_stop_pending" if stop_file and stop_file.exists() else "running",
                            **snapshot})
                last_progress = elapsed
            if breach:
                stop_tree(process)
                break
            time.sleep(limits["poll_seconds"])
        code = child.wait()
    record.update(status="guarded" if breach else ("completed" if code == 0 else "failed"),
                  finished_utc=stamp(), elapsed_seconds=time.monotonic() - started,
                  returncode=code, breach=breach, final_resources=resources())
    atomic_json(output / "guard.json", record)
    print(json.dumps({key: record[key] for key in ("status", "elapsed_seconds", "returncode", "breach")}), flush=True)
    return 2 if breach else (0 if code == 0 else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
    if args.plan:
        print(json.dumps(resolve_spec(spec), indent=2))
        return 0
    return run(spec)


if __name__ == "__main__":
    raise SystemExit(main())

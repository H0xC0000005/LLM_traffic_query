"""Freeze and run the twelve approved full-formation identities, two at a time."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = ROOT / "tests/auto_prompting"
sys.path.insert(0, str(PROMPT_ROOT))

from aprompt.laststand_generation import VARIANTS, describe, file_record, prepare_inputs
from experiments.feature_workflow.laststand_guard import atomic_json, resources


def stamp():
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def freeze(study_root, python):
    study = Path(study_root).resolve()
    if not study.is_relative_to(ROOT):
        raise ValueError("The study must stay in this checkout")
    bank = study / "historical_cases.json"
    expected_bank = "1d4bd5b59c8063f25431891a02b094b27c646992c3a8b57e5cb9776d26d682f1"
    if sha256(bank.read_bytes()).hexdigest() != expected_bank:
        raise ValueError("The frozen historical case bank changed")
    task = PROMPT_ROOT / "templates/semanticurban.yaml"
    template = PROMPT_ROOT / "templates/template_phase2_dedup.yaml"
    records = []
    for draw in range(1, 4):
        for variant in VARIANTS:
            bank_arg = bank if variant.endswith("cases") else None
            task_view, template_view, cases = prepare_inputs(task, template, variant, case_bank_path=bank_arg)
            output = study / "formation" / variant / f"draw_{draw:02d}"
            argv = [str(Path(python).resolve(strict=True)), str(PROMPT_ROOT / "run_laststand_generation.py"),
                    "phase12", "--variant", variant, "--output-dir", str(output)]
            if bank_arg:
                argv.extend(["--case-bank", str(bank_arg)])
            records.append({"job_id": f"phase12-{variant}-draw-{draw:02d}", "draw": draw,
                "variant": variant, "output_dir": str(output), "argv": argv,
                "resolved_generation": describe(variant, task, template, bank_arg),
                "task_view_sha256": canonical_hash(task_view),
                "template_view_sha256": canonical_hash(template_view),
                "case_view_sha256": canonical_hash(cases)})
    pins = [PROMPT_ROOT / "run_laststand_generation.py",
            PROMPT_ROOT / "aprompt/laststand_generation.py", PROMPT_ROOT / "aprompt/llm.py",
            PROMPT_ROOT / "aprompt/api_budget.py", PROMPT_ROOT / "aprompt/orchestrator.py",
            PROMPT_ROOT / "aprompt/topic_to_code_orchestrator.py", task, template, Path(__file__)]
    record = {"schema_version": "laststand.generation-freeze.v1", "created_utc": stamp(),
        "case_bank": file_record(bank), "source_pins": [file_record(path) for path in pins],
        "maximum_parallel_pipelines": 2, "candidate_utility_read": False,
        "schedule": records}
    destination = study / "GENERATION_FREEZE.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        for key in ("case_bank", "source_pins", "schedule"):
            if existing[key] != record[key]:
                raise ValueError("Preserve the existing freeze; a source or schedule changed")
        return existing
    atomic_json(destination, record)
    return record


def run(study_root, python, *, resume_map=None, parallel_pipelines=2):
    study = Path(study_root).resolve()
    frozen = freeze(study, python)
    stop = study / "STOP_REQUESTED"
    pending = list(frozen["schedule"])
    resumes = json.loads(Path(resume_map).read_text(encoding="utf-8")) if resume_map else {}
    if parallel_pipelines not in (1, 2):
        raise ValueError("Only one or two API pipelines may run concurrently")
    for job in pending:
        if job["job_id"] in resumes:
            resume = resumes[job["job_id"]]
            destination = Path(resume["output_dir"]).resolve()
            replay = Path(resume["replay_transport"]).resolve(strict=True)
            if not destination.is_relative_to(ROOT) or not replay.is_relative_to(ROOT):
                raise ValueError("Resume artifacts must remain in this checkout")
            job["output_dir"] = str(destination)
            output_arg = job["argv"].index("--output-dir") + 1
            job["argv"][output_arg] = str(destination)
            job["argv"].extend(["--replay-transport", str(replay), "--allow-uncertain-retry"])
            job["resume_suffix"] = "-resume-" + canonical_hash(resume)[:8]
    active = []
    completed = []
    infrastructure_stop = None
    state_path = study / "GENERATION_BATCH_STATUS.json"
    base_python = Path(sys.executable).resolve()
    state = {"schema_version": "laststand.generation-batch.v1", "started_utc": stamp(),
             "status": "running", "freeze_sha256": sha256((study / "GENERATION_FREEZE.json").read_bytes()).hexdigest(),
             "resume_map": file_record(resume_map) if resume_map else None,
             "parallel_pipelines": parallel_pipelines,
             "completed": [], "active": [], "pending": [r["job_id"] for r in pending]}
    atomic_json(state_path, state)
    while pending or active:
        if stop.exists() or infrastructure_stop:
            state["status"] = "graceful_stop_pending" if stop.exists() else "infrastructure_stop"
        while pending and len(active) < parallel_pipelines and not stop.exists() and infrastructure_stop is None:
            job = pending.pop(0)
            output = Path(job["output_dir"])
            guard_output = study / "generation_guards" / (job["job_id"] + job.get("resume_suffix", ""))
            if (output / "COMPLETION.json").exists():
                completed.append({"job_id": job["job_id"], "status": "completed_existing",
                                  "output_dir": str(output)})
                continue
            if output.exists() or guard_output.exists():
                raise FileExistsError("Preserve partial generation; explicit retry/replay is required: " + job["job_id"])
            spec = {"job_id": job["job_id"], "argv": job["argv"], "cwd": str(ROOT),
                "output_root": str(guard_output), "stop_file": str(stop),
                "env": {"APROMPT_BUDGET_FILE": str(study / "api_budget.json"),
                        "APROMPT_USAGE_LOG": str(study / "api_usage.jsonl"),
                        "APROMPT_STOP_FILE": str(stop), "PYTHONIOENCODING": "utf-8"},
                "limits": {"max_tree_rss_gib": 28, "min_available_gib": 8,
                           "startup_available_gib": 9, "wall_seconds": 18 * 3600}}
            spec_path = study / "generation_specs" / (job["job_id"] + job.get("resume_suffix", "") + ".json")
            spec_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(spec_path, spec)
            argv = [str(base_python), "-m", "experiments.feature_workflow.laststand_guard", str(spec_path)]
            proc = subprocess.Popen(argv, cwd=ROOT, env=dict(os.environ),
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            active.append({"job": job, "process": proc, "guard_output": guard_output})
            print(json.dumps({"event": "pipeline_started", "job_id": job["job_id"],
                              "guard_pid": proc.pid, "observed_utc": stamp()}), flush=True)
        for entry in list(active):
            process = entry["process"]
            if process.poll() is None:
                continue
            job = entry["job"]
            guard = entry["guard_output"] / "guard.json"
            receipt = json.loads(guard.read_text(encoding="utf-8")) if guard.exists() else {}
            status = "completed" if process.returncode == 0 else "failed"
            if (Path(job["output_dir"]) / "COMPLETION.json").exists():
                status = "completed"
            outcome = {"job_id": job["job_id"], "status": status,
                       "exit_code": process.returncode, "output_dir": job["output_dir"],
                       "guard_record": str(guard), "finished_utc": stamp()}
            completed.append(outcome)
            active.remove(entry)
            print(json.dumps({"event": "pipeline_finished", **outcome}), flush=True)
            if status != "completed":
                stderr = entry["guard_output"] / "worker.stderr.log"
                error_text = stderr.read_text(encoding="utf-8", errors="replace") if stderr.exists() else ""
                if any(term in error_text for term in ("BudgetExceeded", "APIConnectionError", "APITimeoutError",
                        "AuthenticationError", "PermissionDeniedError", "RateLimitError", "StopRequested")):
                    infrastructure_stop = "API/stop boundary; no automatic retry"
        state.update(observed_utc=stamp(), completed=completed,
                     active=[{"job_id": entry["job"]["job_id"], "guard_pid": entry["process"].pid}
                             for entry in active], pending=[job["job_id"] for job in pending],
                     infrastructure_stop=infrastructure_stop, resources=resources())
        atomic_json(state_path, state)
        if (stop.exists() or infrastructure_stop) and not active:
            break
        time.sleep(5)
    state["status"] = ("stopped" if stop.exists() else "infrastructure_stop" if infrastructure_stop
                       else "complete" if all(r["status"].startswith("completed") for r in completed)
                       else "complete_with_failures")
    state["finished_utc"] = stamp()
    atomic_json(state_path, state)
    print(json.dumps({"event": "batch_finished", "status": state["status"],
                      "completed": len(completed), "pending": len(pending)}), flush=True)
    return 0 if state["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--resume-map", type=Path)
    parser.add_argument("--parallel-pipelines", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.freeze_only:
        result = freeze(args.study_root, args.python)
        print(json.dumps({"frozen_candidates": len(result["schedule"]),
                          "freeze": str(args.study_root / "GENERATION_FREEZE.json")}), flush=True)
        return
    raise SystemExit(run(args.study_root, args.python, resume_map=args.resume_map,
                         parallel_pipelines=args.parallel_pipelines))


if __name__ == "__main__":
    main()

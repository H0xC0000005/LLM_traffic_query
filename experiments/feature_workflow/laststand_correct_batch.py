"""Freeze and run one target-free native correction for each formed identity.

This controller has no learner, metric or label interface. It accepts only the
completed formation inventory and Urban's hash-bound observation-statistics
receipts. Incomplete inventories fail before any paid request.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.feature_workflow.laststand_guard import atomic_json


ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = ROOT / "tests/auto_prompting"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def checked(item):
    actual = record(item["path"])
    if actual != item:
        raise ValueError("A pinned correction input changed: " + item["path"])
    return Path(item["path"])


def build_entry(job, completed, receipt_path, python, study):
    """Bind the statistics and qualification to this exact formed program."""
    source = Path(completed["output_dir"])
    done = json.loads((source / "COMPLETION.json").read_text(encoding="utf-8"))
    if done["status"] != "phase12_complete":
        raise ValueError("Formation is not complete")
    checked(done["extractor"])
    checked(done["mapping"])
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if (receipt.get("status") != "completed" or receipt.get("rows") != 247827
            or receipt.get("base_dimensions") != 11
            or receipt.get("supplementary_dimensions") != done["total_supplementary_columns"]
            or receipt.get("labels_opened") is not False
            or receipt.get("learner_fits") != 0
            or receipt.get("utility_obtained") is not False):
        raise ValueError("Correction requires the fixed target-free observation receipt")
    formed = json.loads(checked(receipt["formed_plan"]).read_text(encoding="utf-8"))
    if len(formed["arms"]) != 1:
        raise ValueError("Statistics must identify exactly one formed source")
    arm = formed["arms"][0]
    if (arm.get("source_record") != done["extractor"]
            or arm.get("mapping_record") != done["mapping"]):
        raise ValueError("Statistics belong to another formed extractor")
    qualification = json.loads(checked(receipt["qualification"]).read_text(encoding="utf-8"))
    if (qualification.get("status") != "passed"
            or qualification.get("source") != done["extractor"]
            or qualification.get("mapping") != done["mapping"]
            or qualification.get("labels_opened") is not False
            or qualification.get("learner_fits") != 0):
        raise ValueError("The exact formed source must pass target-free qualification")
    arguments = {
        "--expert-stats": "expert_stats.csv",
        "--baseline-stats": "baseline_stats.csv",
        "--baseline-description": "baseline_feature_description.yaml",
    }
    inputs = {name: receipt["phase3_inputs"][name] for name in arguments.values()}
    for item in inputs.values():
        checked(item)
    output = Path(study) / "correction" / job["variant"] / f"draw_{job['draw']:02d}"
    argv = [str(Path(python).resolve(strict=True)), str(PROMPT_ROOT / "run_laststand_generation.py"),
            "phase3", "--phase12-dir", str(source), "--output-dir", str(output)]
    for option, name in arguments.items():
        argv.extend([option, inputs[name]["path"]])
    return {"job_id": job["job_id"].replace("phase12-", "phase3-", 1),
            "variant": job["variant"], "draw": job["draw"], "phase12_dir": str(source),
            "phase12_completion": record(source / "COMPLETION.json"),
            "statistics_receipt": record(receipt_path), "inputs": inputs,
            "output_dir": str(output), "argv": argv}


def freeze(study, python):
    study = Path(study).resolve(strict=True)
    state_path = study / "GENERATION_BATCH_STATUS.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("status") != "complete" or state.get("active") or state.get("pending"):
        raise ValueError("Freeze all twelve formed identities before correction")
    generation = json.loads((study / "GENERATION_FREEZE.json").read_text(encoding="utf-8"))
    completed = {item["job_id"]: item for item in state["completed"]}
    if len(generation["schedule"]) != 12 or len(completed) != 12:
        raise ValueError("Exactly twelve formed identities are required")
    jobs = []
    for job in generation["schedule"]:
        item = completed[job["job_id"]]
        if item["status"] not in {"completed", "completed_existing"}:
            raise ValueError("A formed identity failed; preserve it for review")
        receipt = study / "urban" / f"{job['variant']}_draw{job['draw']:02d}_statistics_receipt.json"
        jobs.append(build_entry(job, item, receipt, python, study))
    pins = [Path(__file__), PROMPT_ROOT / "run_laststand_generation.py",
            PROMPT_ROOT / "aprompt/laststand_generation.py", PROMPT_ROOT / "aprompt/phase3_orchestrator.py",
            PROMPT_ROOT / "aprompt/llm.py", PROMPT_ROOT / "aprompt/api_budget.py",
            PROMPT_ROOT / "templates/template_phase3_evaluator_general.yaml",
            PROMPT_ROOT / "templates/template_phase3_expert_correction.yaml"]
    result = {"schema_version": "laststand.correction-freeze.v1", "created_utc": stamp(),
              "generation_freeze": record(study / "GENERATION_FREEZE.json"),
              "candidate_utility_read": False, "opportunities_per_identity": 1,
              "maximum_parallel_pipelines": 1, "source_pins": [record(p) for p in pins],
              "schedule": jobs}
    destination = study / "CORRECTION_FREEZE.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if {k: v for k, v in existing.items() if k != "created_utc"} != {
                k: v for k, v in result.items() if k != "created_utc"}:
            raise ValueError("Preserve the existing correction freeze; an input changed")
        return existing
    atomic_json(destination, result)
    return result


def run(study, python, *, resume_map=None):
    study = Path(study).resolve(strict=True)
    frozen = freeze(study, python)
    jobs = deepcopy(frozen["schedule"])
    resumes = json.loads(Path(resume_map).read_text(encoding="utf-8")) if resume_map else {}
    if set(resumes) - {job["job_id"] for job in jobs}:
        raise ValueError("A correction resume map names an unknown identity")
    for job in jobs:
        if job["job_id"] not in resumes:
            continue
        resume = resumes[job["job_id"]]
        destination = Path(resume["output_dir"]).resolve()
        replay = Path(resume["replay_transport"]).resolve(strict=True)
        if not destination.is_relative_to(ROOT) or not replay.is_relative_to(ROOT):
            raise ValueError("Correction resume artifacts must remain in this checkout")
        job["output_dir"] = str(destination)
        job["argv"][job["argv"].index("--output-dir") + 1] = str(destination)
        job["argv"].extend(["--replay-transport", str(replay)])
        if resume.get("allow_uncertain_retry") is True:
            job["argv"].append("--allow-uncertain-retry")
        job["resume_suffix"] = "-resume-" + sha256(json.dumps(resume, sort_keys=True).encode()).hexdigest()[:8]
    stop = study / "STOP_REQUESTED"
    state = {"schema_version": "laststand.correction-batch.v1", "status": "running",
             "started_utc": stamp(), "freeze": record(study / "CORRECTION_FREEZE.json"),
             "resume_map": record(resume_map) if resume_map else None,
             "completed": [], "active": [], "pending": [j["job_id"] for j in jobs]}
    state_path = study / "CORRECTION_BATCH_STATUS.json"
    for job in jobs:
        if stop.exists():
            state["status"] = "stopped"
            break
        output = Path(job["output_dir"])
        guard_output = study / "correction_guards" / (job["job_id"] + job.get("resume_suffix", ""))
        if (output / "COMPLETION.json").exists():
            state["completed"].append({"job_id": job["job_id"], "status": "completed_existing",
                                       "output_dir": str(output)})
            state["pending"].remove(job["job_id"])
            continue
        if output.exists() or guard_output.exists():
            raise FileExistsError("Preserve partial correction; explicit successful-call replay required")
        spec = {"job_id": job["job_id"], "argv": job["argv"], "cwd": str(ROOT),
                "output_root": str(guard_output), "stop_file": str(stop),
                "env": {"APROMPT_BUDGET_FILE": str(study / "api_budget.json"),
                        "APROMPT_USAGE_LOG": str(study / "api_usage.jsonl"),
                        "APROMPT_STOP_FILE": str(stop), "PYTHONIOENCODING": "utf-8"},
                "limits": {"max_tree_rss_gib": 28, "min_available_gib": 8,
                           "startup_available_gib": 9, "wall_seconds": 18 * 3600}}
        spec_path = study / "correction_specs" / (job["job_id"] + job.get("resume_suffix", "") + ".json")
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(spec_path, spec)
        proc = subprocess.Popen([sys.executable, "-m", "experiments.feature_workflow.laststand_guard",
                                 str(spec_path)], cwd=ROOT, env=dict(os.environ),
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        state["active"] = [{"job_id": job["job_id"], "guard_pid": proc.pid}]
        state["pending"].remove(job["job_id"])
        atomic_json(state_path, state)
        print(json.dumps({"event": "correction_started", **state["active"][0]}), flush=True)
        while proc.poll() is None:
            time.sleep(5)
        success = proc.returncode == 0 and (output / "COMPLETION.json").exists()
        outcome = {"job_id": job["job_id"], "status": "completed" if success else "failed",
                   "exit_code": proc.returncode, "output_dir": str(output),
                   "guard_record": str(guard_output / "guard.json"), "finished_utc": stamp()}
        state["completed"].append(outcome)
        state["active"] = []
        atomic_json(state_path, state)
        print(json.dumps({"event": "correction_finished", **outcome}), flush=True)
        if not success:
            state["status"] = "failed_no_automatic_retry"
            break
    else:
        state["status"] = "complete"
    state["finished_utc"] = stamp()
    atomic_json(state_path, state)
    return 0 if state["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--resume-map", type=Path)
    args = parser.parse_args()
    if not args.study_root.resolve().is_relative_to(ROOT):
        raise ValueError("The correction study must stay in this checkout")
    if args.freeze_only:
        frozen = freeze(args.study_root, args.python)
        print(json.dumps({"frozen_corrections": len(frozen["schedule"])}))
    else:
        raise SystemExit(run(args.study_root, args.python, resume_map=args.resume_map))


if __name__ == "__main__":
    main()

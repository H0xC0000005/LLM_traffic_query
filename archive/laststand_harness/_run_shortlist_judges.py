"""Run the three frozen blind reviews in one API role; never fit a learner."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.feature_workflow.laststand_guard import atomic_json
from experiments.feature_workflow.laststand_shortlist import pin


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    banks = [STUDY / "shortlists" / f"draw_{draw:02d}" / "bank/BANK_FREEZE.json" for draw in (1, 2, 3)]
    state = {"schema": "laststand.shortlist-batch.v1", "started_utc": stamp(), "status": "running",
             "banks": [pin(path) for path in banks], "api_roles": 1, "utility_read": False,
             "completed": [], "active": None, "source": pin(__file__)}
    atomic_json(STUDY / "SHORTLIST_BATCH_STATUS.json", state)
    for draw, bank in enumerate(banks, 1):
        if (STUDY / "STOP_REQUESTED").exists():
            state["status"] = "stopped"
            break
        output = STUDY / "shortlists" / f"draw_{draw:02d}" / "judge"
        if output.exists():
            raise FileExistsError("Preserve partial paid review; no automatic retry")
        guard_output = STUDY / "shortlist_guards" / f"draw_{draw:02d}"
        spec = {"job_id": f"shortlist-draw-{draw:02d}",
            "argv": [sys.executable, "-m", "experiments.feature_workflow.laststand_shortlist", "judge",
                     "--bank", str(bank), "--output", str(output)],
            "cwd": str(ROOT), "output_root": str(guard_output), "stop_file": str(STUDY / "STOP_REQUESTED"),
            "env": {"APROMPT_BUDGET_FILE": str(STUDY / "api_budget.json"),
                    "APROMPT_USAGE_LOG": str(STUDY / "api_usage.jsonl"),
                    "APROMPT_STOP_FILE": str(STUDY / "STOP_REQUESTED"), "PYTHONIOENCODING": "utf-8"},
            "limits": {"max_tree_rss_gib": 4, "min_available_gib": 8,
                       "startup_available_gib": 9, "wall_seconds": 7200}}
        spec_path = STUDY / "shortlist_specs" / f"draw_{draw:02d}.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(spec_path, spec)
        process = subprocess.Popen([sys.executable, "-m", "experiments.feature_workflow.laststand_guard", str(spec_path)],
            cwd=ROOT, env=dict(os.environ), creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        state["active"] = {"draw": draw, "guard_pid": process.pid, "spec": pin(spec_path)}
        atomic_json(STUDY / "SHORTLIST_BATCH_STATUS.json", state)
        print(json.dumps({"event": "blind_review_started", "draw": draw, "pid": process.pid}), flush=True)
        while process.poll() is None:
            time.sleep(3)
        passed = process.returncode == 0 and (output / "POLICY_FREEZE.json").is_file()
        row = {"draw": draw, "status": "completed" if passed else "failed",
               "returncode": process.returncode, "output": str(output), "finished_utc": stamp()}
        if passed:
            row["policy"] = pin(output / "POLICY_FREEZE.json")
        state["completed"].append(row)
        state["active"] = None
        atomic_json(STUDY / "SHORTLIST_BATCH_STATUS.json", state)
        print(json.dumps({"event": "blind_review_finished", **row}), flush=True)
        if not passed:
            state["status"] = "failed_no_automatic_retry"
            break
    else:
        state["status"] = "complete"
    state["finished_utc"] = stamp()
    atomic_json(STUDY / "SHORTLIST_BATCH_STATUS.json", state)
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Publish a compact pointer/snapshot of the authoritative continuation state."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.feature_workflow.laststand_guard import atomic_json

directory = Path(__file__).resolve().parent
queue_path = directory / "reference_queue_v3_parallel.json"
queue = json.loads(queue_path.read_text())
state_path = Path(queue["status"])
state = json.loads(state_path.read_text())
amendment = json.loads((directory / "REFERENCE_PARALLEL_AMENDMENT.json").read_text())
result = {"schema": "laststand.active-reference.v1", "status": state["status"],
          "observed_utc": datetime.now(timezone.utc).isoformat(),
          "authoritative_queue": str(queue_path), "authoritative_status": str(state_path),
          "source_state_observed_utc": state["observed_utc"],
          "reference_plan": str(ROOT / "launch_runs/laststand_urban/references_v3/plan.json"),
          "completed_jobs": amendment["previously_completed_jobs"] + len(state["completed"]),
          "previous_queue_completed_jobs": amendment["previously_completed_jobs"],
          "continuation_completed_jobs": len(state["completed"]),
          "continuation_remaining_jobs": len(state["remaining"]),
          "total_jobs": amendment["previously_completed_jobs"] + amendment["continuation_jobs"],
          "active_job": state.get("active"),
          "historical_states_preserved": [str(directory / "REFERENCE_QUEUE_STATUS.json"),
                                          str(directory / "REFERENCE_QUEUE_V3_STATUS.json")],
          "snapshot_note": "Follow authoritative_status for immediate job transitions; this compact snapshot is refreshed by the supervising task."}
if state.get("active"):
    spec = json.loads(Path(state["active"]).read_text())
    result["active_job_id"] = spec["job_id"]
    progress = Path(spec["output_root"]) / "progress.json"
    result["active_guard_progress"] = str(progress)
    if progress.exists():
        result["resources"] = json.loads(progress.read_text())
atomic_json(directory / "ACTIVE_REFERENCE_STATUS.json", result)
print(json.dumps({key: result[key] for key in ("status", "completed_jobs", "total_jobs", "active_job")}))

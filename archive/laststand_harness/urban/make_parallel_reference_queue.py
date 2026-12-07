"""Preserve the first reference queue; issue stricter guarded continuation jobs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban.laststand_data import write_once

directory = Path(__file__).resolve().parent
old = json.loads((directory / "reference_queue_v3.json").read_text())
state = json.loads(Path(old["status"]).read_text())
if state["status"] != "yielded":
    raise ValueError("The original queue must have yielded before parallel continuation.")
jobs = []
for source in state["remaining"]:
    source = Path(source)
    spec = json.loads(source.read_text())
    spec["job_id"] += "-parallel"
    spec["output_root"] += "_parallel"
    spec["limits"]["startup_available_gib"] = 32
    spec["limits"]["min_available_gib"] = 12
    destination = source.with_name(source.stem + "_parallel.json")
    write_once(destination, spec)
    jobs.append(str(destination))
queue = {**old, "jobs": jobs,
         "status": str(directory / "REFERENCE_QUEUE_V3_PARALLEL_STATUS.json")}
write_once(directory / "reference_queue_v3_parallel.json", queue)
write_once(directory / "REFERENCE_PARALLEL_AMENDMENT.json", {
    "reason": "Parent-approved measured-headroom release: one candidate-statistics worker, one reference worker, one peer worker maximum.",
    "parent_queue": str(directory / "reference_queue_v3.json"),
    "previously_completed_jobs": len(state["completed"]),
    "continuation_jobs": len(jobs),
    "scientific_plan_unchanged": True,
    "startup_available_gib": 32, "min_available_gib": 12,
    "max_worker_rss_gib": 28, "global_max_cpu_heavy_workers": 3,
    "own_max_cpu_heavy_workers": 2,
    "old_jobs_and_outputs_preserved": True})
print(json.dumps({"continuation_jobs": len(jobs), "queue": str(directory / "reference_queue_v3_parallel.json")}))

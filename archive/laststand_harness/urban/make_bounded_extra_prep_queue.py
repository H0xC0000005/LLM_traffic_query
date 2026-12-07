"""Issue the fourth, feature-only resource lane authorized by the parent."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

import psutil

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import resources

directory = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--key", required=True)
parser.add_argument("--selection")
args = parser.parse_args()
key = args.key
old_path = directory / (key + "_formed_prep_queue.json")
old = json.loads(old_path.read_text())
live = []
for path in (ROOT / "launch_runs").rglob("guard.json"):
    try:
        guard = json.loads(path.read_text())
        if guard["status"] == "running" and psutil.pid_exists(guard["pid"]):
            live.append({"guard": str(path), "pid": guard["pid"], "job_id": guard["spec"]["job_id"]})
    except (OSError, KeyError, json.JSONDecodeError):
        continue
initial = resources()
if any(row["job_id"].endswith("-bounded-extra") for row in live):
    raise RuntimeError("Only one bounded additional feature worker may be live.")
if initial["available_gib"] < 34:
    raise RuntimeError("Additional feature lane requires at least 34 GiB available before release.")
jobs = []
for source in old["jobs"]:
    source = Path(source)
    spec = json.loads(source.read_text())
    if "reference_window.py" not in spec["argv"][1] or "--role" not in spec["argv"]:
        raise ValueError("The fourth lane is exclusively fixed observation feature preparation.")
    spec["job_id"] += "-bounded-extra"
    spec["output_root"] += "_bounded_extra"
    spec["limits"].update(startup_available_gib=34, max_tree_rss_gib=4, min_available_gib=16)
    destination = source.with_name(source.stem + "_bounded_extra.json")
    write_once(destination, spec)
    jobs.append(str(destination))
queue = {**old, "jobs": jobs,
         "status": str(directory / (key + "_BOUNDED_EXTRA_PREP_STATUS.json")),
         "yield_file": str(directory.parent / "EXTRA_FEATURE_YIELD_REQUESTED")}
path = directory / (key + "_bounded_extra_prep_queue.json")
write_once(path, queue)
write_once(directory / (key + "_BOUNDED_EXTRA_PREP_AMENDMENT.json"), {
    "observed_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "Parent-approved resource-only amendment: at most one fourth worker, feature preparation only; no RF or API.",
    "initial_resources": initial, "live_launch_guards_before_start": live,
    "live_launch_guard_count": len(live), "peer_worker_reserved_slots": 1,
    "general_worker_cap": 3, "additional_feature_worker_cap": 1,
    "startup_available_gib": 34, "max_tree_rss_gib": 4, "min_available_gib": 16,
    "scientific_plan_unchanged": True,
    "selection": args.selection or "Outcome-cases draw01 is qualified and has the lowest remaining measured validation-feature cost (94.2s). Ordinary draw01 training pages are already complete.",
    "parent_queue_preserved": str(old_path), "queue": str(path)})
print(json.dumps({"queue": str(path), "windows": len(jobs), "initial_resources": initial,
                  "live_launch_guards_before_start": live}))

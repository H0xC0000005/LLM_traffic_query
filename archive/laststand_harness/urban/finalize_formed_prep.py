"""Pin coverage and actual costs of completed target-free formed training pages."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once

directory = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--key", required=True)
parser.add_argument("--queue", type=Path)
args = parser.parse_args()
key = args.key
policy = json.loads((directory / (key + "_FORMED_PREP_POLICY.json")).read_text())
plan = evaluate.load_plan(evaluate.checked(policy["formed_plan"]))
queue = json.loads((args.queue or directory / (key + "_formed_prep_queue.json")).read_text())
state = json.loads(Path(queue["status"]).read_text())
if state["status"] != "completed" or state["remaining"]:
    raise ValueError("All frozen training windows must have completed.")
receipts, scenes = [], []
guard_seconds = 0.0
for path in queue["jobs"]:
    spec = json.loads(Path(path).read_text())
    guard_path = Path(spec["output_root"]) / "guard.json"
    guard = json.loads(guard_path.read_text())
    if guard["status"] != "completed" or guard.get("breach"):
        raise ValueError("Incomplete or breached target-free preparation window.")
    window_path = Path(spec["argv"][spec["argv"].index("--receipt") + 1])
    window = json.loads(window_path.read_text())
    if window["plan_id"] != plan["plan_id"] or window["role"] != "fit":
        raise ValueError("Preparation window belongs to another frozen query set.")
    receipts.append({"window": evaluate.pin(window_path), "guard": evaluate.pin(guard_path)})
    scenes.extend(window["scenes"])
    guard_seconds += guard["elapsed_seconds"]
manifest = json.loads(evaluate.checked(plan["manifest"]).read_text())
if [(row["scene_id"], row["points"]) for row in scenes] != [(row["scene_id"], len(row["point_indices"])) for row in manifest["fit"]]:
    raise ValueError("Window coverage/order does not match the full frozen training manifest.")
result = {"status": "completed", "formed_plan": policy["formed_plan"],
          "source": policy["source"], "mapping": policy["mapping"],
          "training_scenes": len(scenes), "training_queries": sum(row["points"] for row in scenes),
          "elapsed_guard_seconds": guard_seconds,
          "feature_materialization_seconds": sum(row["features"]["seconds"] for row in scenes),
          "feature_cache_hits": sum(row["features"]["hit"] for row in scenes),
          "labels_opened": False, "learner_fits": 0, "utility_obtained": False,
          "reuse_policy": "Retain all costs. Corrected programs may reuse only matching exact source/feature/input identities, with an explicit proof.",
          "windows": receipts}
output = directory / (key + "_formed_prep_receipt.json")
write_once(output, result)
print(json.dumps({"receipt": str(output), **{name: result[name] for name in
                 ("training_scenes", "training_queries", "elapsed_guard_seconds", "feature_materialization_seconds")}}))

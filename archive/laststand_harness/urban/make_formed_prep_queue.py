"""Plan pre-feedback formed-feature pages for an otherwise idle statistics slot."""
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
args = parser.parse_args()
key = args.key
receipt = json.loads((directory / (key + "_statistics_receipt.json")).read_text())
plan = evaluate.load_plan(evaluate.checked(receipt["formed_plan"]))
arm = plan["arms"][0]
if receipt["learner_fits"] or receipt["utility_obtained"]:
    raise ValueError("This is a target-free preparation scheduling path.")
manifest = json.loads(evaluate.checked(plan["manifest"]).read_text())
template = json.loads((directory / "jobs/ordinary_draw01_formed_stats_v3.json").read_text())
jobs = []
for start in range(0, len(manifest["fit"]), 5):
    stop = min(start + 5, len(manifest["fit"]))
    label = f"{key}_formed_fit_window{start:03d}_{stop:03d}_v3"
    spec = {**template, "job_id": "urban-" + label.replace("_", "-"),
            "output_root": str(ROOT / "launch_runs/laststand_urban/guards" / label),
            "argv": [sys.executable, str(directory / "reference_window.py"),
                     "--plan", receipt["formed_plan"]["path"], "--arm", arm["id"],
                     "--role", "fit", "--start", str(start), "--stop", str(stop),
                     "--receipt", str(directory / "windows" / (label + ".json"))]}
    path = directory / "jobs" / (label + ".json")
    write_once(path, spec)
    jobs.append(str(path))
queue = {"jobs": jobs, "status": str(directory / (key + "_FORMED_PREP_STATUS.json")),
         "stop_file": plan["stop_file"],
         "yield_file": str(directory.parent / "FORMED_PREP_YIELD_REQUESTED")}
path = directory / (key + "_formed_prep_queue.json")
write_once(path, queue)
write_once(directory / (key + "_FORMED_PREP_POLICY.json"), {
    "formed_plan": receipt["formed_plan"], "arm": arm["id"],
    "role": "training observation features only", "queries": plan["fit_points"],
    "no_labels": True, "learner_fits": 0, "utility_obtained": False,
    "scheduling": "Uses only an idle candidate-statistics slot. New formed-program statistics have priority at the next five-scene boundary.",
    "cost_attribution": "Each window is charged even if a later correction changes code. Reuse requires matching exact feature/input identity; changed source automatically has a different cache identity.",
    "source": arm["source_record"], "mapping": arm["mapping_record"]})
print(json.dumps({"queue": str(path), "windows": len(jobs), "points": plan["fit_points"]}))

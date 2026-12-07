"""Create pinned target-free formed-program jobs; never fit a learner or call an API."""
from pathlib import Path
import argparse
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once

STUDY = Path(__file__).resolve().parent.parent
URBAN = STUDY / "urban"


def prepare(key, formation, source_sha256, mapping_sha256, *, role="formed",
            source_path=None, mapping_path=None, qualification_argv=None):
    if not key or not key.replace("_", "").isalnum():
        raise ValueError("Use an unambiguous alphanumeric/underscore candidate key.")
    formation = Path(formation).resolve(strict=True)
    if role not in {"formed", "corrected"}:
        raise ValueError("Artifact role must be formed or corrected.")
    source = Path(source_path) if source_path else formation / "assembled_feature_function.py"
    mapping = Path(mapping_path) if mapping_path else formation / "expert_feature_mapping.yaml"
    for path, expected in ((source, source_sha256), (mapping, mapping_sha256)):
        if len(expected) != 64 or evaluate.file_sha256(path) != expected:
            raise ValueError(f"Announced artifact hash does not match: {path}")
    reference = evaluate.load_plan(ROOT / "launch_runs/laststand_urban/references_v3/plan.json")
    arm_id = key + "_" + role
    output = ROOT / "launch_runs/laststand_urban" / role / key
    arm = {"id": arm_id, "kind": "generated", "source": str(source),
           "source_sha256": source_sha256, "mapping": str(mapping),
           "mapping_sha256": mapping_sha256}
    plan = evaluate.freeze_plan(reference["dataset_root"], reference["manifest"]["path"],
                                [arm], output, reference["cache_root"],
                                seeds=reference["seeds"], stop_file=reference["stop_file"])
    plan_path = output / "plan.json"
    receipt = URBAN / (key + "_" + role + "_qualification.json")
    specs = {}
    for stage in ("qualify", "stats"):
        template = json.loads((URBAN / "jobs" / ("ordinary_draw01_formed_" + stage + "_v3.json")).read_text())
        template["job_id"] = "urban-" + key.replace("_", "-") + "-" + role + "-" + stage + "-v3"
        template["output_root"] = str(ROOT / "launch_runs/laststand_urban/guards" / (key + "_" + role + "_" + stage + "_v3"))
        if role == "corrected":
            # Parent-approved fourth lane: target-free qualification/statistics only.
            template["limits"].update(startup_available_gib=34, max_tree_rss_gib=4, min_available_gib=16)
        if stage == "qualify":
            template["argv"] = [sys.executable, str(URBAN / "qualify_generated.py"),
                                "--plan", str(plan_path), "--arm", arm_id, "--receipt", str(receipt)]
            if qualification_argv is not None:
                template["argv"] = list(qualification_argv)
        else:
            template["argv"] = [sys.executable, "-m", "experiments.semanticurban.laststand_eval",
                                "--stage", "stats", "--plan", str(plan_path), "--arm", arm_id]
        spec_path = URBAN / "jobs" / (key + "_" + role + "_" + stage + "_v3.json")
        write_once(spec_path, template)
        specs[stage] = str(spec_path)
    result = {"key": key, "plan": evaluate.pin(plan_path), "arm": arm_id,
              "supplementary_dimensions": len(plan["arms"][0]["addition_columns"]),
              "source": evaluate.pin(source), "mapping": evaluate.pin(mapping),
              "jobs": specs, "utility_obtained": False}
    write_once(URBAN / (key + "_" + role + "_jobs.json"), result)
    return result


def finalize(key, *, role="formed"):
    jobs = json.loads((URBAN / (key + "_" + role + "_jobs.json")).read_text())
    plan = evaluate.load_plan(evaluate.checked(jobs["plan"]))
    arm = evaluate.arm_named(plan, jobs["arm"])
    guards = {}
    for stage, path in jobs["jobs"].items():
        spec = json.loads(Path(path).read_text())
        receipt = Path(spec["output_root"]) / "guard.json"
        record = json.loads(receipt.read_text())
        if (record["status"] != "completed" or record.get("breach")
                or any(record["spec"][field] != spec[field] for field in ("job_id", "argv", "output_root", "cwd"))):
            raise ValueError(f"Incomplete guarded {stage}: {receipt}")
        guards[stage] = evaluate.pin(receipt)
    directory = Path(plan["output_root"]) / "statistics" / arm["id"]
    statistics = json.loads(directory.with_suffix(".json").read_text())
    if (statistics["rows"] != plan["score_points"] or statistics["base_columns"] != 11
            or statistics["generated_columns"] != len(arm["addition_columns"])):
        raise ValueError("Statistics do not cover the complete frozen validation query set.")
    for name, width in (("baseline", 11), ("expert", len(arm["addition_columns"]))):
        with (directory / (name + "_stats.csv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != width or [int(row["idx"]) for row in rows] != list(range(width)):
            raise ValueError("Phase-3 statistics dimensions or indices differ from the frozen mapping.")
        if any(not math.isfinite(float(value)) for row in rows for value in row.values()):
            raise ValueError("Phase-3 statistics must contain only finite numeric fields.")
    result = {"status": "completed", "formed_plan": evaluate.pin(Path(plan["output_root"]) / "plan.json"),
              "statistics": evaluate.pin(directory.with_suffix(".json")),
              "phase3_inputs": {name: evaluate.pin(directory / name) for name in
                                ("baseline_stats.csv", "expert_stats.csv", "baseline_feature_description.yaml", "expert_feature_names.yaml")},
              "rows": plan["score_points"], "base_dimensions": 11,
              "supplementary_dimensions": len(arm["addition_columns"]),
              "labels_opened": False, "learner_fits": 0, "utility_obtained": False,
              "qualification": evaluate.pin(URBAN / (key + "_" + role + "_qualification.json")),
              "guards": guards}
    path = URBAN / (key + ("_corrected" if role == "corrected" else "") + "_statistics_receipt.json")
    write_once(path, result)
    return {"receipt": str(path), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "finalize"))
    parser.add_argument("--key", required=True)
    parser.add_argument("--formation", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--mapping-sha256")
    args = parser.parse_args()
    if args.stage == "prepare":
        if not all((args.formation, args.source_sha256, args.mapping_sha256)):
            parser.error("prepare requires formation and announced source/mapping hashes")
        result = prepare(args.key, args.formation, args.source_sha256, args.mapping_sha256)
    else:
        result = finalize(args.key)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

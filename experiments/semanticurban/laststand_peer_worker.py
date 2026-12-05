"""Isolated candidate qualification and the common full-cohort RF32 evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from experiments.semanticurban import laststand_eval as common
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.laststand_peer import atomic_json, reuse_common_base


def evaluate(request):
    started = perf_counter()
    if file_sha256(request["common_plan"]) != request["common_plan_sha256"]:
        raise ValueError("Common peer evaluation plan changed.")
    parent = common.load_plan(request["common_plan"])
    common.check_stop(parent)
    if file_sha256(request["source"]) != request["source_sha256"]:
        raise ValueError("Frozen peer source changed.")
    root = Path(request["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    candidate = {"id": "peer", "kind": "peer", "source": request["source"],
                 "source_sha256": request["source_sha256"],
                 "function_name": request.get("function_name", "modify_features")}
    qualification_path = root / "qualification.json"
    arm_path = root / "qualified_arm.json"
    if qualification_path.exists() and arm_path.exists():
        qualification = json.loads(qualification_path.read_text())
        candidate = json.loads(arm_path.read_text())
        if qualification["source"]["sha256"] != request["source_sha256"]:
            raise ValueError("Previously qualified peer source changed.")
    else:
        candidate, qualification = common.qualify_peer(parent["dataset_root"], parent["manifest"]["path"], candidate,
                                                      max_new_columns=int(request["max_new_columns"]))
        atomic_json(qualification_path, qualification)
        atomic_json(arm_path, candidate)
    seed = int(request["learner_seed"])
    plan = common.freeze_plan(parent["dataset_root"], parent["manifest"]["path"], [candidate],
                              root, parent["cache_root"], legacy_plan=parent["legacy_plan"]["path"] if parent.get("legacy_plan") else None,
                              seeds=(seed,), stop_file=parent.get("stop_file"))
    arm = plan["arms"][0]
    materialize_started = perf_counter()
    fit_pages = common.prepare_arm(plan, arm, "fit")
    score_pages = common.prepare_arm(plan, arm, "score")
    materialize_seconds = perf_counter() - materialize_started
    if not arm["addition_columns"]:
        # Qualification plus all-scene replay establishes exact base+zero view.
        reused = reuse_common_base(parent, seed)
        return {**reused, "qualified_arm": candidate, "candidate_plan": common.pin(root / "plan.json"),
                "qualification": qualification, "source_sha256": request["source_sha256"],
                "materialize_seconds": materialize_seconds, "new_columns": 0,
                "fit_points": parent["fit_points"], "score_points": parent["score_points"],
                "elapsed_seconds": perf_counter() - started}
    fit_path = root / "learner" / arm["id"] / f"seed-{seed}" / "fit.json"
    existed = fit_path.exists()
    fit = common.fit_arm(plan, arm, seed)
    scored = common.score_arm(plan, arm, seed)
    score_path = root / "learner" / arm["id"] / f"seed-{seed}" / "score.json"
    return {"status": "passed", "score": float(scored["pooled"]["miou23"]),
            "completed_new_fits": 1, "new_fits_this_execution": 0 if existed else 1,
            "reused_fit_count_this_execution": 1 if existed else 0,
            "qualified_arm": candidate, "candidate_plan": common.pin(root / "plan.json"),
            "fit": common.pin(fit_path), "score_receipt": common.pin(score_path),
            "fit_points": plan["fit_points"], "score_points": plan["score_points"],
            "learner_settings": fit["settings"], "new_columns": len(arm["addition_columns"]),
            "qualification": qualification, "materialize_seconds": materialize_seconds,
            "fit_seconds": fit["fit_seconds"], "fit_seconds_this_execution": 0.0 if existed else fit["fit_seconds"],
            "fit_pages": len(fit_pages), "score_pages": len(score_pages),
            "elapsed_seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    try:
        result = evaluate(request)
    except common.GracefulStop:
        result = {"status": "gracefully_paused", "source_sha256": request["source_sha256"]}
    except Exception as error:
        result = {"status": "rejected", "source_sha256": request["source_sha256"],
                  "error_type": type(error).__name__, "error": str(error)}
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()

"""Isolated candidate qualification and the common full-cohort RF32 evaluation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

from experiments.semanticurban import laststand_eval as common
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.laststand_peer import atomic_json, reuse_common_base
from experiments.semanticurban.laststand_peer_lock import feature_preparation_lock, PreparationLockStopped


def definition(request):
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
    return parent, plan, arm, candidate, qualification


def stage(request, name):
    started = perf_counter()
    parent, plan, arm, candidate, qualification = definition(request)
    root, seed = Path(plan["output_root"]), int(request["learner_seed"])
    stage_root = root / "stages"
    stage_root.mkdir(exist_ok=True)
    receipt = stage_root / (name + ".json")
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["plan_id"] != plan["plan_id"]:
            raise ValueError("Saved peer stage belongs to a different plan.")
        return {**saved, "stage_reused_this_execution": True}
    details = {}
    if name == "prepare":
        manager = (feature_preparation_lock(plan["cache_root"], arm["feature_id"],
                                           stop_file=plan.get("stop_file"),
                                           timeout_seconds=float(request.get("preparation_lock_timeout_seconds", 18 * 3600)))
                   if request.get("preparation_writer_lock") else nullcontext(None))
        try:
            with manager as lock_receipt:
                fit_pages = common.prepare_arm(plan, arm, "fit")
                score_pages = common.prepare_arm(plan, arm, "score")
        except PreparationLockStopped as error:
            raise common.GracefulStop(str(error)) from error
        details = {"fit_pages": len(fit_pages), "score_pages": len(score_pages),
                   "qualification": qualification, "preparation_lock": lock_receipt}
    elif name == "fit":
        if not (stage_root / "prepare.json").exists():
            raise ValueError("Complete candidate materialization before fitting.")
        if arm["addition_columns"]:
            fit_path = root / "learner" / arm["id"] / f"seed-{seed}" / "fit.json"
            existed = fit_path.exists()
            fitted = common.fit_arm(plan, arm, seed)
            details = {"fit": common.pin(fit_path), "fit_seconds": fitted["fit_seconds"],
                       "completed_new_fits": 1, "new_fits_this_execution": 0 if existed else 1}
        else:
            details = {"completed_new_fits": 0, "new_fits_this_execution": 0,
                       "base_reuse": reuse_common_base(parent, seed)}
    elif name == "score":
        if not (stage_root / "fit.json").exists():
            raise ValueError("Complete candidate fitting before scoring.")
        if arm["addition_columns"]:
            common.score_arm(plan, arm, seed)
            score_path = root / "learner" / arm["id"] / f"seed-{seed}" / "score.json"
            details = {"score_receipt": common.pin(score_path)}
        else:
            details = {"base_reuse": reuse_common_base(parent, seed)}
    else:
        raise ValueError("Use prepare, fit or score as a guarded stage.")
    result = {"status": "passed", "stage": name, "plan_id": plan["plan_id"],
              "seconds": perf_counter() - started, "source_sha256": request["source_sha256"], **details}
    atomic_json(receipt, result)
    return result


def collect(request):
    parent, plan, arm, candidate, qualification = definition(request)
    root, seed = Path(plan["output_root"]), int(request["learner_seed"])
    records = {name: json.loads((root / "stages" / (name + ".json")).read_text())
               for name in ("prepare", "fit", "score")}
    if any(r["plan_id"] != plan["plan_id"] for r in records.values()):
        raise ValueError("Completed peer stages differ in their frozen plan.")
    common_fields = {"qualified_arm": candidate, "candidate_plan": common.pin(root / "plan.json"),
                     "qualification": qualification, "source_sha256": request["source_sha256"],
                     "materialize_seconds": records["prepare"]["seconds"],
                     "new_columns": len(arm["addition_columns"]),
                     "fit_points": parent["fit_points"], "score_points": parent["score_points"],
                     "stage_receipts": {n: common.pin(root / "stages" / (n + ".json")) for n in records}}
    if not arm["addition_columns"]:
        return {**reuse_common_base(parent, seed), **common_fields}
    fit_path = root / "learner" / arm["id"] / f"seed-{seed}" / "fit.json"
    score_path = root / "learner" / arm["id"] / f"seed-{seed}" / "score.json"
    fit, scored = json.loads(fit_path.read_text()), json.loads(score_path.read_text())
    return {"status": "passed", "score": float(scored["pooled"]["miou23"]),
            "completed_new_fits": 1, "fit_seconds": fit["fit_seconds"],
            "fit": common.pin(fit_path), "score_receipt": common.pin(score_path),
            "learner_settings": fit["settings"], **common_fields}


def evaluate(request):
    """Fixture/direct complete execution; production guards each stage separately."""
    results = {name: stage(request, name) for name in ("prepare", "fit", "score")}
    result = collect(request)
    result["new_fits_this_execution"] = (0 if results["fit"].get("stage_reused_this_execution")
                                         else results["fit"].get("new_fits_this_execution", 0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "fit", "score", "collect", "all"), default="all")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    try:
        result = evaluate(request) if args.stage == "all" else collect(request) if args.stage == "collect" else stage(request, args.stage)
    except common.GracefulStop:
        result = {"status": "gracefully_paused", "source_sha256": request["source_sha256"]}
    except Exception as error:
        result = {"status": "rejected", "source_sha256": request["source_sha256"],
                  "error_type": type(error).__name__, "error": str(error)}
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()

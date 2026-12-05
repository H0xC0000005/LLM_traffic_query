"""Confirm frozen native-search endpoints; never generate or select new features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from experiments.semanticurban.laststand_peer import atomic_json
from experiments.semanticurban.laststand_peer_aggregate import checked, digest, pin, read, _selection


def freeze_endpoints(contract_path):
    from experiments.semanticurban import laststand_eval as common
    contract_path = Path(contract_path).resolve(strict=True)
    contract = read(contract_path)
    output = Path(contract["output_root"])
    search_path = output / "search/search.json"
    saved = read(search_path)
    if saved["status"] != "completed" or saved["attempts_consumed"] != contract["max_generated_attempts"]:
        raise ValueError("Freeze all native search attempts before endpoint confirmation.")
    parent = common.load_plan(checked({"path": contract["common_plan"], "sha256": contract["common_plan_sha256"]}))
    endpoint_root = output / "endpoints"
    endpoint_root.mkdir(exist_ok=True)
    index_path = endpoint_root / "index.json"
    if index_path.exists():
        index = read(index_path)
        checked(index["search_summary"])
        checked(index["contract"])
        for record in index["representations"].values():
            checked(record["plan"])
        return index
    representations, budgets = {}, {}
    for budget in contract["report_budgets"]:
        retained = saved["budget_curves"][str(budget)]["retained"]
        selected = _selection(retained)
        key = selected["source"]["sha256"]
        budgets[str(budget)] = key
        if key in representations:
            representations[key]["budgets"].append(budget)
            continue
        if selected["baseline"]:
            plan_path = Path(contract["common_plan"])
            arm_id = next(a["id"] for a in parent["arms"] if a["kind"] == "base")
        else:
            evaluation = retained["evaluation"]
            candidate = dict(evaluation["qualified_arm"])
            if candidate["source_sha256"] != key:
                raise ValueError("Selected qualified program and source disagree.")
            target = endpoint_root / key[:20]
            plan = common.freeze_plan(parent["dataset_root"], parent["manifest"]["path"], [candidate],
                                      target, parent["cache_root"],
                                      legacy_plan=parent["legacy_plan"]["path"] if parent.get("legacy_plan") else None,
                                      seeds=(156, 157, 158), stop_file=parent.get("stop_file"))
            if plan["settings"] != parent["settings"] or plan["manifest"] != parent["manifest"]:
                raise ValueError("Endpoint confirmation must keep cohort and learner fixed.")
            plan_path, arm_id = target / "plan.json", candidate["id"]
        representations[key] = {"selected": selected, "plan": pin(plan_path), "arm": arm_id,
                                "baseline": selected["baseline"], "budgets": [budget],
                                "primary_seed_reused": 155, "new_confirmation_seeds": [156, 157, 158]}
    index = {"schema": "semanticurban.laststand.peer-endpoints.v1",
             "contract": pin(contract_path), "search_summary": pin(search_path),
             "common_plan": pin(contract["common_plan"]), "manifest": parent["manifest"],
             "settings": parent["settings"], "budgets": budgets, "representations": representations,
             "runner_sha256": digest(__file__),
             "policy": "No reselection by confirmation seeds. Reuse primary155. Deduplicate identical prefix winners; common baseline fits belong to the reference line."}
    atomic_json(index_path, index)
    return index


def worker(request):
    from experiments.semanticurban import laststand_eval as common
    plan = common.load_plan(checked(request["plan"]))
    common.check_stop(plan)
    arm = common.arm_named(plan, request["arm"])
    seed = int(request["seed"])
    if seed not in (156, 157, 158):
        raise ValueError("Primary155 must be reused, not refitted for confirmation.")
    folder = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}"
    if request["stage"] == "fit":
        path = folder / "fit.json"
        existed = path.exists()
        common.fit_arm(plan, arm, seed)
        return {"status": "passed", "stage": "fit", "fit": pin(path),
                "completed_new_fits": 0 if existed else 1}
    if request["stage"] == "score":
        common.score_arm(plan, arm, seed)
        return {"status": "passed", "stage": "score", "score": pin(folder / "score.json")}
    raise ValueError("Endpoint workers only fit or score frozen programs.")


def run_endpoints(contract_path):
    from experiments.semanticurban import laststand_eval as common
    from experiments.semanticurban.llmfe_adapter import execute_worker
    contract = read(contract_path)
    if not contract.get("released"):
        raise ValueError("Endpoint work requires the released parent search contract.")
    index = freeze_endpoints(contract_path)
    root = Path(contract["output_root"]) / "endpoints"
    status_path = root / "status.json"
    def save(status, **details):
        value = {"status": status, "index": pin(root / "index.json"), **details}
        atomic_json(status_path, value)
        return value
    missing_base, done = [], []
    for key, record in index["representations"].items():
        plan = common.load_plan(checked(record["plan"]))
        for seed in record["new_confirmation_seeds"]:
            common.check_stop(plan)
            folder = Path(plan["output_root"]) / "learner" / record["arm"] / f"seed-{seed}"
            if record["baseline"]:
                if not (folder / "fit.json").exists() or not (folder / "score.json").exists():
                    missing_base.append(seed)
                else:
                    done.append({"representation": key, "seed": seed, "common_base_reused": True})
                continue
            for stage in ("fit", "score"):
                common.check_stop(plan)
                if (folder / (stage + ".json")).exists():
                    continue
                stage_root = root / "guards" / key[:20] / f"seed-{seed}" / stage
                count = len(list(stage_root.glob("execution-*"))) + 1
                execution_dir = stage_root / f"execution-{count:03d}"
                request = {"plan": record["plan"], "arm": record["arm"], "seed": seed, "stage": stage}
                command = [sys.executable, "-m", "experiments.semanticurban.laststand_peer_endpoints", "--worker",
                           "--request", str(execution_dir / "request.json"),
                           "--output", str(execution_dir / "response.json")]
                save("running", representation=key, seed=seed, stage=stage, completed=done)
                result = execute_worker(request, execution_dir, worker_command=command,
                                        timeout_seconds=float(contract.get(stage + "_wall_seconds", 4 * 3600)),
                                        memory_limit_bytes=int(float(contract.get("worker_memory_gib", 28)) * 2**30),
                                        startup_available_bytes=(int(float(contract["worker_startup_available_gib"]) * 2**30)
                                                                 if contract.get("worker_startup_available_gib") is not None else None))
                if result["status"] != "passed":
                    return save(result["status"], execution=result, completed=done,
                                missing_common_base_seeds=sorted(set(missing_base)))
            done.append({"representation": key, "seed": seed, "common_base_reused": False})
    return save("waiting_common_base" if missing_base else "completed", completed=done,
                missing_common_base_seeds=sorted(set(missing_base)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        try:
            value = worker(read(args.request))
        except Exception as error:
            from experiments.semanticurban import laststand_eval as common
            value = {"status": "gracefully_paused" if isinstance(error, common.GracefulStop) else "failed",
                     "error_type": type(error).__name__, "error": str(error)}
        atomic_json(args.output, value)
    elif args.run:
        from experiments.semanticurban import laststand_eval as common
        try:
            value = run_endpoints(args.contract)
        except common.GracefulStop:
            value = {"status": "gracefully_paused"}
        print(json.dumps({"status": value["status"], "utility_printed": False}))
    else:
        index = freeze_endpoints(args.contract)
        print(json.dumps({"status": "planned", "representations": len(index["representations"]),
                          "budgets": sorted(index["budgets"]), "utility_printed": False}))


if __name__ == "__main__":
    main()

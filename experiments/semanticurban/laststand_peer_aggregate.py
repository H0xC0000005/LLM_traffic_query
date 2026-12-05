"""Read saved peer evidence without rerunning generation, features or learners.

The output contains private utility. Stdout deliberately reports completion and
cost only; publication waits for the root study's explicit UTILITY_RELEASE.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import pickle
import statistics


SCHEMA = "semanticurban.laststand.peer-collection.v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def checked(pin):
    path = Path(pin["path"]).resolve(strict=True)
    if digest(path) != pin["sha256"]:
        raise ValueError("Saved peer evidence changed: " + str(path))
    return path


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def _selection(retained):
    source = checked({"path": retained["source"], "sha256": retained["source_sha256"]})
    evaluation = retained["evaluation"]
    width = evaluation.get("new_columns", 0 if evaluation.get("base_only") else None)
    if width is None:
        qualified = evaluation.get("qualified_arm", {})
        width = len(qualified["columns"]) if "columns" in qualified else None
    if width is None:
        raise ValueError("A selected peer representation must have a saved qualified width.")
    for key in ("fit", "score_receipt", "candidate_plan"):
        if key in evaluation:
            checked(evaluation[key])
    return {"source": pin(source), "function_sha256": retained["function_sha256"],
            "addition_columns": int(width), "total_columns": 11 + int(width),
            "baseline": bool(evaluation.get("base_only")),
            "primary_seed": 155, "primary_miou23": float(retained["score"]),
            "primary_fit": evaluation.get("fit"),
            "primary_score": evaluation.get("score_receipt"),
            "candidate_plan": evaluation.get("candidate_plan")}


def _work(output, maximum_attempt=None):
    """Count durable work once, including partial attempts and failed guards."""
    stage_seconds = Counter()
    stage_executions = Counter()
    fits = {}
    provider = []
    for folder in sorted((output / "provider").glob("attempt-*")):
        attempt = int(folder.name.split("-")[-1])
        if maximum_attempt is not None and attempt > maximum_attempt:
            continue
        request = folder / "request.json"
        receipt = folder / "receipt.json"
        item = {"attempt": attempt, "request_saved": request.exists(),
                "response_saved": (folder / "response.json").exists(),
                "receipt": pin(receipt) if receipt.exists() else None}
        response_path = folder / "response.json"
        if response_path.exists():
            response = read(response_path)
            nodes = response.get("output", [])
            call_types = Counter(n.get("type") for n in nodes if isinstance(n, dict)
                                 and str(n.get("type", "")).endswith("_call")) if isinstance(nodes, list) else Counter()
            item.update(response_usage=response.get("usage", {}), tool_calls_by_type=dict(call_types),
                        response_sha256=digest(response_path))
        if receipt.exists():
            value = read(receipt)
            item.update(accounted_usd=value.get("accounted_usd"),
                        seconds=value.get("seconds"),
                        budget_request_id=value.get("global_budget_request_id"))
        provider.append(item)
    for folder in sorted((output / "search").glob("attempt-*")):
        attempt = int(folder.name.split("-")[-1])
        if maximum_attempt is not None and attempt > maximum_attempt:
            continue
        evaluation = folder / "evaluation"
        for path in sorted(evaluation.glob("guarded-*/execution-*/execution.json")):
            phase = path.parents[1].name.removeprefix("guarded-")
            value = read(path)
            stage_seconds[phase] += float(value.get("elapsed_seconds", 0))
            stage_executions[phase] += 1
        for path in sorted((evaluation / "common" / "learner").glob("*/seed-*/fit.json")):
            fit = read(path)
            fits[str(path.resolve())] = {"receipt": pin(path), "seed": fit["seed"],
                                        "seconds": float(fit["fit_seconds"]),
                                        "columns": len(fit["columns"])}
    return {"completed_actual_rf_fits": len(fits), "fit_core_seconds": sum(f["seconds"] for f in fits.values()),
            "actual_fit_receipts": list(fits.values()),
            "guard_seconds_by_phase": dict(stage_seconds),
            "guard_executions_by_phase": dict(stage_executions),
            "api_requests_saved": sum(p["request_saved"] for p in provider),
            "api_responses_saved": sum(p["response_saved"] for p in provider),
            "api_accounted_usd": sum(p.get("accounted_usd") or 0 for p in provider),
            "api_seconds": sum(p.get("seconds") or 0 for p in provider),
            "api_tool_calls_by_type": dict(sum((Counter(p.get("tool_calls_by_type", {})) for p in provider), Counter())),
            "direct_peer_api_tool_cost_usd": (0.0 if not any(p.get("tool_calls_by_type") for p in provider) else None),
            "api_receipts": provider,
            "cost_scope": "Saved successful/rejected responses and durable completed fits. Unsettled requests and incomplete work remain explicit; infrastructure predecessor is separate."}


def _confirmations(selection, endpoint_index):
    rows = []
    records = endpoint_index.get("representations", {})
    record = records.get(selection["source"]["sha256"])
    for seed in (155, 156, 157, 158):
        fit_pin = score_pin = None
        if seed == 155:
            fit_pin, score_pin = selection.get("primary_fit"), selection.get("primary_score")
        elif record:
            plan = read(checked(record["plan"]))
            if ("manifest" in endpoint_index and
                    (plan["manifest"] != endpoint_index["manifest"] or plan["settings"] != endpoint_index["settings"])):
                raise ValueError("Endpoint cohort or learner differs from the frozen index.")
            if "arms" in plan:
                arm = next(a for a in plan["arms"] if a["id"] == record["arm"])
                if not selection["baseline"] and arm["source_sha256"] != selection["source"]["sha256"]:
                    raise ValueError("Endpoint plan uses a different selected program.")
            folder = Path(plan["output_root"]) / "learner" / record["arm"] / f"seed-{seed}"
            fit, score = folder / "fit.json", folder / "score.json"
            if fit.exists() and score.exists():
                fit_pin, score_pin = pin(fit), pin(score)
        if not fit_pin or not score_pin:
            rows.append({"seed": seed, "status": "pending"})
            continue
        fitted, scored = read(checked(fit_pin)), read(checked(score_pin))
        if fitted["seed"] != seed or scored["seed"] != seed or fitted["plan_id"] != scored["plan_id"]:
            raise ValueError("Endpoint fit and score provenance disagree.")
        if len(scored["columns"]) != selection["total_columns"]:
            raise ValueError("Endpoint confirmation used different feature dimensions.")
        if seed == 155 and float(scored["pooled"]["miou23"]) != selection["primary_miou23"]:
            raise ValueError("Retained native score differs from its primary score receipt.")
        rows.append({"seed": seed, "status": "completed", "miou23": float(scored["pooled"]["miou23"]),
                     "fit": fit_pin, "score": score_pin, "primary_reused": seed == 155})
    values = [r["miou23"] for r in rows if r["status"] == "completed"]
    return {"seeds": rows, "complete": len(values) == 4,
            "mean_miou23": statistics.mean(values) if values else None,
            "sample_std_miou23": statistics.stdev(values) if len(values) > 1 else None}


def _endpoint_work(index, index_path):
    root = Path(index_path).parent.resolve()
    fits, phase_seconds, phase_executions = {}, Counter(), Counter()
    for record in index.get("representations", {}).values():
        plan = read(checked(record["plan"]))
        if record["baseline"]:
            continue  # Shared references are reused and accounted on their own line.
        folder = Path(plan["output_root"]) / "learner" / record["arm"]
        for path in folder.glob("seed-*/fit.json"):
            if not path.resolve().is_relative_to(root):
                raise ValueError("Endpoint fit is outside its declared output root.")
            fit = read(path)
            fits[str(path.resolve())] = {"fit": pin(path), "seed": fit["seed"], "seconds": float(fit["fit_seconds"])}
    for path in (root / "guards").glob("*/seed-*/*/execution-*/execution.json"):
        phase = path.parents[1].name
        phase_executions[phase] += 1
        phase_seconds[phase] += float(read(path).get("elapsed_seconds", 0))
    return {"completed_new_rf_fits": len(fits), "fit_core_seconds": sum(v["seconds"] for v in fits.values()),
            "actual_fit_receipts": list(fits.values()), "guard_seconds_by_phase": dict(phase_seconds),
            "guard_executions_by_phase": dict(phase_executions), "api_queries": 0,
            "policy": "Primary155 and shared baseline confirmations reused; only newly completed private endpoint fits counted here."}


def native_reset_trace(output):
    """Observe the native wall-clock field in trusted, hash-pinned saved states."""
    paths = sorted((Path(output) / "search/checkpoints").glob("*.pkl"))
    if not paths:
        return {"checkpoints_read": 0, "events": [], "method": "saved checkpoints only"}
    # Register the unchanged native classes so their locally generated states
    # can be unpickled. This does not call the search, sampler or learner.
    from experiments.semanticurban.laststand_peer import native_core
    native_core()
    clocks = {}
    for path in paths:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != path.stem:
            raise ValueError("Content-addressed native checkpoint changed.")
        state = pickle.loads(payload)  # Trusted study-owned local artifacts only.
        clock = float(state["database"]._last_reset_time)
        observed = {"native_reset_epoch_seconds": clock,
                    "completed_attempts": len(state["attempts"]),
                    "next_attempt": state["next_attempt"], "checkpoint": pin(path)}
        if clock not in clocks or observed["completed_attempts"] < clocks[clock]["completed_attempts"]:
            clocks[clock] = observed
    ordered = [clocks[t] for t in sorted(clocks)]
    return {"checkpoints_read": len(paths), "initial_clock": ordered[0], "events": ordered[1:],
            "method": "Read persisted native _last_reset_time; no algorithm instrumentation or changed wall-reset policy."}


def aggregate_search(contract_path, *, endpoint_index=None):
    contract_path = Path(contract_path).resolve(strict=True)
    contract = read(contract_path)
    output = Path(contract["output_root"])
    summary_path = output / "search" / "search.json"
    if not summary_path.exists():
        return {"contract": pin(contract_path), "status": "not_yet_summarized", "budgets": {},
                "all_saved_work": _work(output)}
    payload = summary_path.read_bytes()
    saved = json.loads(payload)
    # Native progress is overwritten atomically. Preserve the exact input of
    # this collection so a later attempt cannot invalidate its provenance.
    snapshot = output / "collections/inputs" / ("search-" + sha256(payload).hexdigest() + ".json")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        snapshot.write_bytes(payload)
    elif snapshot.read_bytes() != payload:
        raise ValueError("Saved collection snapshot changed.")
    attempts = saved["attempts"]
    if [a["attempt"] for a in attempts] != list(range(1, len(attempts) + 1)):
        raise ValueError("Scientific attempts must be a complete numbered prefix.")
    endpoints = read(endpoint_index) if endpoint_index and Path(endpoint_index).exists() else {}
    budgets = {}
    for budget in contract["report_budgets"]:
        if len(attempts) < budget:
            budgets[str(budget)] = {"status": "pending", "generated_attempts": budget}
            continue
        prefix = attempts[:budget]
        curve = saved["budget_curves"][str(budget)]
        if curve["retained"] != prefix[-1]["best_after"]:
            raise ValueError("Saved retained curve differs from its actual search prefix.")
        selection = _selection(curve["retained"])
        counts = {"generated_attempts": budget,
                  "valid_attempts": sum(a["status"] == "passed" for a in prefix),
                  "valid_unique_attempts": sum(a["status"] == "passed" and not a.get("duplicate_reuse") for a in prefix),
                  "duplicate_attempts": sum(bool(a.get("duplicate_reuse")) for a in prefix),
                  "invalid_attempts": sum(a["status"] != "passed" for a in prefix)}
        budgets[str(budget)] = {"status": "completed", **counts,
                               "selected": selection, "work": _work(output, budget),
                               "confirmation": _confirmations(selection, endpoints)}
    bootstrap = saved.get("bootstrap", {}).get("evaluation", {})
    return {"contract": pin(contract_path), "saved_summary": pin(snapshot), "original_summary": str(summary_path.resolve()),
            "search_seed": contract["search_seed"], "learner_seed": contract["learner_seed"],
            "status": saved["status"], "scientific_attempts_consumed": len(attempts),
            "attempt_status_counts": dict(Counter(a["status"] for a in attempts)),
            "infrastructure_attempts_predecessor": int(contract.get("infrastructure_failed_transport_attempts", 0)),
            "infrastructure_attempts_current": len(saved.get("infrastructure_events", [])),
            "infrastructure_attempts_total": int(contract.get("infrastructure_failed_transport_attempts", 0)) + len(saved.get("infrastructure_events", [])),
            "infrastructure_events_current": saved.get("infrastructure_events", []),
            "infrastructure_cost_receipt": contract.get("infrastructure_cost_receipt"),
            "bootstrap": {"new_peer_fits": 0, "reused_fit_count": bootstrap.get("reused_fit_count", 0),
                          "underlying_fit_seconds": bootstrap.get("underlying_fit_seconds"),
                          "fit": bootstrap.get("fit"), "score": bootstrap.get("score_receipt")},
            "output_allowance": {"base": 11, "new_max": contract["max_new_columns"], "total_max": 11 + contract["max_new_columns"]},
            "budgets": budgets, "all_saved_work": _work(output),
            "endpoint_work": _endpoint_work(endpoints, endpoint_index) if endpoints else None,
            "native_wall_reset_trace": native_reset_trace(output)}


def collect(contracts, *, endpoint_root=None):
    result = {"schema": SCHEMA, "utility_private_until": "root UTILITY_RELEASE",
              "aggregation_only": True, "searches": []}
    for path in contracts:
        output = Path(read(path)["output_root"])
        index = (Path(endpoint_root) / output.name / "index.json") if endpoint_root else output / "endpoints/index.json"
        result["searches"].append(aggregate_search(path, endpoint_index=index))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contracts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint-root", type=Path)
    args = parser.parse_args()
    result = collect(args.contracts, endpoint_root=args.endpoint_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2) + "\n"
    # Content-addressed collection avoids replacing an earlier partial snapshot.
    destination = args.output.with_name(args.output.stem + "-" + sha256(payload.encode()).hexdigest()[:16] + args.output.suffix)
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise ValueError("Collection hash collision or changed saved evidence.")
    destination.write_text(payload, encoding="utf-8", newline="\n")
    print(json.dumps({"collection": str(destination.resolve()), "searches": len(result["searches"]),
                      "complete_searches": sum(s["status"] == "completed" for s in result["searches"]),
                      "utility_printed": False}))


if __name__ == "__main__":
    main()

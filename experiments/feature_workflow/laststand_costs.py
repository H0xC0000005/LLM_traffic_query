"""Account for saved API receipts without reading learner utility or billing secrets."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _traces(study):
    """Only transport metadata is read; native peer results are never opened."""
    result, partial = [], []
    for directory, phase in (("formation", "initial_formation"), ("correction", "statistical_correction")):
        root = study / directory
        for variant in sorted(root.iterdir() if root.exists() else []):
            if not variant.is_dir():
                continue
            for draw in (1, 2, 3):
                paths = sorted(variant.glob(f"draw_{draw:02d}*/transport/*_response.json"))
                failures = sorted(variant.glob(f"draw_{draw:02d}*/transport/*_transport_failure.json"))
                if paths or failures:
                    result.append(_read_trace_group(paths, failures, phase, variant.name, draw, partial))
    root = study / "shortlists"
    for draw in (1, 2, 3):
        paths = sorted(root.glob(f"draw_{draw:02d}*/**/transport/*_response.json")) if root.exists() else []
        failures = sorted(root.glob(f"draw_{draw:02d}*/**/transport/*_transport_failure.json")) if root.exists() else []
        if paths or failures:
            result.append(_read_trace_group(paths, failures, "prospective_shortlist", None, draw, partial))
    return result, partial


def _read_trace_group(paths, failures, phase, variant, draw, partial):
    responses, copies, replays = {}, 0, 0
    for path in paths:
        try:
            receipt = load(path)
        except json.JSONDecodeError:
            # A live DurableClient creates its file before writing the JSON body.
            # Retain this incomplete snapshot fact instead of inventing a response.
            partial.append(str(path))
            continue
        response_id = receipt.get("response_id")
        if not response_id:
            continue
        copies += 1
        replays += bool(receipt.get("replayed_from"))
        if response_id in responses:
            previous = responses[response_id]
            if previous.get("usage") != receipt.get("usage"):
                raise ValueError("Replay usage differs from the original receipt")
            if (previous.get("elapsed_seconds") is not None and receipt.get("elapsed_seconds") is not None
                    and previous["elapsed_seconds"] != receipt["elapsed_seconds"]):
                raise ValueError("Replay elapsed time differs from the original receipt")
            if not receipt.get("replayed_from"):
                responses[response_id] = receipt
        else:
            responses[response_id] = receipt
    return {"phase": phase, "variant": variant, "draw": draw, "responses": responses,
            "response_trace_copies": copies, "replay_trace_copies": replays,
            "transport_failure_trace_copies": len(failures)}


def _web_counts(rows):
    counts = [row.get("web_search_calls") for row in rows]
    known = [count for count in counts if type(count) is int and count >= 0]
    return {"actual_web_search_calls": sum(known) if len(known) == len(counts) else None,
            "recorded_web_search_calls": sum(known),
            "responses_missing_web_call_counts": len(counts) - len(known)}


def _group(record, indexed, used):
    responses = record["responses"]
    if used.intersection(responses):
        raise ValueError("An API response is attributed to different scientific identities")
    missing = set(responses) - set(indexed)
    if missing:
        raise ValueError("Transport receipts are missing from the shared API ledger")
    used.update(responses)
    ledger_rows = [indexed[key] for key in responses]
    for key, receipt in responses.items():
        if (indexed[key].get("usage") is not None and receipt.get("usage") is not None
                and indexed[key]["usage"] != receipt["usage"]):
            raise ValueError("Transport usage differs from the authoritative shared ledger")
    waits = [r["elapsed_seconds"] for r in responses.values()
             if isinstance(r.get("elapsed_seconds"), (int, float)) and r["elapsed_seconds"] >= 0]
    return {key: value for key, value in record.items() if key != "responses"} | {
        "unique_provider_responses": len(responses), "provider_response_ids": sorted(responses),
        "provider_response_statuses": dict(Counter(r.get("response_status", "not_recorded") for r in responses.values())),
        "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in responses.values()),
        "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in responses.values()),
        "sum_request_elapsed_seconds": sum(waits),
        "responses_missing_elapsed_time": len(responses) - len(waits),
        "conservative_accounted_usd": sum(row["accounted_usd"] for row in ledger_rows),
        **_web_counts(ledger_rows)}


def _acquisition(formation, corrections, shortlists):
    lookup = {(row["variant"], row["draw"], row["phase"]): row for row in formation + corrections}
    candidates = []
    for variant, draw in sorted({(row["variant"], row["draw"]) for row in formation + corrections}):
        phases = [lookup.get((variant, draw, phase)) for phase in ("initial_formation", "statistical_correction")]
        present = [row for row in phases if row is not None]
        candidates.append({"variant": variant, "draw": draw,
            "recorded_phase_groups_complete": len(present) == 2,
            "unique_provider_responses": sum(row["unique_provider_responses"] for row in present),
            "input_tokens": sum(row["input_tokens"] for row in present),
            "output_tokens": sum(row["output_tokens"] for row in present),
            "actual_web_search_calls": sum(row["actual_web_search_calls"] for row in present)
                if all(row["actual_web_search_calls"] is not None for row in present) else None,
            "sum_request_elapsed_seconds": sum(row["sum_request_elapsed_seconds"] for row in present),
            "conservative_accounted_usd": sum(row["conservative_accounted_usd"] for row in present)})
    banks = []
    for draw in (1, 2, 3):
        members = [row for row in candidates if row["draw"] == draw]
        judge = next((row for row in shortlists if row["draw"] == draw), None)
        total = sum(row["conservative_accounted_usd"] for row in members)
        complete = (len(members) == 4 and all(row["recorded_phase_groups_complete"] for row in members))
        banks.append({"draw": draw, "candidate_identities_recorded": len(members),
            "all_four_candidate_phase_groups_recorded": complete,
            "four_candidate_acquisition_conservative_usd": total,
            "uniform_policy_acquisition_conservative_usd": total if complete else None,
            "judge_completed_provider_responses_recorded": judge["unique_provider_responses"] if judge else 0,
            "judge_conservative_usd": judge["conservative_accounted_usd"] if judge else None,
            "ranked_policy_acquisition_conservative_usd": total + judge["conservative_accounted_usd"]
                if complete and judge and judge["unique_provider_responses"] else None})
    return candidates, banks


def summarize(study):
    study = Path(study)
    traces, partial = _traces(study)
    # Read after collecting traces: a completed receipt is written only after its
    # ledger settlement. Newer ledger completions can remain unattributed in this snapshot.
    ledger_bytes = (study / "api_budget.json").read_bytes()
    budget = json.loads(ledger_bytes.decode("utf-8-sig"))
    ledger = budget["requests"]
    response_ids = [row["response_id"] for row in ledger if row.get("response_id")]
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("A provider response appears in multiple ledger entries")
    indexed = {row["response_id"]: row for row in ledger if row.get("response_id")}
    used = set()
    groups = [_group(trace, indexed, used) for trace in traces]
    formation = [row for row in groups if row["phase"] == "initial_formation"]
    corrections = [row for row in groups if row["phase"] == "statistical_correction"]
    shortlists = [row for row in groups if row["phase"] == "prospective_shortlist"]
    completed = [row for row in ledger if row["status"].startswith("completed")]
    uncertain = [row for row in ledger if "uncertain" in row["status"]]
    peer_uncertain = [row for row in uncertain if row.get("accounting_amendment") == "peer_infrastructure_cost_bound_001"]
    other_uncertain = [row for row in uncertain if row not in peer_uncertain]
    candidates, banks = _acquisition(formation, corrections, shortlists)
    return {"schema": "laststand.api-cost-audit.v2", "quality_read": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_snapshot_sha256": sha256(ledger_bytes).hexdigest(),
        "note": "Conservative rate-based accounting and uncertain-charge bounds; not a provider invoice. Replays are not new paid responses. Request durations are deduplicated recorded client waits, not controlled end-to-end wall time. Native peer per-search accounting is separate; the residual below is part of the shared total, never an additional charge to add to that peer collector.",
        "source_scope": "Only the shared API ledger and formation/correction/root-shortlist transport metadata; no native fitness, learner predictions or model results read.",
        "partial_receipt_files_not_yet_counted": partial,
        "ledger_request_records": len(ledger),
        "request_statuses": dict(Counter(row["status"] for row in ledger)),
        "completed_provider_responses": len({row["response_id"] for row in completed if row.get("response_id")}),
        "completed_accounted_usd": sum(row["accounted_usd"] for row in completed),
        "uncertain_charge_upper_usd": sum(row["accounted_usd"] for row in uncertain),
        "uncertain_peer_network": {"request_records": len(peer_uncertain),
            "request_ids": [row.get("request_id") for row in peer_uncertain],
            "conservative_charge_upper_usd": sum(row["accounted_usd"] for row in peer_uncertain),
            "input_token_upper_bound": sum(row.get("input_token_upper_bound", 0) for row in peer_uncertain),
            "output_token_upper_bound": sum(row.get("output_token_upper_bound", 0) for row in peer_uncertain),
            "actual_usage_known": False, "attribution": "Historical eight peer transport failures; not allocated to a candidate or represented as free requests."},
        "other_uncertain_charge_upper_usd": sum(row["accounted_usd"] for row in other_uncertain),
        "pending_reservation_usd": sum(row["accounted_usd"] for row in ledger if row["status"] == "reserved"),
        "completed_input_tokens": sum((row.get("usage") or {}).get("input_tokens", 0) for row in completed),
        "completed_output_tokens": sum((row.get("usage") or {}).get("output_tokens", 0) for row in completed),
        "completed_web_search_counts": _web_counts(completed),
        "formation": formation, "corrections": corrections, "shortlist_reviews": shortlists,
        "single_recipe_acquisition": candidates, "four_candidate_policy_acquisition": banks,
        "completed_attributed_accounted_usd": sum(row["conservative_accounted_usd"] for row in groups),
        "completed_other_or_peer_accounted_usd": sum(row["accounted_usd"] for row in completed if row.get("response_id") not in used),
        "completed_other_or_peer_response_ids": sorted(row["response_id"] for row in completed
            if row.get("response_id") and row["response_id"] not in used)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({key: result[key] for key in ("quality_read", "completed_accounted_usd", "uncertain_charge_upper_usd")}))


if __name__ == "__main__":
    main()

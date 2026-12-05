"""Account for saved API receipts without reading learner utility or billing secrets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def summarize(study):
    study = Path(study)
    budget = load(study / "api_budget.json")
    ledger = budget["requests"]
    response_ids = [row["response_id"] for row in ledger if row.get("response_id")]
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("A provider response appears in multiple ledger entries")
    indexed = {row["response_id"]: row for row in ledger if row.get("response_id")}
    used, groups = set(), []
    formation = study / "formation"
    for variant in sorted(formation.iterdir() if formation.exists() else []):
        if not variant.is_dir():
            continue
        for draw in (1, 2, 3):
            traces = sorted(variant.glob(f"draw_{draw:02d}*/transport/*_response.json"))
            responses, replays = {}, 0
            for path in traces:
                receipt = load(path)
                response_id = receipt.get("response_id")
                if not response_id:
                    continue
                replays += bool(receipt.get("replayed_from"))
                if response_id in responses and responses[response_id].get("usage") != receipt.get("usage"):
                    raise ValueError("Replay usage differs from the original receipt")
                responses[response_id] = receipt
            if not responses:
                continue
            if used.intersection(responses):
                raise ValueError("An API response is attributed to different generation identities")
            used.update(responses)
            missing = set(responses) - set(indexed)
            if missing:
                raise ValueError("Successful transport receipts are missing from the shared API ledger")
            groups.append({"phase": "initial_formation", "variant": variant.name, "draw": draw,
                "unique_provider_responses": len(responses), "replay_trace_copies": replays,
                "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in responses.values()),
                "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in responses.values()),
                "sum_request_elapsed_seconds": sum(r.get("elapsed_seconds", 0) for r in responses.values()),
                "conservative_accounted_usd": sum(indexed[key]["accounted_usd"] for key in responses)})
    completed = [row for row in ledger if row["status"].startswith("completed")]
    uncertain = [row for row in ledger if "uncertain" in row["status"]]
    return {"schema": "laststand.api-cost-audit.v1", "quality_read": False,
        "note": "Conservative rate-based accounting and uncertain-charge bounds; not a provider invoice. Replays are not new paid responses. Request durations are summed service waits, not controlled end-to-end wall time.",
        "request_statuses": dict(Counter(row["status"] for row in ledger)),
        "completed_accounted_usd": sum(row["accounted_usd"] for row in completed),
        "uncertain_charge_upper_usd": sum(row["accounted_usd"] for row in uncertain),
        "pending_reservation_usd": sum(row["accounted_usd"] for row in ledger if row["status"] == "reserved"),
        "completed_input_tokens": sum((row.get("usage") or {}).get("input_tokens", 0) for row in completed),
        "completed_output_tokens": sum((row.get("usage") or {}).get("output_tokens", 0) for row in completed),
        "formation": groups,
        "completed_other_or_peer_accounted_usd": sum(row["accounted_usd"] for row in completed if row.get("response_id") not in used)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({key: result[key] for key in ("quality_read", "completed_accounted_usd", "uncertain_charge_upper_usd")}))


if __name__ == "__main__":
    main()

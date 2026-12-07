"""Saved-only, post-release study synthesis. Does not dispatch any work."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import statistics

from experiments.feature_workflow.laststand_collect import (
    generation_summary, quality_rows, read, utility_release,
)


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def four_seed(rows):
    seeds = [row["seed"] for row in rows]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicated learner seed in a source summary")
    complete = set(seeds) == {155, 156, 157, 158}
    values = [row["miou_percent"] for row in rows]
    return {"complete": complete, "seeds": sorted(seeds),
            "mean_miou_percent": statistics.mean(values) if complete else None,
            "learner_sample_std_pp": statistics.stdev(values) if complete else None,
            "values": sorted(rows, key=lambda row: row["seed"])}


def selected_pair(pair, rows_by_id):
    primaries = {}
    for identity in pair:
        values = [row for row in rows_by_id[identity] if row["seed"] == 155]
        if len(values) > 1:
            raise ValueError("Multiple seed155 outcomes for one frozen design")
        if values:
            primaries[identity] = values[0]["miou_percent"]
    if len(primaries) != 2:
        return {"shortlist": pair, "complete_primary_pair": False,
                "primary_miou_percent": primaries, "selected": None}
    selected = sorted(pair, key=lambda identity: (-primaries[identity], identity))[0]
    return {"shortlist": pair, "complete_primary_pair": True,
            "primary_miou_percent": primaries, "selected": selected,
            "confirmation": four_seed(rows_by_id[selected]),
            "selection_rule": "Highest seed155 pooled mIoU; exact tie lexical candidate ID.",
            "prospective_new_development_fits": 2,
            "required_additional_confirmation_fits_per_path": 3,
            "confirmation_cost_scope": "Per-path requirement; policies sharing the same selected source reuse physical fits. Actual completed study fits are counted from deduplicated receipts."}


def collect(study, peer_collections):
    study = Path(study).resolve(strict=True)
    if not utility_release(study):
        raise ValueError("All corrected banks and policies must be released first")
    inventory = read(study / "CORRECTED_CANDIDATES.json")
    execution = read(study / "urban/CANDIDATE_EXECUTION_PLAN.json")
    entries = {row["candidate_id"]: row for row in inventory["candidates"]}
    if len(entries) != 12:
        raise ValueError("Expected all twelve distinct frozen candidates")
    plans = [row["plan"]["path"] for row in execution["candidates"]]
    for row in execution["candidates"]:
        if pin(row["plan"]["path"]) != row["plan"]:
            raise ValueError("A canonical candidate plan changed")
    # The reference profile is fixed in the root plan; it is not selected by quality.
    references_path = study.parents[2] / "launch_runs/laststand_urban/references_v3/plan.json"
    candidate_rows = quality_rows(study, plans)
    reference_rows = quality_rows(study, [references_path])
    grouped, rows_by_id = defaultdict(list), defaultdict(list)
    arm_to_id = {row["arm"]: row["candidate_id"] for row in execution["candidates"]}
    for row in reference_rows:
        grouped[row["arm"]].append(row)
    for row in candidate_rows:
        rows_by_id[arm_to_id[row["arm"]]].append(row)
    references = {name: four_seed(rows) for name, rows in grouped.items()}
    baseline_mean = references.get("base11", {}).get("mean_miou_percent")
    identities = [{"variant": entry["variant"], "draw": entry["draw"],
                   "arm": next(row["arm"] for row in execution["candidates"]
                               if row["candidate_id"] == entry["candidate_id"])}
                  for entry in inventory["candidates"]]
    policies = []
    for release in read(study / "UTILITY_RELEASE.json")["policies"]:
        policy = read(release["policy"]["path"])
        bank_ids = [row["candidate_id"] for row in read(release["bank"]["path"])["candidates"]]
        available = {identity: next((row["miou_percent"] for row in rows_by_id[identity]
                                    if row["seed"] == 155), None) for identity in bank_ids}
        audit_oracle = None
        if all(value is not None for value in available.values()):
            oracle = sorted(bank_ids, key=lambda identity: (-available[identity], identity))[0]
            audit_oracle = {"selected": oracle, "confirmation": four_seed(rows_by_id[oracle]),
                           "retrospective_only": True,
                           "selection_uses": "All four seed155 scores; confirmation never reselects."}
        policies.append({"draw": release["draw"], "bank": release["bank"],
                         "policy": release["policy"],
                         "blind_judge": selected_pair(policy["judge_shortlist"], rows_by_id),
                         "uniform_control": selected_pair(policy["uniform_shortlist"], rows_by_id),
                         "all_bank_audit_oracle": audit_oracle})
    policy_summaries = {}
    for name in ("blind_judge", "uniform_control", "all_bank_audit_oracle"):
        selected = [row.get(name) for row in policies]
        complete = len(selected) == 3 and all(
            row and row.get("confirmation", {}).get("complete") for row in selected)
        values = [row["confirmation"]["mean_miou_percent"] for row in selected
                  if row and row.get("confirmation", {}).get("complete")]
        policy_summaries[name] = {"complete_three_banks": complete,
            "selected_candidate_ids": [row.get("selected") if row else None for row in selected],
            "bank_means_percent": values,
            "mean_percent": statistics.mean(values) if complete else None,
            "bank_sample_std_pp": statistics.stdev(values) if complete else None,
            "retrospective_only": name == "all_bank_audit_oracle"}
    peers = []
    seen_seeds = set()
    for path in peer_collections:
        for search in read(path)["searches"]:
            search = dict(search)
            search.setdefault("search_seed", read(search["contract"]["path"])["search_seed"])
            if search["search_seed"] in seen_seeds:
                raise ValueError("Pass one final snapshot per native search seed")
            seen_seeds.add(search["search_seed"])
            peers.append(search)
    comparators = {name: row["mean_miou_percent"] for name, row in references.items()
                   if row["complete"] and name != "base11"}
    for search in peers:
        for budget, endpoint in search.get("budgets", {}).items():
            confirmation = endpoint.get("confirmation", {})
            if confirmation.get("complete"):
                comparators[f"native_search_{search['search_seed']}_attempt_{budget}"] = (
                    100 * confirmation["mean_miou23"])
    native_group_curves = []
    for budget in (1, 2, 4, 8):
        endpoints = [search.get("budgets", {}).get(str(budget), {}) for search in peers]
        complete = (len(endpoints) == 3 and all(
            endpoint.get("confirmation", {}).get("complete") for endpoint in endpoints))
        values = [100 * endpoint["confirmation"]["mean_miou23"] for endpoint in endpoints
                  if endpoint.get("confirmation", {}).get("complete")]
        native_group_curves.append({"generated_attempt_budget": budget,
            "complete_three_searches": complete,
            "independent_search_means_percent": values,
            "mean_percent": statistics.mean(values) if complete else None,
            "search_sample_std_pp": statistics.stdev(values) if complete else None,
            "strongest_individual_percent": max(values) if complete else None})
        if complete:
            comparators[f"native_group_attempt_{budget}"] = statistics.mean(values)
    endpoint = native_group_curves[-1]
    if endpoint["complete_three_searches"] and references.get("thomas", {}).get("complete"):
        specialist = references["thomas"]["mean_miou_percent"]
        comparators["group_endpoint_reference"] = max(specialist, endpoint["mean_percent"])
        comparators["strict_individual_endpoint_reference"] = max(specialist, endpoint["strongest_individual_percent"])
        prefix_values = [row["strongest_individual_percent"] for row in native_group_curves
                         if row["complete_three_searches"]]
        comparators["descriptive_strongest_observed_prefix_envelope"] = max([specialist] + prefix_values)
    recipe_summaries = {name: generation_summary(candidate_rows, identities,
                        baseline_mean=baseline_mean, reference_mean=value, margin_pp=1.0)
                        for name, value in comparators.items()}
    return {"schema": "laststand.root-released-snapshot.v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "utility_read": True, "aggregation_only": True,
            "inputs": {"inventory": pin(study / "CORRECTED_CANDIDATES.json"),
                       "execution": pin(study / "urban/CANDIDATE_EXECUTION_PLAN.json"),
                       "release": pin(study / "UTILITY_RELEASE.json"),
                       "references_plan": pin(references_path),
                       "peer_collections": [pin(path) for path in peer_collections]},
            "completed_candidate_fits": len(candidate_rows), "planned_candidate_fits": 48,
            "candidate_complete": len(candidate_rows) == 48,
            "reference_rows": reference_rows, "references": references,
            "candidate_rows": candidate_rows,
            "candidate_sources": {identity: four_seed(rows_by_id[identity]) for identity in entries},
            "recipe_summaries_by_named_reference": recipe_summaries,
            "prospective_policies": policies, "native_peers": peers,
            "policy_summaries": policy_summaries,
            "native_group_curves": native_group_curves,
            "scope_notes": [
                "Incomplete sources cannot satisfy the one-shot feasibility rule.",
                "Fresh complete designs are the repetition unit; learner seeds are nested.",
                "Named-reference comparisons are displayed separately; none is chosen after quality.",
                "The strongest-prefix envelope is descriptive sensitivity, not confirmation-based native reselection.",
                "The all-bank oracle is retrospective research evidence, never a prospective policy.",
                "Two-fit deployment accounting excludes neither four formations nor the additional research audit.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--peer-collection", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = collect(args.study, args.peer_collection)
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    destination = args.study / ("RELEASED_SNAPSHOT_" + sha256(payload).hexdigest()[:16] + ".json")
    destination.write_bytes(payload)
    print(json.dumps({"snapshot": str(destination), "completed_candidate_fits": result["completed_candidate_fits"],
                      "complete": result["candidate_complete"]}))


if __name__ == "__main__":
    main()

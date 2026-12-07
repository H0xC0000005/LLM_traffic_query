"""Saved-only work accounting. Never trains, generates features or calls an API."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from experiments.feature_workflow.laststand_costs import summarize as api_summary
from experiments.semanticurban.laststand_peer_aggregate import _work, _endpoint_work


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def group_for_path(path, repo):
    parts = Path(path).resolve().relative_to(repo).parts
    if parts[1] == "laststand_peer":
        return "native_confirmation" if "endpoints" in parts else "native_search"
    if "references_v3" in parts:
        return "references"
    if "corrected" in parts:
        return "candidates"
    return "qualification_extra"


def fit_identity(record):
    # Copying a receipt that points to the same physical model is not another fit.
    # Equal model bytes at different physical output paths do not prove reuse.
    return (str(Path(record["model"]["path"]).resolve()), record["model"]["sha256"])


def fits(repo, candidate_ids, primary_ids, winners):
    indexed = {}
    priority = {"references": 5, "candidates": 5, "native_search": 4,
                "native_confirmation": 4, "qualification_extra": 0}
    for root in (repo / "launch_runs/laststand_urban", repo / "launch_runs/laststand_peer"):
        for path in sorted(root.rglob("fit.json")):
            if not path.parent.name.startswith("seed-") or path.parent.parent.parent.name != "learner":
                continue
            record = read(path)
            if "model" not in record or "fit_seconds" not in record:
                continue
            key = fit_identity(record)
            group = group_for_path(path, repo)
            alias = pin(path)
            if key in indexed:
                if indexed[key]["fit_seconds"] != record["fit_seconds"]:
                    raise ValueError("Reused physical model has inconsistent recorded fit duration")
                indexed[key]["aliases"].append(alias)
                indexed[key]["score_saved"] |= (path.parent / "score.json").is_file()
                if priority[group] > priority[indexed[key]["group"]]:
                    indexed[key].update(group=group, purpose=group, representative_receipt=alias)
                continue
            candidate = next((identity for identity in candidate_ids if identity in path.parts), None)
            seed = int(record["seed"])
            purpose = group
            if group == "candidates":
                if candidate in primary_ids and seed == 155:
                    purpose = "candidate_declared_primary"
                elif candidate in winners and seed in (156, 157, 158):
                    purpose = "candidate_selected_confirmation"
                else:
                    purpose = "candidate_research_audit"
            indexed[key] = {
                "group": group, "purpose": purpose, "candidate_id": candidate,
                "seed": seed, "fit_points": record["fit_points"],
                "inputs": len(record["columns"]), "fit_seconds": record["fit_seconds"],
                "serialization_seconds": record.get("serialization_seconds"),
                "matrix_loading_preparation_seconds": record.get("preparation_seconds"),
                "model": record["model"], "model_exists": Path(record["model"]["path"]).is_file(),
                "representative_receipt": alias, "aliases": [alias],
                "score_saved": (path.parent / "score.json").is_file(),
            }
    rows = list(indexed.values())
    summary = {}
    for group in sorted({row["group"] for row in rows}):
        members = [row for row in rows if row["group"] == group]
        summary[group] = {"physical_completed_rf_fits": len(members),
            "fit_component_elapsed_seconds": sum(row["fit_seconds"] for row in members),
            "serialization_elapsed_seconds": sum(row["serialization_seconds"] or 0 for row in members),
            "fit_input_loading_elapsed_seconds": sum(row["matrix_loading_preparation_seconds"] or 0 for row in members),
            "scored_models": sum(row["score_saved"] for row in members)}
    return {"physical_completed_rf_fits": len(rows),
            "fit_component_elapsed_seconds": sum(row["fit_seconds"] for row in rows),
            "groups": summary, "purposes": dict(Counter(row["purpose"] for row in rows)),
            "receipt_aliases": sum(len(row["aliases"]) - 1 for row in rows), "rows": rows}


def arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def phase_for_guard(path, argv):
    parts = Path(path).parts
    for part in parts:
        if part.startswith("guarded-"):
            return "native_" + part.removeprefix("guarded-")
    if "endpoints" in parts and path.parent.parent.parent.name.startswith("seed-"):
        return "native_confirmation_" + path.parent.parent.name
    if any(Path(token).name == "reference_window.py" for token in argv):
        return "feature_preparation_" + (arg(argv, "--role") or "unknown")
    if ("qualify" in argv or "reuse-qualification" in argv
            or any("qualify" in Path(token).name for token in argv)):
        return "qualification"
    if "stats" in argv or "statistics" in argv:
        return "feature_statistics"
    if "fit" in argv:
        return "rf_fit_save"
    if "score" in argv:
        return "rf_score"
    if "endpoints" in parts:
        for value in ("fit", "score", "prepare", "collect"):
            if value in parts:
                return "native_confirmation_" + value
    return "other"


def guards(repo, candidate_ids):
    urban = repo / "launch_runs/laststand_urban"
    peer = repo / "launch_runs/laststand_peer"
    paths = list((urban / "guards").rglob("guard.json"))
    paths += list((urban / "candidate_guards").rglob("guard.json"))
    paths += list(peer.glob("*/search/attempt-*/evaluation/guarded-*/execution-*/execution.json"))
    paths += list(peer.glob("*/endpoints/guards/**/execution.json"))
    records, partial = [], []
    page_calls = []
    for path in sorted(set(paths)):
        try:
            record = read(path)
        except json.JSONDecodeError:
            partial.append(str(path)); continue
        argv = record.get("spec", {}).get("argv", record.get("command", []))
        phase = phase_for_guard(path, argv)
        candidate = next((identity for identity in candidate_ids if identity in str(path)), None)
        item = {"receipt": pin(path), "phase": phase, "candidate_id": candidate,
                "status": record["status"], "elapsed_seconds": record.get("elapsed_seconds"),
                "job_id": record.get("spec", {}).get("job_id"),
                "started_utc": record.get("started_utc"),
                "finished_utc": record.get("finished_utc"),
                "returncode": record.get("returncode", record.get("exit_code")),
                "breach": record.get("breach"),
                "mutable_until_finished": record.get("elapsed_seconds") is None}
        window_path = arg(argv, "--receipt")
        if window_path and phase.startswith("feature_preparation_"):
            item["expected_window_receipt"] = window_path
            item["window_receipt_present"] = Path(window_path).is_file()
        if window_path and Path(window_path).is_file() and phase.startswith("feature_preparation_"):
            window = read(window_path)
            item["feature_window"] = pin(window_path)
            for scene in window.get("scenes", []):
                seen = set()
                for kind in ("base", "features"):
                    value = scene[kind]
                    key = (value["path"], value.get("metadata_sha256"), value.get("seconds"))
                    if key in seen:
                        continue
                    seen.add(key)
                    page_calls.append({"guard": str(path), "candidate_id": candidate,
                        "role": window["role"], "scene_id": scene["scene_id"], "kind": kind,
                        "path": value["path"], "hit": value["hit"],
                        "elapsed_seconds": value.get("seconds", 0),
                        "legacy_reuse": value.get("legacy_reuse")})
        records.append(item)
    phases = {}
    for phase in sorted({row["phase"] for row in records}):
        members = [row for row in records if row["phase"] == phase]
        phases[phase] = {"executions": len(members),
            "statuses": dict(Counter(row["status"] for row in members)),
            "finished_elapsed_seconds": sum(row["elapsed_seconds"] or 0 for row in members),
            "active_or_untimed": sum(row["elapsed_seconds"] is None for row in members),
            "running_or_starting": sum(row["status"] in {"running", "starting"} for row in members),
            "untimed_terminal_executions": sum(row["elapsed_seconds"] is None and
                row["status"] not in {"running", "starting"} for row in members)}
    return {"phase_totals": phases, "physical_guard_files": len(records),
            "partial_json_files": partial, "records": records,
            "running_or_starting_guard_files": [row["receipt"] for row in records
                if row["status"] in {"running", "starting"}],
            "untimed_terminal_receipts": [row["receipt"] for row in records
                if row["elapsed_seconds"] is None and row["status"] not in {"running", "starting"}],
            "missing_finished_window_receipts": [row["expected_window_receipt"] for row in records
                if row.get("window_receipt_present") is False and row["elapsed_seconds"] is not None],
            "window_page_calls": {"calls": len(page_calls),
                "cache_hit_calls": sum(row["hit"] for row in page_calls),
                "nonhit_calls": sum(not row["hit"] for row in page_calls),
                "legacy_reuse_calls": sum(bool(row["legacy_reuse"]) for row in page_calls),
                "elapsed_seconds": sum(row["elapsed_seconds"] for row in page_calls),
                "rows": page_calls}}


def peer_costs(study):
    result = []
    filenames = ("peer_search_01_infra_recovery01_resource32.json",
                 "peer_search_02_v3_resource32_locked.json", "peer_search_03_v3_resource32_locked.json")
    for filename in filenames:
        path = study / "peer" / filename
        contract = read(path)
        output = Path(contract["output_root"])
        search_path = output / "search/search.json"
        saved = read(search_path) if search_path.exists() else {}
        attempts = saved.get("attempts", [])
        budgets = {str(budget): _work(output, budget) for budget in (1, 2, 4, 8)}
        index_path = output / "endpoints/index.json"
        endpoint_index = read(index_path) if index_path.exists() else None
        endpoint_work = _endpoint_work(endpoint_index, index_path) if endpoint_index else None
        expected_confirmation_fits = (3 * sum(not row["baseline"] for row in endpoint_index["representations"].values())
                                      if endpoint_index else None)
        result.append({"contract": pin(path), "output_root": str(output),
            "search_seed": contract["search_seed"], "status": saved.get("status", "not_started"),
            "search_summary": pin(search_path) if search_path.exists() else None,
            "finalized_proposals": len(attempts), "planned_proposals": 8,
            "attempt_status_counts": dict(Counter(row["status"] for row in attempts)),
            "proposals": [{"attempt": row["attempt"], "status": row["status"],
                           "duplicate_reuse": bool(row.get("duplicate_reuse"))} for row in attempts],
            "all_search_work": _work(output), "prefix_work": budgets,
            "endpoint_work": endpoint_work,
            "expected_new_confirmation_fits": expected_confirmation_fits,
            "endpoint_fits_complete": bool(endpoint_work is not None and
                endpoint_work["completed_new_rf_fits"] == expected_confirmation_fits),
            "endpoint_index": pin(index_path) if index_path.exists() else None,
            "shared_base_bootstrap_new_fits": 0})
    return result


def policy_paths(study, api, fit_data, guard_data):
    rows, banks = [], []
    guard_rows = guard_data["records"]
    by_id = {f"{row['variant']}_draw{row['draw']:02d}": row for row in api["single_recipe_acquisition"]}
    for identity, api_row in by_id.items():
        own_guards = [row for row in guard_rows if row["candidate_id"] == identity]
        own_fits = [row for row in fit_data["rows"] if row["candidate_id"] == identity]
        phases = defaultdict(float)
        for guard in own_guards:
            phases[guard["phase"]] += guard["elapsed_seconds"] or 0
        row = {"candidate_id": identity, "api": api_row,
            "observed_guard_elapsed_by_phase": dict(phases),
            "fit_scene_receipts": len({call["scene_id"] for call in guard_data["window_page_calls"]["rows"]
                                       if call["candidate_id"] == identity and call["role"] == "fit"}),
            "planned_fit_scenes": 105,
            "primary155_fit": next((fit for fit in own_fits if fit["seed"] == 155), None),
            "research_confirmation_completed_fits": sum(fit["seed"] != 155 for fit in own_fits)}
        rows.append(row)
    by_candidate = {row["candidate_id"]: row for row in rows}
    for release in read(study / "UTILITY_RELEASE.json")["policies"]:
        bank = read(release["bank"]["path"])
        policy = read(release["policy"]["path"])
        ids = [row["candidate_id"] for row in bank["candidates"]]
        api_bank = next(row for row in api["four_candidate_policy_acquisition"] if row["draw"] == release["draw"])
        for name, field, api_field in (("blind_judge", "judge_shortlist", "ranked_policy_acquisition_conservative_usd"),
                                       ("uniform", "uniform_shortlist", "uniform_policy_acquisition_conservative_usd")):
            selected = policy[field]
            completed = [by_candidate[identity]["primary155_fit"] for identity in selected
                         if by_candidate[identity]["primary155_fit"] is not None]
            banks.append({"draw": release["draw"], "policy": name, "shortlist": selected,
                "api_conservative_usd": api_bank[api_field],
                "complete_formations_and_corrections": 4, "planned_new_candidate155_fits": 2,
                "completed_new_candidate155_fits": len(completed),
                "observed_fit_component_elapsed_seconds": sum(row["fit_seconds"] for row in completed),
                "all_four_qualification_statistics_elapsed_seconds": sum(
                    sum(value for phase, value in by_candidate[identity]["observed_guard_elapsed_by_phase"].items()
                        if phase in ("qualification", "feature_statistics", "feature_preparation_score")) for identity in ids),
                "selected_two_training_preparation_elapsed_seconds": sum(
                    by_candidate[identity]["observed_guard_elapsed_by_phase"].get("feature_preparation_fit", 0)
                    for identity in selected),
                "research_confirmations_excluded_from_prospective_two_fit_cost": True,
                "not_additive_to_study_total": True,
                "scope": "Observed cached path components, not a cold-start runtime estimate. All four require observation statistics; only selected sources require enlarged training features. Shared base preparation, historical experience and engineering setup are separate."})
    return {"single_recipe_paths": rows, "two_fit_policy_paths": banks}


def collect(study):
    study = Path(study).resolve(strict=True)
    repo = study.parents[2]
    inventory = read(study / "CORRECTED_CANDIDATES.json")
    ids = [row["candidate_id"] for row in inventory["candidates"]]
    execution = read(study / "urban/CANDIDATE_EXECUTION_PLAN.json")
    winner_path = study / "urban/candidate_execution/PAIR_WINNERS.json"
    winners = set(row["selected_candidate_id"] for row in read(winner_path)["winners"]) if winner_path.exists() else set()
    physical = fits(repo, ids, execution["primary_order"], winners)
    guard_data = guards(repo, ids)
    api = api_summary(study)
    peer = peer_costs(study)
    reuse = [{"candidate_id": identity,
              "proof": pin(study / f"urban/{identity}_corrected_reuse_proof.json"),
              "statistics_receipt": pin(study / f"urban/{identity}_statistics_receipt.json"),
              "corrected_statistics_receipt": pin(study / f"urban/{identity}_corrected_statistics_receipt.json")}
             for identity in ids]
    work_complete = (physical["groups"].get("candidates", {}).get("physical_completed_rf_fits") == 48
                     and physical["groups"].get("references", {}).get("physical_completed_rf_fits") == 12
                     and all(row["status"] == "completed" and row["endpoint_fits_complete"] for row in peer))
    scored_complete = work_complete and all(row["score_saved"] and row["model_exists"]
        for row in physical["rows"] if row["group"] != "qualification_extra")
    return {"schema": "laststand.comprehensive-costs.v1", "aggregation_only": True,
        "all_expected_fits_complete": work_complete,
        "all_expected_fits_and_scores_complete": scored_complete,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"candidate_inventory": pin(study / "CORRECTED_CANDIDATES.json"),
                   "execution_plan": pin(study / "urban/CANDIDATE_EXECUTION_PLAN.json"),
                   "pair_winners": pin(winner_path) if winner_path.exists() else None},
        "physical_rf_work": physical, "guarded_work": guard_data,
        "api": api, "native_searches": peer,
        "candidate_expected_fits": 48,
        "candidate_completed_fits": physical["groups"].get("candidates", {}).get("physical_completed_rf_fits", 0),
        "reference_expected_fits": 12,
        "reference_completed_fits": physical["groups"].get("references", {}).get("physical_completed_rf_fits", 0),
        "prospective_paths": policy_paths(study, api, physical, guard_data),
        "qualified_reuse": reuse,
        "interpretation": [
            "Every model path/hash represents one physical completed fit; aliased v2/v3 reference receipts count once.",
            "Different model output paths are not collapsed merely because their bytes match.",
            "Unique guard files count executions; summary receipts and status copies add no execution.",
            "Per-worker guards are covered; enclosing controller/API pipeline elapsed times are not added to overlapping child phases.",
            "Fit/load/serialization/page-call times are subcomponents, never added again to their enclosing guard elapsed duration.",
            "Guard and component seconds are summed elapsed observations under concurrency, not CPU-seconds or controlled walltime.",
            "Shared API ledger is authoritative for total charges. Per-peer amounts are partitions, not additions to its residual.",
            "Infrastructure API charges can remain uncertain; retain the ledger-reported conservative upper bound separately.",
            "Conservative pricing is not a provider invoice. Pending reservations are not settled charges.",
            "Known-domain historical-experience acquisition is nonzero and not fully reconstructed.",
            "Reuse of formed validation pages or old420k rows is qualified reuse, not zero original acquisition cost.",
            "All48 candidate fits and all native endpoint confirmations remain research cost; a hypothetical2-fit deployment does not reduce the realized study bill.",
            "Partial or active jobs remain pending; no unrecorded duration or cold-recompute cost is invented.",
        ]}


def markdown(result, snapshot):
    rf, api = result["physical_rf_work"], result["api"]
    lines = ["# Work and cost accounting", "",
        ("**Status: all expected reference, candidate and native confirmation fits are complete.** "
         if result["all_expected_fits_and_scores_complete"] else "**Status: saved-evidence snapshot; remaining jobs are still pending.** ")
        + "This record distinguishes what was physically run from the smaller prospective paths being evaluated. It does not judge scientific success.", "",
        f"At this snapshot, **{rf['physical_completed_rf_fits']} physical RF fits** are durable: {result['reference_completed_fits']}/12 reference fits and {result['candidate_completed_fits']}/48 candidate fits, plus the native search/confirmation rows below. Aliased receipts are deduplicated by the physical model path and hash.", "",
        f"Covered per-worker guards have **{len(result['guarded_work']['running_or_starting_guard_files'])} running/starting receipts**, {len(result['guarded_work']['partial_json_files'])} incomplete JSON files and {len(result['guarded_work']['missing_finished_window_receipts'])} missing finished window receipts. There are {len(result['guarded_work']['untimed_terminal_receipts'])} historical closed receipts without an elapsed measurement: inspect the saved terminal receipt for its execution stage and recovery status. An absent duration remains unknown rather than being invented or interpreted as an active job.", "",
        "| Work group | Physical completed fits | Sum of RF-fit elapsed minutes |", "| --- | ---: | ---: |"]
    for name, row in rf["groups"].items():
        lines.append(f"| {name} | {row['physical_completed_rf_fits']} | {row['fit_component_elapsed_seconds']/60:.1f} |")
    lines += ["", "These are measured component elapsed times under concurrent load. They are neither CPU-minutes nor an end-to-end controlled speed comparison. Guard totals, fit components and page-call timings overlap and must not be added together.", "",
        "## Feature preparation", "",
        "| Physical guarded work | Finished executions | Sum of elapsed minutes |", "| --- | ---: | ---: |"]
    for phase, label in (("feature_preparation_fit", "Urban training-feature windows, references and candidates"),
                         ("feature_preparation_score", "Urban reference validation-feature windows"),
                         ("feature_statistics", "Aggregate-observation preparation/statistics, formed and corrected"),
                         ("qualification", "Interface and qualified-reuse checks"),
                         ("native_prepare", "Native fit and validation-feature preparation")):
        row = result["guarded_work"]["phase_totals"].get(phase, {})
        finished = row.get("executions", 0) - row.get("active_or_untimed", 0)
        lines.append(f"| {label} | {finished} | {row.get('finished_elapsed_seconds', 0)/60:.1f} |")
    lines += ["", "Training-feature windows and validation/statistical preparation are separate work. Reference/base reuse and cached loads remain represented by their actual guarded execution time; this is not a cold-start cost estimate.", "",
        "| Complete feature source | Formation + correction USD | Training scenes receipted / 105 | Observed training-preparation minutes |", "| --- | ---: | ---: | ---: |"]
    for row in result["prospective_paths"]["single_recipe_paths"]:
        lines.append(f"| {row['candidate_id']} | {row['api']['conservative_accounted_usd']:.3f} | {row['fit_scene_receipts']} | {row['observed_guard_elapsed_by_phase'].get('feature_preparation_fit', 0)/60:.1f} |")
    lines += ["", "Incomplete source rows are lower bounds on recorded work, not cheap completed designs.", "",
        "## API work", "",
        f"Settled conservative accounting is **USD {api['completed_accounted_usd']:.4f}**. Recorded infrastructure failures retain a separate **USD {api['uncertain_charge_upper_usd']:.5f} upper bound**; their actual charge is unknown. Pending reservations are USD {api['pending_reservation_usd']:.4f}. These are not provider invoices.", "",
        "| Completed response category | Responses | Conservative USD |", "| --- | ---: | ---: |"]
    for field, label in (("formation", "Twelve formations"), ("corrections", "Twelve correction opportunities"), ("shortlist_reviews", "Three blind judges")):
        values = api[field]
        lines.append(f"| {label} | {sum(row['unique_provider_responses'] for row in values)} | {sum(row['conservative_accounted_usd'] for row in values):.4f} |")
    lines += [f"| Other/native partition of the same ledger | {len(api['completed_other_or_peer_response_ids'])} | {api['completed_other_or_peer_accounted_usd']:.4f} |", "",
        "Peer accounting below partitions that ledger; it must not be added to the ledger residual again. Exact replayed provider responses count once.", "",
        "## Native search work", "", "| Search RNG seed | Finalized proposals / 8 | Search fits | New confirmation fits |", "| --- | ---: | ---: | ---: |"]
    for search in result["native_searches"]:
        endpoint = search["endpoint_work"] or {}
        lines.append(f"| {search['search_seed']} | {search['finalized_proposals']} | {search['all_search_work']['completed_actual_rf_fits']} | {endpoint.get('completed_new_rf_fits', 0)} |")
    lines += ["", "Generated proposals, valid evaluations and actual RF fits are distinct counts. Invalid programs and transport failures stay in their own cost records. Primary155 and shared base confirmations are reused rather than fitted again for each prefix.", "",
        "## What a prospective path pays for", "",
        "- **One recipe:** one full formation and its correction opportunity, qualification and aggregate observations, training-feature preparation, and one candidate fit/score. Additional learner-seed confirmation is research evidence.",
        "- **Blind two-fit policy:** four full formations/corrections and their observation statistics, one blind judge, and the two selected training-feature preparations/fits. The uniform control pays for the same four designs and two fits without the judge.",
        "- **Actual study:** all twelve designs, all48 candidate fits, reference fits, peer searches, confirmations and failed work are retained. The prospective path is not a claim of realized study savings.", "",
        "Corrected programs reuse the formed validation pages through exact-source/mapping/input proofs. Some training rows also reuse qualified older420k data. Those are real acquisition resources, not free data; the record exposes observed cached execution costs without inventing a cold-start recomputation time. Historical case acquisition also remains an incompletely reconstructed up-front research cost.", "",
        f"[Machine-readable snapshot]({snapshot.as_posix()}) contains every counted model/guard receipt, window-page timings, per-recipe and per-policy components, prefix budgets and qualified-reuse links.", "",
        ("**Next action:** use this accounting in the final study handoff; no new API request or learner work is launched by the collector."
         if result["all_expected_fits_and_scores_complete"] else "**Next action:** refresh this saved-only collection after all released jobs finish; no new API request or learner work is launched by the collector."), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.study)
    destination = args.study.resolve() / "costs"
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    snapshot = destination / ("COST_SNAPSHOT_" + sha256(payload).hexdigest()[:16] + ".json")
    destination.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(payload)
    report = snapshot.with_suffix(".md")
    report.write_text(markdown(result, snapshot), encoding="utf-8")
    (destination / "LATEST.json").write_text(json.dumps({"snapshot": pin(snapshot), "report": pin(report)}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"snapshot": str(snapshot), "report": str(report),
                      "physical_fits": result["physical_rf_work"]["physical_completed_rf_fits"],
                      "candidate_fits": result["candidate_completed_fits"],
                      "reference_fits": result["reference_completed_fits"]}))


if __name__ == "__main__":
    main()

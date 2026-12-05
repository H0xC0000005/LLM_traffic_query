"""A fixed, outcome-gated recipient followed by three outcome-free nominations.

Only the FIRST ordinary artifact o1 is eligible, and only after all four paired
learner gains over its rich37 parent are positive. Otherwise defer; never pick a
replacement winner. No change to frozen primary generation or evaluation code.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban import discovery_study as d
from experiments.semanticurban import discovery_repeats as fresh
from experiments.semanticurban import collect_discovery_study as collect_primary
from experiments.semanticurban.discovery_revision_confirmation import primary_references
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, content_hash
from tests.auto_prompting.aprompt.urban_realization import mapping_columns

SCHEMA = "semanticurban.sequential-discovery.v1"
PARENT_ID = "eaecc8611b9d8344585eccd42e63e04b84973bfafd411c1ad52bd50e5391f101"
RICH_ID = "6da7ae847a6cc686df98c6d1fc238dcf84fb4c8d32ff5386a3cc3bd41b9a2554"
TRIALS = ("n1", "n2", "n3")
TERMINAL = {"qualified", "retain", "unresolved", "nomination_failed", "realization_failed", "unqualified"}
load, require = d.load, d.require


def positive_gate(pairs):
    require([row["seed"] for row in pairs] == [155, 156, 157, 158], "Eligibility requires all four declared paired seeds")
    require(all(type(row["gain"]) in (int, float) and math.isfinite(row["gain"]) for row in pairs), "Eligibility gains must be finite")
    return "eligible" if all(row["gain"] > 0 for row in pairs) else "defer"


def request_inputs(request):
    require(request.get("schema") == SCHEMA + ".request", "Wrong sequential request schema")
    base = load(request["primary_config"])
    root, _ = d.verify_config(base)
    formation, parent = d._completed(base)
    require(base["trial_id"] == "o1" and base["policy"] == "ordinary" and root.candidate_id == RICH_ID
            and formation["status"] == "qualified" and parent.candidate_id == PARENT_ID
            and 11 + len(mapping_columns(parent.feature_mapping)) == 41,
            "Secondary recipient must be the exact first ordinary program, never a score-selected replacement")
    study, output = Path(request["study_dir"]).resolve(), Path(request["output_base"]).resolve()
    require(study.is_relative_to(b.REPO / "temp_content") and output.is_relative_to(b.REPO / "launch_runs")
            and study != Path(base["cohort_seal"]).parent.resolve()
            and not output.is_relative_to(Path(base["shared_dir"]).resolve()), "Secondary work needs separate namespaces")
    return base, formation, parent


def eligibility(request):
    base, formation, parent = request_inputs(request)
    spec = fresh.verify_spec(load(request["primary_repeat_spec"]))
    require(spec["reference_candidate_id"] == RICH_ID and spec["formation_seal"] == b.pin(base["cohort_seal"]), "Eligibility repeats changed the original recipient/cohort")
    sources = {row["candidate_id"]: row for row in spec["sources"]}
    require(PARENT_ID in sources, "Four-seed batch omits the fixed first ordinary program")
    folder = Path(spec["output_dir"])
    summary = load(folder / "summary.json") if (folder / "summary.json").is_file() else {}
    progress = load(folder / "progress.json") if (folder / "progress.json").is_file() else {}
    identity = dict(schema=SCHEMA + ".eligibility", fixed_trial="o1", parent_id=PARENT_ID, rich_reference_id=RICH_ID,
        primary_config=b.pin(request["primary_config"]), primary_formation=b.pin(Path(base["output_dir"]) / "formation_result.json"),
        repeat_spec=b.pin(request["primary_repeat_spec"]), rule="All four paired gains strictly >0; otherwise defer, no alternative recipient",
        recipient_selection_outcome_gated=True, learner_outcomes_to_new_experts=False)
    if (summary.get("status") != "complete" or summary.get("repeat_spec_id") != spec["repeat_spec_id"]
            or progress.get("status") != "completed" or progress.get("returncode") != 0 or progress.get("guard") is not None):
        return {**identity, "status": "pending", "reason": "Complete original repeat batch and successful supervision required"}
    refs = primary_references(sources[PARENT_ID], spec)
    rich = fresh.historical_reference(spec["reference"], b.checked(spec["historical_reference"]["spec"]))
    parent_job = load(b.checked(sources[PARENT_ID]["source_job"]))
    rich_job = load(b.checked(spec["reference"]["source_job"]))
    first, reference = b.ingest_result(parent_job), b.ingest_result(rich_job)
    parent_values = {155: first["value"], **{row["seed"]: row["value"] for row in refs["rows"]}}
    rich_values = {155: reference["value"], **{row["seed"]: row["value"] for row in rich["rows"]}}
    pairs = [dict(seed=seed, parent=parent_values[seed], rich=rich_values[seed], gain=parent_values[seed] - rich_values[seed]) for seed in (155, 156, 157, 158)]
    return {**identity, "status": positive_gate(pairs), "pairs": pairs, "parent_source": sources[PARENT_ID],
        "rich_source": spec["reference"], "parent_references": refs, "rich_references": rich,
        "repeat_summary": b.pin(folder / "summary.json"), "repeat_progress": b.pin(folder / "progress.json"),
        "limits": "Four fixed learner seeds on the same development cohort; not an unbiased recipient selection or new data replication."}


def prepare(request, request_path):
    base, _, parent = request_inputs(request)
    folder = Path(request["study_dir"])
    gate = eligibility(request)
    if gate["status"] == "pending":
        b.write_new(folder / "ELIGIBILITY_PENDING.json", gate)
        return dict(status="pending", reason=gate["reason"], new_API_calls=0, new_fits=0)
    gate = {**gate, "frozen_utc": datetime.now(timezone.utc).isoformat()}
    gate_path = folder / "ELIGIBILITY.json"
    if gate_path.exists():
        saved = load(gate_path)
        require({k: v for k, v in saved.items() if k != "frozen_utc"} == {k: v for k, v in gate.items() if k != "frozen_utc"}, "Frozen eligibility changed")
        gate = saved
    else:
        b.write_new(gate_path, gate)
    if gate["status"] != "eligible":
        return dict(status="defer", rule=gate["rule"], alternative_selected=False, new_API_calls=0, new_fits=0)
    shared = Path(base["shared_dir"])
    require((shared / "qual" / PARENT_ID[:16] / "qualification_receipt.json").is_file(), "Preparation only reuses an existing qualified parent; no new worker is allowed here")
    runtime = d.runtime_for({**base, "root_candidate": str(shared / "candidates" / (PARENT_ID + ".json")),
                             "output_dir": str(Path(request["output_base"]) / "preparation")})
    evidence = runtime.feature_evidence(parent)  # Existing qualification/statistics only.
    packet_path = folder / "PARENT_FEATURE_EVIDENCE.json"
    b.write_new(packet_path, dict(candidate_id=PARENT_ID, profile_sha256=b.file_hash(base["profile"]), evidence=[row.to_dict() for row in evidence]))
    old = load(base["source_freeze"])
    files = {row["path"]: b.pin(row["path"]) for row in old["files"]}
    for path in (Path(__file__), Path(__file__).with_name("sequential_discovery_repeats.py")):
        files[str(path.resolve())] = b.pin(path)
    freeze = folder / "SOURCE_FREEZE.json"
    b.write_new(freeze, dict(schema=SCHEMA + ".sources", files=list(files.values())))
    configs = []
    for trial in TRIALS:
        config = {**base, "trial_id": trial, "policy": "ordinary", "recipient_width": 41, "maximum_new_features": 4,
            "root_candidate": str(shared / "candidates" / (PARENT_ID + ".json")), "initial_evidence_packet": b.pin(packet_path),
            "cohort_trial_ids": list(TRIALS), "expected_auxiliary_trial_ids": [], "cohort_seal": str(folder / "COHORT_SEAL.json"),
            "source_freeze": str(freeze), "output_dir": str(Path(request["output_base"]) / trial),
            "sequential_eligibility": b.pin(gate_path), "sequential_request": b.pin(request_path)}
        path = folder / "configs" / (trial + ".json")
        b.write_new(path, config)
        check_config(config)
        configs.append(b.pin(path))
    b.write_new(folder / "PREPARED.json", dict(schema=SCHEMA + ".prepared", eligibility=b.pin(gate_path),
        configs=configs, evidence=b.pin(packet_path), source_freeze=b.pin(freeze), recipient_width=41,
        maximum_width=45, effective_mtry=6, outcomes_to_formation=False, new_API_calls=0, new_fits=0))
    return dict(status="prepared", configs=configs, recipient_id=PARENT_ID, new_API_calls=0, new_fits=0)


def check_config(config):
    gate = load(b.checked(config["sequential_eligibility"]))
    require(gate.get("status") == "eligible" and positive_gate(gate["pairs"]) == "eligible" and gate["parent_id"] == PARENT_ID,
            "No new formation/evaluation without the frozen four-seed eligibility")
    root, evidence = d.verify_config(config)
    require(root.candidate_id == PARENT_ID and config["recipient_width"] == 41 and config["maximum_new_features"] == 4
            and config["trial_id"] in TRIALS and tuple(config["cohort_trial_ids"]) == TRIALS
            and config.get("expected_auxiliary_trial_ids") == [] and config["policy"] == "ordinary",
            "Sequential scope/recipient/opportunity allowance changed")
    b.checked(config["sequential_request"])
    return root, evidence


def seal(request):
    folder = Path(request["study_dir"])
    configs = [load(folder / "configs" / (trial + ".json")) for trial in TRIALS]
    path = Path(configs[0]["cohort_seal"])
    if path.exists():
        for config in configs: d.verify_cohort_seal(config, path)
        return dict(status="already_sealed", seal=b.pin(path))
    rows, payloads = [], set()
    for config in configs:
        check_config(config)
        record, candidate = d._completed(config)
        require(record["status"] in TERMINAL and record["new_learner_fits"] == 0, "Every sequential attempt must be terminal and unscored")
        output = Path(config["output_dir"])
        require(not (output / "external_evaluation.json").exists(), "Sequential score already exists before formation seal")
        if candidate.candidate_id != PARENT_ID:
            evaluation = Path(config["shared_dir"]) / "eval" / candidate.candidate_id[:16]
            require(not (evaluation / "supervisor.started.json").exists() and not (evaluation / "result/learner_result.json").exists(),
                    "Sequential candidate evaluation began before all formations were frozen")
        payloads.add(load(output / "formation_manifest.json")["payload_sha256"])
        rows.append(dict(trial_id=config["trial_id"], policy="ordinary", status=record["status"],
            config=b.pin(folder / "configs" / (config["trial_id"] + ".json")), result=b.pin(output / "formation_result.json")))
    require(len(payloads) == 1, "Sequential fresh attempts received different inputs")
    record = dict(schema=d.SCHEMA + ".cohort-seal", all_formations_frozen=True, learner_outcomes_used=False,
        recipient_selection_outcome_gated=True, eligibility=configs[0]["sequential_eligibility"],
        recorded_utc=datetime.now(timezone.utc).isoformat(), implementation=b.pin(__file__), formations=rows, auxiliary_formations=[])
    b.write_new(path, record)
    for config in configs: d.verify_cohort_seal(config, path)
    return dict(status="sealed", seal=b.pin(path), attempts=3, failures_preserved=True)


def collect(request, output):
    folder = Path(request["study_dir"])
    gate = load(folder / "ELIGIBILITY.json")
    require(gate["status"] == "eligible", "No eligible sequential study")
    configs = [load(folder / "configs" / (trial + ".json")) for trial in TRIALS]
    seal_path = Path(configs[0]["cohort_seal"])
    for config in configs: check_config(config); d.verify_cohort_seal(config, seal_path)
    parent_job = load(b.checked(gate["parent_source"]["source_job"]))
    parent_outcome = b.ingest_result(parent_job)
    reference = dict(candidate_id=PARENT_ID, value=parent_outcome["value"], protocol_id=parent_job["protocol_id"],
                     source_job=gate["parent_source"]["source_job"], learner_result=gate["parent_source"]["learner_result"])
    rows = []
    for config in configs:
        record, candidate = d._completed(config)
        audit = load(b.checked(record["audit"]))
        width = 11 + len(mapping_columns(candidate.feature_mapping))
        require(41 <= width <= 45 and math.isqrt(width) == 6, "Sequential width/sampling count changed")
        score_path = Path(config["output_dir"]) / "external_evaluation.json"
        score = None
        if score_path.exists():
            external = load(score_path)
            require(external["formation_result"] == b.pin(Path(config["output_dir"]) / "formation_result.json"), "Sequential score belongs to another formation")
            score = collect_primary.score_record(config, candidate, external, seal_path, reference, gate["frozen_utc"])
            require(not score["new_physical_fit_in_this_pass"] or candidate.candidate_id != PARENT_ID, "Parent reference is reused, not a new secondary fit")
        failed = record["status"] not in {"qualified", "retain", "unresolved"}
        require(not failed or score is None, "A technical failure cannot be hidden as successful retention")
        review = audit["review"]
        rows.append(dict(trial_id=config["trial_id"], formation_status=record["status"], qualified=record["status"] == "qualified",
            selected_id=candidate.candidate_id, new_outputs=list(mapping_columns(candidate.feature_mapping))[30:], total_width=width, effective_mtry=6,
            review=review, repairs=audit["repairs"], technical_attempts=audit["attempts"], score=score,
            failure=failed, formation_result=b.pin(Path(config["output_dir"]) / "formation_result.json"), api_transports=collect_primary.transport_cost(config["output_dir"])))
    complete = all(row["score"] is not None or row["failure"] for row in rows)
    result = dict(schema=SCHEMA + ".collection", status="complete" if complete else "partial", eligibility=b.pin(folder / "ELIGIBILITY.json"),
        recipient_selection_outcome_gated=True, experts_outcome_free=True, independent_primary_policy_estimate=False,
        reference=reference, cohort_seal=b.pin(seal_path), attempts=3, rows=rows,
        physical_fits=collect_primary.unique_fit_accounting(rows), new_API_calls=0, new_learner_fits=0,
        limits=["Secondary conditional exploration on a fixed four-seed-eligible recipient; not an unbiased fresh-study replication.",
                "A new relationship within the same broad feature family can be a genuine complement; no family ban or winner formula is supplied."])
    b.write_new(Path(output) / "comparison.json", result)
    lines = ["# Sequential complement discovery", "", "The fixed first ordinary chromatic-context program was retained only after four positive paired learner gains. Three fresh ordinary experts then received its complete updated representation, without the selection scores or a family ban.", "",
             "| Attempt | Formation | Inputs | Conditional mIoU | Gain over updated recipient, points |", "| --- | --- | ---: | ---: | ---: |"]
    for row in rows:
        score = row["score"]
        lines.append("| " + row["trial_id"] + " | " + row["formation_status"] + " | " + str(row["total_width"]) + " | " +
                     (f"{100 * score['value']:.4f}% | {score['delta_miou_points']:+.4f}" if score else "not scored | —") + " |")
    lines += ["", "Every nomination, no-change and technical failure remains part of the three-attempt allowance. This is an adaptive secondary episode; the new experts themselves receive no task outcome. Broad family names alone do not establish redundancy or diversity.", ""]
    text = "\n".join(lines)
    path = Path(output) / "comparison.md"
    require(not path.exists() or path.read_text(encoding="utf-8") == text, "Use a new secondary collection snapshot")
    path.write_text(text, encoding="utf-8")
    return dict(status=result["status"], verified_new_fits=result["physical_fits"]["unique_new_physical_fits"], output=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--request", type=Path); inputs.add_argument("--config", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true"); modes.add_argument("--form", action="store_true")
    modes.add_argument("--seal", action="store_true"); modes.add_argument("--evaluate", action="store_true"); modes.add_argument("--collect", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    require((args.form or args.evaluate) == (args.config is not None), "Only formation/evaluation use an individual config")
    require(args.collect == (args.output_dir is not None), "Only collection publishes a snapshot directory")
    if args.config:
        config = load(args.config); check_config(config)
        result = d.form(config) if args.form else d.evaluate(config, config["cohort_seal"])
    else:
        request = load(args.request)
        if args.prepare: result = prepare(request, args.request)
        elif args.seal: result = seal(request)
        elif args.collect: result = collect(request, args.output_dir)
        else: result = dict(mode="plan", eligibility=eligibility(request), new_API_calls=0, new_fits=0)
    print(json.dumps(result, indent=2, ensure_ascii=True)); return 0


if __name__ == "__main__": raise SystemExit(main())

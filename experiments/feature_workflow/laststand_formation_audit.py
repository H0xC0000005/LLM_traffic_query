"""Describe formation decisions and information contracts without task outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/auto_prompting"))
from aprompt.laststand_generation import COMMON_CASE_FIELDS, validate_mapping_allowance


def record(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def bounded(value, limit=1400):
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text[:limit]


def candidate(path, variant, draw):
    path = Path(path)
    result = {"variant": variant, "draw": draw, "directory": str(path),
              "status": "not_reached", "plan_choices": []}
    if not path.exists():
        return result
    manifest_path = path / "FORMATION_MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result.update(manifest=record(manifest_path), base_columns=manifest.get("base_columns"),
                      current_task_outcomes_admitted=manifest.get("current_task_outcomes_admitted"),
                      historical_outcomes_admitted=manifest.get("historical_outcomes_admitted"))
    result["status"] = "phase12_complete" if (path / "COMPLETION.json").exists() else "partial"
    if result["status"] == "phase12_complete":
        result["completion"] = json.loads((path / "COMPLETION.json").read_text(encoding="utf-8"))
        try:
            result["allowance"] = validate_mapping_allowance(path / "expert_feature_mapping.yaml")
        except Exception as error:
            result["allowance_error"] = type(error).__name__
    topics = load_yaml(path / "final_topics.yaml") if (path / "final_topics.yaml").exists() else []
    result["topics"] = [{"expert_id": t["expert_id"], "relationship": t["aspect"],
                         "description": bounded(t["aspect_summary"])} for t in topics]
    plans = load_yaml(path / "expert_feature_plans.yaml") if (path / "expert_feature_plans.yaml").exists() else {}
    for expert_id, plan_record in plans.items():
        plan = plan_record.get("response", plan_record).get("feature_plan", {})
        contrast = plan.get("relationship_contrast")
        if not isinstance(contrast, dict):
            contrast = None
        result["plan_choices"].append({
            "expert_id": expert_id, "feature_family": plan.get("feature_family_name"),
            "measurement": bounded(plan.get("computation_strategy", "not found")),
            "declared_outputs": plan.get("expected_outputs", []),
            "intended_distinction": bounded(contrast.get("intended_distinction", "not found")) if contrast else "not found",
            "alternative_realization": bounded(contrast.get("alternative_realization", "not found")) if contrast else "not found",
            "choice_and_support": bounded(contrast.get("choice_and_support", "not found")) if contrast else "not found",
            "remaining_uncertainty": bounded(contrast.get("remaining_uncertainty", "not found")) if contrast else "not found",
            "contrast_record_present": contrast is not None,
            "declared_observables": plan.get("required_observables", []),
        })
    calls = path / "calls.jsonl"
    call_rows = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines() if line] if calls.exists() else []
    result["parsed_role_counts"] = dict(Counter(row.get("role") for row in call_rows))
    expert_topics = [row for row in call_rows if row.get("role") == "expert"]
    judges = [row for row in call_rows if row.get("role") == "judge"]
    result["topic_coordination"] = {
        "expert_topic_calls": len(expert_topics), "judge_calls": len(judges),
        "final_judge_no_overlap": judges[-1].get("parsed", {}).get("no_overlap") if judges else None,
        "topic_trajectory": [{"expert_id": row.get("expert_id"), "round": row.get("round_id"),
            "template": row.get("template_key"), "aspect": row.get("parsed", {}).get("aspect")}
            for row in expert_topics],
        "overlap_trajectory": [{"round": row.get("round_id"),
            "no_overlap": row.get("parsed", {}).get("no_overlap"),
            "clusters": [{"relationship": cluster.get("cluster_name"),
                          "members": [member.get("expert_id") for member in cluster.get("members", [])]}
                         for cluster in row.get("parsed", {}).get("clusters", [])]}
            for row in judges],
        "interpretation": "These are the ordinary judge's recorded overlap decisions, not proof of useful diversity."}
    if (path / "admitted_cases.json").exists():
        cases = json.loads((path / "admitted_cases.json").read_text(encoding="utf-8"))
        result["case_contract"] = {
            "case_ids": [c["case_id"] for c in cases["cases"]],
            "common_case_hash": sha256(json.dumps(
                [{key: c[key] for key in COMMON_CASE_FIELDS} for c in cases["cases"]],
                sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "outcome_fields_present": ["outcome" in c for c in cases["cases"]],
            "declared_outcomes_admitted": cases.get("outcomes_admitted"),
            "cutoff_utc": cases.get("cutoff_utc")}
        text = json.dumps(plans, ensure_ascii=False)
        result["explicit_case_ids_in_plans"] = sorted(set(re.findall(r"case_\d+", text)))
        result["case_use_interpretation"] = (
            "Specific case IDs are cited; inspect the recorded measurement choices for substantive use."
            if result["explicit_case_ids_in_plans"] else
            "Explicit case IDs not found; actual influence is unresolved, not proven absent.")
    return result


def audit(study):
    study = Path(study).resolve()
    frozen = json.loads((study / "GENERATION_FREEZE.json").read_text(encoding="utf-8"))
    overrides = {}
    for path in sorted(study.glob("GENERATION_RESUME_MAP_*.json")):
        overrides.update(json.loads(path.read_text(encoding="utf-8")))
    candidates = []
    for job in frozen["schedule"]:
        selected = overrides.get(job["job_id"], {}).get("output_dir", job["output_dir"])
        candidates.append(candidate(selected, job["variant"], job["draw"]))
    case_pairs = []
    for draw in (1, 2, 3):
        semantic = next(c for c in candidates if c["variant"] == "semantic_cases" and c["draw"] == draw)
        outcome = next(c for c in candidates if c["variant"] == "outcome_cases" and c["draw"] == draw)
        left, right = semantic.get("case_contract"), outcome.get("case_contract")
        case_pairs.append({"draw": draw, "status": "unresolved" if not left or not right else
            "matched_common_context" if left["common_case_hash"] == right["common_case_hash"]
            and not any(left["outcome_fields_present"]) and all(right["outcome_fields_present"])
            else "contract_mismatch"})
    attempts = []
    response_ids = set()
    for directory in sorted((study / "formation").glob("*/draw_*")):
        if not directory.is_dir():
            continue
        failures = []
        for path in sorted((directory / "transport").glob("*_transport_failure.json")):
            failure = json.loads(path.read_text(encoding="utf-8"))
            failures.append({"receipt": record(path), "error_type": failure.get("error_type")})
        replays = 0
        for path in (directory / "transport").glob("*_response.json"):
            response = json.loads(path.read_text(encoding="utf-8"))
            replays += bool(response.get("replayed_from"))
            if response.get("response_id"):
                response_ids.add(response["response_id"])
        attempts.append({"directory": str(directory),
                         "phase12_complete": (directory / "COMPLETION.json").exists(),
                         "transport_failures": failures, "replayed_responses": replays})
    completed = [c for c in candidates if c["status"] == "phase12_complete"]
    return {"schema_version": "laststand.formation-hypothesis-audit.v1",
        "scope": "No new-candidate learner utility, target labels or predictions read; descriptive plan/code lineage and the explicitly frozen historical case context only.",
        "key_conclusion": ("All twelve complete definitions are available for examining actual decisions."
                           if len(completed) == 12 else
                           f"Formation is incomplete: {len(completed)} of twelve definitions are complete."),
        "hypotheses": {
            "formation_choices": {
                "question": "Did contrast reasoning change the relationships and measurements experts chose?",
                "evidence": "Candidate plan_choices expose actual measurement and contrast text by expert.",
                "interpretation": "Different fresh draws are not paired causal edits; contrast-field presence alone is schema compliance, not a demonstrated improvement."},
            "frozen_experience": {
                "question": "Are case descriptions matched, with outcomes admitted only to the declared recipe?",
                "case_pairs": case_pairs,
                "interpretation": "Case admission is checkable; actual useful transfer remains unresolved without the later comparison."},
            "complete_generation": {
                "question": "Were complete supplementary designs formed from base11 rather than a rich parent?",
                "declared_base11_all_started": all(c.get("base_columns") == 11 for c in candidates if c["status"] != "not_reached"),
                "interpretation": "The neutral full orchestrator has no inherited parent argument. Runtime feature/support correctness requires separate qualification."},
            "observation_and_composition": {
                "question": "Are references, support and cache assumptions explicit, and within the compact allowance?",
                "interpretation": "Read declared_observables and choice_and_support with the eventual runtime checks. No semantic or cache validity is certified by prose alone."}},
        "completed_definitions": len(completed), "planned_definitions": 12,
        "unique_provider_response_ids": len(response_ids),
        "response_id_scope": "Retained generation transport receipts, deduplicated across replay copies; use the shared API ledger for all accounted calls and uncertain failures.",
        "candidates": candidates, "technical_attempt_lineage": attempts,
        "source_records": [record(study / "GENERATION_FREEZE.json"), record(Path(__file__))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.study_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"completed_definitions": result["completed_definitions"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()

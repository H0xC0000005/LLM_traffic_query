"""Seal six terminal discovery formations and one terminal matched-C branch.

This metadata-only barrier does not open new learner outcomes. It refuses a new
candidate's evaluation-start or result files, and preserves failures in place.
Existing archived recipient evidence is allowed because it was fixed beforehand.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban import discovery_study as d
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, content_hash
from tests.auto_prompting.aprompt.urban_realization import mapping_columns

TRIALS = ("o1", "c1", "o2", "c2", "o3", "c3")
RECIPIENT_ID = "6da7ae847a6cc686df98c6d1fc238dcf84fb4c8d32ff5386a3cc3bd41b9a2554"
TERMINAL_STATUSES = {"qualified", "retain", "unresolved", "nomination_failed", "realization_failed", "unqualified"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def assert_no_started_evaluation(config, candidate_id, *, extra_output=None):
    """Check existence only; never open a score or learner result."""
    paths = [Path(config["output_dir"]) / "external_evaluation.json"]
    if extra_output is not None:
        paths.append(Path(extra_output) / "external_evaluation.json")
    if candidate_id != RECIPIENT_ID:
        folder = Path(config["shared_dir"]) / "eval" / candidate_id[:16]
        paths += [folder / "supervisor.started.json", folder / "result/learner_result.json", folder / "admitted_outcome.json"]
    for path in paths:
        require(not path.exists(), "Cannot create a prospective formation seal after evaluation started: " + str(path))
    return [dict(path=str(path), existed_before_seal=False) for path in paths]


def verify_auxiliary(path, ordinary_config, ordinary_formation, parent, evidence):
    """Accept only a terminal exact-question result or explicit technical failure."""
    path = Path(path).resolve(strict=True)
    result = load(path)
    require(result.get("new_learner_fits") == 0, "Construction receipt includes a learner fit")
    schema = result.get("schema")
    contract_path = path.parent / "contract.json"
    contract = load(contract_path)
    require(result.get("contract_hash") == content_hash(contract) and contract.get("parent_id") == RECIPIENT_ID,
            "Construction receipt changed its frozen contract or recipient")
    ordinary_audit = load(b.checked(ordinary_formation["audit"]))
    request = d.nomination_request(parent, ordinary_audit["review"], evidence)
    expected_question = content_hash(request.proposal.generation_view())
    require(contract["incoming_question_hash"] == expected_question and contract["new_learner_fits"] == 0,
            "Construction did not keep the exact first ordinary incoming question")
    if schema == "semanticurban.matched-discovery-construction.v1.failure":
        require(isinstance(result.get("construction_receipt"), dict), "Technical failure needs its explicit construction receipt")
        return dict(trial_id="matched-C", receipt=b.pin(path), status="technical_failure", selected_id=None,
                    incoming_question_hash=expected_question), []
    require(schema == "semanticurban.matched-discovery-construction.v1.result", "Unrecognized terminal construction record")
    receipt = result["construction_receipt"]
    require(receipt["incoming_question_hash"] == expected_question, "Construction completion changed the question")
    candidate = CandidateArtifact.load(path.parent / "selected_candidate.json")
    require(candidate.candidate_id == result["selected_id"] and result["parent_id"] == RECIPIENT_ID, "Selected C artifact differs")
    width = 11 + len(mapping_columns(candidate.feature_mapping))
    require(37 <= width <= 41 and math.isqrt(width) == 6, "Construction violates the common width/sampling allowance")
    # The helper's output layout is <trial>/matched_construction/<episode>/result.
    extra_output = path.parent.parent.parent
    checked = assert_no_started_evaluation(ordinary_config, candidate.candidate_id, extra_output=extra_output)
    return dict(trial_id="matched-C", receipt=b.pin(path), status=receipt.get("classification", "unknown"),
                selected_id=candidate.candidate_id, incoming_question_hash=expected_question), checked


def build(study_dir, construction_receipt):
    study_dir = Path(study_dir).resolve()
    configs, formations, selected = {}, {}, {}
    payloads, roots, checks = set(), set(), []
    for trial in TRIALS:
        path = study_dir / "configs" / (trial + ".json")
        config = load(path)
        parent, evidence = d.verify_config(config)
        require(config["trial_id"] == trial and config["policy"] == ("ordinary" if trial.startswith("o") else "coverage"), "Planned trial/policy differs")
        require(parent.candidate_id == RECIPIENT_ID and config["recipient_width"] == 37 and config["maximum_new_features"] == 4
                and tuple(config["cohort_trial_ids"]) == TRIALS and config["expected_auxiliary_trial_ids"] == ["matched-C"], "Discovery contract differs")
        result, candidate = d._completed(config)
        require(result["status"] in TERMINAL_STATUSES and result["new_learner_fits"] == 0 and result["evaluated"] is False,
                "Formation is not terminal and outcome-free")
        manifest = load(Path(config["output_dir"]) / "formation_manifest.json")
        require(manifest["identity"] == d.identity(config) and manifest["learner_outcomes_to_formation"] is False
                and manifest["maximum_nomination_calls"] == 1 and manifest["maximum_technical_repairs"] == 1,
                "Prospective formation manifest changed")
        roots.add(result["root_id"])
        payloads.add(manifest["payload_sha256"])
        width = 11 + len(mapping_columns(candidate.feature_mapping))
        require(37 <= width <= 41 and math.isqrt(width) == 6, "Frozen selection changes common sampling count")
        checks += assert_no_started_evaluation(config, candidate.candidate_id)
        configs[trial], formations[trial], selected[trial] = config, result, candidate
    require(roots == {RECIPIENT_ID} and len(payloads) == 1, "Supplied information or recipient differs between policies")
    seal_paths = {str(Path(config["cohort_seal"]).resolve()) for config in configs.values()}
    require(len(seal_paths) == 1, "Configs name different barrier files")
    parent, evidence = d.verify_config(configs["o1"])
    auxiliary, extra_checks = verify_auxiliary(construction_receipt, configs["o1"], formations["o1"], parent, evidence)
    checks += extra_checks
    seal = dict(schema=d.SCHEMA + ".cohort-seal", all_formations_frozen=True, learner_outcomes_used=False,
        recorded_utc=datetime.now(timezone.utc).isoformat(), implementation=b.pin(__file__),
        supplied_payload_sha256=next(iter(payloads)), recipient_id=RECIPIENT_ID,
        formations=[dict(trial_id=trial, policy=configs[trial]["policy"], status=formations[trial]["status"],
                         config=b.pin(study_dir / "configs" / (trial + ".json")),
                         result=b.pin(Path(configs[trial]["output_dir"]) / "formation_result.json")) for trial in TRIALS],
        auxiliary_formations=[auxiliary], pre_score_existence_checks=checks,
        failures_preserved=True, technical_failure_is_not_empirical_no_gain=True)
    return seal, Path(next(iter(seal_paths))), configs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--construction-receipt", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    # A completed barrier is reusable after scoring; never rewrite its timestamp.
    first = load(args.study_dir / "configs/o1.json")
    existing_path = Path(first["cohort_seal"])
    if existing_path.is_file():
        existing = d.verify_cohort_seal(first, existing_path)
        require(existing["auxiliary_formations"][0]["receipt"] == b.pin(args.construction_receipt), "Existing seal names a different construction result")
        print(json.dumps(dict(status="already_sealed", seal=b.pin(existing_path)), indent=2))
        return 0
    seal, path, configs = build(args.study_dir, args.construction_receipt)
    if args.write:
        b.write_new(path, seal)
        for config in configs.values():
            d.verify_cohort_seal(config, path)
    print(json.dumps(dict(status="sealed" if args.write else "ready_to_seal", path=str(path), primary_formations=6,
        terminal_construction=seal["auxiliary_formations"][0]["status"], failures_preserved=True, learner_outcomes_opened=False), indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())

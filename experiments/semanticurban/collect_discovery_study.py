"""Collect frozen discovery formations and saved RF evidence; never run a worker.

The complete outcome-free formation seal is verified before any new score file
is opened. Costs distinguish physical fits, reused results, known API accounting
and uncertain reservations. The collector does not select another proposal.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban import discovery_study as d
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, content_hash
from tests.auto_prompting.aprompt.urban_realization import mapping_columns

SCHEMA = "semanticurban.fresh-discovery-collection.v1"
TRIALS = ("o1", "c1", "o2", "c2", "o3", "c3")
RECIPIENT_ID = "6da7ae847a6cc686df98c6d1fc238dcf84fb4c8d32ff5386a3cc3bd41b9a2554"
RECIPIENT_VALUE = 0.24492778643197505


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Timestamp requires a timezone")
    return result.astimezone(timezone.utc)


def mean(values):
    return statistics.mean(values) if values else None


def api_accounting(path):
    ledger = load(path)
    requests = ledger["requests"]
    require(all(type(row.get("accounted_usd")) in (int, float) and math.isfinite(row["accounted_usd"])
                and row["accounted_usd"] >= 0 for row in requests), "API accounting is nonfinite or negative")
    known = [row for row in requests if row["status"] == "completed"]
    uncertain = [row for row in requests if row["status"] != "completed"]
    return dict(ledger=b.pin(path), requests=len(requests), statuses=dict(Counter(row["status"] for row in requests)),
        known_completed_requests=len(known), known_accounted_usd=sum(row["accounted_usd"] for row in known),
        uncertain_or_pending_requests=len(uncertain), uncertain_or_pending_reserved_usd=sum(row["accounted_usd"] for row in uncertain),
        conservative_committed_usd=sum(row["accounted_usd"] for row in requests), limit_usd=ledger["limit_usd"],
        input_tokens=sum(row.get("usage", {}).get("input_tokens", 0) for row in known),
        output_tokens=sum(row.get("usage", {}).get("output_tokens", 0) for row in known),
        interpretation="Local conservative accounting; uncertain reservations are not observed billing or a provider balance.")


def transport_cost(folder):
    paths = sorted((Path(folder) / "api").rglob("*_response.json")) if (Path(folder) / "api").exists() else []
    responses = [(path, load(path)) for path in paths if path.parent.name == "transport"]
    failures = [(path, load(path)) for path in sorted((Path(folder) / "api").rglob("*_transport_failure.json"))] if (Path(folder) / "api").exists() else []
    return dict(completed_transport_calls=len(responses), failed_transport_calls=len(failures),
        completed_transport_seconds=sum(row.get("elapsed_seconds", 0) for _, row in responses),
        failed_transport_seconds=sum(row.get("elapsed_seconds", 0) for _, row in failures),
        input_tokens=sum((row.get("usage") or {}).get("input_tokens", 0) for _, row in responses),
        output_tokens=sum((row.get("usage") or {}).get("output_tokens", 0) for _, row in responses),
        completed_response_ids=[row.get("response_id") for _, row in responses],
        failure_types=dict(Counter(row.get("error_type", "unknown") for _, row in failures)),
        timing_scope="Summed request elapsed time, not parallel-study wall time.")


def read_cohort(study_dir):
    """The barrier is deliberately checked before calling any score reader."""
    study_dir = Path(study_dir)
    configs, formations, candidates = {}, {}, {}
    for trial in TRIALS:
        path = study_dir / "configs" / (trial + ".json")
        config = load(path)
        root, _ = d.verify_config(config)
        require(config["trial_id"] == trial and config["policy"] == ("ordinary" if trial.startswith("o") else "coverage"), "Planned attempt identity/policy changed")
        require(root.candidate_id == RECIPIENT_ID and config["recipient_width"] == 37
                and config["maximum_new_features"] == 4 and tuple(config["cohort_trial_ids"]) == TRIALS,
                "Recipient or common opportunity limit differs")
        formation, selected = d._completed(config)
        configs[trial], formations[trial], candidates[trial] = config, formation, selected
    seal_paths = {str(Path(config["cohort_seal"]).resolve()) for config in configs.values()}
    require(len(seal_paths) == 1, "Attempt configs point to different formation barriers")
    seal_path = Path(next(iter(seal_paths)))
    seals = [d.verify_cohort_seal(config, seal_path) for config in configs.values()]
    require(all(seal == seals[0] for seal in seals), "Formation seal differs between attempts")
    return configs, formations, candidates, seals[0], seal_path


def reference(config):
    job_path = Path(config["shared_dir"]) / "eval" / (RECIPIENT_ID[:16] + ".job.json")
    job = load(job_path)
    result = b.ingest_result(job)
    require(job["candidate_id"] == RECIPIENT_ID and result["value"] == RECIPIENT_VALUE
            and job["n_fit"] == 420000 and job["n_dev"] == 247827, "Exact reused recipient result differs")
    return dict(candidate_id=RECIPIENT_ID, value=RECIPIENT_VALUE, total_predictors=37, effective_mtry=6,
                protocol_id=job["protocol_id"], job=b.pin(job_path),
                learner_result=b.pin(Path(job["output_dir"]) / "learner_result.json"), reused_reference=True)


def score_record(config, candidate, external, seal_path, ref, start_utc):
    require(external.get("feedback_to_formation") is False and external.get("cohort_seal") == b.pin(seal_path), "Score record changes the sealed information policy")
    outcome = external["outcome"]
    job_path = Path(config["shared_dir"]) / "eval" / (candidate.candidate_id[:16] + ".job.json")
    job = load(job_path)
    actual = b.ingest_result(job)
    require(outcome == actual and outcome["candidate_id"] == candidate.candidate_id and outcome["protocol_id"] == ref["protocol_id"],
            "External outcome differs from saved model/confusion/protocol")
    require(job["learner_params"]["n_estimators"] == 32 and job["learner_params"]["random_state"] == 155
            and job["learner_params"]["n_jobs"] == 1 and job["learner_params"]["max_features"] == "sqrt", "Primary RF settings differ")
    progress_path = Path(job["output_dir"]).parent / "progress.json"
    progress = load(progress_path)
    require(progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None, "Saved evaluation worker is incomplete")
    started_path = Path(job["output_dir"]).parent / "supervisor.started.json"
    started = load(started_path)
    created = utc(started["created_utc"])
    new_fit = bool(outcome["costs"]["physical_new_learner_fits"] and created >= utc(start_utc))
    require(not new_fit or candidate.candidate_id != RECIPIENT_ID, "Reused recipient cannot count as a new study fit")
    return dict(value=outcome["value"], delta_miou_points=100 * (outcome["value"] - ref["value"]),
                evaluation_id=outcome["evaluation_id"], candidate_id=candidate.candidate_id,
                new_physical_fit_in_this_pass=new_fit, costs=outcome["costs"],
                source_job=b.pin(job_path), learner_result=b.pin(Path(job["output_dir"]) / "learner_result.json"),
                supervisor_progress=b.pin(progress_path), supervisor_started=b.pin(started_path))


def primary_row(config, formation, candidate, seal_path, ref, start_utc):
    folder = Path(config["output_dir"])
    audit = load(b.checked(formation["audit"]))
    review = audit["review"]
    names = mapping_columns(candidate.feature_mapping)
    width = 11 + len(names)
    require(37 <= width <= 41 and math.isqrt(width) == 6, "Width or effective sampling count differs")
    external_path = folder / "external_evaluation.json"
    score = None
    if external_path.exists():
        external = load(external_path)
        require(external.get("formation_result") == b.pin(folder / "formation_result.json"), "Score is attached to another formation")
        score = score_record(config, candidate, external, seal_path, ref, start_utc)
    status = formation["status"]
    if status == "qualified":
        usefulness = "single_seed_gain" if score and score["delta_miou_points"] > 0 else "single_seed_no_gain" if score else "not_yet_evaluated"
    elif status in {"retain", "unresolved"}:
        usefulness = "unchanged_recipient"
    else:
        require(score is None, "Failed realization cannot be disguised as a successful retained evaluation")
        usefulness = "technical_or_contract_failure"
    relation = review.get("relation") if isinstance(review, dict) else None
    return dict(trial_id=config["trial_id"], policy=config["policy"], formation_status=status, usefulness=usefulness,
        nomination_action=review.get("action") if isinstance(review, dict) else None,
        relation_name=relation.get("name") if relation else None, nominated_question=relation.get("question") if relation else None,
        prospective_reasoning=review.get("reasoning", []) if isinstance(review, dict) else [],
        recipient_dependence=relation.get("recipient_dependence") if relation else None,
        nomination_opportunities_used=1, technical_repairs=audit["repairs"], technical_attempt_records=audit["attempts"],
        qualified=status == "qualified", total_predictors=width, new_predictors=width - 37, effective_mtry=math.isqrt(width),
        selected_id=candidate.candidate_id, transformation_id=candidate.transformation_id,
        changed_from_recipient=candidate.candidate_id != RECIPIENT_ID, output_names=list(names),
        formation_result=b.pin(folder / "formation_result.json"), formation_audit=formation["audit"],
        score=score, api_transports=transport_cost(folder))


def summarize_policies(rows):
    summaries = {}
    for policy in ("ordinary", "coverage"):
        selected = [row for row in rows if row["policy"] == policy]
        require(len(selected) == 3, "Each policy needs exactly three attempted generation episodes")
        scored = [row for row in selected if row["score"] is not None]
        changed_scored = [row for row in scored if row["changed_from_recipient"]]
        deltas = [row["score"]["delta_miou_points"] for row in scored]
        summaries[policy] = dict(attempts=3, qualified=sum(row["qualified"] for row in selected),
            failed=sum(row["usefulness"] == "technical_or_contract_failure" for row in selected),
            unchanged=sum(row["formation_status"] in {"retain", "unresolved"} for row in selected),
            scored=len(scored), changed_scored=len(changed_scored), positive_changes=sum(value > 0 for value in deltas),
            positive_changes_denominator_all_attempts=3, mean_delta_points_among_scored=mean(deltas),
            delta_points_among_scored=deltas, unique_frozen_transformations=len({row["transformation_id"] for row in selected}),
            limits="Three fresh isolated contexts per policy, not statistically independent guaranteed samples; learner seed155 only.")
    return summaries


def unique_fit_accounting(rows):
    unique = {}
    for row in rows:
        score = row.get("score")
        if score:
            previous = unique.setdefault(score["evaluation_id"], score)
            require(previous == score, "One evaluation identity has inconsistent saved evidence")
    new = [score for score in unique.values() if score["new_physical_fit_in_this_pass"]]
    return dict(unique_scored_evaluations=len(unique), unique_new_physical_fits=len(new),
        evaluations=[dict(evaluation_id=score["evaluation_id"], candidate_id=score["candidate_id"], new_fit=score["new_physical_fit_in_this_pass"],
                          learner_result=score["learner_result"]) for score in unique.values()],
        new_fit_costs={key: sum(score["costs"].get(key, 0) for score in new)
                      for key in ("preparation_seconds", "fit_seconds", "scoring_seconds", "model_artifact_seconds", "elapsed_seconds")})


def construction_row(configs, formations, seal, seal_path, ref, start_utc, score_path=None):
    auxiliary = seal["auxiliary_formations"]
    require(len(auxiliary) == 1 and auxiliary[0]["trial_id"] == "matched-C", "Unexpected construction branch")
    path = b.checked(auxiliary[0]["receipt"])
    result = load(path)
    schema = result.get("schema", "")
    if schema.endswith(".failure"):
        return dict(trial_id="matched-C", formation_status="technical_failure", result=auxiliary[0]["receipt"], score=None,
                    interpretation="Technical nonrealization, not an empirical failure of the semantic idea.")
    require(schema == "semanticurban.matched-discovery-construction.v1.result", "Unknown construction receipt schema")
    parent, evidence = d.verify_config(configs["o1"])
    ordinary_audit = load(b.checked(formations["o1"]["audit"]))
    request = d.nomination_request(parent, ordinary_audit["review"], evidence)
    receipt = result["construction_receipt"]
    require(receipt["incoming_question_hash"] == content_hash(request.proposal.generation_view())
            and result["parent_id"] == RECIPIENT_ID and result["new_learner_fits"] == 0, "Construction does not share the exact incoming question/recipient")
    candidate = CandidateArtifact.load(path.parent / "selected_candidate.json")
    require(candidate.candidate_id == result["selected_id"], "Construction selected artifact differs")
    width = 11 + len(mapping_columns(candidate.feature_mapping))
    require(37 <= width <= 41 and math.isqrt(width) == 6, "Construction sampling/width contract differs")
    score = None
    if score_path is not None:
        external = load(score_path)
        require(external.get("construction_result") == auxiliary[0]["receipt"], "Construction score belongs to another frozen result")
        score = score_record(configs["o1"], candidate, external, seal_path, ref, start_utc)
    return dict(trial_id="matched-C", formation_status=receipt.get("classification", "unknown"),
        selected_id=candidate.candidate_id, changed_from_recipient=result["changed"], total_predictors=width, effective_mtry=6,
        incoming_question_hash=receipt["incoming_question_hash"], ordinary_comparator="o1", result=auxiliary[0]["receipt"],
        construction_receipt=receipt, score=score,
        limits="One preselected incoming question; larger reasoning/probe budget; no replicated component-effect or free-cost advantage.")


def completion(rows, construction):
    primary_complete = all(row["score"] is not None or row["usefulness"] == "technical_or_contract_failure" for row in rows)
    construction_complete = (construction.get("score") is not None or construction["formation_status"] == "technical_failure"
                             or construction.get("changed_from_recipient") is False)
    return dict(primary_complete=primary_complete, construction_evaluation_complete=construction_complete,
                status="complete" if primary_complete and construction_complete else "partial")


def collect(study_dir, ledger, *, construction_score=None):
    configs, formations, candidates, seal, seal_path = read_cohort(study_dir)
    # No saved outcome is read before the preceding complete-cohort verification.
    authorization = load(Path(study_dir) / "authorization.json")
    start = authorization["observed_start_utc"]
    ref = reference(configs["o1"])
    rows = [primary_row(configs[t], formations[t], candidates[t], seal_path, ref, start) for t in TRIALS]
    extra = construction_row(configs, formations, seal, seal_path, ref, start, construction_score)
    all_scored = rows + [extra]
    completeness = completion(rows, extra)
    return dict(schema=SCHEMA, **completeness, recorded_utc=datetime.now(timezone.utc).isoformat(), collector=b.pin(__file__),
        authorization=b.pin(Path(study_dir) / "authorization.json"), cohort_seal=b.pin(seal_path), reference=ref,
        primary_rows=rows, policy_summary=summarize_policies(rows), matched_construction=extra,
        physical_fits=unique_fit_accounting(all_scored), api_accounting=api_accounting(ledger),
        hypothesis_scope=dict(H1="Observed conditional gains and comparative fresh-nomination behavior, not universal coverage sufficiency.",
            H2="Matched construction has the same incoming relationship; one branch cannot establish a general component advantage.",
            H3="Three generation contexts per policy; repeated learners on one artifact would answer a different question."),
        limits=["Development-only, single primary learner seed; no held-out scene generalization or significance claim.",
            "All attempted nominations remain in the denominator; technical failures are not imputed utility zero.",
            "Formation API time and candidate preparation/fit/scoring costs are distinct; no controlled search-efficiency claim.",
            "Qualification-only candidate policy; full new-candidate statistical-review integration remains unfinished."])


def markdown(result):
    rows = result["primary_rows"]
    lines = ["# Fresh feature discovery: saved-evidence comparison", "", "**Purpose.** Test whether experts can repeatedly find useful complements for the same rich Urban recipient, rather than merely produce technically valid additions.", "",
        "**Status.** " + result["status"] + ". All primary formations and the matched construction branch were sealed before these saved scores were collected.", "",
        "**Matched conditions.** 420,000 training /247,827 validation queries, RF32, seed155, unchanged rich37 recipient, six split candidates for every allowed width. Recipient mIoU: **24.4928%**.", "",
        "| Attempt | Nomination | Formation | Inputs | Development mIoU | Change, points |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in rows:
        score = row["score"]
        value = f"{100 * score['value']:.4f}%" if score else "not scored"
        delta = f"{score['delta_miou_points']:+.4f}" if score else "—"
        name = (row["relation_name"] or "no qualified nomination").replace("|", "/").replace("\n", " ")
        lines.append(f"| {row['trial_id']} ({row['policy']}) | {name} | {row['formation_status']} | {row['total_predictors']} | {value} | {delta} |")
    lines += ["", "**What these attempts establish.**"]
    for policy, summary in result["policy_summary"].items():
        avg = f"{summary['mean_delta_points_among_scored']:+.4f}" if summary["mean_delta_points_among_scored"] is not None else "unavailable"
        lines.append(f"- {policy.capitalize()}: {summary['qualified']}/3 qualified, {summary['scored']}/3 scored, {summary['positive_changes']}/3 attempts produced a positive observed change; mean change among scored representations {avg} points. {summary['failed']} failed technical/contract attempts remain recorded.")
    extra = result["matched_construction"]
    score = extra.get("score")
    lines += ["", "**Matched explicit construction.** " + extra["formation_status"] + ". " +
        (f"Its frozen representation scored {100 * score['value']:.4f}% ({score['delta_miou_points']:+.4f} points against the recipient)." if score else "Its task utility is not scored in this collection.") +
        " This is one shared incoming question, with additional reasoning/probe cost; it is not a general isolated component-effect estimate.", "",
        "**Cost and interpretation.** " + str(result["physical_fits"]["unique_new_physical_fits"]) + " unique new physical fits are verified. API accounting records $" +
        f"{result['api_accounting']['known_accounted_usd']:.4f}" + " in completed known usage and $" +
        f"{result['api_accounting']['uncertain_or_pending_reserved_usd']:.4f}" + " in uncertain/pending reservations. Reservations are not observed billing. Training, preparation and request elapsed costs are retained separately in the JSON.", "",
        "**Limits.** Three fresh generation contexts per policy are distinct from learner-seed repetition. Semantic plausibility, qualification and net utility remain separate. These same-cohort results do not establish generalization, significance, autonomous reliability at scale or comparative search efficiency.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--construction-score", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = collect(args.study_dir, args.ledger, construction_score=args.construction_score)
    b.write_new(args.output_dir / "comparison.json", result)
    path = args.output_dir / "comparison.md"
    content = markdown(result).encode("utf-8")
    if path.exists():
        require(path.read_bytes() == content, "Existing collection narrative differs; use a new snapshot directory")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(json.dumps(dict(status=result["status"], primary_attempts=6, new_physical_fits=result["physical_fits"]["unique_new_physical_fits"],
                          json=str(args.output_dir / "comparison.json"), markdown=str(path)), indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())

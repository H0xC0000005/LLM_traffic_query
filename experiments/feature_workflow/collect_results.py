"""Read saved module-study results; never run features, predictions, APIs or fits.

Completed jobs use the existing bridge's strict source/environment/statistics
validation. Its interpreter probe reads package metadata only. No diagnostics or
row-level prediction artifact is opened. Each collection is a fresh snapshot.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path

from experiments.ashrae import development_feedback as bridge
from tests.auto_prompting.aprompt.candidate_realization import mapping_columns, safe_bundle_path
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, plain

ROOT = Path(__file__).resolve().parents[2]
BASE_COLUMNS = ("meter", "primary_use", "square_feet", "floor_count", "air_temperature", "cloud_coverage",
    "dew_temperature", "precip_depth_1_hr", "sea_level_pressure", "wind_direction", "wind_speed",
    "hour_sin", "hour_cos", "dayofweek", "doy_sin", "doy_cos", "is_weekend", "is_na_holiday", "is_eu_holiday",
    "is_holiday_any", "is_business_hours", "CDH_18C", "HDH_18C", "is_hot_24C", "is_cold_10C",
    "dewpoint_depression", "log_sqft", "year_built_clipped")
ROWS = dict(inner_fit=13487272, early_stop=776650, fit=14263922, score=2494235)
LEARNER = dict(learning_rate=0.05, num_leaves=63, max_depth=-1, min_data_in_leaf=500,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    max_bin=255, seed=155, num_threads=0, n_estimators=12000,
    early_stopping_rounds=200, early_stopping_min_delta=0.001)
WINDOWS = dict(inner_fit=["2016-01-01T00:00:00", "2016-09-13T00:00:00"],
    early_stop=["2016-09-13T00:00:00", "2016-09-27T00:00:00"],
    fit=["2016-01-01T00:00:00", "2016-09-27T00:00:00"], score=["2016-09-27T00:00:00", "2016-11-11T00:00:00"])
RECIPES = {"revision": (False, True), "construction": (True, False), "combined": (True, True)}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def within(path, root):
    path = Path(path).resolve()
    require(path.is_relative_to(root), "Artifact path escapes the selected study: " + str(path))
    return path


def candidate_info(path, study):
    path = within(path, study)
    candidate = CandidateArtifact.load(path)
    folder = within(candidate.provenance["artifact_dir"], study)
    for name, source in candidate.code.items():
        file = within(folder / safe_bundle_path(name), folder)
        require(file.read_bytes() == source.encode("utf-8"), "Candidate source differs from its manifest")
    mapping = load(folder / "feature_mapping.json")
    require(mapping == plain(candidate.feature_mapping)["blocks"], "Candidate mapping differs from its manifest")
    require(load(folder / "runtime_context_bindings.json") == plain(candidate.runtime_bindings),
            "Candidate bindings differ from its manifest")
    names = mapping_columns(mapping)
    return dict(candidate_id=candidate.candidate_id, transformation_id=candidate.transformation_id,
                candidate_manifest=str(path), engineered_dimensions=len(names), learner_dimensions=28 + len(names),
                feature_names=list(names), artifact_dir=str(folder), profile_id=candidate.profile_id,
                task_id=candidate.task_id)


def validate_job(job, path, study):
    require(job.get("job_sha256") == bridge._digest({k:v for k,v in job.items() if k != "job_sha256"}),
            "Frozen job digest differs: " + str(path))
    require(job.get("schema_version") == "ashrae.development_job.v1" and job.get("stage") == "fit"
            and job.get("split") == "development" and job.get("arm") == "base_plus", "Unexpected job contract")
    require(job.get("expected_rows") == ROWS and job["plan"]["windows"] == WINDOWS,
            "Job changed the fixed development dates/counts")
    require(job["environment"]["columns"]["base"] == list(BASE_COLUMNS), "Job changed the 28 ordered baseline columns")
    require(job["plan"]["learner"] == LEARNER and job["plan"]["expected_model_fits"] == 2,
            "Job changed its learner or two-fit contract")
    expected_id = bridge._digest(dict(protocol_id=job["protocol_id"], transform=job["transform"], stage="fit"))
    require(job["evaluation_id"] == expected_id, "Evaluation identity differs from its protocol/transformation")
    output = within(job["output_dir"], study)
    source = Path(job["plan"]["variant"]["components"][0]["path"])
    info = candidate_info(source.parent / "candidate.json", study)
    require(info["candidate_id"] == job["candidate_id"], "Job and candidate identities differ")
    require(load(job["plan"]["variant"]["source_mappings"][0]["path"]) == load(Path(info["artifact_dir"]) / "feature_mapping.json"),
            "Job mapping differs from its candidate")
    return output, info


def read_progress(output):
    path = output.parent / "progress.json"
    if path.exists():
        return load(path)
    return {}


def collect_job(job, path, study):
    output, info = validate_job(job, path, study)
    progress = read_progress(output)
    settings_path = output / "evaluation_settings.json"
    settings = load(settings_path) if settings_path.exists() else {}
    if settings:
        for key in ("data_parquet", "evaluation", "stage", "arms", "variant", "windows", "learner", "provenance"):
            require(settings.get(key) == job["plan"].get(key), "Saved settings changed " + key)
    status = "planned"
    outcome = None
    if settings.get("status") == "complete":
        require(progress.get("status") == "completed" and progress.get("returncode") == 0
                and progress.get("guard") is None, "Complete learner files lack a successful supervisor outcome")
        outcome = bridge.ingest_result(job)
        require(outcome["candidate_id"] == info["candidate_id"] and outcome["protocol_id"] == job["protocol_id"],
                "Bridge outcome identity mismatch")
        require(outcome["n_fit"] == ROWS["fit"] and outcome["n_dev"] == ROWS["score"], "Outcome row counts differ")
        metrics = load(output / "metrics.json")["metrics"]["base_plus"]
        require(metrics["columns"] == [*BASE_COLUMNS, *info["feature_names"]], "Scored columns differ from candidate")
        status = "complete"
    elif progress.get("status") in {"resource_deferred", "deadline_deferred"}:
        status = "not_started"
    elif progress.get("status") in {"failed", "stopped_or_failed", "guard_stopped"} or progress.get("kind") in {"guard_stop", "supervisor_error"} or settings.get("status") == "failed":
        status = "not_started" if progress.get("worker_pid") is None and not settings else "failed_or_stopped"
    elif progress.get("status") == "completed":
        status = "incomplete_outputs"
    elif progress or settings or (output.parent / "supervisor.started.json").exists():
        status = "running_or_interrupted"
    elapsed = progress.get("elapsed_seconds")
    require(elapsed is None or finite(elapsed), "Invalid supervised elapsed time")
    return dict(job_record=str(path), output_dir=str(output), candidate=info, candidate_id=job["candidate_id"],
                evaluation_id=job["evaluation_id"], protocol_id=job["protocol_id"], status=status,
                physical_completed_fits=2 if status == "complete" else None,
                fit_attempt_ceiling=2 if status not in {"planned", "not_started"} else 0,
                last_recorded_elapsed_seconds=elapsed, supervisor_pid=progress.get("supervisor_pid"),
                worker_pid=progress.get("worker_pid"), guard=progress.get("guard"),
                outcome=None if outcome is None else {k:outcome[k] for k in (
                    "candidate_id", "evaluation_id", "protocol_id", "split", "arm", "status", "rmsle", "n_fit", "n_dev")})


def verify_reference(outcome, complete_jobs):
    require(isinstance(outcome, dict) and outcome.get("status") == "complete", "Recipe outcome is not complete")
    matches = [job for job in complete_jobs if job["candidate_id"] == outcome.get("candidate_id")
               and job["evaluation_id"] == outcome.get("evaluation_id")]
    require(matches, "Recipe outcome has no verified saved physical evaluation")
    fields = ("candidate_id", "evaluation_id", "protocol_id", "split", "arm", "status", "rmsle", "n_fit", "n_dev")
    require(all(all(job["outcome"][key] == outcome.get(key) for key in fields) for job in matches),
            "Recipe outcome differs from saved matched results")
    return matches[0]


def api_accounting(path):
    if not path.exists():
        return dict(status="missing", completed_requests=None, pending_requests=None, uncertain_requests=None,
                    completed_known_usage_accounted_usd=None, pending_reservations_usd=None, uncertain_retained_usd=None)
    ledger = load(path)
    groups = {"completed": [], "pending": [], "uncertain": []}
    for request in ledger["requests"]:
        amount = request.get("accounted_usd")
        require(finite(amount), "API ledger has invalid accounting amount")
        group = "completed" if request["status"] == "completed" else "pending" if request["status"] == "reserved" else "uncertain"
        if group == "completed":
            usage = request.get("usage", {})
            require(all(type(usage.get(key)) is int and usage[key] >= 0 for key in ("input_tokens", "output_tokens")),
                    "Completed API accounting lacks valid usage")
        groups[group].append(request)
    amounts = {key:float(sum((Decimal(str(r["accounted_usd"])) for r in values), Decimal(0)))
               for key, values in groups.items()}
    total = float(sum((Decimal(str(value)) for value in amounts.values()), Decimal(0)))
    return dict(status="snapshot", ledger=str(path), status_counts=dict(Counter(r["status"] for r in ledger["requests"])),
        completed_requests=len(groups["completed"]), pending_requests=len(groups["pending"]), uncertain_requests=len(groups["uncertain"]),
        completed_known_usage_accounted_usd=amounts["completed"], pending_reservations_usd=amounts["pending"],
        uncertain_retained_usd=amounts["uncertain"], committed_conservative_total_usd=total, limit_usd=ledger["limit_usd"],
        explanation="Conservative local accounting, not provider billing/account balance. Pending and uncertain reservations are excluded from completed known-usage cost.")


def collect(study_root, evidence_root):
    study, evidence = Path(study_root).resolve(), Path(evidence_root).resolve()
    root = candidate_info(study / "root/candidate.json", study)
    physical = {}
    for path in sorted((study / "shared/eval").glob("*.job.json")):
        job = collect_job(load(path), path, study)
        key = job["output_dir"]
        if key in physical:
            require(physical[key]["evaluation_id"] == job["evaluation_id"]
                    and physical[key]["candidate_id"] == job["candidate_id"], "Different jobs share a physical output directory")
            continue
        physical[key] = job
    jobs = list(physical.values())
    protocols = {job["protocol_id"] for job in jobs}
    require(len(protocols) <= 1, "Live jobs use different matched protocols")
    complete = [job for job in jobs if job["status"] == "complete"]
    require(all(job["candidate"]["profile_id"] == root["profile_id"] and job["candidate"]["task_id"] == root["task_id"] for job in jobs),
            "A candidate changed the common task/profile")
    root_jobs = [job for job in complete if job["candidate_id"] == root["candidate_id"]]
    common = root_jobs[0]["outcome"] if root_jobs else None
    control_folder = study / "control"
    control_config = evidence / "control_config.json"
    if control_config.exists():
        config = load(control_config)
        require(config["construction"] is False and config["development_revision"] is False,
                "Common control unexpectedly enables a new module")
        control_folder = within(config["output_dir"], study)
        require(Path(config["shared_dir"]).resolve() == study / "shared", "Common control uses another evaluation store")
        require(CandidateArtifact.load(within(config["root_candidate"], study)).candidate_id == root["candidate_id"],
                "Common control uses another root")
    if (control_folder / "selected_candidate.json").exists():
        require(candidate_info(control_folder / "selected_candidate.json", study)["candidate_id"] == root["candidate_id"],
                "Common control selected another candidate")
    if (control_folder / "result.json").exists():
        result = load(control_folder / "result.json")
        require(result["selected_id"] == root["candidate_id"], "Common control result selected another candidate")
        require(verify_reference(result.get("outcome"), complete)["candidate_id"] == root["candidate_id"],
                "Common control outcome belongs to another candidate")
    rows = [dict(recipe="common_root", status="complete" if common else "pending_evaluation", **root,
                 outcome=common, rmsle=None if common is None else common["rmsle"], gain_vs_common_rmsle=None if common is None else 0.0,
                 attributed_evaluation_ids=[] if common is None else [common["evaluation_id"]])]
    for name, expected_flags in RECIPES.items():
        config_path = evidence / (name + "_config.json")
        folder = study / name
        if config_path.exists():
            config = load(config_path)
            require((config["construction"], config["development_revision"]) == expected_flags, "Recipe switches differ from its label")
            folder = within(config["output_dir"], study)
            require(Path(config["shared_dir"]).resolve() == study / "shared", "Recipe uses another evaluation store")
            require(CandidateArtifact.load(within(config["root_candidate"], study)).candidate_id == root["candidate_id"], "Recipe uses another common root")
        selected, result = folder / "selected_candidate.json", folder / "result.json"
        row = dict(recipe=name, status="pending", candidate_id=None, engineered_dimensions=None, learner_dimensions=None,
                   outcome=None, rmsle=None, gain_vs_common_rmsle=None, attributed_evaluation_ids=[])
        references = set()
        for path in sorted((folder / "revision/evaluations").glob("*.json")):
            job = verify_reference(load(path), complete)
            references.add(job["evaluation_id"])
        if selected.exists() and result.exists():
            info, recorded = candidate_info(selected, study), load(result)
            require(recorded["selected_id"] == info["candidate_id"], "Selected candidate and result identity differ")
            job = verify_reference(recorded.get("outcome"), complete)
            require(job["candidate_id"] == info["candidate_id"], "Selected candidate and outcome identity differ")
            references.add(job["evaluation_id"])
            outcome = job["outcome"]
            row.update(info, status="complete", outcome=outcome, rmsle=outcome["rmsle"],
                       gain_vs_common_rmsle=None if common is None else common["rmsle"] - outcome["rmsle"])
        elif selected.exists() or result.exists():
            row["status"] = "selection_publication_incomplete"
        row["attributed_evaluation_ids"] = sorted(references)
        rows.append(row)
    attribution = Counter(identity for row in rows for identity in row["attributed_evaluation_ids"])
    for row in rows:
        row["attributed_fit_equivalents"] = 2 * len(row["attributed_evaluation_ids"])
    for job in jobs:
        job["recipe_attribution_count"] = attribution[job["evaluation_id"]]
    api = api_accounting(evidence / "api_budget.json")
    comparison_status = "complete" if all(row["status"] == "complete" for row in rows) and all(job["status"] == "complete" for job in jobs) else "partial"
    accounting_status = "pending" if api.get("pending_requests") is None or api.get("pending_requests") else "uncertain" if api.get("uncertain_requests") else "settled"
    status = "complete" if comparison_status == "complete" and accounting_status == "settled" else "partial"
    return dict(schema_version="semantic.study_collection.v1", collected_utc=datetime.now(timezone.utc).isoformat(),
        status=status, comparison_status=comparison_status, accounting_status=accounting_status,
        study_root=str(study), evidence_root=str(evidence), matched_protocol_id=next(iter(protocols), None), recipes=rows,
        physical_jobs=jobs, physical_accounting=dict(unique_jobs=len(jobs), completed_evaluations=len(complete),
            completed_learner_fits=2 * len(complete), failed_or_stopped_attempts=sum(job["status"] in {"failed_or_stopped", "incomplete_outputs"} for job in jobs),
            running_or_interrupted_attempts=sum(job["status"] == "running_or_interrupted" for job in jobs),
            planned_or_not_started=sum(job["status"] in {"planned", "not_started"} for job in jobs),
            completed_job_elapsed_seconds=None if any(job["last_recorded_elapsed_seconds"] is None for job in complete)
                else sum(job["last_recorded_elapsed_seconds"] for job in complete)),
        api_accounting=api, historical_context=dict(label="Historical base-only development; original environment not recorded",
            rmsle=1.1903803538060918, current_cached_result=False, comparison_role="context_only_outside_controller",
            provenance_review=str(evidence / "readiness/BASE_REFERENCE.md")),
        limits=["No score establishes a unique causal mechanism or statistical significance.",
            "Physical fits count each completed output directory once; recipe fit equivalents are separate reuse attribution.",
            "Unfinished/failed attempts have unknown completed-fit counts and retain a two-fit attempt ceiling.",
            "Elapsed time sums supervised completed jobs; it is not isolated fitting time or total study wall time.",
            "API accounting covers the shared ledger and is not allocated across recipes. Other extraction/generation time is not reconstructed."])


def markdown(report):
    fmt = lambda value: "pending" if value is None else f"{value:.6f}"
    lines = ["# Feature module study — saved-result snapshot", "", f"Status: **{report['status']}**. Collected {report['collected_utc']}.", "",
        "| Recipe | Status | Baseline + additions | RMSLE | Gain vs common |", "| --- | --- | ---: | ---: | ---: |"]
    for row in report["recipes"]:
        dimensions = "pending" if row["engineered_dimensions"] is None else f"28 + {row['engineered_dimensions']}"
        lines.append(f"| {row['recipe']} | {row['status']} | {dimensions} | {fmt(row['rmsle'])} | {fmt(row['gain_vs_common_rmsle'])} |")
    p, a = report["physical_accounting"], report["api_accounting"]
    lines += ["", "Positive gain means lower RMSLE than the common root. These are conditional development comparisons.", "",
        f"Unique physical work: {p['completed_evaluations']} completed evaluations / {p['completed_learner_fits']} learner fits; "
        f"{p['failed_or_stopped_attempts']} failed/stopped and {p['running_or_interrupted_attempts']} active/interrupted attempts. "
        "Shared evaluations are counted once physically; recipe attribution is recorded separately in JSON.", "",
        "| API accounting category | Requests | Conservative USD |", "| --- | ---: | ---: |",
        f"| Completed with known usage | {a['completed_requests']} | {fmt(a['completed_known_usage_accounted_usd'])} |",
        f"| Pending reservations | {a['pending_requests']} | {fmt(a['pending_reservations_usd'])} |",
        f"| Uncertain retained amounts | {a['uncertain_requests']} | {fmt(a['uncertain_retained_usd'])} |", "",
        "Pending/uncertain reservations are not completed expenditure; these are local bounds, not an account balance.", "",
        "Historical context only: archived 28-column development base RMSLE **1.190380**. It is separate from the new-study common root and is not a current cached result.", "",
        "No raw predictions, labels, features, APIs or learner execution were used by this collector. Completed outcomes were checked against their frozen bridge jobs, source/context/environment and aggregate statistics.", ""]
    return "\n".join(lines)


def write_collection(report, output_dir):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, text in (("comparison.json", json.dumps(report, indent=2, allow_nan=False) + "\n"), ("comparison.md", markdown(report))):
        with (output / name).open("x", encoding="utf-8") as stream:
            stream.write(text)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "launch_runs/semantic_modules/20261203_study")
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "temp_content/milestones/semantic_modules_20261203")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Collection output directory already exists; preserve it")
    report = collect(args.study_root, args.evidence_root)
    output = write_collection(report, args.output_dir)
    print(json.dumps(dict(status=report["status"], output_dir=str(output), physical_accounting=report["physical_accounting"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

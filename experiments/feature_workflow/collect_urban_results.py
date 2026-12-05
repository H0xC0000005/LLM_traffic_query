"""Collect saved Urban study artifacts; never prepare features, predict, fit or query.

The collector imports only stdlib-backed project records. Completed outcomes are
checked by the existing bridge's --ingest command in its pinned interpreter. That
command reads saved aggregate confusion/model pins, never executes an extractor.
Each publication uses a new directory; live/unfinished work remains explicit.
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
import re
import subprocess

from experiments.semanticurban import development_feedback as bridge
from tests.auto_prompting.aprompt.candidate_realization import mapping_columns, safe_bundle_path
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, MetricEvidence, content_hash, plain

ROOT = Path(__file__).resolve().parents[2]
RECIPES = {"control": (False, False), "revision": (False, True),
           "construction": (True, False), "combined": (True, True)}
OBJECTIVE = dict(metric_name="pooled_miou", direction="maximize", units="fraction",
                 value_bounds=[0, 1], metric_scope="pooled 23-class development")
COST_KEYS = ("physical_new_learner_fits", "reference_outcome_reused", "elapsed_seconds",
             "preparation_seconds", "fit_seconds", "scoring_seconds", "model_artifact_seconds")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def within(path, root):
    value = Path(path).resolve()
    require(value.is_relative_to(root), "Artifact escapes the selected study")
    return value


def candidate_info(path, study):
    candidate = CandidateArtifact.load(within(path, study))
    folder = within(candidate.provenance["artifact_dir"], study)
    for name, source in candidate.code.items():
        saved = within(folder / safe_bundle_path(name), folder)
        require(saved.read_bytes() == source.encode("utf-8"), "Candidate source differs")
    require(load(folder / "feature_mapping.json") == plain(candidate.feature_mapping)["blocks"],
            "Candidate mapping differs")
    names = mapping_columns(candidate.feature_mapping)
    require(candidate.task_id == "semanticurban_point_classification", "Candidate task differs")
    return dict(candidate_id=candidate.candidate_id, transformation_id=candidate.transformation_id,
                parent_id=candidate.parent_id, profile_id=candidate.profile_id,
                supplemental_width=len(names), total_width=11 + len(names),
                extractor_sha256=sha256(candidate.code["assembled_feature_function.py"].encode()).hexdigest())


def verified_metric(payload, job):
    evidence = MetricEvidence.from_dict(payload)
    data = evidence.to_dict()
    require(all(data[key] == value for key, value in OBJECTIVE.items()), "Outcome objective differs")
    for key in ("candidate_id", "evaluation_id", "protocol_id", "n_fit", "n_dev", "split", "arm"):
        require(data[key] == job[key], "Outcome identity differs")
    require(data["status"] == "complete", "Outcome is not complete")
    require(set(data["costs"]) <= set(COST_KEYS), "Unexpected outcome costs")
    fits = data["costs"].get("physical_new_learner_fits")
    require(type(fits) is int and fits in (0, 1), "Invalid physical fit count")
    return data


def ingest_completed(job, path):
    """Read-only bridge verification in the saved native environment, never --run."""
    require((Path(job["output_dir"]) / "learner_result.json").is_file(), "No completed saved result")
    process = subprocess.run([job["interpreter"]["path"], "-m",
        "experiments.semanticurban.development_feedback", "--job", str(path), "--ingest"],
        cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    require(process.returncode == 0, "Saved bridge ingestion failed")
    return json.loads(process.stdout)


def collect_job(path, study, ingest):
    job = load(path)
    output = within(job["output_dir"], study)
    # No dataset arrays, feature matrices or model are deserialized here.
    bridge.verify_job(job)
    require(job["schema"] == bridge.SCHEMA and job["n_fit"] == 420000 and job["n_dev"] == 247827,
            "Job changed the released cohort")
    require(job["split"] == "official-development" and job["arm"] == "base_plus_generated",
            "Job changed its evaluation arm")
    require(all(job["learner_params"].get(key) == value for key, value in
                dict(n_estimators=32, random_state=155, n_jobs=1, max_features="sqrt").items()),
            "Job changed the matched learner")
    protocol = {key: job[key] for key in ("reference_plan", "reference_plan_id", "versions", "learner_params",
                "n_fit", "n_dev", "split", "arm", "query_chunk")}
    require(bridge.digest(protocol) == job["protocol_id"], "Job protocol identity differs")
    info = candidate_info(study / "shared/candidates" / (job["candidate_id"] + ".json"), study)
    require(Path(job["extractor"]["path"]).resolve() == within(
            CandidateArtifact.load(study / "shared/candidates" / (job["candidate_id"] + ".json")).provenance["artifact_dir"], study)
            / "assembled_feature_function.py", "Job uses another candidate source")
    require(job["extractor"]["sha256"] == info["extractor_sha256"], "Job source hash differs")
    require(load(job["mapping"]["path"]) == load(Path(job["extractor"]["path"]).parent / "feature_mapping.json"),
            "Job mapping differs")
    progress_path = output.parent / "progress.json"
    progress = load(progress_path) if progress_path.is_file() else {}
    saved_result = output / "learner_result.json"
    outcome = None
    if saved_result.is_file():
        require(progress.get("status") == "completed" and progress.get("returncode") == 0
                and progress.get("guard") is None, "Saved result lacks successful supervision")
        outcome = verified_metric(ingest(job, path), job)
        require(outcome["costs"]["physical_new_learner_fits"] == (0 if info["parent_id"] is None else 1),
                "Physical fit count differs from root/change contract")
        status = "complete"
    elif progress.get("status") in {"resource_deferred", "deadline_deferred"}:
        status = "not_started"
    elif progress.get("status") in {"failed", "stopped_or_failed", "guard_stopped"} or progress.get("kind") in {"guard_stop", "supervisor_error"}:
        status = "not_started" if progress.get("worker_pid") is None else "failed_or_stopped"
    elif progress.get("status") == "completed":
        status = "incomplete_outputs"
    elif progress or (output.parent / "supervisor.started.json").exists():
        status = "running_or_interrupted"
    else:
        status = "planned"
    elapsed = progress.get("elapsed_seconds")
    require(elapsed is None or finite(elapsed), "Invalid supervised elapsed time")
    return dict(candidate_id=job["candidate_id"], evaluation_id=job["evaluation_id"],
                protocol_id=job["protocol_id"], output_key=output.relative_to(study).as_posix(),
                status=status, candidate=info, outcome=outcome,
                physical_completed_fits=None if outcome is None else outcome["costs"]["physical_new_learner_fits"],
                fit_attempt_ceiling=0 if status in {"planned", "not_started"} else 1,
                last_recorded_elapsed_seconds=elapsed,
                source_versions=dict(adapter_sha256=job["adapter"]["sha256"],
                    extractor_sha256=job["extractor"]["sha256"], mapping_sha256=job["mapping"]["sha256"],
                    reference_plan_sha256=job["reference_plan"]["sha256"], packages=job["versions"]))


def checkpoint_state(directory):
    """Verify an append-only chain without constructing a store or writing to it."""
    records = []
    for path in sorted((directory / "checkpoints").glob("*.json")):
        record = load(path)
        body = {k: v for k, v in record.items() if k != "checkpoint_id"}
        require(record["checkpoint_id"] == content_hash(body), "Checkpoint content differs")
        require(record["sequence"] == len(records) + 1 and record["previous_id"] ==
                (records[-1]["checkpoint_id"] if records else None), "Checkpoint chain differs")
        records.append(record)
    return records[-1] if records else None


def episode_records(folder):
    episodes, opportunities, decisions = [], [], []
    for path in sorted((folder / "construction").glob("*/manifest.json")):
        manifest, latest = load(path), checkpoint_state(path.parent)
        state = latest["state"] if latest else {}
        disposition = state.get("disposition", "pending")
        classification = "pending" if not state.get("complete") else (
            "constructed" if disposition == "constructed" else "legitimate_retention" if disposition == "retain"
            else "semantic_nonrealization" if disposition in {"unresolved", "reject", "incoming_question_not_preserved", "unsupported_realization"}
            else "technical_failure")
        episodes.append(dict(episode=path.parent.name, manifest_sha256=bridge.file_hash(path),
            incoming_proposal_id=manifest.get("incoming_proposal_id"), classification=classification,
            disposition=disposition, selected_id=state.get("selected_id"), candidate_id=state.get("candidate_id"),
            technical_repairs=state.get("repairs", 0), probe_count=len(state.get("probes", [])),
            qualification_valid=(state.get("qualification") or {}).get("valid"),
            implementation_sha256=manifest.get("implementation_sha256"),
            attempts=[{key: value[key] for key in ("stage", "error_type") if key in value}
                      for value in state.get("attempts", [])]))
    latest = checkpoint_state(folder / "revision")
    if latest:
        for record in latest["state"].get("opportunities", []):
            qualification = record.get("qualification") or {}
            opportunities.append(dict(opportunity=record["opportunity"], phase=record["phase"],
                candidate_id=record.get("candidate_id"), evaluation_id=record.get("evaluation_id"),
                qualification_valid=qualification.get("valid"), technical_failure=qualification.get("technical_failure"),
                attempts=[{key: value[key] for key in ("stage", "error_type") if key in value}
                          for value in record.get("attempts", [])]))
        decisions = [{key: value.get(key) for key in ("opportunity", "disposition", "proposal_id", "challenger_id", "paired_gain")}
                     for value in latest["state"].get("decisions", [])]
    for episode in episodes:
        episode["misleading_reuse"] = episode["classification"] in {"technical_failure", "semantic_nonrealization"} and any(
            decision["disposition"] == "reuse" and episode["incoming_proposal_id"] is not None
            and decision["proposal_id"] == episode["incoming_proposal_id"] for decision in decisions)
    return dict(construction=episodes, opportunities=opportunities, decisions=decisions)


def qualification_records(study):
    rows = []
    for folder in sorted((study / "shared/qual").glob("*")):
        if not folder.is_dir():
            continue
        receipt_path = folder / "qualification_receipt.json"
        reuse = folder / "qualification_reuse.json"
        if reuse.is_file():
            pin = load(reuse)["receipt"]
            receipt_path = bridge.checked(pin)
        receipt = load(receipt_path) if receipt_path.is_file() else {}
        comp = receipt.get("computation_evidence", {})
        progress = folder / "supervisor/progress.json"
        guarded = load(progress) if progress.is_file() else {}
        job_path = folder / "qualification.job.json"
        job = load(job_path) if job_path.is_file() else {}
        rows.append(dict(candidate_id=comp.get("candidate_id", job.get("candidate_id")),
            status=receipt.get("status", guarded.get("status", "incomplete")),
            valid=comp.get("valid"), queries=comp.get("queries"),
            technical_failure=bool(receipt and receipt.get("status") != "qualified") or
                guarded.get("status") in {"failed", "stopped_or_failed", "guard_stopped"},
            worker_sha256=receipt.get("worker", {}).get("sha256"),
            error_type=receipt.get("error_type"), reused_receipt=reuse.is_file()))
    return rows


def _account(records):
    groups = {"completed": [], "pending": [], "uncertain": []}
    for item in records:
        require(finite(item.get("accounted_usd")), "Invalid ledger accounting")
        key = "completed" if item["status"] == "completed" else "pending" if item["status"] == "reserved" else "uncertain"
        groups[key].append(item)
    result = {}
    for key, values in groups.items():
        result[key + "_requests"] = len(values)
        result[key + "_accounted_usd"] = float(sum((Decimal(str(v["accounted_usd"])) for v in values), Decimal(0)))
    return result


def resolve_recipe_directories(study, evidence, overrides=None):
    overrides = {} if overrides is None else overrides
    require(isinstance(overrides, dict) and set(overrides) <= set(RECIPES), "Unknown recipe override")
    directories = {}
    for recipe in RECIPES:
        config_path = evidence / (recipe + "_config.json")
        default = load(config_path).get("output_dir", str(study / recipe)) if config_path.is_file() else study / recipe
        value = overrides.get(recipe, default)
        require(isinstance(value, (str, Path)) and str(value).strip(), "Recipe override needs a directory")
        value = Path(value)
        folder = within(value if value.is_absolute() else study / value, study)
        require(folder != study, "Recipe override cannot select the study root")
        directories[recipe] = folder
    require(len(set(directories.values())) == len(directories), "Recipes cannot share an active directory")
    return directories


def recipe_attempt_directories(study, active):
    """Retain original and numbered engineering versions alongside active paths."""
    result = {}
    for recipe in RECIPES:
        folders = {study / recipe, active[recipe]}
        folders.update(path for path in study.glob(recipe + "_v*")
                       if path.is_dir() and re.fullmatch(re.escape(recipe) + r"_v[0-9]+", path.name))
        result[recipe] = sorted(folders)
    return result


def preserved_attempt_records(study, active, attempts):
    records = []
    for recipe, folders in attempts.items():
        for folder in folders:
            if folder == active[recipe] or not folder.is_dir():
                continue
            record = dict(recipe=recipe, directory=folder.relative_to(study).as_posix(),
                          has_saved_result=(folder / "result.json").is_file())
            latest = checkpoint_state(folder / "revision")
            if latest:
                record.update(last_revision_stage=latest["stage"], revision_done=latest["state"].get("done"))
            version = folder / "version_manifest.json"
            if version.is_file():
                record["version_manifest_sha256"] = bridge.file_hash(version)
            records.append(record)
    return records


def api_accounting(study, evidence, *, active_directories=None):
    freeze = load(evidence / "SOURCE_FREEZE_v1.json") if (evidence / "SOURCE_FREEZE_v1.json").is_file() else {}
    ledger_path = evidence.parent / "api_budget.json"
    result = dict(status="missing", shared_pre_urban_completed_requests=freeze.get("pre_urban_completed_api_requests"),
                  shared_pre_urban_accounted_usd=freeze.get("pre_urban_accounted_usd"), recipes={})
    if not ledger_path.is_file():
        return result
    requests = load(ledger_path)["requests"]
    responses = {}
    unfinished = Counter()
    cached_without_transport = Counter()
    active = active_directories or resolve_recipe_directories(study, evidence)
    attempts = recipe_attempt_directories(study, active)
    for recipe in RECIPES:
        found = set()
        versions = []
        for attempt in attempts[recipe]:
            if not attempt.is_dir():
                continue
            version_responses, version_unfinished, version_cached = set(), 0, 0
            for folder in sorted((attempt / "api").glob("*")):
                if not folder.is_dir():
                    continue
                saved = list((folder / "transport").glob("*_response.json"))
                for path in saved:
                    identity = load(path).get("response_id")
                    if identity:
                        version_responses.add(identity)
                if (folder / "request.json").is_file() and not saved:
                    if (folder / "parsed_response.json").is_file():
                        version_cached += 1
                    else:
                        version_unfinished += 1
            found.update(version_responses)
            unfinished[recipe] += version_unfinished
            cached_without_transport[recipe] += version_cached
            versions.append(dict(directory=attempt.relative_to(study).as_posix(), active=attempt == active[recipe],
                                 response_ids=sorted(version_responses), unfinished_transports=version_unfinished,
                                 cached_completed_roles_without_transport=version_cached))
        result["recipes"][recipe] = dict(response_ids=sorted(found), unfinished_transports=unfinished[recipe], versions=versions,
                                        cached_completed_roles_without_transport=cached_without_transport[recipe])
        for identity in found:
            responses.setdefault(identity, set()).add(recipe)
    by_id = {item["response_id"]: item for item in requests if item.get("response_id")}
    require(len(by_id) == sum(bool(item.get("response_id")) for item in requests), "Duplicate API ledger response identity")
    matched = [by_id[identity] for identity in responses if identity in by_id]
    result.update(status="snapshot", urban_exact=_account(matched),
        urban_response_ids=sorted(identity for identity in responses if identity in by_id),
        unmatched_urban_response_ids=sorted(set(responses) - set(by_id)),
        shared_ledger=_account(requests))
    for recipe, record in result["recipes"].items():
        record.update(_account([by_id[key] for key in record["response_ids"] if key in by_id]))
    if freeze.get("recorded_utc"):
        boundary = datetime.fromisoformat(freeze["recorded_utc"])
        post = [item for item in requests if datetime.fromisoformat(item["reserved_utc"]) >= boundary]
        result["post_freeze_shared_unattributed"] = _account([item for item in post if item not in matched])
    result["explanation"] = ("Only exact saved Urban transport response IDs are attributed to Urban. Shared ledger totals include Energy. "
        "Pending/uncertain reservations are not completed expenditure; unfinished Urban transports do not prove which reservation they own. "
        "Original, numbered engineering versions and the explicitly active recipe directory retain their transport costs. "
        "Recipe attribution may reuse a response; Urban totals deduplicate it. Amounts are conservative local accounting, not provider billing.")
    return result


def failed_job_accounting(path, study):
    """A failed check never turns potentially attempted work into zero fits."""
    try:
        job = load(path)
        output = within(job["output_dir"], study)
        progress_path = output.parent / "progress.json"
        progress = load(progress_path) if progress_path.is_file() else {}
        attempted = (output / "learner_result.json").exists() or progress.get("worker_pid") is not None
        return dict(artifact=path.name, physical_completed_fits=None,
                    output_key=output.relative_to(study).as_posix(), fit_attempt_ceiling=1 if attempted else 0)
    except Exception:
        return dict(artifact=path.name, output_key=None, physical_completed_fits=None, fit_attempt_ceiling=1)


def collect(study_root, evidence_root, *, ingest=None, recipe_overrides=None):
    study, evidence = Path(study_root).resolve(), Path(evidence_root).resolve()
    active = resolve_recipe_directories(study, evidence, recipe_overrides)
    attempts = recipe_attempt_directories(study, active)
    ingest = ingest or ingest_completed
    ingested = {}

    def ingest_once(job, path):
        key = (job["evaluation_id"], str(Path(job["output_dir"]).resolve()))
        if key not in ingested:
            ingested[key] = ingest(job, path)
        return ingested[key]

    root = candidate_info(study / "root/candidate.json", study)
    jobs, issues, seen, failures, failed_seen = [], [], {}, [], set()
    for path in sorted((study / "shared/eval").glob("*.job.json")):
        try:
            record = collect_job(path, study, ingest_once)
            key = record["output_key"]
            if key in seen:
                require(seen[key]["evaluation_id"] == record["evaluation_id"], "Different evaluations share physical output")
                continue
            seen[key] = record
            jobs.append(record)
        except Exception as error:
            # Arbitrary exception text may include private paths or source values.
            issues.append(dict(artifact=path.name, error_type=type(error).__name__, check="saved_job_verification"))
            failure = failed_job_accounting(path, study)
            key = failure["output_key"] or ("unverified:" + path.name)
            if key not in failed_seen:
                failed_seen.add(key)
                failures.append(failure)
    protocols = {row["protocol_id"] for row in jobs}
    require(len(protocols) <= 1, "Physical evaluations have unmatched protocols")
    require(all(row["candidate"]["profile_id"] == root["profile_id"] for row in jobs), "Candidate changed the common profile")
    # If one duplicate record failed but another verified the same physical
    # output, retain its QA issue without charging a second unknown attempt.
    failures = [row for row in failures if row["output_key"] not in seen]
    complete = {row["evaluation_id"]: row for row in jobs if row["status"] == "complete"}

    def reference(payload):
        require(isinstance(payload, dict) and payload.get("evaluation_id") in complete,
                "Recipe has no verified completed physical evaluation")
        saved = complete[payload["evaluation_id"]]
        parsed = verified_metric(payload, saved["outcome"])
        require(parsed == saved["outcome"], "Recipe evidence differs from saved outcome")
        return saved

    common = next((job["outcome"] for job in complete.values() if job["candidate_id"] == root["candidate_id"]), None)
    rows = []
    for name, flags in RECIPES.items():
        folder = active[name]
        row = dict(recipe=name, status="pending", candidate_id=None, supplemental_width=None, total_width=None,
                   pooled_miou=None, absolute_gain=None, relative_gain=None, outcome=None, attributed_evaluation_ids=[],
                   active_directory=folder.relative_to(study).as_posix())
        try:
            config_path = evidence / (name + "_config.json")
            if config_path.is_file():
                config = load(config_path)
                require((config["construction"], config["development_revision"]) == flags, "Recipe flags differ")
                require(Path(config["shared_dir"]).resolve() == study / "shared", "Recipe uses another evaluation store")
                require(CandidateArtifact.load(within(config["root_candidate"], study)).candidate_id == root["candidate_id"],
                        "Recipe changed the common root")
            refs = {reference(load(path))["evaluation_id"] for path in (folder / "revision/evaluations").glob("*.json")}
            selected, result = folder / "selected_candidate.json", folder / "result.json"
            if selected.is_file() and result.is_file():
                info, recorded = candidate_info(selected, study), load(result)
                require(recorded["selected_id"] == info["candidate_id"], "Selected result identity differs")
                job = reference(recorded["outcome"])
                require(job["candidate_id"] == info["candidate_id"], "Selected outcome belongs to another candidate")
                if name == "control":
                    require(info["candidate_id"] == root["candidate_id"], "Control changed the common root")
                refs.add(job["evaluation_id"])
                value = job["outcome"]["value"]
                gain = None if common is None else value - common["value"]
                row.update(info, status="complete", outcome=job["outcome"], pooled_miou=value,
                           absolute_gain=gain, relative_gain=None if common is None or common["value"] == 0 else gain / common["value"])
            elif selected.is_file() or result.is_file():
                row["status"] = "selection_publication_incomplete"
            row["attributed_evaluation_ids"] = sorted(refs)
            row["episodes"] = episode_records(folder)
        except Exception as error:
            row.update(status="verification_failed", error_type=type(error).__name__)
            issues.append(dict(recipe=name, error_type=type(error).__name__, check="saved_recipe_verification"))
        rows.append(row)
    for row in rows:
        attributed = [complete[key] for key in row["attributed_evaluation_ids"]]
        row["attributed_new_fits"] = sum(job["physical_completed_fits"] for job in attributed)
        row["attributed_costs"] = {key: sum(job["outcome"]["costs"].get(key, 0) for job in attributed)
                                   for key in COST_KEYS if key not in {"reference_outcome_reused", "physical_new_learner_fits"}}
    partial = [job for job in jobs if job["status"] not in {"complete", "planned", "not_started"}]
    physical = dict(unique_jobs=len(jobs) + len(failures), completed_evaluations=len(complete),
        completed_new_fits=sum(job["physical_completed_fits"] for job in complete.values()),
        unknown_fit_attempts=len(partial) + sum(job["fit_attempt_ceiling"] > 0 for job in failures),
        unknown_fit_attempt_ceiling=sum(job["fit_attempt_ceiling"] for job in partial + failures),
        verification_failed_jobs=len(failures),
        costs={key: sum(job["outcome"]["costs"].get(key, 0) for job in complete.values())
               for key in COST_KEYS if key not in {"reference_outcome_reused", "physical_new_learner_fits"}})
    freeze_path = evidence / "SOURCE_FREEZE_v1.json"
    freeze = load(freeze_path) if freeze_path.is_file() else {}
    api = api_accounting(study, evidence, active_directories=active)
    comparison_status = "complete" if not issues and not partial and all(row["status"] == "complete" for row in rows) else "partial"
    unallocated = api.get("post_freeze_shared_unattributed", {})
    accounting_status = ("missing" if api["status"] == "missing" else "pending" if
        unallocated.get("pending_requests", 0) or any(row["unfinished_transports"] for row in api["recipes"].values()) else
        "uncertain" if unallocated.get("uncertain_requests", 0) or api.get("unmatched_urban_response_ids") else "settled")
    return dict(schema_version="semanticurban.study_collection.v1", collected_utc=datetime.now(timezone.utc).isoformat(),
        status="complete" if comparison_status == "complete" and accounting_status == "settled" else "partial",
        comparison_status=comparison_status, accounting_status=accounting_status,
        objective=OBJECTIVE, matched_protocol_id=next(iter(protocols), None), root=root,
        resolved_active_versions={key: value.relative_to(study).as_posix() for key, value in active.items()},
        preserved_attempts=preserved_attempt_records(study, active, attempts),
        recipes=rows, physical_jobs=jobs, verification_failed_jobs=failures, physical_accounting=physical,
        qualifications=qualification_records(study), api_accounting=api, qa_issues=issues,
        source_freeze={key: freeze[key] for key in ("recorded_utc", "status", "root_candidate") if key in freeze},
        source_versions=[dict(file=Path(pin["path"]).name, sha256=pin["sha256"]) for pin in freeze.get("files", [])],
        collector_sha256=bridge.file_hash(__file__),
        limits=["Development comparisons do not establish a unique cause, significance or held-out generalization.",
                "Completed physical output directories count once; recipe cost attribution can overlap and must not be summed.",
                "Unfinished learner attempts have unknown fits with a one-fit ceiling, never an assumed zero.",
                "A failed saved-result verification is excluded from confirmed costs and has unknown fit accounting.",
                "No data arrays, predictions, labels, scene identities, API calls or learner execution are emitted or requested."])


def markdown(report):
    def fmt(value):
        return "pending" if value is None else f"{value:.6f}"
    lines = ["# Urban saved-result snapshot", "", f"Status: **{report['status']}** at {report['collected_utc']}.", "",
        "| Recipe | Status | Supplementary / total width | Pooled mIoU | Relative gain | Verified attributed new fits | Attributed seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["recipes"]:
        width = "pending" if row["total_width"] is None else f"{row['supplemental_width']} / {row['total_width']}"
        lines.append(f"| {row['recipe']} | {row['status']} | {width} | {fmt(row['pooled_miou'])} | {fmt(row['relative_gain'])} | {row['attributed_new_fits']} | {fmt(row['attributed_costs'].get('elapsed_seconds'))} |")
    lines += ["", "Active recipe versions: " + "; ".join(f"{key} = `{value}`" for key, value in report["resolved_active_versions"].items()) + ".",
              "Preserved attempt directories: " + (", ".join("`" + row["directory"] + "`" for row in report["preserved_attempts"]) or "none") + "."]
    p = report["physical_accounting"]
    lines += ["", "Relative gain = (candidate − common control) / common control, in fraction units. Positive means higher pooled mIoU.", "",
        f"Physical work: {p['completed_evaluations']} verified evaluations, {p['completed_new_fits']} new fits. "
        f"{p['unknown_fit_attempts']} unfinished attempts have unknown fit counts, combined ceiling {p['unknown_fit_attempt_ceiling']}. "
        f"{p['verification_failed_jobs']} jobs failed saved-result verification.", "",
        "Recipe attribution includes reused work; sum the physical view to avoid counting cached parents twice.", "",
        "| Completed physical cost | Seconds |", "| --- | ---: |"]
    lines += [f"| {key} | {fmt(value)} |" for key, value in p["costs"].items()]
    api = report["api_accounting"]
    if api["status"] == "snapshot":
        exact = api["urban_exact"]
        lines += ["", f"Exact Urban API attribution: {exact['completed_requests']} completed responses / "
            f"${exact['completed_accounted_usd']:.6f} conservative known usage. "
            f"Shared pre-Urban context: {api['shared_pre_urban_completed_requests']} completed / "
            f"${api['shared_pre_urban_accounted_usd']}; this is not Urban cost.", "", api["explanation"], ""]
        pending = api["post_freeze_shared_unattributed"] if "post_freeze_shared_unattributed" in api else api["shared_ledger"]
        lines += [f"Unattributed shared pending reservations: {pending['pending_requests']} / ${pending['pending_accounted_usd']:.6f}. "
                  f"Uncertain retained accounting: {pending['uncertain_requests']} / ${pending['uncertain_accounted_usd']:.6f}."]
    failures = [(row["recipe"], episode) for row in report["recipes"] for episode in row.get("episodes", {}).get("construction", [])
                if episode["classification"] in {"technical_failure", "semantic_nonrealization"}]
    if failures:
        lines += ["", "Construction nonrealizations:"]
        lines += [f"- {recipe}/{episode['episode']}: {episode['classification']} ({episode['disposition']}); misleading reuse: {episode['misleading_reuse']}."
                  for recipe, episode in failures]
    lines += ["", f"Qualification records: {len(report['qualifications'])}; technical failures: "
        f"{sum(row['technical_failure'] for row in report['qualifications'])}. QA issues: {len(report['qa_issues'])}.", ""]
    lines += ["- " + value for value in report["limits"]]
    return "\n".join(lines) + "\n"


def write_collection(report, output_dir):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, text in (("comparison.json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
                       ("comparison.md", markdown(report))):
        with (output / name).open("x", encoding="utf-8") as stream:
            stream.write(text)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "launch_runs/semantic_modules/20261203_urban")
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "temp_content/milestones/semantic_modules_20261203/urban")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe-overrides", type=Path,
                        help="JSON mapping of recipe names to active directories relative to, or absolute within, the study root")
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Snapshot directory exists; preserve it")
    report = collect(args.study_root, args.evidence_root,
                     recipe_overrides=load(args.recipe_overrides) if args.recipe_overrides else None)
    output = write_collection(report, args.output_dir)
    print(json.dumps(dict(status=report["status"], output_dir=str(output), physical_accounting=report["physical_accounting"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

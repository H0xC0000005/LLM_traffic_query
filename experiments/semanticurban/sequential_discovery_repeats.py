"""Cached, seed-only confirmation of EVERY changed sequential discovery arm.

No proposal, API, extraction or winner selection occurs here. The reference is
the fixed first ordinary program o1, whose four existing seeds are reused.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import sequential_discovery as study
from experiments.semanticurban import discovery_repeats as fresh
from experiments.semanticurban.discovery_revision_confirmation import primary_references

b, repeat = fresh.b, fresh.repeat
load, require = fresh.load, fresh.require
SCHEMA = "semanticurban.sequential-discovery-repeats.v1"
SEEDS = (156, 157, 158)


def request_from_study(path):
    """Derive every changed source mechanically; no gain or winner filter."""
    request = load(path)
    folder = Path(request["study_dir"])
    paths = {}
    for trial in study.TRIALS:
        config = load(folder / "configs" / (trial + ".json"))
        study.check_config(config)
        study.d.verify_cohort_seal(config, folder / "COHORT_SEAL.json")
        record, selected = study.d._completed(config)
        if record["status"] == "qualified" and selected.candidate_id != study.PARENT_ID:
            paths[selected.candidate_id] = str(Path(config["shared_dir"]) / "eval" / (selected.candidate_id[:16] + ".job.json"))
    return dict(sequential_request=str(Path(path).resolve()), source_jobs=[paths[key] for key in sorted(paths)],
        output_dir=str(Path(request["output_base"]) / "repeats"), due_utc="2026-12-04T10:20:00Z")


def build_spec(request):
    config_request = load(request["sequential_request"])
    folder = Path(config_request["study_dir"])
    gate = load(folder / "ELIGIBILITY.json")
    require(gate.get("status") == "eligible" and study.positive_gate(gate["pairs"]) == "eligible",
            "Sequential repeats require the fixed four-seed-eligible recipient")
    seal_path = folder / "COHORT_SEAL.json"
    attempts = fresh.declared_attempts(seal_path)
    require([row["trial_id"] for row in attempts] == list(study.TRIALS), "Repeat cohort differs from all three sequential opportunities")
    for trial in study.TRIALS:
        study.check_config(load(folder / "configs" / (trial + ".json")))
    primary_spec = fresh.verify_spec(load(config_request["primary_repeat_spec"]))
    reference_job, reference = repeat._source_metadata(b.checked(gate["parent_source"]["source_job"]))
    require(reference == gate["parent_source"] and reference["candidate_id"] == study.PARENT_ID
            and reference["total_width"] == 41, "Sequential reference is not the exact eligible o1")
    references = primary_references(reference, primary_spec)
    initial = b.ingest_result(reference_job)
    references["primary"] = dict(seed=155, value=initial["value"], result=reference["learner_result"], model_artifact=reference["source_model"])
    entries, jobs = [], []
    for path in request["source_jobs"]:
        job, entry = repeat._source_metadata(path)
        entries.append(entry); jobs.append(job)
    fresh.require_complete_sources(attempts, entries, reference["candidate_id"])
    require(all(job["protocol_id"] == reference_job["protocol_id"] and job["learner_params"] == reference_job["learner_params"]
                for job in jobs), "Sequential arms/reference changed the scientific learner protocol")
    require(all(42 <= row["total_width"] <= 45 and math.isqrt(row["total_width"]) == 6 for row in entries),
            "Sequential repeats require 1..4 additions to 41D with unchanged sqrt6 sampling")
    output = Path(request["output_dir"]).resolve()
    protected = [Path(job["output_dir"]).parent for job in [reference_job, *jobs]]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Repeats need a separate in-mirror output namespace")
    require(fresh.discovery._utc(request["due_utc"]) <= fresh.LATEST_STOP, "Repeat deadline exceeds the afternoon guard")
    body = dict(schema=SCHEMA, seeds=list(SEEDS), source_seed=155, reference_candidate_id=study.PARENT_ID,
        reference=reference, sources=sorted(entries, key=lambda row: row["candidate_id"]), attempts=attempts,
        formation_seal=b.pin(seal_path), sequential_request=b.pin(request["sequential_request"]),
        eligibility=b.pin(folder / "ELIGIBILITY.json"), primary_repeat_spec=b.pin(config_request["primary_repeat_spec"]),
        historical_reference=references, source_protocol_id=reference_job["protocol_id"],
        output_dir=str(output), due_utc=request["due_utc"],
        only_changed_learner_parameter="random_state", feedback_to_feature_api=False,
        all_qualified_changed_arms=True, reuse_reference_fits=True, adaptive_secondary_episode=True,
        implementation=b.pin(__file__), helpers=[b.pin(study.__file__), b.pin(fresh.__file__), b.pin(repeat.__file__),
            b.pin(b.__file__), b.pin(repeat.saved_verification.__file__), b.pin(primary_references.__code__.co_filename)])
    return {**body, "repeat_spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS) and spec.get("source_seed") == 155
            and spec.get("only_changed_learner_parameter") == "random_state" and spec.get("feedback_to_feature_api") is False
            and spec.get("all_qualified_changed_arms") is True and spec.get("reuse_reference_fits") is True
            and spec.get("adaptive_secondary_episode") is True, "Sequential repeat contract changed")
    require(spec["repeat_spec_id"] == b.digest({k: v for k, v in spec.items() if k != "repeat_spec_id"}), "Sequential repeat identity changed")
    for pin in [spec["implementation"], *spec["helpers"]]: b.checked(pin)
    rebuilt = build_spec(dict(sequential_request=str(b.checked(spec["sequential_request"])),
        source_jobs=[str(b.checked(row["source_job"])) for row in spec["sources"]],
        output_dir=spec["output_dir"], due_utc=spec["due_utc"]))
    require(rebuilt == spec, "Sequential cohort, reference, source cache or guard changed")
    return spec


def fit_jobs(spec):
    jobs = []
    for source in spec["sources"]:
        original = load(b.checked(source["source_job"]))["learner_params"]
        for seed in SEEDS:
            body = dict(schema=SCHEMA + ".fit", repeat_spec_id=spec["repeat_spec_id"], source=source, seed=seed,
                learner_params={**original, "random_state": seed},
                protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed)))
            jobs.append({**body, "repeat_id": b.digest(body)})
    return jobs


def validate_parent_matrices(matrices, reference_id):
    fresh.validate_parent_matrices(matrices, reference_id, parent_width=41)


def paired_summary(spec, results):
    """Include primary155 and every repeated seed, including negative arms."""
    refs = {155: spec["historical_reference"]["primary"]["value"],
            **{row["seed"]: row["value"] for row in spec["historical_reference"]["rows"]}}
    values = {(row["candidate_id"], row["seed"]): row["value"] for row in results}
    rows = []
    for source in spec["sources"]:
        primary = b.ingest_result(load(b.checked(source["source_job"])))
        values[(source["candidate_id"], 155)] = primary["value"]
        gains = [values[(source["candidate_id"], seed)] - refs[seed] for seed in (155, *SEEDS)]
        rows.append(dict(candidate_id=source["candidate_id"], trial_ids=[row["trial_id"] for row in spec["attempts"]
            if row["needs_repeat"] and row["selected_id"] == source["candidate_id"]],
            paired_gains=[dict(seed=seed, gain=gain) for seed, gain in zip((155, *SEEDS), gains)],
            mean_gain=sum(gains) / 4, positive_seeds=sum(x > 1e-6 for x in gains),
            tied_seeds=sum(abs(x) <= 1e-6 for x in gains), negative_seeds=sum(x < -1e-6 for x in gains)))
    return rows


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec); fresh.deadline(spec)
    jobs, saved = fit_jobs(spec), {}
    for job in jobs:
        folder = repeat._fit_directory(spec, job)
        if folder.exists():
            require((folder / "result.json").is_file(), "Interrupted sequential repeat fit preserved; no automatic refit")
            saved[job["repeat_id"]] = repeat._saved_repeat(job, folder, repeat.COUNTS)
    output = Path(spec["output_dir"])
    require(not (output / "summary.json").exists() or len(saved) == len(jobs), "Sequential repeat summary lacks completed fits")
    started = time.monotonic()
    matrices, targets, identities = repeat._load_matrices(dict(sources=[spec["reference"], *spec["sources"]]))
    validate_parent_matrices(matrices, spec["reference_candidate_id"])
    for row in spec["historical_reference"]["rows"]:
        require(row["matrix_sha256"] == identities["matrix_sha256"][spec["reference_candidate_id"]]
                and row["target_sha256"] == identities["target_sha256"], "Existing o1 repeat matrices/labels differ")
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][result["candidate_id"]]
                and result["target_sha256"] == identities["target_sha256"], "Saved sequential repeat input identities differ")
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(repeat_spec_id=spec["repeat_spec_id"], **identities))
    preparation, new_fits = time.monotonic() - started, 0
    for job in jobs:
        if job["repeat_id"] in saved: continue
        fresh.deadline(spec)
        folder = repeat._fit_directory(spec, job); folder.mkdir(parents=True, exist_ok=False)
        b.write_new(folder / "started.json", job)
        forest = RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"], "Installed RF defaults differ")
        matrix = matrices[job["source"]["candidate_id"]]
        tick = time.monotonic(); forest.fit(matrix["fit"], targets["fit"]); fit_seconds = time.monotonic() - tick
        tick = time.monotonic(); joblib.dump(forest, folder / "model.joblib"); model = b.pin(folder / "model.joblib")
        model_seconds = time.monotonic() - tick
        tick = time.monotonic(); prediction = np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction >= 1) & (prediction <= 23)).all(), "Sequential repeat predictions are invalid")
        cm = np.bincount((targets["score"].astype(np.int64) - 1) * 23 + prediction.astype(np.int64) - 1, minlength=529).reshape(23, 23)
        result = dict(repeat_id=job["repeat_id"], protocol_id=job["protocol_id"], source_evaluation_id=job["source"]["evaluation_id"],
            candidate_id=job["source"]["candidate_id"], seed=job["seed"], learner_params=job["learner_params"],
            status="complete", physical_new_fits=1, **repeat.COUNTS, metric_name="pooled_miou", direction="maximize",
            metric_scope=b.METRIC_SCOPE, units="fraction", value_bounds=[0, 1], value=b.pooled_miou(cm),
            matrix_sha256=identities["matrix_sha256"][job["source"]["candidate_id"]], target_sha256=identities["target_sha256"],
            confusion_matrix=cm.tolist(), model_artifact=model,
            costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds, scoring_seconds=time.monotonic() - tick))
        b.write_new(folder / "result.json", result); saved[job["repeat_id"]] = result; new_fits += 1
        print(json.dumps(dict(candidate_id=result["candidate_id"], seed=result["seed"], value=result["value"], status="complete")), flush=True)
        del forest; gc.collect()
    summary = dict(schema=SCHEMA + ".summary", repeat_spec_id=spec["repeat_spec_id"], status="complete",
        source_seed=155, seeds=list(SEEDS), reference_candidate_id=spec["reference_candidate_id"], physical_new_fits=len(jobs), reference_new_fits=0,
        attempts=spec["attempts"], scores=[dict(candidate_id=row["candidate_id"], seed=row["seed"], value=row["value"], repeat_id=row["repeat_id"],
            result_sha256=b.file_hash(repeat._fit_directory(spec, job) / "result.json")) for job in jobs for row in [saved[job["repeat_id"]]]],
        paired_vs_same_seed_recipient=paired_summary(spec, list(saved.values())), no_api_feedback=True, no_primary_reselection=True,
        adaptive_secondary_episode=True, costs=dict(preparation_seconds_recording_invocation=preparation,
            elapsed_seconds_recording_invocation=time.monotonic() - started,
            completed_fit_seconds=sum(row["costs"]["fit_seconds"] for row in saved.values()),
            completed_scoring_seconds=sum(row["costs"]["scoring_seconds"] for row in saved.values()),
            completed_model_artifact_seconds=sum(row["costs"]["model_artifact_seconds"] for row in saved.values())),
        limits=["All qualified changed new attempts are included regardless of primary sign; the recipient is adaptively accepted fixed o1.",
                "These are learner-seed checks on the same development cohort, not new independent data or generation trials."])
    summary_path = output / "summary.json"
    if summary_path.exists():
        old = load(summary_path)
        for key in ("schema", "repeat_spec_id", "status", "physical_new_fits", "reference_new_fits", "attempts", "scores", "paired_vs_same_seed_recipient"):
            require(old[key] == summary[key], "Completed sequential repeat summary differs")
        return {**old, "new_fits_this_invocation": new_fits}
    b.write_new(summary_path, summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--request", type=Path); inputs.add_argument("--spec", type=Path)
    inputs.add_argument("--study-request", type=Path, help="Derive sources from every frozen sequential attempt; no outcome selection")
    parser.add_argument("--write-spec", type=Path); parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.request or args.study_request:
        require(not args.run, "Freeze the explicit sequential repeat spec before running")
        spec = build_spec(request_from_study(args.study_request) if args.study_request else load(args.request))
        if args.write_spec: b.write_new(args.write_spec, spec)
    else:
        require(args.write_spec is None, "Frozen spec owns metadata")
        spec = verify_spec(load(args.spec))
    result = run_spec(spec) if args.run else dict(status="plan", repeat_spec_id=spec["repeat_spec_id"],
        representations=len(spec["sources"]), new_learner_fits=len(fit_jobs(spec)), reference_new_fits=0,
        seeds=list(SEEDS), attempts=spec["attempts"], output_dir=spec["output_dir"], api_queries=0, feature_extractions=0)
    print(json.dumps(result, indent=2, allow_nan=False)); return 0


if __name__ == "__main__": raise SystemExit(main())

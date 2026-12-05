"""Cached-only learner-seed checks for every qualified fresh discovery arm.

Planning freezes the complete formation cohort and explicit source jobs. Running
loads existing feature matrices only, reuses the rich recipient's old seed
references, and changes RF random_state only. No feature/API callback exists.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import repeat_semantic_seeds as repeat
from experiments.semanticurban import discovery_study as discovery

b = repeat.bridge
load, require = repeat.load, repeat.require
SCHEMA = "semanticurban.fresh-discovery-repeats.v1"
SEEDS = (156, 157, 158)
LATEST_STOP = datetime(2026, 12, 4, 10, 20, tzinfo=timezone.utc)


def deadline(spec):
    due = datetime.fromisoformat(spec["due_utc"].replace("Z", "+00:00"))
    require(due.tzinfo is not None and due <= LATEST_STOP,
            "Repeat deadline exceeds the afternoon work margin")
    require(datetime.now(timezone.utc) < due, "Discovery-repeat deadline reached")


def declared_attempts(seal_path):
    """Inventory all frozen attempts, including failed and unchanged attempts."""
    seal = load(seal_path)
    require(seal.get("formations"), "A complete formation cohort is required")
    first = load(b.checked(seal["formations"][0]["config"]))
    discovery.verify_cohort_seal(first, seal_path)
    attempts = []
    for row in seal["formations"]:
        config = load(b.checked(row["config"]))
        result = load(b.checked(row["result"]))
        attempts.append(dict(trial_id=config["trial_id"], policy=config["policy"],
            status=result["status"], selected_id=result["selected_id"],
            needs_repeat=result["status"] == "qualified" and result["selected_id"] != result["root_id"],
            formation_result=row["result"]))
    for row in seal.get("auxiliary_formations", []):
        result = load(b.checked(row["receipt"]))
        receipt = result.get("construction_receipt", {})
        require(result.get("schema") in {
            "semanticurban.matched-discovery-construction.v1.result",
            "semanticurban.matched-discovery-construction.v1.failure"},
            "Auxiliary repeat source must be terminal matched-C result/failure")
        changed = result.get("changed") is True and receipt.get("classification") == "constructed"
        attempts.append(dict(trial_id=row["trial_id"], policy="explicit_alternatives",
            status=receipt.get("classification"), selected_id=result.get("selected_id", receipt.get("selected_id")),
            needs_repeat=changed, formation_result=row["receipt"]))
    require(len({row["trial_id"] for row in attempts}) == len(attempts), "Duplicate formation trial")
    return attempts


def require_complete_sources(attempts, sources, reference_id):
    expected = {row["selected_id"] for row in attempts if row["needs_repeat"]}
    actual = {row["candidate_id"] for row in sources}
    require(reference_id not in expected, "Unchanged recipient needs no new repeat fits")
    require(actual == expected, "Repeat sources must include EVERY qualified changed arm and no selected subset")
    require(len(actual) == len(sources), "Duplicate source representation")


def historical_reference(reference_source, repeat_spec_path):
    old_spec = repeat.verify_spec(load(repeat_spec_path))
    index = {row["candidate_id"]: row for row in old_spec["sources"]}
    cid = reference_source["candidate_id"]
    require(index.get(cid) == reference_source, "Historical repeats do not match the exact rich recipient")
    folder = Path(old_spec["output_dir"])
    summary, progress = load(folder / "summary.json"), load(folder / "progress.json")
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == old_spec["repeat_spec_id"]
            and progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Historical reference batch is incomplete")
    scores = {row["repeat_id"]: row for row in summary["scores"]}
    rows = []
    for job in repeat.repeat_jobs(old_spec):
        if job["source"]["candidate_id"] != cid:
            continue
        result_folder = repeat._fit_directory(old_spec, job)
        result = repeat._saved_repeat(job, result_folder, repeat.COUNTS)
        pin = b.pin(result_folder / "result.json")
        require(scores[job["repeat_id"]]["result_sha256"] == pin["sha256"]
                and scores[job["repeat_id"]]["value"] == result["value"], "Historical repeat summary/result mismatch")
        rows.append(dict(seed=job["seed"], value=result["value"], result=pin,
            model_artifact=result["model_artifact"], matrix_sha256=result["matrix_sha256"],
            target_sha256=result["target_sha256"]))
    require(sorted(row["seed"] for row in rows) == list(SEEDS), "Three exact historical reference seeds required")
    return dict(spec=b.pin(repeat_spec_path), summary=b.pin(folder / "summary.json"),
        inputs=b.pin(folder / "input_manifest.json"), progress=b.pin(folder / "progress.json"), rows=rows)


def build_spec(source_job_paths, reference_job_path, reference_repeat_spec, formation_seal, output_dir, *, due_utc):
    attempts = declared_attempts(formation_seal)
    reference_job, reference = repeat._source_metadata(reference_job_path)
    require(reference["total_width"] == 37, "The frozen rich37 recipient is required")
    entries, jobs = [], []
    for path in source_job_paths:
        job, entry = repeat._source_metadata(path)
        entries.append(entry); jobs.append(job)
    require_complete_sources(attempts, entries, reference["candidate_id"])
    require(all(job["protocol_id"] == reference_job["protocol_id"] and job["learner_params"] == reference_job["learner_params"]
                for job in jobs), "Fresh arms and reference have different protocols/parameters")
    require(all(38 <= row["total_width"] <= 41 for row in entries), "Fresh discovery width differs from declared 1..4 additions")
    output = Path(output_dir).resolve()
    protected = [Path(job["output_dir"]).parent for job in [reference_job, *jobs]]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Repeats need a separate in-mirror output namespace")
    body = dict(schema=SCHEMA, seeds=list(SEEDS), source_seed=155,
        reference_candidate_id=reference["candidate_id"], reference=reference,
        sources=sorted(entries, key=lambda row: row["candidate_id"]), attempts=attempts,
        formation_seal=b.pin(formation_seal), historical_reference=historical_reference(reference, reference_repeat_spec),
        source_protocol_id=reference_job["protocol_id"], output_dir=str(output), due_utc=due_utc,
        implementation=b.pin(__file__), helpers=[b.pin(repeat.__file__), b.pin(b.__file__),
            b.pin(repeat.saved_verification.__file__), b.pin(discovery.__file__)],
        only_changed_learner_parameter="random_state", feedback_to_feature_api=False,
        primary_selection_frozen=True, reuse_reference_fits=True)
    due = datetime.fromisoformat(due_utc.replace("Z", "+00:00"))
    require(due.tzinfo is not None and due <= LATEST_STOP, "Invalid repeat work deadline")
    return {**body, "repeat_spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("source_seed") == 155 and spec.get("only_changed_learner_parameter") == "random_state"
            and spec.get("feedback_to_feature_api") is False and spec.get("primary_selection_frozen") is True
            and spec.get("reuse_reference_fits") is True, "Discovery-repeat contract changed")
    require(spec["repeat_spec_id"] == b.digest({k:v for k,v in spec.items() if k != "repeat_spec_id"}), "Repeat spec identity changed")
    for pin in [spec["implementation"], *spec["helpers"]]: b.checked(pin)
    rebuilt = build_spec([b.checked(row["source_job"]) for row in spec["sources"]],
        b.checked(spec["reference"]["source_job"]), b.checked(spec["historical_reference"]["spec"]),
        b.checked(spec["formation_seal"]), spec["output_dir"], due_utc=spec["due_utc"])
    require(rebuilt == spec, "Frozen cohort, source caches or historical references changed")
    return spec


def fit_jobs(spec):
    result = []
    for source in spec["sources"]:
        original = load(b.checked(source["source_job"]))["learner_params"]
        for seed in SEEDS:
            body = dict(schema=SCHEMA + ".fit", repeat_spec_id=spec["repeat_spec_id"], source=source,
                seed=seed, learner_params={**original, "random_state":seed},
                protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed)))
            result.append({**body, "repeat_id":b.digest(body)})
    return result


def validate_parent_matrices(matrices, reference_id, parent_width=37):
    import numpy as np
    parent = matrices[reference_id]
    for identity, values in matrices.items():
        if identity == reference_id: continue
        for role in ("fit", "score"):
            require(values[role].shape[0] == parent[role].shape[0]
                    and 1 <= values[role].shape[1] - parent_width <= 4
                    and np.array_equal(values[role][:, :parent_width], parent[role]),
                    "Fresh cached matrix changed frozen rich recipient values/order")


def paired_summary(spec, results):
    references = {row["seed"]:row["value"] for row in spec["historical_reference"]["rows"]}
    index = {(row["candidate_id"],row["seed"]):row for row in results}
    rows = []
    for source in spec["sources"]:
        gains = [index[(source["candidate_id"],seed)]["value"] - references[seed] for seed in SEEDS]
        rows.append(dict(candidate_id=source["candidate_id"], trial_ids=[row["trial_id"] for row in spec["attempts"]
            if row["needs_repeat"] and row["selected_id"] == source["candidate_id"]],
            paired_gains=[dict(seed=seed,gain=gain) for seed,gain in zip(SEEDS,gains)],
            mean_gain=sum(gains)/len(gains), positive_seeds=sum(x > 1e-6 for x in gains),
            tied_seeds=sum(abs(x) <= 1e-6 for x in gains), negative_seeds=sum(x < -1e-6 for x in gains)))
    return rows


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec); deadline(spec)
    jobs, saved = fit_jobs(spec), {}
    for job in jobs:
        folder = repeat._fit_directory(spec, job)
        if folder.exists():
            require((folder / "result.json").is_file(), "Interrupted repeat fit preserved; no automatic refit")
            saved[job["repeat_id"]] = repeat._saved_repeat(job, folder, repeat.COUNTS)
    require(not (Path(spec["output_dir"]) / "summary.json").exists() or len(saved) == len(jobs), "Completed repeat summary lacks fits")
    started = time.monotonic()
    matrices, targets, identities = repeat._load_matrices(dict(sources=[spec["reference"], *spec["sources"]]))
    validate_parent_matrices(matrices, spec["reference_candidate_id"])
    for row in spec["historical_reference"]["rows"]:
        require(row["matrix_sha256"] == identities["matrix_sha256"][spec["reference_candidate_id"]]
                and row["target_sha256"] == identities["target_sha256"], "Historical reference input matrices/labels differ")
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][result["candidate_id"]]
                and result["target_sha256"] == identities["target_sha256"], "Saved repeat input identities differ")
    output = Path(spec["output_dir"])
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(repeat_spec_id=spec["repeat_spec_id"], **identities))
    preparation, new_fits = time.monotonic() - started, 0
    for job in jobs:
        if job["repeat_id"] in saved: continue
        deadline(spec)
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
                and ((prediction >= 1) & (prediction <= 23)).all(), "Repeat predictions are invalid")
        cm = np.bincount((targets["score"].astype(np.int64)-1)*23 + prediction.astype(np.int64)-1, minlength=529).reshape(23,23)
        result = dict(repeat_id=job["repeat_id"], protocol_id=job["protocol_id"], source_evaluation_id=job["source"]["evaluation_id"],
            candidate_id=job["source"]["candidate_id"], seed=job["seed"], learner_params=job["learner_params"],
            status="complete", physical_new_fits=1, **repeat.COUNTS, metric_name="pooled_miou", direction="maximize",
            metric_scope=b.METRIC_SCOPE, units="fraction", value_bounds=[0,1], value=b.pooled_miou(cm),
            matrix_sha256=identities["matrix_sha256"][job["source"]["candidate_id"]], target_sha256=identities["target_sha256"],
            confusion_matrix=cm.tolist(), model_artifact=model,
            costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds, scoring_seconds=time.monotonic()-tick))
        b.write_new(folder / "result.json", result); saved[job["repeat_id"]] = result; new_fits += 1
        print(json.dumps(dict(candidate_id=result["candidate_id"],seed=result["seed"],value=result["value"],status="complete")),flush=True)
        del forest; gc.collect()
    summary = dict(schema=SCHEMA + ".summary", repeat_spec_id=spec["repeat_spec_id"], status="complete",
        source_seed=155, seeds=list(SEEDS), reference_candidate_id=spec["reference_candidate_id"],
        physical_new_fits=len(jobs), reference_new_fits=0, attempts=spec["attempts"],
        scores=[dict(candidate_id=row["candidate_id"],seed=row["seed"],value=row["value"],repeat_id=row["repeat_id"],
            result_sha256=b.file_hash(repeat._fit_directory(spec, job) / "result.json"))
            for job in jobs for row in [saved[job["repeat_id"]]]],
        paired_vs_same_seed_recipient=paired_summary(spec, list(saved.values())),
        no_api_feedback=True, no_primary_reselection=True,
        costs=dict(preparation_seconds_recording_invocation=preparation, elapsed_seconds_recording_invocation=time.monotonic()-started,
            completed_fit_seconds=sum(row["costs"]["fit_seconds"] for row in saved.values()),
            completed_scoring_seconds=sum(row["costs"]["scoring_seconds"] for row in saved.values()),
            completed_model_artifact_seconds=sum(row["costs"]["model_artifact_seconds"] for row in saved.values())),
        limits=["Learner-seed checks on the same development cohort; not independent data or fresh-generation trials.",
                "All qualified changed attempts included regardless of seed155 sign; primary results stay frozen."])
    summary_path = output / "summary.json"
    if summary_path.exists():
        old = load(summary_path)
        for key in ("schema","repeat_spec_id","status","physical_new_fits","reference_new_fits","attempts","scores","paired_vs_same_seed_recipient"):
            require(old[key] == summary[key], "Completed discovery-repeat summary differs")
        return {**old,"new_fits_this_invocation":new_fits}
    b.write_new(summary_path,summary)
    return {**summary,"new_fits_this_invocation":new_fits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--request",type=Path,help="Explicit jobs/reference/seal/output/deadline JSON; planning only")
    inputs.add_argument("--spec",type=Path)
    parser.add_argument("--write-spec",type=Path)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args(argv)
    if args.request:
        require(not args.run, "Build/freeze the repeat spec before executing it")
        request=load(args.request)
        spec=build_spec(request["source_jobs"],request["reference_job"],request["reference_repeat_spec"],
            request["formation_seal"],request["output_dir"],due_utc=request["due_utc"])
        if args.write_spec:b.write_new(args.write_spec,spec)
    else:
        require(args.write_spec is None,"Frozen spec owns all metadata")
        spec=verify_spec(load(args.spec))
    result=run_spec(spec) if args.run else dict(status="plan",repeat_spec_id=spec["repeat_spec_id"],
        representations=len(spec["sources"]),new_learner_fits=3*len(spec["sources"]),reference_new_fits=0,
        seeds=list(SEEDS),attempts=spec["attempts"],output_dir=spec["output_dir"],api_queries=0,feature_extractions=0)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

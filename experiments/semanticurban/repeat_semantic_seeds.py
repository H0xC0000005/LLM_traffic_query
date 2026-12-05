"""Separate cached-only RF seed diagnostic. Default CLI plans; --run fits.

Source jobs/caches keep their original seed-155 identities. Only the learner's
random_state changes. This module has no feature/API/preparation callback and
never publishes outcomes into the primary workflow's evaluation store.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban import verify_semantic_result as saved_verification
from experiments.semanticurban.verify_semantic_result import BASE_COLUMNS, _mapping_names, confusion

SEEDS = (156, 157, 158)
COUNTS = {"n_fit": 420000, "n_dev": 247827}
SCHEMA = "semanticurban.cached-seed-repeat.v1"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _source_metadata(path):
    path = Path(path).resolve()
    job = load(path)
    bridge.verify_job(job)
    require(all(job.get(key) == value for key, value in COUNTS.items()), "Source cohort differs from released counts")
    require(job["split"] == "official-development" and job["arm"] == "base_plus_generated", "Source arm differs")
    require(all(job["learner_params"].get(key) == value for key, value in
                {"n_estimators": 32, "n_jobs": 1, "random_state": 155, "max_features": "sqrt"}.items()),
            "Source learner differs from fixed RF32/seed155/CPU1/sqrt")
    params = ("reference_plan", "reference_plan_id", "versions", "learner_params", "n_fit", "n_dev", "split", "arm", "query_chunk")
    require(job["protocol_id"] == bridge.digest({key: job[key] for key in params}), "Source protocol differs")
    output = Path(job["output_dir"])
    progress_path = output.parent / "progress.json"
    progress = load(progress_path)
    require(progress.get("status") == "completed" and progress.get("returncode") == 0
            and progress.get("guard") is None, "Source evaluation is incomplete or guarded")
    result_path, feature_path = output / "learner_result.json", output / "feature_manifest.json"
    result, features = load(result_path), load(feature_path)
    names = _mapping_names(bridge.checked(job["mapping"]))
    require(features.get("schema") == "semanticurban.feature-manifest.v1"
            and features.get("candidate_id") == job["candidate_id"]
            and features.get("evaluation_id") == job["evaluation_id"]
            and features.get("columns") == names, "Source feature manifest differs")
    require(result["job_id"] == job["evaluation_id"] and result["evidence"]["status"] == "complete",
            "Source result is incomplete or mismatched")
    ref = bridge._reference(job)
    records = ref["records"]
    require({row["scene_id"] for row in records} == set(features["scenes"])
            and len(records) == len(features["scenes"]), "Source does not contain every frozen scene cache")
    require(all(sum(row["query_count"] for row in records if row["role"] == role) == job[key]
                for role, key in (("fit", "n_fit"), ("score", "n_dev"))), "Source frozen query counts differ")
    root = (job["extractor"]["sha256"] == ref["pinned_files"]["generated_source"]["sha256"]
            and names == ref["generated_columns"] and job["parent_job"] is None)
    return job, dict(candidate_id=job["candidate_id"], evaluation_id=job["evaluation_id"],
        source_job=bridge.pin(path), feature_manifest=bridge.pin(feature_path), learner_result=bridge.pin(result_path),
        supervisor_progress=bridge.pin(progress_path), source_model=result["model_artifact"],
        supplemental_width=len(names), total_width=len(BASE_COLUMNS) + len(names), is_root=root)


def build_spec(source_job_paths, output_dir):
    """Freeze an explicit complete source list; metadata checks only, no arrays."""
    require(isinstance(source_job_paths, (list, tuple)) and source_job_paths, "Supply explicit source job paths")
    entries, jobs = {}, {}
    for path in source_job_paths:
        job, entry = _source_metadata(path)
        identity = entry["candidate_id"]
        if identity in entries:
            require(job == jobs[identity], "Duplicate candidate has different source jobs")
            continue
        entries[identity], jobs[identity] = entry, job
    roots = [key for key, entry in entries.items() if entry["is_root"]]
    require(len(roots) == 1, "Exactly one frozen Root16 source is required")
    first = jobs[roots[0]]
    require(all(job["protocol_id"] == first["protocol_id"] and job["learner_params"] == first["learner_params"]
                for job in jobs.values()), "Sources do not share the exact primary protocol/parameters")
    output = Path(output_dir).resolve()
    require(output.is_relative_to(bridge.REPO), "Repeat output must stay in the improvement checkout")
    require(all(not output.is_relative_to(Path(job["output_dir"]).parent.parent) for job in jobs.values()),
            "Repeat output must use a separate namespace outside primary evaluations")
    body = dict(schema=SCHEMA, seeds=list(SEEDS), source_seed=155, root_candidate_id=roots[0],
        source_protocol_id=first["protocol_id"], output_dir=str(output),
        sources=sorted(entries.values(), key=lambda entry: (not entry["is_root"], entry["candidate_id"])),
        only_changed_learner_parameter="random_state", implementation=bridge.pin(__file__),
        helper_sources=[bridge.pin(bridge.__file__), bridge.pin(saved_verification.__file__)],
        frozen_primary_selection=True, repeat_feedback_to_feature_api=False)
    return {**body, "repeat_spec_id": bridge.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("source_seed") == 155 and spec.get("only_changed_learner_parameter") == "random_state"
            and spec.get("frozen_primary_selection") is True and spec.get("repeat_feedback_to_feature_api") is False,
            "Repeat contract changed")
    require(spec["repeat_spec_id"] == bridge.digest({k: v for k, v in spec.items() if k != "repeat_spec_id"}),
            "Repeat spec identity differs")
    bridge.checked(spec["implementation"])
    for helper in spec["helper_sources"]:
        bridge.checked(helper)
    rebuilt = build_spec([bridge.checked(entry["source_job"]) for entry in spec["sources"]], spec["output_dir"])
    require(rebuilt == spec, "Frozen source manifests/results/progress changed")
    return spec


def repeat_jobs(spec):
    result = []
    for seed in SEEDS:
        protocol = bridge.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed))
        for source in spec["sources"]:
            params = {**load(source["source_job"]["path"])["learner_params"], "random_state": seed}
            body = dict(schema=SCHEMA + ".fit", repeat_spec_id=spec["repeat_spec_id"], source=source,
                        seed=seed, learner_params=params, protocol_id=protocol)
            result.append({**body, "repeat_id": bridge.digest(body)})
    return result


def _load_matrices(spec):
    """Validate every source/cache before the first new fit; never extract."""
    import numpy as np
    sources = []
    common = None
    for entry in spec["sources"]:
        job = load(bridge.checked(entry["source_job"]))
        bridge._native(job)
        bridge.ingest_result(job)
        bridge.checked(entry["supervisor_progress"])
        bridge.checked(entry["source_model"])
        features = load(bridge.checked(entry["feature_manifest"]))
        ref, manifest = bridge._reference(job), bridge._manifest(job)
        if common is None:
            bases, targets = {"fit": [], "score": []}, {"fit": [], "score": []}
            for record in ref["records"]:
                ids = bridge._ids(manifest, record)
                role = record["role"]
                require(role in bases, "Unexpected frozen role")
                require(record["reference_caches"]["specialist"]["columns"][:len(BASE_COLUMNS)] == list(BASE_COLUMNS),
                        "Cached baseline column order differs")
                bases[role].append(bridge._reference_cache(job, record, "specialist", ids)[:, :len(BASE_COLUMNS)].copy())
                path = bridge.reference_path(job, record["label_file"])
                bridge.checked({"path": str(path), "sha256": record["label_file_sha256"]})
                selected = np.load(path, mmap_mode="r", allow_pickle=False).reshape(-1)[ids]
                labels = np.asarray(selected, dtype=np.uint8)
                require(np.array_equal(labels, selected) and bridge._raw(labels) == record["selected_labels_sha256"]
                        and ((labels >= 1) & (labels <= 23)).all(), "Frozen learner-side label identity differs")
                targets[role].append(labels)
            common = (ref, {role: np.concatenate(rows) for role, rows in bases.items()},
                      {role: np.concatenate(rows) for role, rows in targets.items()})
        else:
            require(ref == common[0], "Sources changed the complete frozen reference")
        values = {"fit": [], "score": []}
        for record in ref["records"]:
            ids = bridge._ids(manifest, record)
            values[record["role"]].append(bridge._saved_features(features["scenes"][record["scene_id"]],
                                        job, record, ids, features["columns"]))
        matrices = {role: np.column_stack((common[1][role], np.concatenate(rows))) for role, rows in values.items()}
        require(matrices["fit"].shape == (job["n_fit"], entry["total_width"])
                and matrices["score"].shape == (job["n_dev"], entry["total_width"]), "Assembled cached matrix shape differs")
        for matrix in matrices.values():
            matrix.flags.writeable = False
        sources.append((entry["candidate_id"], matrices))
    for target in common[2].values():
        target.flags.writeable = False
    matrices = dict(sources)
    identities = dict(matrix_sha256={identity: {role: bridge._raw(value) for role, value in data.items()}
                                    for identity, data in matrices.items()},
                      target_sha256={role: bridge._raw(value) for role, value in common[2].items()})
    return matrices, common[2], identities


def _fit_directory(spec, job):
    return Path(spec["output_dir"]) / "fits" / job["source"]["candidate_id"][:16] / ("seed-" + str(job["seed"]))


def _saved_repeat(job, folder, expected_rows):
    saved = load(folder / "result.json")
    require(saved["repeat_id"] == job["repeat_id"] and saved["protocol_id"] == job["protocol_id"]
            and saved["candidate_id"] == job["source"]["candidate_id"] and saved["seed"] == job["seed"]
            and saved["source_evaluation_id"] == job["source"]["evaluation_id"]
            and saved["learner_params"] == job["learner_params"] and saved["status"] == "complete"
            and type(saved["physical_new_fits"]) is int and saved["physical_new_fits"] == 1 and saved["n_fit"] == expected_rows["n_fit"]
            and saved["n_dev"] == expected_rows["n_dev"] and saved["metric_name"] == "pooled_miou"
            and saved["direction"] == "maximize" and saved["metric_scope"] == bridge.METRIC_SCOPE
            and saved["units"] == "fraction" and saved["value_bounds"] == [0, 1], "Saved repeat identity differs")
    matrix = confusion(saved["confusion_matrix"], queries=expected_rows["n_dev"])
    require(saved["value"] == bridge.pooled_miou(matrix), "Saved repeat pooled metric differs")
    require(Path(saved["model_artifact"]["path"]).resolve() == (folder / "model.joblib").resolve(), "Saved repeat model path differs")
    bridge.checked(saved["model_artifact"])
    require(set(saved["costs"]) == {"fit_seconds", "model_artifact_seconds", "scoring_seconds"}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in saved["costs"].values()), "Saved repeat cost fields differ")
    return saved


def run_spec(spec):
    """One guarded batch; incomplete attempts are preserved, never retried."""
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    verify_spec(spec)
    jobs = repeat_jobs(spec)
    saved = {}
    # Refuse any interrupted fit before starting another member of the batch.
    for job in jobs:
        folder = _fit_directory(spec, job)
        if folder.exists():
            if not (folder / "result.json").is_file():
                raise RuntimeError("Incomplete repeat preserved; no automatic refit")
            saved[job["repeat_id"]] = _saved_repeat(job, folder, COUNTS)
    if (Path(spec["output_dir"]) / "summary.json").exists():
        require(len(saved) == len(jobs), "Completed batch lacks its complete repeat results")
    started = time.monotonic()
    matrices, targets, identities = _load_matrices(spec)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][result["candidate_id"]]
                and result["target_sha256"] == identities["target_sha256"], "Completed repeat input hashes differ")
    preparation = time.monotonic() - started
    output = Path(spec["output_dir"])
    bridge.write_new(output / "spec.snapshot.json", spec)
    bridge.write_new(output / "input_manifest.json", dict(repeat_spec_id=spec["repeat_spec_id"], **identities))
    new_fits = 0
    for job in jobs:
        if job["repeat_id"] in saved:
            continue
        folder = _fit_directory(spec, job)
        folder.mkdir(parents=True, exist_ok=False)
        bridge.write_new(folder / "started.json", dict(repeat_id=job["repeat_id"], learner_params=job["learner_params"]))
        matrix = matrices[job["source"]["candidate_id"]]
        forest = RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"], "Installed RF defaults differ")
        fit_start = time.monotonic()
        forest.fit(matrix["fit"], targets["fit"])
        fit_seconds = time.monotonic() - fit_start
        model_start = time.monotonic()
        joblib.dump(forest, folder / "model.joblib")
        model_pin = bridge.pin(folder / "model.joblib")
        model_seconds = time.monotonic() - model_start
        score_start = time.monotonic()
        predicted = np.asarray(forest.predict(matrix["score"]))
        require(predicted.shape == targets["score"].shape and predicted.dtype.kind in "iu"
                and ((predicted >= 1) & (predicted <= 23)).all(), "Repeat predictions are invalid")
        y = targets["score"].astype(np.int64)
        cm = np.bincount((y - 1) * 23 + predicted.astype(np.int64) - 1, minlength=529).reshape(23, 23)
        require(int(cm.sum()) == COUNTS["n_dev"], "Repeat scored row count differs")
        result = dict(repeat_id=job["repeat_id"], protocol_id=job["protocol_id"],
            source_evaluation_id=job["source"]["evaluation_id"], candidate_id=job["source"]["candidate_id"],
            seed=job["seed"], learner_params=job["learner_params"], status="complete", physical_new_fits=1,
            **COUNTS, metric_name="pooled_miou", direction="maximize", metric_scope=bridge.METRIC_SCOPE,
            units="fraction", value_bounds=[0, 1], value=bridge.pooled_miou(cm),
            matrix_sha256=identities["matrix_sha256"][job["source"]["candidate_id"]], target_sha256=identities["target_sha256"],
            confusion_matrix=cm.tolist(), model_artifact=model_pin,
            costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds, scoring_seconds=time.monotonic() - score_start))
        bridge.write_new(folder / "result.json", result)
        saved[job["repeat_id"]] = result
        new_fits += 1
        print(json.dumps(dict(candidate_id=result["candidate_id"], seed=result["seed"], value=result["value"], status="complete")), flush=True)
        del forest
        gc.collect()
    scores = {(row["candidate_id"], row["seed"]): row["value"] for row in saved.values()}
    pairs = []
    for source in spec["sources"]:
        if source["is_root"]:
            continue
        gains = [scores[(source["candidate_id"], seed)] - scores[(spec["root_candidate_id"], seed)] for seed in SEEDS]
        pairs.append(dict(candidate_id=source["candidate_id"], paired_gains=[dict(seed=seed, gain=gain) for seed, gain in zip(SEEDS, gains)],
            mean_gain=sum(gains) / len(gains), min_gain=min(gains), max_gain=max(gains), positive_seeds=sum(gain > 1e-6 for gain in gains),
            tied_seeds=sum(abs(gain) <= 1e-6 for gain in gains), negative_seeds=sum(gain < -1e-6 for gain in gains)))
    summary = dict(schema=SCHEMA + ".summary", repeat_spec_id=spec["repeat_spec_id"], status="complete",
        seeds=list(SEEDS), source_seed=155, root_candidate_id=spec["root_candidate_id"],
        physical_new_fits=len(jobs), new_fits_in_recording_invocation=new_fits,
        costs=dict(preparation_seconds_recording_invocation=preparation,
                   elapsed_seconds_recording_invocation=time.monotonic() - started,
                   completed_fit_seconds=sum(result["costs"]["fit_seconds"] for result in saved.values()),
                   completed_model_artifact_seconds=sum(result["costs"]["model_artifact_seconds"] for result in saved.values()),
                   completed_scoring_seconds=sum(result["costs"]["scoring_seconds"] for result in saved.values())),
        timing_scope="Recording-invocation times are not multi-invocation batch wall time; completed per-fit stage costs sum all saved fits.",
        scores=[{**{key: result[key] for key in ("candidate_id", "seed", "value", "repeat_id")},
                 "result_sha256": bridge.file_hash(_fit_directory(spec, job) / "result.json")}
                for job in jobs for result in [saved[job["repeat_id"]]]],
        paired_vs_same_seed_root=pairs, no_primary_reselection=True, no_api_feedback=True,
        limits=["Three fixed additional seeds describe learner randomization on the same development cohort, not an independent held-out test.",
                "Original seed-155 choices and results stay fixed; these diagnostics cannot reselect a primary winner."])
    summary_path = output / "summary.json"
    if summary_path.exists():
        old = load(summary_path)
        for key in ("schema", "repeat_spec_id", "status", "seeds", "root_candidate_id", "physical_new_fits", "scores", "paired_vs_same_seed_root"):
            require(old[key] == summary[key], "Completed batch summary differs")
        return {**old, "new_fits_this_invocation": new_fits}
    bridge.write_new(summary_path, summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def describe(spec):
    return dict(status="plan", repeat_spec_id=spec["repeat_spec_id"], seeds=spec["seeds"],
        distinct_representations=len(spec["sources"]), planned_new_fits=len(spec["sources"]) * len(SEEDS),
        root_fresh_fits=len(SEEDS), feature_extractions=0, api_requests=0, new_queries=0,
        output_dir=spec["output_dir"], requires_external_heavy_supervisor=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-jobs", type=Path, help="JSON array of explicit complete primary job paths")
    inputs.add_argument("--spec", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--write-spec", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.source_jobs:
        require(args.output_dir is not None and not args.run, "Source-list mode only plans; provide --output-dir")
        spec = build_spec(load(args.source_jobs), args.output_dir)
        if args.write_spec:
            bridge.write_new(args.write_spec, spec)
    else:
        require(args.output_dir is None and args.write_spec is None, "Frozen spec owns its output namespace")
        spec = verify_spec(load(args.spec))
    print(json.dumps(run_spec(spec) if args.run else describe(spec), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

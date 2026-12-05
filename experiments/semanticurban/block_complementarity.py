"""Cached four-arm block diagnostic; only the missing arrangement arm is fit.

Default CLI plans. Source matrices, models and outcomes stay frozen. No feature
extractor/API callback exists; only a named, recorded cached-column projection
is new. Every arm has effective mtry5, with differing inclusion probabilities.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import fixed_mtry_control as fixed

repeat, b = fixed.repeat, fixed.b
load, require = repeat.load, repeat.require
SEEDS = (155, 156, 157, 158)
SCHEMA = "semanticurban.cached-block-complementarity.v1"
COUNT_NAMES = ("vertical_support_log1p_count_0p30m", "vertical_support_log1p_count_1p00m")
REPEAT_SHA = "600f80278d5c4969a57158117338d41f87f264b5ee894328343e5fa0e5c208b0"
FIXED_SHA = "873b8252cacb69355ef469a253d48be161945a34dcaeceab753bfa48a66759df"


def _helpers():
    require(b.file_hash(repeat.__file__) == REPEAT_SHA and b.file_hash(fixed.__file__) == FIXED_SHA,
            "Frozen cached-evaluation helper changed")


def projection_schema(root_names, full_names, counts_names):
    """Derive by names; positions are checks, never an unchecked slice recipe."""
    require(len(root_names) == 16 and len(full_names) == 26 and len(counts_names) == 18,
            "Expected Root16, rich26 and counts18 supplementary schemas")
    require(len(set(full_names)) == 26 and full_names[:16] == root_names,
            "Rich source does not preserve the ordered Root16 names")
    require(all(name in full_names for name in COUNT_NAMES), "Required logcount feature name is missing")
    positions = [full_names.index(name) for name in COUNT_NAMES]
    require(positions == [20, 25], "Named logcounts are not at the frozen supplementary positions")
    require(counts_names == root_names + list(COUNT_NAMES), "Counts-only schema is not exact Root16 plus named logcounts")
    indices = [index for index, name in enumerate(full_names) if name not in COUNT_NAMES]
    remaining = [full_names[index] for index in indices]
    require(len(remaining) == 24 and remaining[:16] == root_names, "Arrangement projection schema differs")
    return dict(drop_names=list(COUNT_NAMES), drop_supplementary_indices=positions,
        drop_absolute_indices=[len(repeat.BASE_COLUMNS) + value for value in positions],
        kept_absolute_indices=list(range(len(repeat.BASE_COLUMNS))) + [len(repeat.BASE_COLUMNS) + index for index in indices],
        supplementary_names=remaining, total_names=list(repeat.BASE_COLUMNS) + remaining, total_width=35)


def _completed_batch(spec):
    root = Path(spec["output_dir"])
    progress = load(root / "progress.json")
    summary = load(root / "summary.json")
    require(progress.get("status") == "completed" and progress.get("returncode") == 0
            and progress.get("guard") is None and summary.get("status") == "complete",
            "Comparator batch is incomplete or guarded")
    return dict(summary=b.pin(root / "summary.json"), input_manifest=b.pin(root / "input_manifest.json"),
                supervisor=b.pin(root / "progress.json"))


def build_spec(repeat_spec_path, fixed_spec_path, output_dir):
    _helpers()
    seed_spec = repeat.verify_spec(load(repeat_spec_path))
    fixed_spec = fixed.verify_spec(load(fixed_spec_path))
    require(fixed_spec["repeat_spec"] == b.pin(repeat_spec_path), "Fixed control references another repeat spec")
    roots = [entry for entry in seed_spec["sources"] if entry["is_root"]]
    require(len(roots) == 1, "Exactly one Root16 source is required")
    root, full, counts = roots[0], *fixed_spec["sources"]
    names = [repeat._mapping_names(b.checked(load(entry["source_job"]["path"])["mapping"])) for entry in (root, full, counts)]
    projection = projection_schema(*names)
    require([entry["total_width"] for entry in (root, full, counts)] == [27, 37, 29], "Source total widths differ")
    variant_id = b.digest(dict(source_candidate_id=full["candidate_id"], projection=projection, method="manual_cached_projection"))
    output = Path(output_dir).resolve()
    protected = [Path(load(entry["source_job"]["path"])["output_dir"]).parent.parent for entry in (root, full, counts)]
    protected += [Path(seed_spec["output_dir"]), Path(fixed_spec["output_dir"])]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(path) and not path.is_relative_to(output)
            for path in protected), "Projection output must use a separate namespace")
    body = dict(schema=SCHEMA, seeds=list(SEEDS), max_features=5, sources=[root, full, counts],
        repeat_spec=b.pin(repeat_spec_path), fixed_spec=b.pin(fixed_spec_path),
        repeat_batch=_completed_batch(seed_spec), fixed_batch=_completed_batch(fixed_spec),
        source_protocol_id=seed_spec["source_protocol_id"], variant_id=variant_id, projection=projection,
        method="manual_cached_projection", output_dir=str(output), implementation=b.pin(__file__),
        helpers=[b.pin(repeat.__file__), b.pin(fixed.__file__), *seed_spec["helper_sources"]],
        primary_selection_frozen=True, feedback_to_feature_api=False)
    return {**body, "block_spec_id": b.digest(body)}


def verify_spec(spec):
    _helpers()
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and type(spec.get("max_features")) is int and spec["max_features"] == 5
            and spec.get("method") == "manual_cached_projection"
            and spec.get("primary_selection_frozen") is True and spec.get("feedback_to_feature_api") is False,
            "Block diagnostic contract changed")
    require(spec["block_spec_id"] == b.digest({key: value for key, value in spec.items() if key != "block_spec_id"}),
            "Block spec identity differs")
    for item in [spec["implementation"], spec["repeat_spec"], spec["fixed_spec"], *spec["helpers"]]:
        b.checked(item)
    rebuilt = build_spec(b.checked(spec["repeat_spec"]), b.checked(spec["fixed_spec"]), spec["output_dir"])
    require(rebuilt == spec, "Frozen source/comparator/projection provenance changed")
    return spec


def fit_jobs(spec):
    original = load(spec["sources"][1]["source_job"]["path"])["learner_params"]
    jobs = []
    for seed in SEEDS:
        params = {**original, "random_state": seed, "max_features": 5}
        body = dict(block_spec_id=spec["block_spec_id"], variant_id=spec["variant_id"], seed=seed,
                    learner_params=params, source_evaluation_id=spec["sources"][1]["evaluation_id"],
                    protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"], seed=seed, max_features=5)))
        jobs.append({**body, "fit_id": b.digest(body)})
    return jobs


def _folder(spec, job):
    return Path(spec["output_dir"]) / "fits" / ("seed-" + str(job["seed"]))


def _saved(job, folder):
    saved = load(folder / "result.json")
    expected = {**job, **repeat.COUNTS, "metric_name": "pooled_miou", "direction": "maximize",
                "metric_scope": b.METRIC_SCOPE, "units": "fraction", "value_bounds": [0, 1], "status": "complete"}
    require(all(saved.get(key) == value for key, value in expected.items()) and type(saved["physical_new_fits"]) is int
            and saved["physical_new_fits"] == 1, "Completed arrangement result identity differs")
    cm = repeat.confusion(saved["confusion_matrix"], queries=repeat.COUNTS["n_dev"])
    require(saved["value"] == b.pooled_miou(cm), "Arrangement pooled metric differs")
    require(Path(saved["model_artifact"]["path"]).resolve() == (folder / "model.joblib").resolve(), "Arrangement model path differs")
    b.checked(saved["model_artifact"])
    require(set(saved["costs"]) == {"fit_seconds", "model_artifact_seconds", "scoring_seconds"}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in saved["costs"].values()),
            "Arrangement cost fields differ")
    return saved


def _comparators(spec, identities):
    """Pin-checked saved reads only; no evaluator execution or predictions."""
    seed_spec = repeat.verify_spec(load(b.checked(spec["repeat_spec"])))
    control_spec = fixed.verify_spec(load(b.checked(spec["fixed_spec"])))
    seed_summary = load(b.checked(spec["repeat_batch"]["summary"]))
    control_summary = load(b.checked(spec["fixed_batch"]["summary"]))
    seed_inputs = load(b.checked(spec["repeat_batch"]["input_manifest"]))
    control_inputs = load(b.checked(spec["fixed_batch"]["input_manifest"]))
    require(seed_inputs["repeat_spec_id"] == seed_spec["repeat_spec_id"]
            and control_inputs["control_spec_id"] == control_spec["control_spec_id"], "Comparator input manifest identity differs")
    seed_jobs = {(job["source"]["candidate_id"], job["seed"]): job for job in repeat.repeat_jobs(seed_spec)}
    score_pins = {row["repeat_id"]: row for row in seed_summary["scores"]}
    rows = []
    root, full, counts = spec["sources"]
    for source, arm in ((root, "original16"), (counts, "original16_plus_counts")):
        cid = source["candidate_id"]
        primary_job = load(b.checked(source["source_job"]))
        require(primary_job["learner_params"]["max_features"] == "sqrt" and math.isqrt(source["total_width"]) == 5,
                "Root/counts comparator does not have effective mtry5")
        primary = b.ingest_result(primary_job)
        b.checked(source["learner_result"])
        rows.append(dict(arm=arm, seed=155, value=primary["value"], result=source["learner_result"]))
        for seed in SEEDS[1:]:
            job = seed_jobs[(cid, seed)]
            folder = repeat._fit_directory(seed_spec, job)
            result = repeat._saved_repeat(job, folder, repeat.COUNTS)
            require(result["matrix_sha256"] == identities["matrix_sha256"][cid]
                    and result["target_sha256"] == identities["target_sha256"]
                    and seed_inputs["matrix_sha256"][cid] == result["matrix_sha256"]
                    and seed_inputs["target_sha256"] == result["target_sha256"], "Root/counts comparator input hashes differ")
            require(score_pins[job["repeat_id"]]["result_sha256"] == b.file_hash(folder / "result.json")
                    and score_pins[job["repeat_id"]]["value"] == result["value"], "Repeat comparator result pin differs")
            rows.append(dict(arm=arm, seed=seed, value=result["value"], result=b.pin(folder / "result.json")))
    for job in fixed.control_jobs(control_spec):
        folder = fixed._folder(control_spec, job)
        result = fixed._saved(job, folder)
        require(result["matrix_sha256"] == identities["matrix_sha256"][full["candidate_id"]]
                and result["target_sha256"] == identities["target_sha256"]
                and control_inputs["matrix_sha256"][full["candidate_id"]] == result["matrix_sha256"]
                and control_inputs["target_sha256"] == result["target_sha256"], "Rich fixed5 comparator input hashes differ")
        pin = b.pin(folder / "result.json")
        require(pin in control_summary["results"] and next(row for row in control_summary["comparisons"]
                if row["seed"] == job["seed"])["full37_mtry5"] == result["value"], "Fixed5 comparator result pin differs")
        rows.append(dict(arm="original16_plus_both", seed=job["seed"], value=result["value"], result=pin))
    require(len(rows) == 12, "Four-arm diagnostic requires twelve complete existing comparators")
    return rows


def _projection(spec):
    """Only source caches are read; shared values must match before fitting."""
    import numpy as np
    matrices, targets, identities = repeat._load_matrices(dict(sources=spec["sources"]))
    root, full, counts = spec["sources"]
    schema = spec["projection"]
    count_indices = list(range(27)) + schema["drop_absolute_indices"]
    for role in ("fit", "score"):
        whole = matrices[full["candidate_id"]][role]
        require(np.array_equal(whole[:, :27], matrices[root["candidate_id"]][role]), "Rich source changed shared Root16 values")
        require(np.array_equal(whole[:, count_indices], matrices[counts["candidate_id"]][role]), "Counts cache is not exact shared rich values")
    projected = {role: matrices[full["candidate_id"]][role][:, schema["kept_absolute_indices"]].copy()
                 for role in ("fit", "score")}
    require(all(value.dtype == np.float32 and value.shape == (repeat.COUNTS["n_fit" if role == "fit" else "n_dev"], 35)
                and np.isfinite(value).all() for role, value in projected.items()), "Arrangement projection matrix shape differs")
    for matrix in projected.values():
        matrix.flags.writeable = False
    identities["projection_matrix_sha256"] = {role: b._raw(value) for role, value in projected.items()}
    return projected, targets, identities


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec)
    jobs, saved = fit_jobs(spec), {}
    for job in jobs:
        folder = _folder(spec, job)
        if folder.exists():
            if not (folder / "result.json").is_file():
                raise RuntimeError("Incomplete arrangement fit preserved; no automatic refit")
            saved[job["fit_id"]] = _saved(job, folder)
    output = Path(spec["output_dir"])
    if (output / "summary.json").exists():
        require(len(saved) == 4, "Completed block summary lacks complete fits")
    started = time.monotonic()
    matrix, targets, identities = _projection(spec)
    comparators = _comparators(spec, identities)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["projection_matrix_sha256"]
                and result["target_sha256"] == identities["target_sha256"], "Completed arrangement input hashes differ")
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(block_spec_id=spec["block_spec_id"], projection=spec["projection"], **identities))
    b.write_new(output / "comparators.snapshot.json", comparators)
    preparation = time.monotonic() - started
    new_fits = 0
    for job in jobs:
        if job["fit_id"] in saved:
            continue
        folder = _folder(spec, job)
        folder.mkdir(parents=True, exist_ok=False)
        b.write_new(folder / "started.json", job)
        forest = RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"], "Installed RF parameters differ")
        tick = time.monotonic()
        forest.fit(matrix["fit"], targets["fit"])
        fit_seconds = time.monotonic() - tick
        tick = time.monotonic()
        joblib.dump(forest, folder / "model.joblib")
        model = b.pin(folder / "model.joblib")
        model_seconds = time.monotonic() - tick
        tick = time.monotonic()
        prediction = np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction >= 1) & (prediction <= 23)).all(), "Arrangement predictions invalid")
        cm = np.bincount((targets["score"].astype(np.int64) - 1) * 23 + prediction.astype(np.int64) - 1,
                         minlength=529).reshape(23, 23)
        result = {**job, **repeat.COUNTS, "status": "complete", "physical_new_fits": 1,
            "metric_name": "pooled_miou", "direction": "maximize", "metric_scope": b.METRIC_SCOPE,
            "units": "fraction", "value_bounds": [0, 1], "value": b.pooled_miou(cm), "confusion_matrix": cm.tolist(),
            "matrix_sha256": identities["projection_matrix_sha256"], "target_sha256": identities["target_sha256"],
            "model_artifact": model, "costs": dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds,
                                                    scoring_seconds=time.monotonic() - tick)}
        b.write_new(folder / "result.json", result)
        saved[job["fit_id"]] = result
        new_fits += 1
        print(json.dumps(dict(seed=job["seed"], value=result["value"], status="complete")), flush=True)
        del forest
        gc.collect()
    lookup = {(row["arm"], row["seed"]): row["value"] for row in comparators}
    rows = []
    for job in jobs:
        seed = job["seed"]
        root = lookup[("original16", seed)]
        counts = lookup[("original16_plus_counts", seed)]
        both = lookup[("original16_plus_both", seed)]
        arrangement = saved[job["fit_id"]]["value"]
        rows.append(dict(seed=seed, original16=root, original16_plus_counts=counts,
            original16_plus_arrangement=arrangement, original16_plus_both=both,
            counts_alone_gain=counts-root, arrangement_alone_gain=arrangement-root, both_gain=both-root,
            counts_given_arrangement=both-arrangement, arrangement_given_counts=both-counts,
            descriptive_interaction=both-arrangement-counts+root))
    contrast_names = ("counts_alone_gain", "arrangement_alone_gain", "both_gain", "counts_given_arrangement",
                      "arrangement_given_counts", "descriptive_interaction")
    contrasts = {key: dict(mean=sum(row[key] for row in rows)/4, min=min(row[key] for row in rows),
                 max=max(row[key] for row in rows), positive_seeds=sum(row[key] > 1e-6 for row in rows),
                 tied_seeds=sum(abs(row[key]) <= 1e-6 for row in rows), negative_seeds=sum(row[key] < -1e-6 for row in rows))
                 for key in contrast_names}
    summary = dict(schema=SCHEMA + ".summary", block_spec_id=spec["block_spec_id"], status="complete", physical_new_fits=4,
        new_fits_in_recording_invocation=new_fits, comparisons=rows, contrasts=contrasts,
        results=[b.pin(_folder(spec, job) / "result.json") for job in jobs],
        costs=dict(preparation_seconds_recording_invocation=preparation, elapsed_seconds_recording_invocation=time.monotonic()-started,
            **{key: sum(row["costs"][key] for row in saved.values()) for key in ("fit_seconds", "scoring_seconds", "model_artifact_seconds")}),
        timing_scope="Recording invocation times are not multi-invocation batch wall time; completed per-fit costs sum all saved fits.",
        primary_selection_frozen=True, feedback_to_feature_api=False,
        limits=["This is a closed cached-column block comparison, not a new generated feature trial.",
                "Interaction is the descriptive pooled-mIoU contrast F-A-C+R, not a physical or causal mechanism.",
                "All arms use effective mtry5, but widths27/29/35/37 imply different inclusion probabilities.",
                "Four fixed seeds on the same development cohort cannot establish significance, held-out generalization or a new primary winner."])
    if (output / "summary.json").exists():
        previous = load(output / "summary.json")
        for key in ("schema", "block_spec_id", "status", "physical_new_fits", "comparisons", "contrasts", "results"):
            require(previous[key] == summary[key], "Completed block summary differs")
        return {**previous, "new_fits_this_invocation": new_fits}
    b.write_new(output / "summary.json", summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def describe(spec):
    return dict(status="plan", block_spec_id=spec["block_spec_id"], variant_id=spec["variant_id"], seeds=list(SEEDS),
        planned_new_fits=4, total_width=35, max_features=5, drop_names=spec["projection"]["drop_names"],
        drop_absolute_indices=spec["projection"]["drop_absolute_indices"], feature_extractions=0, api_requests=0,
        new_queries=0, output_dir=spec["output_dir"], requires_external_heavy_supervisor=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--repeat-spec", type=Path)
    parser.add_argument("--fixed-spec", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--write-spec", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.spec:
        require(not any((args.repeat_spec, args.fixed_spec, args.output_dir, args.write_spec)), "Frozen block spec owns its inputs/output")
        spec = verify_spec(load(args.spec))
    else:
        require(args.repeat_spec and args.fixed_spec and args.output_dir and not args.run,
                "Spec creation is plan-only; provide repeat/fixed specs and output directory")
        spec = build_spec(args.repeat_spec, args.fixed_spec, args.output_dir)
        if args.write_spec:
            b.write_new(args.write_spec, spec)
    print(json.dumps(run_spec(spec) if args.run else describe(spec), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

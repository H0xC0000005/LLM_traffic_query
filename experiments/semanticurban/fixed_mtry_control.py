"""Separate cached-only C1 max_features=5 diagnostic; default CLI only plans.

Four fixed seeds change only max_features relative to the corresponding C1
sqrt learner. This never enters primary selection or feeds feature designers.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import repeat_semantic_seeds as repeat

b = repeat.bridge
load, require = repeat.load, repeat.require
HELPER_SHA256 = "600f80278d5c4969a57158117338d41f87f264b5ee894328343e5fa0e5c208b0"
SEEDS = (155, 156, 157, 158)
WIDTHS = (37, 29)
SCHEMA = "semanticurban.cached-fixed-mtry.v1"


def _helper():
    require(b.file_hash(repeat.__file__) == HELPER_SHA256, "Frozen cache helper changed")


def build_spec(full_job, counts_job, repeat_spec, output_dir):
    """Read metadata only; publish no arrays, fits, extraction or queries."""
    _helper()
    entries, jobs = [], []
    for path in (full_job, counts_job):
        job, entry = repeat._source_metadata(path)
        jobs.append(job)
        entries.append(entry)
    require(tuple(entry["total_width"] for entry in entries) == WIDTHS,
            "Expected C1 full37 and C2 counts29")
    require(jobs[0]["candidate_id"] != jobs[1]["candidate_id"]
            and jobs[0]["protocol_id"] == jobs[1]["protocol_id"]
            and jobs[0]["learner_params"] == jobs[1]["learner_params"], "Source protocols differ")
    names = [repeat._mapping_names(b.checked(job["mapping"])) for job in jobs]
    require(set(names[1]).issubset(names[0]) and len(names[0]) - len(names[1]) == 8,
            "Counts mapping is not the eight-output ablation")
    source = repeat.verify_spec(load(repeat_spec))
    indexed = {entry["candidate_id"]: entry for entry in source["sources"]}
    require(all(indexed.get(entry["candidate_id"]) == entry for entry in entries),
            "Repeat batch does not pin these exact primary sources")
    output = Path(output_dir).resolve()
    require(output.is_relative_to(b.REPO), "Control output must stay in improvement checkout")
    namespaces = [Path(job["output_dir"]).parent.parent for job in jobs] + [Path(source["output_dir"])]
    require(all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in namespaces),
            "Control output must be separate from primary and repeat evaluations")
    body = dict(schema=SCHEMA, seeds=list(SEEDS), max_features=5, sources=entries,
        repeat_spec=b.pin(repeat_spec), source_protocol_id=jobs[0]["protocol_id"], output_dir=str(output),
        implementation=b.pin(__file__), frozen_cache_helper=b.pin(repeat.__file__),
        helper_sources=source["helper_sources"], only_changed_parameter_vs_same_seed="max_features",
        primary_selection_frozen=True, feedback_to_feature_api=False)
    return {**body, "control_spec_id": b.digest(body)}


def verify_spec(spec):
    _helper()
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and type(spec.get("max_features")) is int and spec["max_features"] == 5
            and spec.get("only_changed_parameter_vs_same_seed") == "max_features"
            and spec.get("primary_selection_frozen") is True and spec.get("feedback_to_feature_api") is False,
            "Fixed-mtry contract changed")
    require(spec["control_spec_id"] == b.digest({k: v for k, v in spec.items() if k != "control_spec_id"}),
            "Control spec identity differs")
    for item in [spec["implementation"], spec["frozen_cache_helper"], spec["repeat_spec"], *spec["helper_sources"]]:
        b.checked(item)
    rebuilt = build_spec(*(b.checked(entry["source_job"]) for entry in spec["sources"]),
                         b.checked(spec["repeat_spec"]), spec["output_dir"])
    require(rebuilt == spec, "Frozen control sources changed")
    return spec


def control_jobs(spec):
    source = spec["sources"][0]
    original = load(b.checked(source["source_job"]))["learner_params"]
    jobs = []
    for seed in SEEDS:
        params = {**original, "random_state": seed, "max_features": 5}
        protocol = b.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed, max_features=5))
        body = dict(control_spec_id=spec["control_spec_id"], source=source, seed=seed,
                    learner_params=params, protocol_id=protocol)
        jobs.append({**body, "control_id": b.digest(body)})
    return jobs


def _folder(spec, job):
    return Path(spec["output_dir"]) / "fits" / ("seed-" + str(job["seed"]))


def _saved(job, folder):
    saved = load(folder / "result.json")
    expected = dict(control_id=job["control_id"], protocol_id=job["protocol_id"],
        source_evaluation_id=job["source"]["evaluation_id"], candidate_id=job["source"]["candidate_id"],
        seed=job["seed"], learner_params=job["learner_params"], status="complete", physical_new_fits=1,
        **repeat.COUNTS, metric_name="pooled_miou", direction="maximize", metric_scope=b.METRIC_SCOPE,
        units="fraction", value_bounds=[0, 1])
    require(all(saved.get(key) == value for key, value in expected.items())
            and type(saved["physical_new_fits"]) is int, "Completed control identity differs")
    matrix = repeat.confusion(saved["confusion_matrix"], queries=repeat.COUNTS["n_dev"])
    require(saved["value"] == b.pooled_miou(matrix), "Completed control metric differs")
    require(Path(saved["model_artifact"]["path"]).resolve() == (folder / "model.joblib").resolve(),
            "Completed control model path differs")
    b.checked(saved["model_artifact"])
    require(set(saved["costs"]) == {"fit_seconds", "model_artifact_seconds", "scoring_seconds"}
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in saved["costs"].values()),
            "Completed control costs differ")
    return saved


def _comparators(spec, identities):
    """Strict saved-result reads, never run the source/repeat evaluator."""
    rows = []
    repeat_spec = repeat.verify_spec(load(b.checked(spec["repeat_spec"])))
    jobs = {(job["source"]["candidate_id"], job["seed"]): job for job in repeat.repeat_jobs(repeat_spec)}
    input_manifest = load(Path(repeat_spec["output_dir"]) / "input_manifest.json")
    require(input_manifest["repeat_spec_id"] == repeat_spec["repeat_spec_id"], "Repeat input identity differs")
    for source in spec["sources"]:
        cid = source["candidate_id"]
        primary = load(b.checked(source["learner_result"]))
        cm = repeat.confusion(primary["confusion_matrix"], queries=repeat.COUNTS["n_dev"])
        require(primary["evidence"]["value"] == b.pooled_miou(cm), "Primary comparator metric differs")
        rows.append(dict(candidate_id=cid, seed=155, value=primary["evidence"]["value"],
                         result=source["learner_result"], max_features="sqrt"))
        for seed in SEEDS[1:]:
            job = jobs[(cid, seed)]
            folder = repeat._fit_directory(repeat_spec, job)
            require((folder / "result.json").is_file(), "Required sqrt comparator is incomplete; no control fit")
            saved = repeat._saved_repeat(job, folder, repeat.COUNTS)
            require(saved["matrix_sha256"] == identities["matrix_sha256"][cid]
                    and saved["target_sha256"] == identities["target_sha256"]
                    and input_manifest["matrix_sha256"][cid] == saved["matrix_sha256"]
                    and input_manifest["target_sha256"] == saved["target_sha256"], "Comparator input hashes differ")
            rows.append(dict(candidate_id=cid, seed=seed, value=saved["value"],
                             result=b.pin(folder / "result.json"), max_features="sqrt"))
    return rows


def run_spec(spec):
    """Caller must supply heavy supervisor; interrupted fit directories refuse."""
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    verify_spec(spec)
    jobs, saved = control_jobs(spec), {}
    for job in jobs:
        folder = _folder(spec, job)
        if folder.exists():
            if not (folder / "result.json").is_file():
                raise RuntimeError("Incomplete control preserved; no automatic refit")
            saved[job["control_id"]] = _saved(job, folder)
    output = Path(spec["output_dir"])
    if (output / "summary.json").exists():
        require(len(saved) == len(jobs), "Completed control summary lacks complete fits")
    started = time.monotonic()
    matrices, targets, identities = repeat._load_matrices(dict(sources=spec["sources"]))
    full, counts = spec["sources"]
    full_names, counts_names = [repeat._mapping_names(b.checked(load(entry["source_job"]["path"])["mapping"]))
                               for entry in spec["sources"]]
    indices = list(range(len(repeat.BASE_COLUMNS))) + [len(repeat.BASE_COLUMNS) + full_names.index(n) for n in counts_names]
    require(all(np.array_equal(matrices[full["candidate_id"]][role][:, indices], matrices[counts["candidate_id"]][role])
                for role in ("fit", "score")), "Counts cache does not preserve shared full-matrix values")
    comparisons = _comparators(spec, identities)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][full["candidate_id"]]
                and result["target_sha256"] == identities["target_sha256"], "Completed control input hashes differ")
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(control_spec_id=spec["control_spec_id"], **identities))
    b.write_new(output / "comparators.snapshot.json", comparisons)
    preparation = time.monotonic() - started
    new_fits = 0
    matrix = matrices[full["candidate_id"]]
    del matrices
    for job in jobs:
        if job["control_id"] in saved:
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
                and ((prediction >= 1) & (prediction <= 23)).all(), "Control predictions invalid")
        cm = np.bincount((targets["score"].astype(np.int64) - 1) * 23 + prediction.astype(np.int64) - 1,
                         minlength=529).reshape(23, 23)
        result = dict(control_id=job["control_id"], protocol_id=job["protocol_id"],
            source_evaluation_id=full["evaluation_id"], candidate_id=full["candidate_id"], seed=job["seed"],
            learner_params=job["learner_params"], status="complete", physical_new_fits=1,
            **repeat.COUNTS, metric_name="pooled_miou", direction="maximize", metric_scope=b.METRIC_SCOPE,
            units="fraction", value_bounds=[0, 1], value=b.pooled_miou(cm), confusion_matrix=cm.tolist(),
            matrix_sha256=identities["matrix_sha256"][full["candidate_id"]], target_sha256=identities["target_sha256"],
            model_artifact=model, costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds,
                                             scoring_seconds=time.monotonic() - tick))
        b.write_new(folder / "result.json", result)
        saved[job["control_id"]] = result
        new_fits += 1
        print(json.dumps(dict(seed=job["seed"], value=result["value"], status="complete")), flush=True)
        del forest
        gc.collect()
    lookup = {(row["candidate_id"], row["seed"]): row["value"] for row in comparisons}
    pairs = [dict(seed=job["seed"], full37_mtry5=saved[job["control_id"]]["value"],
        full37_sqrt_mtry6=lookup[(full["candidate_id"], job["seed"])],
        counts29_sqrt_mtry5=lookup[(counts["candidate_id"], job["seed"])],
        full5_minus_full_sqrt=saved[job["control_id"]]["value"] - lookup[(full["candidate_id"], job["seed"])],
        full5_minus_counts5=saved[job["control_id"]]["value"] - lookup[(counts["candidate_id"], job["seed"])])
        for job in jobs]
    summary = dict(schema=SCHEMA + ".summary", control_spec_id=spec["control_spec_id"], status="complete",
        physical_new_fits=4, new_fits_in_recording_invocation=new_fits, comparisons=pairs,
        results=[b.pin(_folder(spec, job) / "result.json") for job in jobs],
        costs=dict(preparation_seconds_recording_invocation=preparation,
            elapsed_seconds_recording_invocation=time.monotonic() - started,
            **{key: sum(row["costs"][key] for row in saved.values()) for key in
               ("fit_seconds", "scoring_seconds", "model_artifact_seconds")}),
        timing_scope="Invocation timing is not multi-invocation batch wall time; per-fit costs sum completed fits.",
        primary_selection_frozen=True, feedback_to_feature_api=False,
        limits=["Fixed mtry removes the 6-to-5 integer jump, while 37 versus 29 columns and feature inclusion probabilities remain different.",
                "Nominal per-split inclusion: full sqrt 6/37; full fixed 5/37; counts sqrt 5/29. These are not causal attribution or a physical-mechanism test.",
                "Four fixed learner seeds on the same development cohort cannot establish held-out generalization or reselect the primary winner."])
    if (output / "summary.json").exists():
        previous = load(output / "summary.json")
        for key in ("schema", "control_spec_id", "status", "physical_new_fits", "comparisons", "results"):
            require(previous[key] == summary[key], "Completed control summary differs")
        return {**previous, "new_fits_this_invocation": new_fits}
    b.write_new(output / "summary.json", summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def describe(spec):
    return dict(status="plan", control_spec_id=spec["control_spec_id"], seeds=list(SEEDS),
        planned_new_fits=4, total_width=37, max_features=5, feature_extractions=0, api_requests=0,
        new_queries=0, output_dir=spec["output_dir"], requires_external_heavy_supervisor=True,
        only_changed_parameter_vs_same_seed="max_features", primary_selection_frozen=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--full-job", type=Path)
    parser.add_argument("--counts-job", type=Path)
    parser.add_argument("--repeat-spec", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--write-spec", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.spec:
        require(not any((args.full_job, args.counts_job, args.repeat_spec, args.output_dir, args.write_spec)),
                "Frozen spec owns all inputs and output namespace")
        spec = verify_spec(load(args.spec))
    else:
        require(all((args.full_job, args.counts_job, args.repeat_spec, args.output_dir)) and not args.run,
                "Creation is plan-only; provide both jobs, repeat spec and output directory")
        spec = build_spec(args.full_job, args.counts_job, args.repeat_spec, args.output_dir)
        if args.write_spec:
            b.write_new(args.write_spec, spec)
    print(json.dumps(run_spec(spec) if args.run else describe(spec), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

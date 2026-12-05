"""Manual same-marginal IC scalar alignment control; plan by default.

Four fresh RF32 fits only after an explicit run. No extraction or feature API.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import repeat_semantic_seeds as repeat
from experiments.semanticurban import union_complementarity as union

b = repeat.bridge
load, require = repeat.load, repeat.require
SCHEMA = "semanticurban.ic-alignment-control.v1"
SEEDS = (155, 156, 157, 158)
PERMUTATION_SEEDS = {"fit": 20261203, "score": 20261204}
ROOT_ID = "5f68d4dc174e35ae61b8405f4fa13d1488109445ad48d7bab4d0dca8138b7dc4"
IC_ID = "6df391ba60b8d94a0caebfcbe26fe046eab6fc66b3be7cbbfbe70b6e9653b9b1"
REPEAT_SHA = "600f80278d5c4969a57158117338d41f87f264b5ee894328343e5fa0e5c208b0"
UNION_SHA = "30798dca47a76654d8be8ebdfceb6e8ef5ddde41232e910d70d4d3181cac8bcf"
DECLARATION = b.REPO / "temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/ic_alignment_control/v1/PREDECLARATION.json"
DECLARATION_SHA = "d33752fd3abf6be869fff6226aede6219d77470d1f5d0f25be1209b3e6f87575"


def _completed_union(spec):
    folder = Path(spec["output_dir"])
    summary, progress = load(folder / "summary.json"), load(folder / "progress.json")
    require(summary.get("status") == "complete" and summary.get("union_spec_id") == spec["union_spec_id"]
            and summary.get("physical_new_fits") == 7 and progress.get("status") == "completed"
            and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Union repeats must complete before the alignment control can be frozen")
    jobs = union.fit_jobs(spec)
    pins = {row["path"]: row for row in summary["results"]}
    require(len(pins) == 7, "Union summary must pin all seven completed results")
    actual = []
    for job in jobs:
        result_path = union._folder(spec, job) / "result.json"
        pin = pins.get(str(result_path.resolve()))
        require(pin is not None, "Union result pin is missing")
        b.checked(pin)
        if job["arm"] == "input_scalar":
            result = union._saved(job, result_path.parent)
            actual.append(dict(seed=job["seed"], result=b.pin(result_path),
                               model=result["model_artifact"]))
    require([row["seed"] for row in actual] == list(SEEDS[1:]), "Actual IC repeats are incomplete")
    return dict(summary=b.pin(folder / "summary.json"), progress=b.pin(folder / "progress.json"),
                inputs=b.pin(folder / "input_manifest.json"), actual_repeats=actual)


def build_spec(root_job, ic_job, union_spec, output_dir):
    """Metadata only; refuses incomplete actual IC/repeat comparators."""
    require(b.file_hash(repeat.__file__) == REPEAT_SHA and b.file_hash(union.__file__) == UNION_SHA,
            "Frozen cache/union helper changed")
    require(b.file_hash(DECLARATION) == DECLARATION_SHA, "Prospective alignment declaration changed")
    declaration = load(DECLARATION)
    require(declaration.get("root_has_seen_ic_primary_score") is False
            and declaration["design"]["seeds"] == list(SEEDS)
            and declaration["design"]["new_fits"] == 4, "Alignment predeclaration differs")
    pairs = [repeat._source_metadata(path) for path in (root_job, ic_job)]
    jobs, sources = [row[0] for row in pairs], [row[1] for row in pairs]
    require(sources[0]["candidate_id"] == ROOT_ID and sources[0]["is_root"]
            and sources[1]["candidate_id"] == IC_ID and not sources[1]["is_root"]
            and jobs[1]["parent_job"] == jobs[0] and jobs[1]["protocol_id"] == jobs[0]["protocol_id"]
            and jobs[1]["learner_params"] == jobs[0]["learner_params"], "Root/IC source protocol differs")
    names = [repeat._mapping_names(b.checked(job["mapping"])) for job in jobs]
    require(len(names[0]) == 16 and len(names[1]) == 17 and names[1][:16] == names[0]
            and names[1][-1] not in names[0] and [row["total_width"] for row in sources] == [27, 28],
            "Alignment requires exactly one appended IC scalar after the shared27 columns")
    uspec = union.verify_spec(load(union_spec))
    require(uspec["sources"][0] == sources[0] and uspec["sources"][2] == sources[1]
            and uspec["union_schema"]["scalar_name"] == names[1][-1],
            "Union batch does not bind the exact root and IC sources")
    batch = _completed_union(uspec)
    output = Path(output_dir).resolve()
    protected = [Path(job["output_dir"]).parent.parent for job in jobs] + [Path(uspec["output_dir"])]
    require(output.is_relative_to(b.REPO)
            and all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in protected),
            "Alignment control needs a separate output namespace")
    policy = dict(algorithm="NumPy Generator(PCG64).permutation", seeds=dict(PERMUTATION_SEEDS),
                  partition_scope="complete frozen fit/score partitions, separately",
                  reused_for_all_learner_seeds=True, retries=0)
    representation_id = b.digest(dict(candidate_id=IC_ID, policy=policy, columns=names[1]))
    helpers = {row["path"]: row for row in uspec["helpers"]}
    helpers[str(Path(union.__file__).resolve())] = b.pin(union.__file__)
    body = dict(schema=SCHEMA, sources=sources, source_protocol_id=jobs[0]["protocol_id"],
        union_spec=b.pin(union_spec), union_batch=batch, predeclaration=b.pin(DECLARATION),
        columns=list(repeat.BASE_COLUMNS) + names[1], scalar_absolute_index=27,
        representation_id=representation_id, permutation_policy=policy, seeds=list(SEEDS),
        output_dir=str(output), implementation=b.pin(__file__), helpers=[helpers[key] for key in sorted(helpers)],
        method="manual_scalar_alignment_negative_control", run_regardless_of_ic_sign=True,
        primary_selection_frozen=True, feedback_to_feature_api=False)
    return {**body, "alignment_spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("run_regardless_of_ic_sign") is True and spec.get("primary_selection_frozen") is True
            and spec.get("feedback_to_feature_api") is False
            and spec.get("method") == "manual_scalar_alignment_negative_control", "Alignment contract changed")
    require(spec["alignment_spec_id"] == b.digest({key: value for key, value in spec.items() if key != "alignment_spec_id"}),
            "Alignment spec identity differs")
    for pin in [spec["implementation"], spec["predeclaration"], *spec["helpers"]]: b.checked(pin)
    rebuilt = build_spec(*(b.checked(row["source_job"]) for row in spec["sources"]),
                         b.checked(spec["union_spec"]), spec["output_dir"])
    require(rebuilt == spec, "Frozen alignment sources or comparators changed")
    return spec


def _scalar_summary(sorted_values):
    import numpy as np
    sorted_values = np.asarray(sorted_values, dtype=np.float64)
    return dict(n_rows=len(sorted_values), n_finite=int(np.isfinite(sorted_values).sum()),
        sentinel_count=int((sorted_values == -1).sum()),
        mean=float(np.mean(sorted_values, dtype=np.float64)) if len(sorted_values) else None,
        median=float(np.median(sorted_values)) if len(sorted_values) else None,
        p05=float(np.quantile(sorted_values, .05)) if len(sorted_values) else None,
        p95=float(np.quantile(sorted_values, .95)) if len(sorted_values) else None,
        min=float(sorted_values[0]) if len(sorted_values) else None,
        max=float(sorted_values[-1]) if len(sorted_values) else None,
        scope="All scalar values, including unavailable sentinel -1; deterministic sorted-value reduction")


def permute_scalar(root, actual):
    """Only predictor matrices enter this rule: no targets, scores or scene IDs."""
    import numpy as np
    require(set(root) == set(actual) == set(PERMUTATION_SEEDS), "Expected fit and score partitions")
    changed, metadata = {}, {}
    for role, seed in PERMUTATION_SEEDS.items():
        common, source = root[role], actual[role]
        require(common.dtype == source.dtype == np.float32 and common.shape == (len(source), 27)
                and source.shape == (len(source), 28) and np.isfinite(source).all()
                and np.array_equal(common, source[:, :27]), "Shared27 predictor values differ")
        scalar = source[:, 27]
        indices = np.random.Generator(np.random.PCG64(seed)).permutation(len(source))
        require(np.array_equal(np.sort(indices), np.arange(len(source))), "Permutation is not bijective")
        matrix = source.copy()
        matrix[:, 27] = scalar[indices]
        sorted_original, sorted_permuted = np.sort(scalar), np.sort(matrix[:, 27])
        require(np.array_equal(matrix[:, :27], common)
                and np.array_equal(sorted_permuted, sorted_original),
                "Permutation changed common values or the scalar multiset")
        matrix.flags.writeable = False
        changed[role] = matrix
        metadata[role] = dict(seed=seed, n_rows=len(source), permutation_sha256=b._raw(indices.astype("<i8")),
            bijective=True, sorted_multiset_equal=True, sorted_scalar_sha256=b._raw(sorted_original),
            original_scalar_sha256=b._raw(scalar), permuted_scalar_sha256=b._raw(matrix[:, 27]),
            original_scalar_summary=_scalar_summary(sorted_original),
            permuted_scalar_summary=_scalar_summary(sorted_permuted),
            unavailable_sentinel_count=int((scalar == -1).sum()),
            permuted_unavailable_sentinel_count=int((matrix[:, 27] == -1).sum()),
            fixed_points=int((indices == np.arange(len(source))).sum()),
            unchanged_scalar_rows=int((matrix[:, 27] == scalar).sum()),
            changed_scalar_rows=int((matrix[:, 27] != scalar).sum()),
            changed_scalar_fraction=float((matrix[:, 27] != scalar).mean()) if len(source) else 0.0,
            max_absolute_scalar_change=float(np.max(np.abs(matrix[:, 27].astype(np.float64)-scalar.astype(np.float64)))) if len(source) else 0.0)
    return changed, metadata


def _matrices(spec):
    matrices, targets, identities = repeat._load_matrices(dict(sources=spec["sources"]))
    root, actual = [matrices[row["candidate_id"]] for row in spec["sources"]]
    changed, permutations = permute_scalar(root, actual)
    for role, target in targets.items():
        require(b._raw(target) == identities["target_sha256"][role], "Target order changed")
        require(b._raw(actual[role]) == identities["matrix_sha256"][IC_ID][role], "Source predictor values changed")
    identities["matrix_sha256"][spec["representation_id"]] = {role: b._raw(value) for role, value in changed.items()}
    return changed, targets, identities, permutations


def _comparators(spec, identities):
    primary = b.ingest_result(load(b.checked(spec["sources"][1]["source_job"])))
    require(primary["candidate_id"] == IC_ID, "Primary IC comparator differs")
    uspec = union.verify_spec(load(b.checked(spec["union_spec"])))
    summary = load(b.checked(spec["union_batch"]["summary"]))
    inputs = load(b.checked(spec["union_batch"]["inputs"]))
    require(inputs["matrix_sha256"][IC_ID] == identities["matrix_sha256"][IC_ID]
            and inputs["target_sha256"] == identities["target_sha256"], "Actual IC comparator inputs differ")
    values = {row["seed"]: row["input_scalar"] for row in summary["comparisons"]}
    require(set(values) == set(SEEDS) and values[155] == primary["value"], "Union primary comparator differs")
    rows = [dict(seed=155, value=primary["value"], result=spec["sources"][1]["learner_result"],
                 model=spec["sources"][1]["source_model"])]
    jobs = {job["seed"]: job for job in union.fit_jobs(uspec) if job["arm"] == "input_scalar"}
    for pin in spec["union_batch"]["actual_repeats"]:
        seed = pin["seed"]; b.checked(pin["result"])
        result = union._saved(jobs[seed], union._folder(uspec, jobs[seed]))
        require(result["matrix_sha256"] == identities["matrix_sha256"][IC_ID]
                and result["target_sha256"] == identities["target_sha256"] and values[seed] == result["value"],
                "Saved IC repeat input or outcome differs")
        rows.append(dict(seed=seed, value=result["value"], result=pin["result"], model=result["model_artifact"]))
    require([row["seed"] for row in rows] == list(SEEDS), "Four actual IC comparisons are required")
    return rows


def fit_jobs(spec):
    params = load(b.checked(spec["sources"][1]["source_job"]))["learner_params"]
    jobs = []
    for seed in SEEDS:
        body = dict(alignment_spec_id=spec["alignment_spec_id"], representation_id=spec["representation_id"],
                    seed=seed, learner_params={**params, "random_state": seed},
                    protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed)))
        jobs.append({**body, "fit_id": b.digest(body)})
    return jobs


def _folder(spec, job):
    return Path(spec["output_dir"]) / "fits" / ("seed-" + str(job["seed"]))


def _saved(job, folder):
    result = load(folder / "result.json")
    expected = {**job, **repeat.COUNTS, "status": "complete", "metric_name": "pooled_miou", "direction": "maximize",
                "metric_scope": b.METRIC_SCOPE, "units": "fraction", "value_bounds": [0, 1]}
    require(all(result.get(key) == value for key, value in expected.items())
            and type(result.get("physical_new_fits")) is int and result["physical_new_fits"] == 1,
            "Completed alignment fit identity differs")
    confusion = repeat.confusion(result["confusion_matrix"], queries=repeat.COUNTS["n_dev"])
    require(result["value"] == b.pooled_miou(confusion), "Completed alignment metric differs")
    require(Path(result["model_artifact"]["path"]).resolve() == (folder / "model.joblib").resolve(), "Alignment model path differs")
    b.checked(result["model_artifact"])
    require(set(result["costs"]) == {"fit_seconds", "scoring_seconds", "model_artifact_seconds"}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in result["costs"].values()),
            "Alignment cost fields differ")
    return result


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec)
    jobs, saved = fit_jobs(spec), {}
    for job in jobs:
        folder = _folder(spec, job)
        if folder.exists():
            require((folder / "result.json").is_file(), "Incomplete alignment fit preserved; no automatic refit")
            saved[job["fit_id"]] = _saved(job, folder)
    output = Path(spec["output_dir"])
    require(not (output / "summary.json").exists() or len(saved) == 4, "Completed alignment summary lacks four fits")
    started = time.monotonic()
    matrices, targets, identities, permutations = _matrices(spec)
    comparators = _comparators(spec, identities)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][spec["representation_id"]]
                and result["target_sha256"] == identities["target_sha256"]
                and result["permutations"] == permutations, "Completed alignment input identities differ")
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(alignment_spec_id=spec["alignment_spec_id"], **identities, permutations=permutations))
    b.write_new(output / "comparators.snapshot.json", comparators)
    preparation, new_fits = time.monotonic() - started, 0
    for job in jobs:
        if job["fit_id"] in saved: continue
        folder = _folder(spec, job); folder.mkdir(parents=True, exist_ok=False)
        b.write_new(folder / "started.json", job)
        model = RandomForestClassifier(**job["learner_params"])
        require(model.get_params(deep=False) == job["learner_params"], "Installed RF parameters differ")
        tick = time.monotonic(); model.fit(matrices["fit"], targets["fit"]); fit_seconds = time.monotonic() - tick
        tick = time.monotonic(); joblib.dump(model, folder / "model.joblib"); artifact = b.pin(folder / "model.joblib")
        model_seconds = time.monotonic() - tick
        tick = time.monotonic(); prediction = np.asarray(model.predict(matrices["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction >= 1) & (prediction <= 23)).all(), "Alignment predictions invalid")
        cm = np.bincount((targets["score"].astype(np.int64)-1)*23 + prediction.astype(np.int64)-1, minlength=529).reshape(23, 23)
        result = dict(**job, **repeat.COUNTS, status="complete", physical_new_fits=1, metric_name="pooled_miou", direction="maximize",
            metric_scope=b.METRIC_SCOPE, units="fraction", value_bounds=[0, 1], value=b.pooled_miou(cm), confusion_matrix=cm.tolist(),
            matrix_sha256=identities["matrix_sha256"][spec["representation_id"]], target_sha256=identities["target_sha256"],
            permutations=permutations, model_artifact=artifact,
            costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds, scoring_seconds=time.monotonic()-tick))
        b.write_new(folder / "result.json", result); saved[job["fit_id"]] = result; new_fits += 1
        print(json.dumps(dict(seed=job["seed"], status="complete", value=result["value"])), flush=True)
        del model; gc.collect()
    actual = {row["seed"]: row["value"] for row in comparators}
    controls = {row["seed"]: row["value"] for row in saved.values()}
    summary = dict(schema=SCHEMA+".summary", alignment_spec_id=spec["alignment_spec_id"], status="complete", physical_new_fits=4,
        new_fits_in_recording_invocation=new_fits, results=[b.pin(_folder(spec, job)/"result.json") for job in jobs],
        comparisons=[dict(seed=seed, actual_ic=actual[seed], permuted_ic=controls[seed], actual_minus_permuted=actual[seed]-controls[seed]) for seed in SEEDS],
        permutations=permutations, effective_mtry=5, width=28, no_primary_reselection=True, no_api_feedback=True,
        costs=dict(preparation_seconds_recording_invocation=preparation, elapsed_seconds_recording_invocation=time.monotonic()-started,
            **{key: sum(row["costs"][key] for row in saved.values()) for key in ("fit_seconds", "model_artifact_seconds", "scoring_seconds")}),
        limits=["Researcher negative control, not a generated feature or pipeline-selected candidate.",
                "Global shuffling breaks multiple joint associations, including sentinel/support and scene context.",
                "One fixed permutation per partition may retain accidental association; four learner seeds are not independent permutation or data replicates.",
                "Marginals/width/learner settings match, but no physical causal interpretation or significance follows."])
    if (output / "summary.json").exists():
        old = load(output / "summary.json")
        for key in ("schema", "alignment_spec_id", "status", "physical_new_fits", "results", "comparisons", "permutations"):
            require(old[key] == summary[key], "Completed alignment summary differs")
        return {**old, "new_fits_this_invocation": new_fits}
    b.write_new(output / "summary.json", summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path); source.add_argument("--spec", type=Path)
    parser.add_argument("--write-spec", type=Path); parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.inputs:
        require(not args.run, "Input mode only plans")
        spec = build_spec(**load(args.inputs))
        if args.write_spec: b.write_new(args.write_spec, spec)
    else:
        require(args.write_spec is None, "Frozen spec cannot republish")
        spec = verify_spec(load(args.spec))
    if args.run:
        result = run_spec(spec)
    else:
        result = dict(status="plan", alignment_spec_id=spec["alignment_spec_id"], planned_new_fits=4,
            seeds=list(SEEDS), width=28, effective_mtry=5, feature_extractions=0, api_requests=0,
            permutation_policy=spec["permutation_policy"], output_dir=spec["output_dir"])
    print(json.dumps(result, indent=2, allow_nan=False)); return 0


if __name__ == "__main__": raise SystemExit(main())

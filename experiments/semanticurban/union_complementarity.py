"""Manual cached union of frozen rich geometry and one input-only scalar.

Default CLI plans. At most seven fresh RF32 fits; no extractor/API/new queries.
This separate diagnostic never changes primary selections or formation payloads.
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
SCHEMA = "semanticurban.cached-union-complementarity.v1"
SEEDS = (155, 156, 157, 158)
ROOT_ID = "5f68d4dc174e35ae61b8405f4fa13d1488109445ad48d7bab4d0dca8138b7dc4"
PROFILE_ID = "6da7ae847a6cc686df98c6d1fc238dcf84fb4c8d32ff5386a3cc3bd41b9a2554"
REPEAT_SHA = "600f80278d5c4969a57158117338d41f87f264b5ee894328343e5fa0e5c208b0"
QUALIFIER_SHA = "cff938aba34a9e23355aa700d8bd4f4476c625a2c9ee85e207ebb8660125f5be"
DECLARATION = b.REPO / ("temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/"
    "union_complementarity/v1/PREDECLARATION.json")


def union_schema(root_names, profile_names, ic_names):
    require(len(root_names) == 16 and len(profile_names) == 26 and len(ic_names) == 17,
            "Union requires Root16, rich26 and exactly one added IC scalar")
    require(all(len(names) == len(set(names)) for names in (root_names, profile_names, ic_names))
            and profile_names[:16] == root_names and ic_names[:16] == root_names,
            "Both sources must preserve ordered Original16 names")
    scalar = ic_names[16]
    require(scalar not in profile_names, "IC scalar already occurs in the rich profile")
    return dict(scalar_name=scalar, ic_absolute_index=27, shared_absolute_indices=list(range(27)),
        total_names=list(repeat.BASE_COLUMNS) + profile_names + [scalar],
        source_widths=[27, 37, 28], union_width=38,
        origin="Manual researcher cached composition; rich37 followed by the named IC scalar")


def _batch(spec):
    folder = Path(spec["output_dir"])
    summary, progress = load(folder / "summary.json"), load(folder / "progress.json")
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == spec["repeat_spec_id"]
            and progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Existing seed-repeat batch must be complete")
    return {name: b.pin(folder / filename) for name, filename in
            (("summary", "summary.json"), ("inputs", "input_manifest.json"), ("progress", "progress.json"))}


def build_spec(root_job, profile_job, ic_job, repeat_spec, formation_result,
               qualification_job, qualification_receipt, output_dir):
    """Only completed artifact metadata; no final spec before IC primary score."""
    require(b.file_hash(repeat.__file__) == REPEAT_SHA, "Frozen cache helper changed")
    declaration = load(DECLARATION)
    require(declaration.get("schema") == SCHEMA+".predeclaration"
            and declaration.get("run_regardless_of_IC_alone_sign") is True
            and declaration.get("seeds") == list(SEEDS) and declaration.get("new_fits", {}).get("maximum") == 7,
            "Prospective seven-fit union declaration differs")
    pairs = [repeat._source_metadata(path) for path in (root_job, profile_job, ic_job)]
    jobs, sources = [row[0] for row in pairs], [row[1] for row in pairs]
    root, profile, ic = sources
    require(root["candidate_id"] == ROOT_ID and root["is_root"] and profile["candidate_id"] == PROFILE_ID
            and not profile["is_root"] and not ic["is_root"] and ic["candidate_id"] not in {ROOT_ID, PROFILE_ID},
            "Expected the exact predeclared Root16/rich profile and a distinct IC artifact")
    require(all(job["protocol_id"] == jobs[0]["protocol_id"] and job["learner_params"] == jobs[0]["learner_params"] for job in jobs)
            and jobs[1]["parent_job"] == jobs[0] and jobs[2]["parent_job"] == jobs[0],
            "Sources require the same frozen protocol and exact cached Root16 parent")
    names = [repeat._mapping_names(b.checked(job["mapping"])) for job in jobs]
    schema = union_schema(*names)
    require([entry["total_width"] for entry in sources] == schema["source_widths"], "Source matrix widths differ")
    formation = load(formation_result)
    require(formation.get("schema") == "semanticurban.input-coverage.v1.result" and formation.get("status") == "qualified"
            and formation.get("selected_id") == ic["candidate_id"] and formation.get("evaluated") is False
            and formation.get("new_learner_fits") == 0, "IC formation must be completed, qualified and unchanged")
    candidate = load(b.checked(formation["selected_candidate"]))
    b.checked(formation["audit"])
    require(candidate.get("candidate_id") == ic["candidate_id"] and candidate.get("parent_id") == ROOT_ID,
            "Formation selected another candidate or parent")
    qjob, receipt = load(qualification_job), load(qualification_receipt)
    b.verify_job(qjob)
    comp = receipt.get("computation_evidence", {})
    require(all(qjob[key] == jobs[2][key] for key in ("candidate_id", "extractor", "mapping", "dependencies", "protocol_id"))
            and receipt.get("status") == "qualified" and receipt.get("job", {}).get("evaluation_id") == qjob["evaluation_id"]
            and receipt.get("worker", {}).get("sha256") == QUALIFIER_SHA
            and comp.get("candidate_id") == ic["candidate_id"] and comp.get("valid") is True
            and comp.get("label_access") is False and comp.get("learner_fits") == 0 and comp.get("columns") == names[2],
            "IC qualification does not bind the frozen one-scalar source")
    b.checked(receipt["worker"]); b.checked(receipt["fixture"])
    seed_spec = repeat.verify_spec(load(repeat_spec))
    indexed = {entry["candidate_id"]: entry for entry in seed_spec["sources"]}
    require(indexed.get(ROOT_ID) == root and indexed.get(PROFILE_ID) == profile,
            "Completed repeats do not bind the exact root/profile comparators")
    output = Path(output_dir).resolve()
    protected = [Path(job["output_dir"]).parent.parent for job in jobs] + [Path(seed_spec["output_dir"])]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(path) and not path.is_relative_to(output)
            for path in protected), "Union diagnostic needs a separate output namespace")
    union_id = b.digest(dict(root=ROOT_ID, profile=PROFILE_ID, scalar_candidate=ic["candidate_id"], schema=schema))
    body = dict(schema=SCHEMA, seeds=list(SEEDS), sources=sources, union_schema=schema, union_id=union_id,
        repeat_spec=b.pin(repeat_spec), repeat_batch=_batch(seed_spec),
        formation_result=b.pin(formation_result), qualification_job=b.pin(qualification_job), qualification_receipt=b.pin(qualification_receipt),
        predeclaration=b.pin(DECLARATION),
        source_protocol_id=jobs[0]["protocol_id"], output_dir=str(output), implementation=b.pin(__file__),
        helpers=[b.pin(repeat.__file__), *seed_spec["helper_sources"]],
        method="manual_cached_union", run_regardless_of_ic_alone_sign=True,
        primary_selection_frozen=True, feedback_to_feature_api=False)
    return {**body, "union_spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("method") == "manual_cached_union" and spec.get("run_regardless_of_ic_alone_sign") is True
            and spec.get("primary_selection_frozen") is True and spec.get("feedback_to_feature_api") is False,
            "Cached union contract changed")
    require(spec["union_spec_id"] == b.digest({key: value for key, value in spec.items() if key != "union_spec_id"}),
            "Union spec identity differs")
    for item in [spec["implementation"], spec["predeclaration"], *spec["helpers"]]: b.checked(item)
    rebuilt = build_spec(*(b.checked(row["source_job"]) for row in spec["sources"]),
        *(b.checked(spec[key]) for key in ("repeat_spec", "formation_result", "qualification_job", "qualification_receipt")), spec["output_dir"])
    require(rebuilt == spec, "Frozen union inputs or provenance changed")
    return spec


def fit_jobs(spec):
    original = load(b.checked(spec["sources"][0]["source_job"]))["learner_params"]
    result = []
    for arm, seeds, identity in (("input_scalar", SEEDS[1:], spec["sources"][2]["candidate_id"]),
                                  ("manual_union", SEEDS, spec["union_id"])):
        for seed in seeds:
            body = dict(union_spec_id=spec["union_spec_id"], arm=arm, representation_id=identity, seed=seed,
                learner_params={**original, "random_state": seed},
                protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"], random_state=seed)))
            result.append({**body, "fit_id": b.digest(body)})
    return result


def _folder(spec, job):
    return Path(spec["output_dir"]) / "fits" / job["arm"] / ("seed-" + str(job["seed"]))


def _saved(job, folder):
    saved = load(folder / "result.json")
    expected = {**job, **repeat.COUNTS, "status": "complete", "metric_name": "pooled_miou", "direction": "maximize",
        "metric_scope": b.METRIC_SCOPE, "units": "fraction", "value_bounds": [0, 1]}
    require(all(saved.get(key) == value for key, value in expected.items())
            and type(saved.get("physical_new_fits")) is int and saved["physical_new_fits"] == 1,
            "Completed union-diagnostic fit identity differs")
    cm = repeat.confusion(saved["confusion_matrix"], queries=repeat.COUNTS["n_dev"])
    require(saved["value"] == b.pooled_miou(cm), "Cached union pooled metric differs")
    require(Path(saved["model_artifact"]["path"]).resolve() == (folder / "model.joblib").resolve(), "Cached union model path differs")
    b.checked(saved["model_artifact"])
    require(set(saved["costs"]) == {"fit_seconds", "scoring_seconds", "model_artifact_seconds"}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in saved["costs"].values()),
            "Cached union cost fields differ")
    return saved


def _matrices(spec):
    import numpy as np
    matrices, targets, identities = repeat._load_matrices(dict(sources=spec["sources"]))
    root, profile, ic = [matrices[entry["candidate_id"]] for entry in spec["sources"]]
    joined = {}
    for role in ("fit", "score"):
        require(root[role].shape[1] == 27 and profile[role].shape[1] == 37 and ic[role].shape[1] == 28
                and np.array_equal(root[role], profile[role][:, :27]) and np.array_equal(root[role], ic[role][:, :27]),
                "Cached IC/profile shared baseline11 and Original16 values differ")
        joined[role] = np.column_stack((profile[role], ic[role][:, spec["union_schema"]["ic_absolute_index"]]))
        require(joined[role].dtype == np.float32 and joined[role].shape == (len(targets[role]), 38)
                and np.isfinite(joined[role]).all(), "Manual cached union matrix differs")
        joined[role].flags.writeable = False
    identities["matrix_sha256"][spec["union_id"]] = {role: b._raw(value) for role, value in joined.items()}
    return {"input_scalar": ic, "manual_union": joined}, targets, identities


def _comparators(spec, identities):
    """Nine saved outcomes/models; no original model prediction or new fit."""
    seed_spec = repeat.verify_spec(load(b.checked(spec["repeat_spec"])))
    summary = load(b.checked(spec["repeat_batch"]["summary"]))
    inputs = load(b.checked(spec["repeat_batch"]["inputs"]))
    b.checked(spec["repeat_batch"]["progress"])
    require(inputs["repeat_spec_id"] == seed_spec["repeat_spec_id"], "Comparator input manifest differs")
    jobs = {(job["source"]["candidate_id"], job["seed"]): job for job in repeat.repeat_jobs(seed_spec)}
    pins = {row["repeat_id"]: row for row in summary["scores"]}
    rows = []
    for arm, source in zip(("original16", "rich_profile", "input_scalar"), spec["sources"]):
        primary = b.ingest_result(load(b.checked(source["source_job"])))
        b.checked(source["learner_result"])
        rows.append(dict(arm=arm, seed=155, value=primary["value"], result=source["learner_result"]))
        if arm == "input_scalar": continue
        cid = source["candidate_id"]
        for seed in SEEDS[1:]:
            job = jobs[(cid, seed)]; folder = repeat._fit_directory(seed_spec, job)
            result = repeat._saved_repeat(job, folder, repeat.COUNTS)
            require(result["matrix_sha256"] == identities["matrix_sha256"][cid]
                    and result["target_sha256"] == identities["target_sha256"]
                    and inputs["matrix_sha256"][cid] == result["matrix_sha256"] and inputs["target_sha256"] == result["target_sha256"],
                    "Saved root/profile comparator input hashes differ")
            require(pins[job["repeat_id"]]["result_sha256"] == b.file_hash(folder / "result.json")
                    and pins[job["repeat_id"]]["value"] == result["value"], "Saved root/profile comparator result pin differs")
            rows.append(dict(arm=arm, seed=seed, value=result["value"], result=b.pin(folder / "result.json")))
    require(len(rows) == 9, "Nine complete comparator results are required before fitting")
    return rows


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec)
    jobs, saved = fit_jobs(spec), {}
    for job in jobs:
        folder = _folder(spec, job)
        if folder.exists():
            require((folder / "result.json").is_file(), "Incomplete union fit preserved; no automatic refit")
            saved[job["fit_id"]] = _saved(job, folder)
    output = Path(spec["output_dir"])
    require(not (output / "summary.json").exists() or len(saved) == 7, "Completed union summary lacks seven complete fits")
    started = time.monotonic()
    matrices, targets, identities = _matrices(spec)
    comparators = _comparators(spec, identities)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][result["representation_id"]]
                and result["target_sha256"] == identities["target_sha256"], "Completed union input hashes differ")
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "input_manifest.json", dict(union_spec_id=spec["union_spec_id"], union_schema=spec["union_schema"], **identities))
    b.write_new(output / "comparators.snapshot.json", comparators)
    preparation, new_fits = time.monotonic() - started, 0
    for job in jobs:
        if job["fit_id"] in saved: continue
        folder = _folder(spec, job); folder.mkdir(parents=True, exist_ok=False)
        b.write_new(folder / "started.json", job)
        forest = RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"], "Installed RF parameters differ")
        matrix = matrices[job["arm"]]
        tick = time.monotonic(); forest.fit(matrix["fit"], targets["fit"]); fit_seconds = time.monotonic() - tick
        tick = time.monotonic(); joblib.dump(forest, folder / "model.joblib"); model = b.pin(folder / "model.joblib")
        model_seconds = time.monotonic() - tick
        tick = time.monotonic(); prediction = np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction >= 1) & (prediction <= 23)).all(), "Union diagnostic predictions invalid")
        cm = np.bincount((targets["score"].astype(np.int64)-1)*23 + prediction.astype(np.int64)-1, minlength=529).reshape(23, 23)
        result = dict(**job, **repeat.COUNTS, status="complete", physical_new_fits=1, metric_name="pooled_miou", direction="maximize",
            metric_scope=b.METRIC_SCOPE, units="fraction", value_bounds=[0, 1], value=b.pooled_miou(cm), confusion_matrix=cm.tolist(),
            matrix_sha256=identities["matrix_sha256"][job["representation_id"]], target_sha256=identities["target_sha256"],
            model_artifact=model, costs=dict(fit_seconds=fit_seconds, model_artifact_seconds=model_seconds, scoring_seconds=time.monotonic()-tick))
        b.write_new(folder / "result.json", result); saved[job["fit_id"]] = result; new_fits += 1
        print(json.dumps(dict(arm=job["arm"], seed=job["seed"], status="complete", value=result["value"])), flush=True)
        del forest; gc.collect()
    scores = {(row["arm"], row["seed"]): row["value"] for row in [*comparators, *saved.values()]}
    comparisons = []
    for seed in SEEDS:
        root, profile, ic, union = [scores[(arm, seed)] for arm in ("original16", "rich_profile", "input_scalar", "manual_union")]
        comparisons.append(dict(seed=seed, original16=root, rich_profile=profile, input_scalar=ic, manual_union=union,
            ic_minus_root=ic-root, profile_minus_root=profile-root, union_minus_profile=union-profile,
            union_minus_ic=union-ic, descriptive_interaction=union-profile-ic+root))
    summary = dict(schema=SCHEMA+".summary", union_spec_id=spec["union_spec_id"], status="complete", seeds=list(SEEDS),
        physical_new_fits=7, new_fits_in_recording_invocation=new_fits, results=[b.pin(_folder(spec, job)/"result.json") for job in jobs],
        comparisons=comparisons, no_primary_reselection=True, no_api_feedback=True, manual_composition=True,
        effective_mtry=dict(original16=5, input_scalar=5, rich_profile=6, manual_union=6),
        costs=dict(preparation_seconds_recording_invocation=preparation, elapsed_seconds_recording_invocation=time.monotonic()-started,
            **{key: sum(result["costs"][key] for result in saved.values()) for key in ("fit_seconds", "model_artifact_seconds", "scoring_seconds")}),
        limits=["Manual cached composition is not a pipeline-discovered candidate or isolated causal effect.",
            "Four fixed seeds reuse the same development cohort; no held-out generalization claim or winner reselection.",
            "Root/IC widths27/28 share effective mtry5, rich/union widths37/38 share mtry6; inclusion pools still differ.",
            "Recording-invocation wall/preparation times exclude earlier invocations; summed saved fit-stage costs cover seven fits."])
    if (output / "summary.json").exists():
        old = load(output / "summary.json")
        for key in ("schema", "union_spec_id", "status", "physical_new_fits", "results", "comparisons"):
            require(old[key] == summary[key], "Completed union summary differs")
        return {**old, "new_fits_this_invocation": new_fits}
    b.write_new(output / "summary.json", summary)
    return {**summary, "new_fits_this_invocation": new_fits}


def describe(spec):
    return dict(status="plan", union_spec_id=spec["union_spec_id"], planned_new_fits=7,
        ic_new_seeds=list(SEEDS[1:]), manual_union_new_seeds=list(SEEDS), existing_comparators=9,
        source_widths=[27, 37, 28], union_width=38, feature_extractions=0, api_requests=0, new_queries=0,
        requires_external_heavy_supervisor=True, output_dir=spec["output_dir"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", type=Path, help="JSON build_spec keyword arguments; only complete IC can plan")
    inputs.add_argument("--spec", type=Path)
    parser.add_argument("--write-spec", type=Path); parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.inputs:
        require(not args.run, "Input mode only plans")
        spec = build_spec(**load(args.inputs))
        if args.write_spec: b.write_new(args.write_spec, spec)
    else:
        require(args.write_spec is None, "Frozen spec cannot republish")
        spec = verify_spec(load(args.spec))
    print(json.dumps(run_spec(spec) if args.run else describe(spec), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Two equal-width cached controls: neighborhood centers versus focal ratios.

The subject is the prospectively fixed first ordinary o1, never a score-selected
winner. The worker adds no data, API call or extraction. It reuses all four rich
and complete-o1 references, then fits two39-column controls at seeds155..158.
Run only under the released afternoon resource supervisor.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import discovery_repeats as fresh

b, repeat = fresh.b, fresh.repeat
load, require = fresh.load, fresh.require
SCHEMA = "semanticurban.chromatic-context-control.v1"
SEEDS = (155, 156, 157, 158)
CONTEXT_COLUMNS = ["chromaticity_mean_r_0p40m", "chromaticity_mean_g_0p40m"]
ALL_O1_COLUMNS = CONTEXT_COLUMNS + ["chromaticity_dispersion_0p40m", "chromaticity_log1p_support_0p40m"]
FOCAL_FORMULA = "For sumRGB>=30 emit R/sumRGB,G/sumRGB; else1/3,1/3"


def focal_chromaticity(rgb):
    """Use exact cached focal RGB; neutral fallback is amendment1's contract."""
    import numpy as np
    raw = np.asarray(rgb)
    require(raw.ndim == 2 and raw.shape[1] == 3 and raw.dtype.kind in "fiu"
            and np.isfinite(raw).all() and ((raw >= 0) & (raw <= 255)).all(),
            "Focal input must be aligned finite recorded RGB in0..255")
    values = raw.astype(np.float64)
    sums = values.sum(axis=1, dtype=np.float64)
    result = np.full((len(raw), 2), 1.0/3.0, dtype=np.float64)
    good = sums >= 30.0
    result[good] = values[good, :2] / sums[good, None]
    return result.astype(np.float32)


def validate_schema(root_names, full_names):
    require(len(root_names) == 26 and len(full_names) == 30 and full_names[:26] == root_names
            and full_names[26:] == ALL_O1_COLUMNS, "Control requires exact rich26 and first ordinary o1's four named outputs")
    require(tuple(repeat.BASE_COLUMNS[:3]) == ("red", "green", "blue"), "Raw focal RGB column order changed")
    return dict(parent_width=37, full_width=41, control_width=39, absolute_context_indices=[37,38],
        context_columns=CONTEXT_COLUMNS, focal_columns=["focal_red_chromaticity", "focal_green_chromaticity"],
        focal_formula=FOCAL_FORMULA, raw_rgb_indices=[0,1,2], raw_rgb_units="recorded RGB0..255",
        origin="Manual cached control recipes; not newly generated expert candidates")


def full_context_references(source, path):
    spec = fresh.verify_spec(load(path))
    entries = {row["candidate_id"]:row for row in spec["sources"]}
    require(entries.get(source["candidate_id"]) == source, "Fresh repeats do not bind exact first-o1 source")
    folder = Path(spec["output_dir"])
    summary, progress = load(folder / "summary.json"), load(folder / "progress.json")
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == spec["repeat_spec_id"]
            and progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Complete first-o1 reference repeat batch is required")
    indexed = {row["repeat_id"]:row for row in summary["scores"]}
    rows = []
    for job in fresh.fit_jobs(spec):
        if job["source"]["candidate_id"] != source["candidate_id"]: continue
        fit_folder = repeat._fit_directory(spec, job)
        result = repeat._saved_repeat(job, fit_folder, repeat.COUNTS)
        pin = b.pin(fit_folder / "result.json")
        require(indexed[job["repeat_id"]]["result_sha256"] == pin["sha256"]
                and indexed[job["repeat_id"]]["value"] == result["value"], "First-o1 repeat summary/result mismatch")
        rows.append(dict(seed=job["seed"], value=result["value"], result=pin,
            model_artifact=result["model_artifact"], matrix_sha256=result["matrix_sha256"], target_sha256=result["target_sha256"]))
    require(sorted(row["seed"] for row in rows) == [156,157,158], "Three complete first-o1 repeated references required")
    return dict(spec=b.pin(path), summary=b.pin(folder / "summary.json"), inputs=b.pin(folder / "input_manifest.json"),
        progress=b.pin(folder / "progress.json"), rows=rows)


def build_spec(request):
    declaration = load(request["predeclaration"])
    amendment = load(request["amendment"])
    require(declaration.get("schema") == "semanticurban.chromatic-context-control.predeclaration.v1"
            and declaration.get("seeds") == list(SEEDS) and declaration.get("new_fits") == 8
            and declaration.get("context_columns") == CONTEXT_COLUMNS, "Original prospective control contract differs")
    b.checked(declaration["plan"])
    require(amendment.get("schema") == "semanticurban.chromatic-context-control.amendment.v1"
            and amendment.get("original_predeclaration") == b.pin(request["predeclaration"])
            and amendment.get("focal_formula") == FOCAL_FORMULA, "Neutral-fallback amendment differs")
    attempts = fresh.declared_attempts(request["formation_seal"])
    selected = [row for row in attempts if row["trial_id"] == "o1"]
    require(len(selected) == 1 and selected[0]["formation_result"] == declaration["ordinary_formation"]
            and selected[0]["selected_id"] == declaration["ordinary_candidate_id"], "Subject changed from predeclared first ordinary o1")
    formation = load(b.checked(declaration["ordinary_formation"]))
    require(formation["status"] == "qualified" and formation["trial_id"] == "o1" and formation["policy"] == "ordinary", "First-o1 formation not qualified")
    root_job, root = repeat._source_metadata(request["reference_job"])
    full_job, full = repeat._source_metadata(request["ordinary_job"])
    require(root["candidate_id"] == declaration["reference_candidate_id"] == formation["root_id"]
            and full["candidate_id"] == declaration["ordinary_candidate_id"] == formation["selected_id"],
            "Source jobs changed frozen subject/recipient")
    require(root_job["protocol_id"] == full_job["protocol_id"] and root_job["learner_params"] == full_job["learner_params"],
            "Control source protocols/learners differ")
    names = [repeat._mapping_names(b.checked(job["mapping"])) for job in (root_job,full_job)]
    recipe = validate_schema(*names)
    require(root["total_width"] == 37 and full["total_width"] == 41, "Control source widths differ")
    output = Path(request["output_dir"]).resolve()
    protected = [Path(job["output_dir"]).parent for job in (root_job,full_job)]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Controls require a separate in-mirror output namespace")
    rich_refs = fresh.historical_reference(root, request["reference_repeat_spec"])
    full_refs = full_context_references(full, request["ordinary_repeat_spec"])
    for arm, source, job, refs in (("rich37",root,root_job,rich_refs),("full_o1_41",full,full_job,full_refs)):
        primary = b.ingest_result(job)
        refs["primary"] = dict(seed=155, value=primary["value"], result=source["learner_result"], model_artifact=source["source_model"])
    representation_ids = {arm:b.digest(dict(schema=SCHEMA,arm=arm,parent=root["candidate_id"],
        source=full["candidate_id"] if arm == "context_centers" else root["candidate_id"],recipe=recipe))
        for arm in ("context_centers","focal_chromaticity")}
    body = dict(schema=SCHEMA,seeds=list(SEEDS),sources=[root,full],recipe=recipe,representation_ids=representation_ids,
        references=dict(rich37=rich_refs,full_o1_41=full_refs),formation_seal=b.pin(request["formation_seal"]),
        predeclaration=b.pin(request["predeclaration"]),amendment=b.pin(request["amendment"]),
        source_protocol_id=root_job["protocol_id"],learner_params=root_job["learner_params"],
        output_dir=str(output),due_utc=request["due_utc"],implementation=b.pin(__file__),
        helpers=[b.pin(fresh.__file__),b.pin(repeat.__file__),b.pin(b.__file__),b.pin(repeat.saved_verification.__file__),
                 b.pin(fresh.discovery.__file__)],no_api_feedback=True,no_primary_reselection=True,
        request={key:request[key] for key in ("reference_job","ordinary_job","reference_repeat_spec","ordinary_repeat_spec",
            "formation_seal","predeclaration","amendment","output_dir","due_utc")})
    require(fresh.discovery._utc(request["due_utc"]) <= fresh.LATEST_STOP, "Control deadline exceeds work margin")
    return {**body,"control_spec_id":b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("no_api_feedback") is True and spec.get("no_primary_reselection") is True,
            "Chromatic control contract changed")
    require(spec["control_spec_id"] == b.digest({k:v for k,v in spec.items() if k != "control_spec_id"}), "Control spec identity differs")
    for pin in [spec["implementation"],spec["predeclaration"],spec["amendment"],*spec["helpers"]]:b.checked(pin)
    require(build_spec(spec["request"]) == spec,"Frozen control sources or references changed")
    return spec


def matrices_from_cached(root, full):
    import numpy as np
    require(root.ndim == 2 and full.ndim == 2 and root.shape[1] == 37 and full.shape == (len(root),41)
            and root.dtype == np.float32 and full.dtype == np.float32 and np.isfinite(root).all() and np.isfinite(full).all()
            and np.array_equal(root,full[:,:37]), "Cached o1 does not preserve all rich37 rows/values")
    context = np.column_stack((root,full[:,37:39]))
    focal = np.column_stack((root,focal_chromaticity(root[:,:3])))
    require(context.shape == focal.shape == (len(root),39), "Two controls must have exactly39 predictors")
    context.flags.writeable=False;focal.flags.writeable=False
    return dict(context_centers=context,focal_chromaticity=focal)


def _inputs(spec):
    matrices,targets,identities=repeat._load_matrices(dict(sources=spec["sources"]))
    root_id,full_id=[row["candidate_id"] for row in spec["sources"]]
    controls={arm:{} for arm in spec["representation_ids"]}
    for role in ("fit","score"):
        pair=matrices_from_cached(matrices[root_id][role],matrices[full_id][role])
        for arm in controls:controls[arm][role]=pair[arm]
    for arm,cid in spec["representation_ids"].items():
        identities["matrix_sha256"][cid]={role:b._raw(value) for role,value in controls[arm].items()}
    for arm,cid in (("rich37",root_id),("full_o1_41",full_id)):
        for row in spec["references"][arm]["rows"]:
            require(row["matrix_sha256"] == identities["matrix_sha256"][cid]
                    and row["target_sha256"] == identities["target_sha256"], "Reused reference matrices/targets differ")
    return controls,targets,identities


def fit_jobs(spec):
    jobs=[]
    for arm,cid in spec["representation_ids"].items():
        for seed in SEEDS:
            source=dict(candidate_id=cid,evaluation_id=b.digest(dict(control_spec_id=spec["control_spec_id"],arm=arm)))
            body=dict(schema=SCHEMA+".fit",control_spec_id=spec["control_spec_id"],arm=arm,source=source,seed=seed,
                learner_params={**spec["learner_params"],"random_state":seed},
                protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"],random_state=seed)))
            jobs.append({**body,"repeat_id":b.digest(body)})
    return jobs


def comparisons(spec,results):
    scores={(row["arm"],row["seed"]):row["value"] for row in results}
    for arm,refs in spec["references"].items():
        for row in [refs["primary"],*refs["rows"]]:scores[(arm,row["seed"])]=row["value"]
    rows=[]
    for seed in SEEDS:
        rich,full,context,focal=[scores[(arm,seed)] for arm in ("rich37","full_o1_41","context_centers","focal_chromaticity")]
        rows.append(dict(seed=seed,rich37=rich,full_o1_41=full,context39=context,focal39=focal,
            context_minus_focal=context-focal,context_minus_rich=context-rich,focal_minus_rich=focal-rich,
            full_minus_context=full-context))
    return rows


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec);fresh.deadline(spec)
    jobs,saved=fit_jobs(spec),{}
    for job in jobs:
        folder=repeat._fit_directory(spec,job)
        if folder.exists():
            require((folder/"result.json").is_file(),"Interrupted control fit preserved; no automatic refit")
            result=repeat._saved_repeat(job,folder,repeat.COUNTS)
            require(result["arm"] == job["arm"] and result["control_spec_id"] == spec["control_spec_id"],"Saved control arm differs")
            saved[job["repeat_id"]]=result
    require(not (Path(spec["output_dir"])/"summary.json").exists() or len(saved)==8,"Completed control summary lacks8fits")
    started=time.monotonic();matrices,targets,identities=_inputs(spec)
    for row in saved.values():
        require(row["matrix_sha256"] == identities["matrix_sha256"][row["candidate_id"]]
                and row["target_sha256"] == identities["target_sha256"],"Saved control input identities differ")
    output=Path(spec["output_dir"])
    b.write_new(output/"spec.snapshot.json",spec)
    b.write_new(output/"input_manifest.json",dict(control_spec_id=spec["control_spec_id"],**identities))
    preparation,new_fits=time.monotonic()-started,0
    for job in jobs:
        if job["repeat_id"] in saved:continue
        fresh.deadline(spec)
        folder=repeat._fit_directory(spec,job);folder.mkdir(parents=True,exist_ok=False)
        b.write_new(folder/"started.json",job)
        forest=RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"],"Installed RF defaults differ")
        matrix=matrices[job["arm"]]
        tick=time.monotonic();forest.fit(matrix["fit"],targets["fit"]);fit_seconds=time.monotonic()-tick
        tick=time.monotonic();joblib.dump(forest,folder/"model.joblib");model=b.pin(folder/"model.joblib");model_seconds=time.monotonic()-tick
        tick=time.monotonic();prediction=np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction>=1)&(prediction<=23)).all(),"Control predictions invalid")
        cm=np.bincount((targets["score"].astype(np.int64)-1)*23+prediction.astype(np.int64)-1,minlength=529).reshape(23,23)
        result=dict(repeat_id=job["repeat_id"],control_spec_id=spec["control_spec_id"],arm=job["arm"],protocol_id=job["protocol_id"],
            source_evaluation_id=job["source"]["evaluation_id"],candidate_id=job["source"]["candidate_id"],seed=job["seed"],
            learner_params=job["learner_params"],status="complete",physical_new_fits=1,**repeat.COUNTS,metric_name="pooled_miou",
            direction="maximize",metric_scope=b.METRIC_SCOPE,units="fraction",value_bounds=[0,1],value=b.pooled_miou(cm),
            confusion_matrix=cm.tolist(),matrix_sha256=identities["matrix_sha256"][job["source"]["candidate_id"]],
            target_sha256=identities["target_sha256"],model_artifact=model,
            costs=dict(fit_seconds=fit_seconds,model_artifact_seconds=model_seconds,scoring_seconds=time.monotonic()-tick))
        b.write_new(folder/"result.json",result);saved[job["repeat_id"]]=result;new_fits+=1
        print(json.dumps(dict(arm=job["arm"],seed=job["seed"],value=result["value"],status="complete")),flush=True)
        del forest;gc.collect()
    summary=dict(schema=SCHEMA+".summary",control_spec_id=spec["control_spec_id"],status="complete",seeds=list(SEEDS),
        physical_new_fits=8,reference_new_fits=0,comparisons=comparisons(spec,list(saved.values())),
        results=[b.pin(repeat._fit_directory(spec,job)/"result.json") for job in jobs],
        no_api_feedback=True,no_primary_reselection=True,
        costs=dict(preparation_seconds_recording_invocation=preparation,elapsed_seconds_recording_invocation=time.monotonic()-started,
            completed_fit_seconds=sum(row["costs"]["fit_seconds"] for row in saved.values()),
            completed_scoring_seconds=sum(row["costs"]["scoring_seconds"] for row in saved.values()),
            completed_model_artifact_seconds=sum(row["costs"]["model_artifact_seconds"] for row in saved.values())),
        limits=["Manual equal-width information-package controls; not a physical causal intervention.",
                "Focal and contextual gates act on different observed populations; both unavailable centers use neutral1/3 placeholders.",
                "Full41versuscontext39also changes support/dispersion columns and width; no unique attribution."])
    path=output/"summary.json"
    if path.exists():
        old=load(path)
        for key in ("schema","control_spec_id","status","physical_new_fits","reference_new_fits","comparisons","results"):
            require(old[key] == summary[key],"Completed chromatic control summary differs")
        return {**old,"new_fits_this_invocation":new_fits}
    b.write_new(path,summary)
    return {**summary,"new_fits_this_invocation":new_fits}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--request",type=Path)
    inputs.add_argument("--spec",type=Path)
    parser.add_argument("--write-spec",type=Path)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args(argv)
    if args.request:
        require(not args.run,"Freeze a separate control spec before executing")
        spec=build_spec(load(args.request))
        if args.write_spec:b.write_new(args.write_spec,spec)
    else:
        require(args.write_spec is None,"Frozen control spec owns metadata")
        spec=verify_spec(load(args.spec))
    result=run_spec(spec) if args.run else dict(status="plan",control_spec_id=spec["control_spec_id"],
        seeds=list(SEEDS),new_learner_fits=8,reference_new_fits=0,widths=[39,39],
        subject_candidate_id=spec["sources"][1]["candidate_id"],output_dir=spec["output_dir"],new_API_queries=0,new_feature_extractions=0)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

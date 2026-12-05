"""Fixed manual cached control: rich37 + contextual centers2 + focal ratios2.

This is an outcome-motivated diagnostic, not a new LLM discovery. No API or
scene extraction exists here. Freeze the spec before the four guarded fits.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import chromatic_context_control as control

b, repeat, fresh = control.b, control.repeat, control.fresh
load, require = control.load, control.require
SCHEMA = "semanticurban.chromatic-joint-control.v1"
SEEDS = (155, 156, 157, 158)
RECIPE = dict(order=["rich37", "context_red_green_means2", "focal_red_green_chromaticity2"],
              total_width=41, preserved_context_prefix=39,
              focal_formula=control.FOCAL_FORMULA,
              context_columns=control.CONTEXT_COLUMNS,
              origin="Fixed manual outcome-motivated cached diagnostic; not LLM generated")


def completed_controls(spec, path):
    root=Path(spec["output_dir"]);summary=load(root/"summary.json");progress=load(root/"progress.json")
    require(summary.get("status")=="complete" and summary.get("control_spec_id")==spec["control_spec_id"]
            and summary.get("physical_new_fits")==8 and progress.get("status")=="completed"
            and progress.get("returncode")==0 and progress.get("guard") is None,
            "Both original controls must have completed successfully")
    pins=summary.get("results",[])
    require(len(pins)==8,"Original control summary omits a fit")
    results=[]
    for job in control.fit_jobs(spec):
        folder=repeat._fit_directory(spec,job)
        result=repeat._saved_repeat(job,folder,repeat.COUNTS)
        require(b.pin(folder/"result.json") in pins and result.get("arm")==job["arm"]
                and result.get("control_spec_id")==spec["control_spec_id"],"Original control result binding differs")
        results.append(result)
    return dict(spec=b.pin(path),summary=b.pin(root/"summary.json"),progress=b.pin(root/"progress.json"),
                input_manifest=b.pin(root/"input_manifest.json"),results=results)


def build_spec(request):
    declaration=load(request["declaration"])
    require(declaration.get("schema")=="semanticurban.afternoon.joint-chromatic.manual-declaration.v1"
            and declaration.get("manual_outcome_motivated_diagnostic") is True
            and declaration.get("not_LLM_generated_discovery") is True
            and declaration.get("declared_utc"),"Prospective manual declaration is required")
    parent=control.verify_spec(load(request["control_spec"]))
    completed=completed_controls(parent,request["control_spec"])
    output=Path(request["output_dir"]).resolve()
    require(output.is_relative_to(b.REPO) and output.name=="joint_chromatic_control"
            and output.parent==(b.REPO/"launch_runs/semantic_afternoon").resolve(),"Use the exact separate joint-control namespace")
    require(fresh.discovery._utc(request["due_utc"])<=fresh.LATEST_STOP,"Joint-control deadline exceeds work margin")
    references={}
    for arm,refs in parent["references"].items():
        references[arm]=[refs["primary"],*refs["rows"]]
    for old,new in (("context_centers","context39"),("focal_chromaticity","focal39")):
        references[new]=[dict(seed=row["seed"],value=row["value"],model_artifact=row["model_artifact"],
                             matrix_sha256=row["matrix_sha256"],target_sha256=row["target_sha256"])
                         for row in completed["results"] if row["arm"]==old]
        require(sorted(row["seed"] for row in references[new])==list(SEEDS),"Completed controls lack exact four seeds")
    representation_id=b.digest(dict(schema=SCHEMA,recipe=RECIPE,
        source_candidates=[row["candidate_id"] for row in parent["sources"]]))
    body=dict(schema=SCHEMA,seeds=list(SEEDS),recipe=RECIPE,representation_id=representation_id,
        sources=parent["sources"],control_spec=completed["spec"],control_summary=completed["summary"],
        control_progress=completed["progress"],control_input_manifest=completed["input_manifest"],
        declaration=b.pin(request["declaration"]),references=references,
        source_protocol_id=parent["source_protocol_id"],learner_params=parent["learner_params"],
        output_dir=str(output),due_utc=request["due_utc"],implementation=b.pin(__file__),
        helpers=[b.pin(control.__file__),b.pin(fresh.__file__),b.pin(repeat.__file__),b.pin(b.__file__),
                 b.pin(repeat.saved_verification.__file__),b.pin(fresh.discovery.__file__)],
        new_API_queries=0,new_scene_feature_extractions=0,manual_diagnostic=True,
        fixed_recipe_no_selection=True,reference_new_fits=0,request=request)
    return {**body,"joint_spec_id":b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema")==SCHEMA and spec.get("seeds")==list(SEEDS)
            and spec.get("recipe")==RECIPE and spec.get("manual_diagnostic") is True
            and spec.get("fixed_recipe_no_selection") is True,"Joint-control contract changed")
    require(spec.get("joint_spec_id")==b.digest({k:v for k,v in spec.items() if k!="joint_spec_id"}),"Joint spec identity changed")
    for pinned in [spec["implementation"],*spec["helpers"],spec["declaration"],spec["control_spec"],spec["control_summary"],
                   spec["control_progress"],spec["control_input_manifest"]]:b.checked(pinned)
    require(build_spec(spec["request"])==spec,"Frozen joint references, recipe or source artifacts changed")
    return spec


def joint_from_controls(context, focal):
    import numpy as np
    require(context.ndim==focal.ndim==2 and context.shape==focal.shape and context.shape[1]==39
            and context.dtype==focal.dtype==np.float32 and np.isfinite(context).all() and np.isfinite(focal).all(),
            "Joint inputs must be aligned finite float32 39-column controls")
    require(b._raw(context[:,:37])==b._raw(focal[:,:37]),"Control rich37 values, order or bytes differ")
    matrix=np.column_stack((context,focal[:,37:39]))
    require(matrix.shape==(len(context),41) and b._raw(matrix[:,:39])==b._raw(context)
            and b._raw(matrix[:,39:41])==b._raw(focal[:,37:39]),"Joint matrix changed exact control columns")
    matrix.flags.writeable=False
    return matrix


def _inputs(spec):
    parent=control.verify_spec(load(b.checked(spec["control_spec"])))
    controls,targets,identities=control._inputs(parent)
    expected=load(b.checked(spec["control_input_manifest"]))
    require(expected.get("control_spec_id")==parent["control_spec_id"]
            and expected.get("target_sha256")==identities["target_sha256"],"Completed control target identities differ")
    require(expected.get("matrix_sha256")==identities["matrix_sha256"],"Cached control matrices differ from completed controls")
    matrix={role:joint_from_controls(controls["context_centers"][role],controls["focal_chromaticity"][role])
            for role in ("fit","score")}
    identities["matrix_sha256"][spec["representation_id"]]={role:b._raw(value) for role,value in matrix.items()}
    return matrix,targets,identities


def fit_jobs(spec):
    source=dict(candidate_id=spec["representation_id"],evaluation_id=b.digest(dict(joint_spec_id=spec["joint_spec_id"],recipe=RECIPE)))
    jobs=[]
    for seed in SEEDS:
        body=dict(schema=SCHEMA+".fit",joint_spec_id=spec["joint_spec_id"],source=source,seed=seed,
            learner_params={**spec["learner_params"],"random_state":seed},
            protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"],random_state=seed)))
        jobs.append({**body,"repeat_id":b.digest(body)})
    return jobs


def comparisons(spec,results):
    references={arm:{row["seed"]:row["value"] for row in rows} for arm,rows in spec["references"].items()}
    scores={row["seed"]:row["value"] for row in results};rows=[]
    for seed in SEEDS:
        values={arm:ref[seed] for arm,ref in references.items()};joint=scores[seed]
        rows.append(dict(seed=seed,joint41=joint,**values,
            joint_minus_context=joint-values["context39"],joint_minus_focal=joint-values["focal39"],
            joint_minus_full=joint-values["full_o1_41"],joint_minus_rich=joint-values["rich37"]))
    return rows


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec);fresh.deadline(spec);jobs=fit_jobs(spec);saved={}
    for job in jobs:
        folder=repeat._fit_directory(spec,job)
        if folder.exists():
            require((folder/"result.json").is_file(),"Interrupted joint fit preserved; no automatic refit")
            result=repeat._saved_repeat(job,folder,repeat.COUNTS)
            require(result.get("joint_spec_id")==spec["joint_spec_id"],"Saved joint result spec differs")
            saved[job["repeat_id"]]=result
    require(not (Path(spec["output_dir"])/"summary.json").exists() or len(saved)==4,"Completed joint summary lacks four fits")
    started=time.monotonic();matrix,targets,identities=_inputs(spec);cid=spec["representation_id"]
    for row in saved.values():
        require(row["matrix_sha256"]==identities["matrix_sha256"][cid] and row["target_sha256"]==identities["target_sha256"],"Saved joint inputs differ")
    output=Path(spec["output_dir"])
    b.write_new(output/"spec.snapshot.json",spec)
    b.write_new(output/"input_manifest.json",dict(joint_spec_id=spec["joint_spec_id"],**identities))
    preparation=time.monotonic()-started;new_fits=0
    for job in jobs:
        if job["repeat_id"] in saved:continue
        fresh.deadline(spec);folder=repeat._fit_directory(spec,job);folder.mkdir(parents=True,exist_ok=False)
        b.write_new(folder/"started.json",job);forest=RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False)==job["learner_params"],"Installed RF defaults differ")
        tick=time.monotonic();forest.fit(matrix["fit"],targets["fit"]);fit_seconds=time.monotonic()-tick
        tick=time.monotonic();joblib.dump(forest,folder/"model.joblib");model=b.pin(folder/"model.joblib");model_seconds=time.monotonic()-tick
        tick=time.monotonic();prediction=np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape==targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction>=1)&(prediction<=23)).all(),"Joint predictions invalid")
        cm=np.bincount((targets["score"].astype(np.int64)-1)*23+prediction.astype(np.int64)-1,minlength=529).reshape(23,23)
        result=dict(repeat_id=job["repeat_id"],joint_spec_id=spec["joint_spec_id"],candidate_id=cid,
            source_evaluation_id=job["source"]["evaluation_id"],protocol_id=job["protocol_id"],seed=job["seed"],
            learner_params=job["learner_params"],status="complete",physical_new_fits=1,**repeat.COUNTS,
            metric_name="pooled_miou",direction="maximize",metric_scope=b.METRIC_SCOPE,units="fraction",value_bounds=[0,1],
            value=b.pooled_miou(cm),confusion_matrix=cm.tolist(),matrix_sha256=identities["matrix_sha256"][cid],
            target_sha256=identities["target_sha256"],model_artifact=model,
            costs=dict(fit_seconds=fit_seconds,model_artifact_seconds=model_seconds,scoring_seconds=time.monotonic()-tick))
        b.write_new(folder/"result.json",result);saved[job["repeat_id"]]=result;new_fits+=1
        print(json.dumps(dict(seed=job["seed"],value=result["value"],status="complete")),flush=True)
        del forest;gc.collect()
    summary=dict(schema=SCHEMA+".summary",joint_spec_id=spec["joint_spec_id"],status="complete",seeds=list(SEEDS),
        physical_new_fits=4,reference_new_fits=0,comparisons=comparisons(spec,list(saved.values())),
        results=[b.pin(repeat._fit_directory(spec,job)/"result.json") for job in jobs],
        manual_diagnostic=True,no_API_feedback=True,no_primary_or_adaptive_reselection=True,
        costs=dict(preparation_seconds_recording_invocation=preparation,elapsed_seconds_recording_invocation=time.monotonic()-started,
            completed_fit_seconds=sum(row["costs"]["fit_seconds"] for row in saved.values()),
            completed_scoring_seconds=sum(row["costs"]["scoring_seconds"] for row in saved.values()),
            completed_model_artifact_seconds=sum(row["costs"]["model_artifact_seconds"] for row in saved.values())),
        limits=["Manual outcome-motivated diagnostic; not a newly generated LLM success.",
                "Conditional package utility on the same development cohort; no unique physical or interaction cause.",
                "Four fixed learner seeds; no unseen-scene generalization or statistical significance."])
    path=output/"summary.json"
    if path.exists():
        old=load(path)
        for key in ("schema","joint_spec_id","status","physical_new_fits","reference_new_fits","comparisons","results"):
            require(old[key]==summary[key],"Completed joint summary differs")
        return {**old,"new_fits_this_invocation":new_fits}
    b.write_new(path,summary);return {**summary,"new_fits_this_invocation":new_fits}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True);inputs.add_argument("--request",type=Path);inputs.add_argument("--spec",type=Path)
    parser.add_argument("--write-spec",type=Path);parser.add_argument("--run",action="store_true");args=parser.parse_args(argv)
    if args.request:
        require(not args.run,"Freeze the separate joint spec before running")
        spec=build_spec(load(args.request))
        if args.write_spec:b.write_new(args.write_spec,spec)
    else:
        require(args.write_spec is None,"Frozen spec owns metadata");spec=verify_spec(load(args.spec))
    result=run_spec(spec) if args.run else dict(status="plan",joint_spec_id=spec["joint_spec_id"],new_learner_fits=4,
        seeds=list(SEEDS),width=41,effective_mtry=6,reference_new_fits=0,new_API_queries=0,new_scene_feature_extractions=0,output_dir=spec["output_dir"])
    print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())

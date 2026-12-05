"""Outcome-informed rich38 alignment follow-up, separate from frozen root control."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import ic_alignment_control as core

b, repeat, union = core.b, core.repeat, core.union
load, require = core.load, core.require
SCHEMA = "semanticurban.ic-union-alignment-control.v1"
CORE_SHA = "572e7fb42d179cd6fcb783727549561968e430e91e5649204ab0c25796ede18c"
DECLARATION = b.REPO / "temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/ic_union_alignment_control/v1/DECLARATION.json"
DECLARATION_SHA = "4868878adfeeed9cb5e41ea06e717f6c9b060e75f42fab9a352dc80ae332cd03"


def _root_complete(spec):
    folder = Path(spec["output_dir"])
    summary, progress, inputs = [load(folder/name) for name in ("summary.json", "progress.json", "input_manifest.json")]
    require(summary.get("status") == "complete" and summary.get("alignment_spec_id") == spec["alignment_spec_id"]
            and summary.get("physical_new_fits") == 4 and progress.get("status") == "completed"
            and progress.get("returncode") == 0 and progress.get("guard") is None
            and inputs["alignment_spec_id"] == spec["alignment_spec_id"],
            "Original root alignment must be complete before the rich control is frozen")
    pins = {row["path"]: row for row in summary["results"]}
    require(len(pins) == 4 and summary["permutations"] == inputs["permutations"], "Root permutation receipt differs")
    for job in core.fit_jobs(spec):
        path = core._folder(spec,job)/"result.json"
        pin = pins.get(str(path.resolve())); require(pin is not None,"Root control result pin missing"); b.checked(pin)
        result = core._saved(job,path.parent)
        require(result["permutations"] == inputs["permutations"]
                and result["matrix_sha256"] == inputs["matrix_sha256"][spec["representation_id"]]
                and result["target_sha256"] == inputs["target_sha256"], "Root control input receipt differs")
    return {name:b.pin(folder/filename) for name,filename in
            (("summary","summary.json"),("progress","progress.json"),("inputs","input_manifest.json"))}


def _union_records(spec):
    folder = Path(spec["output_dir"])
    summary = load(folder/"summary.json")
    pins = {row["path"]:row for row in summary["results"]}
    records=[]
    for job in union.fit_jobs(spec):
        if job["arm"] != "manual_union": continue
        path = union._folder(spec,job)/"result.json"
        pin = pins.get(str(path.resolve())); require(pin is not None,"Actual union result pin missing"); b.checked(pin)
        result = union._saved(job,path.parent)
        records.append(dict(seed=job["seed"],result=b.pin(path),model=result["model_artifact"]))
    require([row["seed"] for row in records] == list(core.SEEDS),"Four actual union comparators required")
    return records


def build_spec(union_spec, root_alignment_spec, output_dir):
    require(b.file_hash(core.__file__) == CORE_SHA,"Original root control helper changed")
    require(b.file_hash(DECLARATION) == DECLARATION_SHA,"Outcome-informed follow-up declaration changed")
    declaration=load(DECLARATION)
    require(declaration["design"]["new_fits"] == 4 and declaration["design"]["seeds"] == list(core.SEEDS),"Rich follow-up scope differs")
    uspec=union.verify_spec(load(union_spec)); root=core.verify_spec(load(root_alignment_spec))
    require(root["sources"][0] == uspec["sources"][0] and root["sources"][1] == uspec["sources"][2],
            "Root control and union do not use the same source rows and scalar")
    batch=core._completed_union(uspec); root_batch=_root_complete(root); comparators=_union_records(uspec)
    output=Path(output_dir).resolve()
    protected=[Path(uspec["output_dir"]),Path(root["output_dir"])] + [Path(load(row["source_job"]["path"])["output_dir"]).parent.parent for row in uspec["sources"]]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Rich alignment needs a separate output namespace")
    helpers={row["path"]:row for row in root["helpers"]};helpers[str(Path(core.__file__).resolve())]=b.pin(core.__file__)
    representation=b.digest(dict(actual_union=uspec["union_id"],permutation_policy=root["permutation_policy"],context="rich37"))
    body=dict(schema=SCHEMA,union_spec=b.pin(union_spec),root_alignment_spec=b.pin(root_alignment_spec),
        sources=uspec["sources"],union_id=uspec["union_id"],source_protocol_id=uspec["source_protocol_id"],
        union_batch=batch,root_control_batch=root_batch,actual_union_records=comparators,
        declaration=b.pin(DECLARATION),outcome_informed_followup=True,followup_basis=declaration["basis"],
        seeds=list(core.SEEDS),permutation_policy=root["permutation_policy"],
        columns=uspec["union_schema"]["total_names"],representation_id=representation,
        output_dir=str(output),implementation=b.pin(__file__),helpers=[helpers[k]for k in sorted(helpers)],
        method="manual_rich_scalar_alignment_negative_control",primary_selection_frozen=True,
        run_without_additional_positivity_filter=True,feedback_to_feature_api=False)
    return {**body,"alignment_spec_id":b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("outcome_informed_followup") is True
            and spec.get("run_without_additional_positivity_filter") is True
            and spec.get("primary_selection_frozen") is True and spec.get("feedback_to_feature_api") is False
            and spec.get("method") == "manual_rich_scalar_alignment_negative_control","Rich alignment contract changed")
    require(spec["alignment_spec_id"] == b.digest({k:v for k,v in spec.items()if k!="alignment_spec_id"}),"Rich spec identity differs")
    for row in [spec["implementation"],spec["declaration"],*spec["helpers"]]:b.checked(row)
    rebuilt=build_spec(b.checked(spec["union_spec"]),b.checked(spec["root_alignment_spec"]),spec["output_dir"])
    require(rebuilt == spec,"Rich control sources or completed receipts changed")
    return spec


def _matrices(spec):
    import numpy as np
    uspec=union.verify_spec(load(b.checked(spec["union_spec"])))
    values,targets,identities=union._matrices(uspec)
    actual_ic,actual_union=values["input_scalar"],values["manual_union"]
    root={role:matrix[:,:27]for role,matrix in actual_ic.items()}
    shuffled,permutations=core.permute_scalar(root,actual_ic)
    previous=load(b.checked(spec["root_control_batch"]["inputs"]))
    require(permutations == previous["permutations"] and identities["target_sha256"] == previous["target_sha256"]
            and identities["matrix_sha256"][core.IC_ID] == previous["matrix_sha256"][core.IC_ID],
            "The prescribed original partition permutations or targets differ")
    changed={}
    for role in ("fit","score"):
        require(b._raw(actual_ic[role]) == identities["matrix_sha256"][core.IC_ID][role]
                and b._raw(actual_union[role]) == identities["matrix_sha256"][spec["union_id"]][role]
                and np.array_equal(actual_union[role][:,:27],actual_ic[role][:,:27])
                and b._raw(targets[role]) == identities["target_sha256"][role],"Actual union/source row identities differ")
        matrix=np.column_stack((actual_union[role][:,:37],shuffled[role][:,27]))
        require(matrix.dtype == np.float32 and matrix.shape == (len(targets[role]),38) and np.isfinite(matrix).all()
                and np.array_equal(matrix[:,:37],actual_union[role][:,:37]),"Rich37 values/order changed")
        matrix.flags.writeable=False;changed[role]=matrix
    identities["matrix_sha256"][spec["representation_id"]]={role:b._raw(matrix)for role,matrix in changed.items()}
    return changed,targets,identities,permutations


def _comparators(spec,identities):
    uspec=union.verify_spec(load(b.checked(spec["union_spec"])))
    summary=load(b.checked(spec["union_batch"]["summary"]))
    inputs=load(b.checked(spec["union_batch"]["inputs"]))
    require(inputs["matrix_sha256"][spec["union_id"]] == identities["matrix_sha256"][spec["union_id"]]
            and inputs["target_sha256"] == identities["target_sha256"],"Actual union matrix/targets differ")
    scores={row["seed"]:row["manual_union"]for row in summary["comparisons"]}
    jobs={job["seed"]:job for job in union.fit_jobs(uspec)if job["arm"]=="manual_union"}
    rows=[]
    for record in spec["actual_union_records"]:
        seed=record["seed"];b.checked(record["result"]);result=union._saved(jobs[seed],union._folder(uspec,jobs[seed]))
        require(result["matrix_sha256"] == identities["matrix_sha256"][spec["union_id"]]
                and result["target_sha256"] == identities["target_sha256"] and scores[seed] == result["value"],
                "Actual union comparator inputs/outcome differ")
        rows.append(dict(seed=seed,value=result["value"],result=record["result"],model=result["model_artifact"]))
    require([row["seed"]for row in rows] == list(core.SEEDS),"Four actual union comparisons required")
    return rows


def fit_jobs(spec):
    params=load(b.checked(spec["sources"][1]["source_job"]))["learner_params"]
    jobs=[]
    for seed in core.SEEDS:
        body=dict(alignment_spec_id=spec["alignment_spec_id"],representation_id=spec["representation_id"],
            comparison_context="rich37",seed=seed,learner_params={**params,"random_state":seed},
            protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"],random_state=seed)))
        jobs.append({**body,"fit_id":b.digest(body)})
    return jobs


def run_spec(spec):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    verify_spec(spec);jobs=fit_jobs(spec);saved={}
    for job in jobs:
        folder=core._folder(spec,job)
        if folder.exists():
            require((folder/"result.json").is_file(),"Incomplete rich alignment fit preserved; no automatic refit")
            saved[job["fit_id"]]=core._saved(job,folder)
    output=Path(spec["output_dir"])
    require(not(output/"summary.json").exists()or len(saved)==4,"Completed rich summary lacks four fits")
    started=time.monotonic();matrices,targets,identities,permutations=_matrices(spec);comparators=_comparators(spec,identities)
    for result in saved.values():
        require(result["matrix_sha256"] == identities["matrix_sha256"][spec["representation_id"]]
                and result["target_sha256"] == identities["target_sha256"] and result["permutations"] == permutations,
                "Completed rich input identities differ")
    b.write_new(output/"spec.snapshot.json",spec)
    b.write_new(output/"input_manifest.json",dict(alignment_spec_id=spec["alignment_spec_id"],**identities,permutations=permutations))
    b.write_new(output/"comparators.snapshot.json",comparators)
    preparation,new_fits=time.monotonic()-started,0
    for job in jobs:
        if job["fit_id"] in saved:continue
        folder=core._folder(spec,job);folder.mkdir(parents=True,exist_ok=False);b.write_new(folder/"started.json",job)
        model=RandomForestClassifier(**job["learner_params"])
        require(model.get_params(deep=False)==job["learner_params"],"Installed RF parameters differ")
        tick=time.monotonic();model.fit(matrices["fit"],targets["fit"]);fit_seconds=time.monotonic()-tick
        tick=time.monotonic();joblib.dump(model,folder/"model.joblib");artifact=b.pin(folder/"model.joblib");artifact_seconds=time.monotonic()-tick
        tick=time.monotonic();prediction=np.asarray(model.predict(matrices["score"]))
        require(prediction.shape==targets["score"].shape and prediction.dtype.kind in"iu"
                and((prediction>=1)&(prediction<=23)).all(),"Rich control predictions invalid")
        cm=np.bincount((targets["score"].astype(np.int64)-1)*23+prediction.astype(np.int64)-1,minlength=529).reshape(23,23)
        result=dict(**job,**repeat.COUNTS,status="complete",physical_new_fits=1,metric_name="pooled_miou",direction="maximize",
            metric_scope=b.METRIC_SCOPE,units="fraction",value_bounds=[0,1],value=b.pooled_miou(cm),confusion_matrix=cm.tolist(),
            matrix_sha256=identities["matrix_sha256"][spec["representation_id"]],target_sha256=identities["target_sha256"],
            permutations=permutations,model_artifact=artifact,
            costs=dict(fit_seconds=fit_seconds,model_artifact_seconds=artifact_seconds,scoring_seconds=time.monotonic()-tick))
        b.write_new(folder/"result.json",result);saved[job["fit_id"]]=result;new_fits+=1
        print(json.dumps(dict(seed=job["seed"],status="complete",value=result["value"])),flush=True);del model;gc.collect()
    aligned={row["seed"]:row["value"]for row in comparators};shuffled={row["seed"]:row["value"]for row in saved.values()}
    summary=dict(schema=SCHEMA+".summary",alignment_spec_id=spec["alignment_spec_id"],status="complete",physical_new_fits=4,
        new_fits_in_recording_invocation=new_fits,results=[b.pin(core._folder(spec,job)/"result.json")for job in jobs],
        comparisons=[dict(seed=seed,actual_union=aligned[seed],permuted_union=shuffled[seed],aligned_minus_permuted=aligned[seed]-shuffled[seed])for seed in core.SEEDS],
        permutations=permutations,width=38,effective_mtry=6,outcome_informed_followup=True,no_primary_reselection=True,no_api_feedback=True,
        costs=dict(preparation_seconds_recording_invocation=preparation,elapsed_seconds_recording_invocation=time.monotonic()-started,
            **{key:sum(row["costs"][key]for row in saved.values())for key in("fit_seconds","model_artifact_seconds","scoring_seconds")}),
        limits=["Outcome-informed researcher follow-up after partial union gains; not prospective before those results.",
                "Same single fit/score permutations as root control; four learner seeds are not four randomizations or independent datasets.",
                "Rich37 and scalar marginals match; shuffling breaks multiple joint associations, not an isolated physical color cause."])
    if(output/"summary.json").exists():
        old=load(output/"summary.json")
        for key in("schema","alignment_spec_id","status","physical_new_fits","results","comparisons","permutations"):
            require(old[key]==summary[key],"Completed rich summary differs")
        return{**old,"new_fits_this_invocation":new_fits}
    b.write_new(output/"summary.json",summary);return{**summary,"new_fits_this_invocation":new_fits}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs",type=Path);source.add_argument("--spec",type=Path)
    parser.add_argument("--write-spec",type=Path);parser.add_argument("--run",action="store_true");args=parser.parse_args(argv)
    if args.inputs:
        require(not args.run,"Input mode only plans");spec=build_spec(**load(args.inputs))
        if args.write_spec:b.write_new(args.write_spec,spec)
    else:
        require(args.write_spec is None,"Frozen spec cannot republish");spec=verify_spec(load(args.spec))
    result=run_spec(spec)if args.run else dict(status="plan",alignment_spec_id=spec["alignment_spec_id"],planned_new_fits=4,
        seeds=list(core.SEEDS),width=38,effective_mtry=6,outcome_informed_followup=True,feature_extractions=0,api_requests=0,output_dir=spec["output_dir"])
    print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())

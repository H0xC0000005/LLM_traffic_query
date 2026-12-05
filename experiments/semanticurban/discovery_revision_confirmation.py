"""Cached confirmation of final selected outputs from declared D trajectories.

This confirms selected workflow outputs, not all proposed/rejected programs.
Only RF random_state changes. Features may be removed or replaced: the shared
base11 is checked, but preserving the initial/rich37 prefix is NOT required.
Default CLI plans; --run requires external afternoon resource supervision.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

from experiments.semanticurban import discovery_repeats as fresh
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, StageStore

b, repeat = fresh.b, fresh.repeat
load, require = fresh.load, fresh.require
SCHEMA = "semanticurban.discovery-revision-confirmation.v1"
SEEDS = (156,157,158)
ALL_SEEDS = (155,156,157,158)


def primary_references(source, spec):
    index = {row["candidate_id"]:row for row in spec["sources"]}
    require(index.get(source["candidate_id"]) == source, "Initial program differs from the frozen fresh-repeat source")
    folder = Path(spec["output_dir"])
    summary, progress = load(folder/"summary.json"),load(folder/"progress.json")
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == spec["repeat_spec_id"]
            and progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Initial primary repeat batch is incomplete")
    indexed = {row["repeat_id"]:row for row in summary["scores"]}
    rows=[]
    for job in fresh.fit_jobs(spec):
        if job["source"]["candidate_id"] != source["candidate_id"]:continue
        fit_folder=repeat._fit_directory(spec,job)
        result=repeat._saved_repeat(job,fit_folder,repeat.COUNTS)
        pin=b.pin(fit_folder/"result.json")
        require(indexed[job["repeat_id"]]["result_sha256"] == pin["sha256"]
                and indexed[job["repeat_id"]]["value"] == result["value"],"Initial repeat result/summary mismatch")
        rows.append(dict(seed=job["seed"],value=result["value"],result=pin,model_artifact=result["model_artifact"],
                         matrix_sha256=result["matrix_sha256"],target_sha256=result["target_sha256"]))
    require(sorted(row["seed"] for row in rows)==list(SEEDS),"Three existing initial-program repeat seeds required")
    return dict(summary=b.pin(folder/"summary.json"),inputs=b.pin(folder/"input_manifest.json"),
                progress=b.pin(folder/"progress.json"),rows=rows)


def trajectory(path, initial_id, expected_trial):
    """Read a completed controller chain without constructing/executing a controller."""
    path=Path(path).resolve()
    result=load(path)
    require(result.get("schema") == "semanticurban.discovery-revision.v1.result"
            and result.get("selected_primary_trial") == expected_trial
            and result.get("adaptive_outcome_guided") is True and result.get("primary_study_unchanged") is True,
            "D result differs from the declared trajectory")
    folder=path.parent
    followup=load(folder/"followup_manifest.json")
    require(followup.get("selected_primary_trial") == expected_trial
            and followup.get("initial_candidate_id") == initial_id
            and followup.get("construction_enabled") is False
            and followup.get("max_challenger_opportunities") == 2,
            "D followup initial program, C flag or opportunity allowance differs")
    selected=CandidateArtifact.load(folder/"selected_candidate.json")
    require(selected.candidate_id == result["selected_id"],"D selected source does not match its final result")
    trace=Path(result["output_dir"]).resolve()
    require(trace == (folder/"revision").resolve(),"D controller trace moved outside its expected namespace")
    manifest=load(trace/"manifest.json")
    require(manifest.get("initial_candidate_id") == initial_id
            and manifest.get("module_flags") == dict(construction=False,development_revision=True),
            "D controller manifest differs from the declared initial/mode")
    reader=object.__new__(StageStore)
    reader.root=trace
    state=reader.load_state()
    require(state is not None and state.get("done") is True and state.get("initial_id") == initial_id
            and state.get("incumbent_id") == selected.candidate_id
            and state.get("decisions") == result["decisions"] and state.get("stopped_reason") == result["stopped_reason"]
            and len(state.get("opportunities",[])) <= 2
            and all(row.get("phase") == "decided" for row in state.get("opportunities",[])),
            "D final result differs from its completed immutable checkpoint chain")
    outcome=result.get("outcome")
    require(isinstance(outcome,dict) and outcome.get("candidate_id") == selected.candidate_id
            and outcome.get("evaluation_id") == state["incumbent_evaluation"]
            and outcome.get("metric_name") == "pooled_miou" and outcome.get("direction") == "maximize"
            and outcome.get("status") == "complete" and type(outcome.get("value")) in (int,float)
            and math.isfinite(outcome["value"]) and 0 <= outcome["value"] <= 1,
            "D result does not contain its completed final selected metric evidence")
    saved=CandidateArtifact.load(trace/"candidates"/(selected.candidate_id+".json"))
    require(saved.to_dict() == selected.to_dict(),"Selected D program differs from its controller artifact")
    files=[b.pin(p) for p in sorted(trace.rglob("*")) if p.is_file()]
    return dict(initial_id=initial_id,selected_id=selected.candidate_id,
        final_evaluation_id=state["incumbent_evaluation"],initial_evaluation_id=state["initial_evaluation_id"],
        selected_primary_value=outcome["value"],
        initial_selection_rule=followup.get("selection_rule","Not specified in frozen manifest"),
        initial_selection_is_outcome_selected=followup.get("selection_is_outcome_selected",False),
        result=b.pin(path),followup_manifest=b.pin(folder/"followup_manifest.json"),selected_candidate=b.pin(folder/"selected_candidate.json"),
        trace_files=files,decisions=result["decisions"],stopped_reason=result["stopped_reason"])


def validate_planned(rows):
    require(isinstance(rows,list) and [row.get("initial_trial_id") for row in rows] in
            (["o1","c1"],["o1","c1","o3"]),
            "Declare fixed o1,c1 trajectories in order, with optional fixed o3 diagnostic")
    for row in rows:
        require(row.get("status") in {"completed","not_completed"} and isinstance(row.get("result"),str)
                and row["result"],"Each planned trajectory needs explicit status and result path")
        if row["status"] == "not_completed":
            require(not Path(row["result"]).exists() and isinstance(row.get("reason"),str) and row["reason"].strip(),
                    "An existing completed result cannot be hidden as an uncompleted trajectory")
    return rows


def build_spec(request):
    planned=validate_planned(request["trajectories"])
    seed_spec=fresh.verify_spec(load(request["fresh_repeat_spec"]))
    require(seed_spec["formation_seal"] == b.pin(request["formation_seal"]),"Confirmation and primary repeats use different formation seals")
    attempts={row["trial_id"]:row for row in seed_spec["attempts"]}
    available={row["candidate_id"]:row for row in seed_spec["sources"]}
    reference=seed_spec["reference"]
    reference_id=reference["candidate_id"]
    all_sources={reference_id:reference}
    reference_job=load(b.checked(reference["source_job"]))
    refs={reference_id:fresh.historical_reference(reference,request["reference_repeat_spec"])}
    primary=b.ingest_result(reference_job)
    refs[reference_id]["primary"]=dict(seed=155,value=primary["value"],result=reference["learner_result"],model_artifact=reference["source_model"])
    rows,new_sources=[],{}
    for entry in planned:
        trial=entry["initial_trial_id"]
        attempt=attempts[trial]
        require(attempt["status"] == "qualified" and attempt["selected_id"] in available,
                "Declared initial trajectory program lacks complete primary repeats")
        initial=available[attempt["selected_id"]]
        initial_id=initial["candidate_id"]
        all_sources[initial_id]=initial
        if initial_id not in refs:
            refs[initial_id]=primary_references(initial,seed_spec)
            initial_job=load(b.checked(initial["source_job"]))
            initial_outcome=b.ingest_result(initial_job)
            refs[initial_id]["primary"]=dict(seed=155,value=initial_outcome["value"],result=initial["learner_result"],model_artifact=initial["source_model"])
        if entry["status"] != "completed":
            rows.append(dict(initial_trial_id=trial,status="not_completed",reason=entry["reason"],
                declared_result_path=str(Path(entry["result"]).resolve()),initial_id=initial_id))
            continue
        record=trajectory(entry["result"],initial_id,trial)
        selected_id=record["selected_id"]
        known={reference_id:reference,**available}
        if selected_id in known:
            source=known[selected_id]
            if entry.get("selected_job"):
                require(b.pin(entry["selected_job"]) == source["source_job"],"Reused final selected source differs from its exact cached reference")
            if selected_id not in refs:
                refs[selected_id]=primary_references(source,seed_spec)
                reused=b.ingest_result(load(b.checked(source["source_job"])))
                refs[selected_id]["primary"]=dict(seed=155,value=reused["value"],result=source["learner_result"],model_artifact=source["source_model"])
            reuse=True
        else:
            require(isinstance(entry.get("selected_job"),str),"A changed final D program needs its explicit completed source job")
            job,source=repeat._source_metadata(entry["selected_job"])
            require(source["candidate_id"] == selected_id and job["protocol_id"] == reference_job["protocol_id"]
                    and job["learner_params"] == reference_job["learner_params"],"Final D source changed candidate/protocol/learner")
            if selected_id in new_sources:require(new_sources[selected_id] == source,"Shared D selection has inconsistent source jobs")
            new_sources[selected_id]=source
            selected_primary=b.ingest_result(job)
            refs[selected_id]=dict(primary=dict(seed=155,value=selected_primary["value"],result=source["learner_result"],
                                                  model_artifact=source["source_model"]),rows=[])
            reuse=False
        require(record["final_evaluation_id"] == source["evaluation_id"]
                and record["initial_evaluation_id"] == initial["evaluation_id"]
                and record["selected_primary_value"] == refs[selected_id]["primary"]["value"],
                "D trace final/initial metric evidence differs from the selected source jobs")
        all_sources[selected_id]=source
        rows.append(dict(initial_trial_id=trial,status="completed",initial_id=initial_id,selected_id=selected_id,
            unchanged_initial=selected_id == initial_id,reuse_existing_repeats=reuse,
            selected_total_width=source["total_width"],effective_mtry=math.isqrt(source["total_width"]),trajectory=record))
    output=Path(request["output_dir"]).resolve()
    protected=[Path(load(b.checked(source["source_job"]))["output_dir"]).parent for source in all_sources.values()]
    require(output.is_relative_to(b.REPO) and all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Confirmation requires a separate in-mirror output namespace")
    require(fresh.discovery._utc(request["due_utc"]) <= fresh.LATEST_STOP,"Confirmation deadline exceeds work margin")
    sources=[reference]+[row for cid,row in sorted(all_sources.items()) if cid != reference_id]
    body=dict(schema=SCHEMA,seeds=list(SEEDS),source_seed=155,reference_candidate_id=reference_id,
        source_protocol_id=reference_job["protocol_id"],sources=sources,fit_sources=sorted(new_sources.values(),key=lambda row:row["candidate_id"]),
        references=refs,trajectories=rows,formation_seal=b.pin(request["formation_seal"]),
        fresh_repeat_spec=b.pin(request["fresh_repeat_spec"]),reference_repeat_spec=b.pin(request["reference_repeat_spec"]),
        only_changed_learner_parameter="random_state",confirmation_scope="Final selected workflow outputs only; rejected-proposal rankings are not repeated",
        feedback_to_feature_api=False,primary_and_adaptive_selection_frozen=True,
        output_dir=str(output),due_utc=request["due_utc"],implementation=b.pin(__file__),
        helpers=[b.pin(fresh.__file__),b.pin(repeat.__file__),b.pin(b.__file__),b.pin(repeat.saved_verification.__file__),
                 b.pin(fresh.discovery.__file__),b.pin(__import__(StageStore.__module__,fromlist=["x"]).__file__)],
        request=request)
    return {**body,"confirmation_spec_id":b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("seeds") == list(SEEDS)
            and spec.get("source_seed") == 155 and spec.get("only_changed_learner_parameter") == "random_state"
            and spec.get("feedback_to_feature_api") is False and spec.get("primary_and_adaptive_selection_frozen") is True,
            "Revision-confirmation contract changed")
    require(spec["confirmation_spec_id"] == b.digest({k:v for k,v in spec.items() if k != "confirmation_spec_id"}),"Confirmation spec identity differs")
    for pin in [spec["implementation"],*spec["helpers"]]:b.checked(pin)
    require(build_spec(spec["request"]) == spec,"Frozen D traces, final selections or cached references changed")
    return spec


def fit_jobs(spec):
    jobs=[]
    for source in spec["fit_sources"]:
        original=load(b.checked(source["source_job"]))["learner_params"]
        for seed in SEEDS:
            body=dict(schema=SCHEMA+".fit",confirmation_spec_id=spec["confirmation_spec_id"],source=source,seed=seed,
                learner_params={**original,"random_state":seed},
                protocol_id=b.digest(dict(primary_protocol_id=spec["source_protocol_id"],random_state=seed)))
            jobs.append({**body,"repeat_id":b.digest(body)})
    return jobs


def validate_base_matrices(matrices,reference_id):
    import numpy as np
    reference=matrices[reference_id]
    width=len(repeat.BASE_COLUMNS)
    for values in matrices.values():
        for role in ("fit","score"):
            require(values[role].ndim == 2 and values[role].shape[0] == reference[role].shape[0]
                    and values[role].shape[1] >= width
                    and np.array_equal(values[role][:,:width],reference[role][:,:width]),
                    "Final D matrix changed shared base11 values or row order")


def comparisons(spec,results):
    values={(row["candidate_id"],row["seed"]):row["value"] for row in results}
    for cid,refs in spec["references"].items():
        for row in [refs["primary"],*refs["rows"]]:values[(cid,row["seed"])]=row["value"]
    rows=[]
    for trajectory_record in spec["trajectories"]:
        if trajectory_record["status"] != "completed":
            rows.append(dict(initial_trial_id=trajectory_record["initial_trial_id"],status="not_completed",reason=trajectory_record["reason"]))
            continue
        initial_id,selected_id=trajectory_record["initial_id"],trajectory_record["selected_id"]
        pairs=[]
        for seed in ALL_SEEDS:
            rich=values[(spec["reference_candidate_id"],seed)];initial=values[(initial_id,seed)];selected=values[(selected_id,seed)]
            pairs.append(dict(seed=seed,rich=rich,initial=initial,selected=selected,
                selected_minus_initial=selected-initial,initial_minus_rich=initial-rich,selected_minus_rich=selected-rich))
        rows.append(dict(initial_trial_id=trajectory_record["initial_trial_id"],status="complete",initial_id=initial_id,selected_id=selected_id,
            unchanged_initial=trajectory_record["unchanged_initial"],selected_total_width=trajectory_record["selected_total_width"],
            effective_mtry=trajectory_record["effective_mtry"],seeds=pairs,
            mean_selected_minus_initial=sum(row["selected_minus_initial"] for row in pairs)/4,
            additional_seed_positive=sum(row["selected_minus_initial"] > 1e-6 for row in pairs[1:])))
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
            require((folder/"result.json").is_file(),"Interrupted confirmation fit preserved; no automatic refit")
            saved[job["repeat_id"]]=repeat._saved_repeat(job,folder,repeat.COUNTS)
    require(not (Path(spec["output_dir"])/"summary.json").exists() or len(saved)==len(jobs),"Completed confirmation summary lacks fits")
    started=time.monotonic()
    matrices,targets,identities=repeat._load_matrices(dict(sources=spec["sources"]))
    validate_base_matrices(matrices,spec["reference_candidate_id"])
    for cid,refs in spec["references"].items():
        for row in refs["rows"]:
            require(row["matrix_sha256"] == identities["matrix_sha256"][cid]
                    and row["target_sha256"] == identities["target_sha256"],"Reused initial/reference input matrices or targets differ")
    for row in saved.values():
        require(row["matrix_sha256"] == identities["matrix_sha256"][row["candidate_id"]]
                and row["target_sha256"] == identities["target_sha256"],"Saved confirmation inputs differ")
    output=Path(spec["output_dir"])
    b.write_new(output/"spec.snapshot.json",spec)
    b.write_new(output/"input_manifest.json",dict(confirmation_spec_id=spec["confirmation_spec_id"],**identities))
    preparation,new_fits=time.monotonic()-started,0
    for job in jobs:
        if job["repeat_id"] in saved:continue
        fresh.deadline(spec)
        folder=repeat._fit_directory(spec,job);folder.mkdir(parents=True,exist_ok=False)
        b.write_new(folder/"started.json",job)
        forest=RandomForestClassifier(**job["learner_params"])
        require(forest.get_params(deep=False) == job["learner_params"],"Installed RF defaults differ")
        matrix=matrices[job["source"]["candidate_id"]]
        tick=time.monotonic();forest.fit(matrix["fit"],targets["fit"]);fit_seconds=time.monotonic()-tick
        tick=time.monotonic();joblib.dump(forest,folder/"model.joblib");model=b.pin(folder/"model.joblib");model_seconds=time.monotonic()-tick
        tick=time.monotonic();prediction=np.asarray(forest.predict(matrix["score"]))
        require(prediction.shape == targets["score"].shape and prediction.dtype.kind in "iu"
                and ((prediction>=1)&(prediction<=23)).all(),"Confirmation predictions invalid")
        cm=np.bincount((targets["score"].astype(np.int64)-1)*23+prediction.astype(np.int64)-1,minlength=529).reshape(23,23)
        result=dict(repeat_id=job["repeat_id"],confirmation_spec_id=spec["confirmation_spec_id"],protocol_id=job["protocol_id"],
            source_evaluation_id=job["source"]["evaluation_id"],candidate_id=job["source"]["candidate_id"],seed=job["seed"],
            learner_params=job["learner_params"],status="complete",physical_new_fits=1,**repeat.COUNTS,metric_name="pooled_miou",
            direction="maximize",metric_scope=b.METRIC_SCOPE,units="fraction",value_bounds=[0,1],value=b.pooled_miou(cm),
            confusion_matrix=cm.tolist(),matrix_sha256=identities["matrix_sha256"][job["source"]["candidate_id"]],
            target_sha256=identities["target_sha256"],model_artifact=model,
            costs=dict(fit_seconds=fit_seconds,model_artifact_seconds=model_seconds,scoring_seconds=time.monotonic()-tick))
        b.write_new(folder/"result.json",result);saved[job["repeat_id"]]=result;new_fits+=1
        print(json.dumps(dict(candidate_id=result["candidate_id"],seed=job["seed"],value=result["value"],status="complete")),flush=True)
        del forest;gc.collect()
    summary=dict(schema=SCHEMA+".summary",confirmation_spec_id=spec["confirmation_spec_id"],status="complete",
        seeds=list(ALL_SEEDS),physical_new_fits=len(jobs),reference_new_fits=0,
        comparisons=comparisons(spec,list(saved.values())),trajectories=spec["trajectories"],
        results=[b.pin(repeat._fit_directory(spec,job)/"result.json") for job in jobs],
        no_api_feedback=True,no_primary_or_adaptive_reselection=True,
        scope="Confirmation of declared final selected workflow outputs; not repeated rankings of all proposals or rejections",
        costs=dict(preparation_seconds_recording_invocation=preparation,elapsed_seconds_recording_invocation=time.monotonic()-started,
            completed_fit_seconds=sum(row["costs"]["fit_seconds"] for row in saved.values()),
            completed_scoring_seconds=sum(row["costs"]["scoring_seconds"] for row in saved.values()),
            completed_model_artifact_seconds=sum(row["costs"]["model_artifact_seconds"] for row in saved.values())),
        limits=["Same development cohort and selected workflow outputs; not independent scenes or further discovery trials.",
                "D may remove/replace features, so total width/effective sqrt mtry can differ under the unchanged learner recipe.",
                "All original D traces/rejections are retained; rejected-program rankings are not confirmed by this batch."])
    path=output/"summary.json"
    if path.exists():
        old=load(path)
        for key in ("schema","confirmation_spec_id","status","physical_new_fits","reference_new_fits","comparisons","trajectories","results"):
            require(old[key] == summary[key],"Completed confirmation summary differs")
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
        require(not args.run,"Freeze a confirmation spec before execution")
        spec=build_spec(load(args.request))
        if args.write_spec:b.write_new(args.write_spec,spec)
    else:
        require(args.write_spec is None,"Frozen confirmation spec owns metadata")
        spec=verify_spec(load(args.spec))
    result=run_spec(spec) if args.run else dict(status="plan",confirmation_spec_id=spec["confirmation_spec_id"],
        trajectories=[{k:row[k] for k in ("initial_trial_id","status")} for row in spec["trajectories"]],
        new_learner_fits=3*len(spec["fit_sources"]),reference_new_fits=0,seeds=list(SEEDS),output_dir=spec["output_dir"],
        feature_extractions=0,API_queries=0)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

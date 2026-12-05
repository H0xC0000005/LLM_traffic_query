"""Read-only inventory of production RF/API work in the released afternoon.

No arrays/model deserialization, API, prediction, fitting or process management.
Default mode only describes explicit search roots. --collect publishes a new
directory and reports unfinished work honestly; process cleanup is separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
START="2026-12-04T05:39:30Z"
USER_LIMIT="2026-12-04T10:39:30Z"
SCHEMA="semanticurban.afternoon-pass-inventory.v1"
COUNTS=dict(n_fit=420000,n_dev=247827)
TERMINAL={"completed","failed","stopped_or_failed","resource_deferred","deadline_deferred","guard_stopped"}


def utc(value):return datetime.fromisoformat(value.replace("Z","+00:00")).astimezone(timezone.utc)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(value):return sha256(canonical(value).encode()).hexdigest()
def content_hash(value):return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def finite(value):return type(value) in (int,float) and math.isfinite(value) and value>=0
def require(value,message):
 if not value:raise ValueError(message)
def hash_file(path):
 h=sha256()
 with Path(path).open("rb") as stream:
  for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
 return h.hexdigest()
def pin(path):
 p=Path(path).resolve();return dict(path=str(p),sha256=hash_file(p))
def read(path):
 p=Path(path);raw=p.read_bytes()
 return json.loads(raw.decode("utf-8-sig")),dict(path=str(p.resolve()),sha256=sha256(raw).hexdigest())
def optional(path):return read(path)[0] if Path(path).is_file() else {}
def _created(path,supervisor=None):
 if supervisor:
  item=optional(supervisor)
  if item.get("created_utc"):return utc(item["created_utc"])
 return datetime.fromtimestamp(Path(path).stat().st_mtime,timezone.utc)
def inside_window(value,scope):return utc(scope["start_utc"])<=value<=utc(scope["user_limit_utc"])


def controller_state(folder):
 previous=None;latest=None
 for number,path in enumerate(sorted((Path(folder)/"revision/checkpoints").glob("*.json")),1):
  record,p=read(path);body={k:v for k,v in record.items() if k!="checkpoint_id"}
  require(record.get("sequence")==number and record.get("previous_id")==previous and content_hash(body)==record.get("checkpoint_id"),
          "D checkpoint chain differs")
  previous=record["checkpoint_id"];latest=(record,p)
 return latest


def default_scope(repo=ROOT):
 repo=Path(repo).resolve();study=repo/"temp_content/milestones/semantic_afternoon_20261204"
 run=repo/"launch_runs/semantic_afternoon"
 return dict(schema=SCHEMA+".scope",repo=str(repo),study=str(study),start_utc=START,user_limit_utc=USER_LIMIT,
  expected_primary_trials=["o1","c1","o2","c2","o3","c3"],expected_auxiliary_trials=["matched-C"],
  formation_seal=str(study/"COHORT_SEAL.json"),api_ledger=str(study/"api_budget.json"),
  default_shared=str(repo/"launch_runs/semantic_modules/20261203_urban/shared"),
  trajectory_dirs=[str(run/name) for name in ("d1","d2","d3")],
  secondary_studies=[dict(name="sequential",study=str(study/"sequential"),expected_trials=["n1","n2","n3"])],
  cached_diagnostic_roots=[dict(kind=kind,path=str(run/name)) for kind,name in
    (("fresh_repeats","repeats"),("chromatic_controls","chromatic_control"),("D_final_confirmation","revision_confirmation"),
     ("sequential_repeats","sequential/repeats"),("joint_chromatic_control","joint_chromatic_control"))])


def describe(scope):
 return dict(mode="plan",start_utc=scope["start_utc"],study=scope["study"],formation_seal=scope["formation_seal"],
  candidate_scope="Sealed primary/C IDs; every D candidate; actual new shared evaluation jobs since start",
  shared_fallback=scope["default_shared"],trajectory_dirs=scope["trajectory_dirs"],
  secondary_studies=scope.get("secondary_studies",[]),cached_diagnostic_roots=scope["cached_diagnostic_roots"],api_ledger=scope["api_ledger"],
  publications=["FIT_INVENTORY.json","COMPLETION.json"],new_API_calls=0,new_learner_fits=0,
  model_deserialization=False,raw_array_loads=0,process_cleanup="Separate root responsibility")


def api_accounting(path):
 data,source=read(path);groups={"known":[],"uncertain":[],"pending":[]};seen={};errors=[]
 for row in data.get("requests",[]):
  identity=row.get("request_id")
  if identity in seen:
   if seen[identity]!=row:errors.append("Conflicting duplicate API request ID: "+str(identity))
   continue
  seen[identity]=row
  require(finite(row.get("accounted_usd")),"Invalid API accounting amount")
  group="known" if row.get("status")=="completed" else "pending" if row.get("status")=="reserved" else "uncertain"
  groups[group].append(row)
 usage=Counter();unknown=[]
 for identity,row in seen.items():
  item=row.get("usage")
  if not isinstance(item,dict):unknown.append(identity);continue
  for key in ("input_tokens","output_tokens","total_tokens"):
   if type(item.get(key)) is int:usage[key]+=item[key]
  for key,parent,name in (("reasoning_tokens","output_tokens_details","reasoning_tokens"),
                          ("cached_input_tokens","input_tokens_details","cached_tokens"),
                          ("cache_write_input_tokens","input_tokens_details","cache_write_tokens")):
   value=(item.get(parent) or {}).get(name)
   if type(value) is int:usage[key]+=value
 result=dict(source=source,status_counts=dict(Counter(row.get("status","unknown") for row in seen.values())),
  distinct_request_count=len(seen),reported_token_usage=dict(usage),usage_unknown_request_ids=unknown,
  local_limit_usd=data.get("limit_usd"),accounting=data.get("accounting"),provider_balance_observed=False,errors=errors)
 for name,rows in groups.items():
  result[name+"_requests"]=len(rows)
  result[name+"_accounted_usd"]=float(sum((Decimal(str(row["accounted_usd"])) for row in rows),Decimal(0)))
  result[name+"_request_ids"]=[row["request_id"] for row in rows]
 result["conservative_accounted_total_usd"]=float(sum((Decimal(str(row["accounted_usd"])) for row in seen.values()),Decimal(0)))
 result["interpretation"]="Local conservative usage/reservations, not provider billing or a balance reading; uncertain charges remain reserved."
 return result


def discover_secondary(item):
 folder=Path(item["study"]);expected=set(item["expected_trials"]);artifacts=[];formations=[];ids=set();shared=set()
 row=dict(name=item["name"],study=str(folder),status="not_started")
 eligibility_path=folder/"ELIGIBILITY.json";pending_path=folder/"ELIGIBILITY_PENDING.json"
 if not eligibility_path.is_file():
  if pending_path.is_file():
   pending,p=read(pending_path);artifacts.append(p)
   require(pending.get("status")=="pending","Secondary eligibility pending marker differs")
   row["status"]="eligibility_pending"
  return row,formations,ids,shared,artifacts
 eligibility,p=read(eligibility_path);artifacts.append(p)
 require(eligibility.get("status") in {"eligible","defer"},"Secondary eligibility status differs")
 if eligibility["status"]=="defer":
  row["status"]="not_eligible";return row,formations,ids,shared,artifacts
 seal_path=folder/"COHORT_SEAL.json"
 if not seal_path.is_file():
  row["status"]="formations_pending";return row,formations,ids,shared,artifacts
 seal,p=read(seal_path);artifacts.append(p)
 require(seal.get("schema")=="semanticurban.fresh-discovery.v1.cohort-seal" and seal.get("all_formations_frozen") is True
   and {entry["trial_id"] for entry in seal.get("formations",[])}==expected,"Secondary formation cohort is incomplete or differs")
 for entry in seal["formations"]:
  config,cp=read(entry["config"]["path"]);result,rp=read(entry["result"]["path"])
  require(cp==entry["config"] and rp==entry["result"] and config["trial_id"]==result["trial_id"]==entry["trial_id"],"Secondary sealed formation changed")
  identity=result["selected_id"];ids.add(identity);shared.add(Path(config["shared_dir"]))
  formations.append(dict(trial_id=entry["trial_id"],status=result["status"],candidate_id=identity,result=rp,secondary_study=item["name"]))
 collection_path=folder/"collection_v1/comparison.json"
 if not collection_path.is_file():
  row["status"]="evaluations_pending";return row,formations,ids,shared,artifacts
 collection,p=read(collection_path);artifacts.append(p)
 require(collection.get("schema")=="semanticurban.sequential-discovery.v1.collection","Secondary collection schema differs")
 if collection.get("status")!="complete":
  row["status"]="evaluations_pending";return row,formations,ids,shared,artifacts
 entries=collection.get("rows",[])
 require(len(entries)==len(expected) and {entry["trial_id"] for entry in entries}==expected,"Secondary complete collection omits a declared attempt")
 indexed={entry["trial_id"]:entry for entry in formations}
 for entry in entries:
  formed=indexed[entry["trial_id"]];failed=formed["status"] not in {"qualified","retain","unresolved"}
  require(entry.get("formation_status")==formed["status"] and entry.get("selected_id")==formed["candidate_id"]
    and entry.get("failure") is failed,"Secondary collection differs from its sealed formation")
  require(entry.get("score") is None if failed else isinstance(entry.get("score"),dict),"Secondary attempt lacks an explicit score or terminal failure")
 row.update(status="complete",formation_count=len(formations),collection=p)
 return row,formations,ids,shared,artifacts


def discover(scope):
 start=utc(scope["start_utc"]);ids=set();shared={Path(scope["default_shared"])};formations=[];artifacts=[];problems=[]
 seal_path=Path(scope["formation_seal"])
 if seal_path.is_file():
  seal,sealp=read(seal_path);artifacts.append(sealp)
  require(seal.get("all_formations_frozen") is True,"Formation set is not frozen")
  require({row["trial_id"] for row in seal.get("formations",[])}==set(scope.get("expected_primary_trials",[])),"Formation seal omits an expected primary attempt")
  require({row["trial_id"] for row in seal.get("auxiliary_formations",[])}==set(scope.get("expected_auxiliary_trials",[])),"Formation seal omits an expected auxiliary attempt")
  for row in seal.get("formations",[]):
   result,resultp=read(row["result"]["path"]);require(resultp==row["result"],"Sealed formation changed")
   config,configp=read(row["config"]["path"]);require(configp==row["config"],"Sealed formation config changed")
   shared.add(Path(config["shared_dir"]));ids.add(result["selected_id"])
   formations.append(dict(trial_id=row["trial_id"],status=result["status"],candidate_id=result["selected_id"],result=resultp))
  for row in seal.get("auxiliary_formations",[]):
   result,resultp=read(row["receipt"]["path"]);require(resultp==row["receipt"],"Sealed auxiliary formation changed")
   identity=result.get("selected_id") or (result.get("construction_receipt") or {}).get("selected_id")
   if identity:ids.add(identity)
   formations.append(dict(trial_id=row["trial_id"],status=(result.get("construction_receipt") or {}).get("classification",result.get("status")),
                          candidate_id=identity,result=resultp))
 else:problems.append("Formation seal absent")
 secondary=[]
 for item in scope.get("secondary_studies",[]):
  try:
   row,formed,extra_ids,extra_shared,extra_artifacts=discover_secondary(item)
   secondary.append(row);formations.extend(formed);ids|=extra_ids;shared|=extra_shared;artifacts.extend(extra_artifacts)
  except (OSError,ValueError,KeyError,TypeError) as error:
   secondary.append(dict(name=item["name"],study=item["study"],status="needs_review"))
   problems.append(dict(artifact=item["study"],error_type=type(error).__name__,message=str(error)))
 trajectories=[]
 for name in scope["trajectory_dirs"]:
  folder=Path(name)
  if not folder.exists():continue
  candidates=[]
  for path in sorted((folder/"revision/candidates").glob("*.json")):
   data,p=read(path);identity=data.get("candidate_id")
   if identity:ids.add(identity);candidates.append(dict(candidate_id=identity,source=p))
  result_path=folder/"result.json"
  try:
   latest=controller_state(folder)
   if result_path.is_file():
    result,p=read(result_path);state={} if latest is None else latest[0].get("state",{})
    selected=result.get("selected_id");outcome=result.get("outcome") or {}
    manifest=optional(folder/"followup_manifest.json");candidate=optional(folder/"selected_candidate.json")
    require(result.get("schema")=="semanticurban.discovery-revision.v1.result" and state.get("done") is True
       and selected==state.get("incumbent_id")==candidate.get("candidate_id")
       and state.get("decisions")==result.get("decisions") and state.get("stopped_reason")==result.get("stopped_reason")
       and outcome.get("candidate_id")==selected and outcome.get("evaluation_id")==state.get("incumbent_evaluation")
       and outcome.get("status")=="complete" and manifest.get("initial_candidate_id")==state.get("initial_id"),
       "D final result is not bound to its completed selected checkpoint/metric")
    if selected:ids.add(selected)
    status="completed";result_pin=p
   else:status="pending_or_interrupted";result_pin=None;selected=None
  except (OSError,ValueError,KeyError,TypeError) as error:
   latest=None;status="needs_review";result_pin=pin(result_path) if result_path.is_file() else None;selected=None
   problems.append(dict(artifact=str(folder),error_type=type(error).__name__,message=str(error)))
  trajectories.append(dict(name=folder.name,status=status,result=result_pin,selected_id=selected,candidates=candidates,
      latest_checkpoint=None if latest is None else latest[1],
      latest_stage=None if latest is None else latest[0].get("stage"),
      decision_count=0 if latest is None else len(latest[0].get("state",{}).get("decisions",[]))))
 jobs=[]
 for base in sorted(shared):
  for path in sorted((base/"eval").glob("*.job.json")):
   if _created(path)>=start:
    jobs.append(path);continue
   if any(path.name==identity[:16]+".job.json" for identity in ids):jobs.append(path)
 return dict(candidate_ids=sorted(ids),shared_roots=[str(p) for p in sorted(shared)],shared_jobs=jobs,
  formations=formations,trajectories=trajectories,secondary_studies=secondary,artifact_links=artifacts,problems=problems)


def check_confusion(matrix,n,value):
 require(isinstance(matrix,list) and len(matrix)==23 and all(isinstance(row,list) and len(row)==23 for row in matrix),"Invalid23-class confusion shape")
 require(all(type(x) is int and x>=0 for row in matrix for x in row) and sum(map(sum,matrix))==n,"Invalid confusion counts")
 ratios=[]
 for k in range(23):
  union=sum(matrix[k])+sum(row[k] for row in matrix)-matrix[k][k]
  require(union>0,"Development class support absent")
  ratios.append(matrix[k][k]/union)
 require(abs(sum(ratios)/23-value)<=1e-12,"Metric differs from saved confusion")


def _model(item,expected,cache,verify):
 require(isinstance(item,dict) and set(item)>={"path","sha256"},"Missing saved model pin")
 path=Path(item["path"]).resolve();require(path==Path(expected).resolve(),"New fit model points outside its own result directory")
 require(path.is_file(),"Saved model artifact is absent")
 key=(str(path).casefold(),path.stat().st_size,path.stat().st_mtime_ns)
 if verify:
  if key not in cache:cache[key]=hash_file(path)
  require(cache[key]==item["sha256"],"Saved model hash differs")
 return dict(path=str(path),sha256=item["sha256"],bytes=path.stat().st_size,hash_verified=verify)


def _terminal_status(progress,started):
 status=progress.get("status")
 if status in {"resource_deferred","deadline_deferred"}:return "not_started"
 if status in {"failed","stopped_or_failed","guard_stopped"}:return "failed_or_stopped"
 if status=="completed":return "incomplete_outputs"
 return "running_or_interrupted" if progress or started else "planned"


def collect_shared_job(path,scope,model_cache,verify_models):
 job,jobp=read(path);output=Path(job["output_dir"]);guard=output.parent
 began=_created(path,guard/"supervisor.started.json")
 row=dict(kind="primary_or_D",job=jobp,candidate_id=job.get("candidate_id"),evaluation_id=job.get("evaluation_id"),
    seed=(job.get("learner_params") or {}).get("random_state"),protocol_id=job.get("protocol_id"),
    output_dir=str(output),began_utc=began.isoformat(),physical_completed_fits=0,new_fit_in_scope=False)
 if began<utc(scope["start_utc"]):return {**row,"status":"historical_reference","excluded_reason":"Source evaluation predates the released pass"}
 if began>utc(scope["user_limit_utc"]):return {**row,"status":"outside_released_window","excluded_reason":"Source evaluation began after the five-hour limit"}
 require(job.get("schema")=="semanticurban.development-job.v1" and all(job.get(k)==v for k,v in COUNTS.items()),"Shared job is not the released production cohort")
 require(digest({k:v for k,v in job.items() if k!="evaluation_id"})==job["evaluation_id"],"Shared job identity changed")
 params=job["learner_params"]
 require(all(params.get(k)==v for k,v in dict(n_estimators=32,n_jobs=1,random_state=155,max_features="sqrt").items()),"Shared RF recipe differs")
 progress=optional(guard/"progress.json");started=(guard/"supervisor.started.json").is_file()
 row.update(learner_params=params,versions=job.get("versions"),source_pins={k:job.get(k) for k in
    ("extractor","mapping","adapter","interpreter","reference_plan","runtime_sources","dependencies")},
    supervisor_progress=pin(guard/"progress.json") if (guard/"progress.json").is_file() else None,
    last_recorded_elapsed_seconds=progress.get("elapsed_seconds"))
 result_path=output/"learner_result.json"
 if not result_path.is_file():
  return {**row,"status":_terminal_status(progress,started),"unverified_model_present":(output/"learner.joblib").is_file(),
          "fit_attempt_ceiling":0 if not started else 1}
 result,resultp=read(result_path);e=result["evidence"]
 require(result["job_id"]==job["evaluation_id"] and e.get("evaluation_id")==job["evaluation_id"]
         and e.get("candidate_id")==job["candidate_id"] and e.get("status")=="complete","Shared saved metric identity differs")
 require(all(e.get(k)==v for k,v in COUNTS.items()) and e.get("metric_name")=="pooled_miou" and e.get("direction")=="maximize","Shared metric/cohort differs")
 require(finite(e.get("value")) and e["value"]<=1,"Invalid shared metric value")
 check_confusion(result["confusion_matrix"],e["n_dev"],e["value"])
 costs=e["costs"];fits=costs.get("physical_new_learner_fits")
 require(type(fits) is int and fits in (0,1),"Invalid physical fit count")
 row.update(result=resultp,costs={k:v for k,v in costs.items() if finite(v)},metric_value=e["value"],
            model=result.get("model_artifact"),status="reused_reference" if fits==0 else "complete")
 if fits==0:return row
 require(progress.get("status")=="completed" and progress.get("returncode")==0 and progress.get("guard") is None,
         "Completed shared result lacks successful supervision")
 row["model"]=_model(result["model_artifact"],output/"learner.joblib",model_cache,verify_models)
 row.update(physical_completed_fits=1,new_fit_in_scope=True,physical_identity=job["evaluation_id"],fit_attempt_ceiling=1)
 return row


def _cached_fit(folder,kind,scope,spec_path,input_path,spec,batch_progress,root,model_cache,verify_models):
 result_path=folder/"result.json";started_path=folder/"started.json"
 began=max(_created(started_path if started_path.exists() else result_path),
           _created(started_path if started_path.exists() else result_path,root/"supervisor.started.json"))
 row=dict(kind=kind,began_utc=began.isoformat(),output_dir=str(folder),physical_completed_fits=0,new_fit_in_scope=False,
          batch_spec=pin(spec_path) if spec_path.is_file() else None,input_manifest=pin(input_path) if input_path.is_file() else None)
 if began<utc(scope["start_utc"]):return {**row,"status":"historical_reference"}
 if began>utc(scope["user_limit_utc"]):return {**row,"status":"outside_released_window","excluded_reason":"Cached fit began after the five-hour limit"}
 started=optional(started_path)
 if not result_path.is_file():
  return {**row,"status":_terminal_status(batch_progress,bool(started)),"started":pin(started_path) if started_path.is_file() else None,
      "candidate_id":(started.get("source") or {}).get("candidate_id"),"seed":started.get("seed"),
      "unverified_model_present":(folder/"model.joblib").is_file(),"fit_attempt_ceiling":1}
 result,resultp=read(result_path)
 require(all(result.get(k)==v for k,v in COUNTS.items()),"Cached result is an engineering fixture or another cohort")
 require(result.get("status")=="complete" and result.get("physical_new_fits")==1 and result.get("metric_name")=="pooled_miou"
         and result.get("direction")=="maximize","Cached result is not a completed physical fit")
 require(started.get("repeat_id")==result.get("repeat_id") and result.get("repeat_id"),"Cached fit result/start identity differs")
 require((started.get("source") or {}).get("candidate_id")==result.get("candidate_id")
         and (started.get("source") or {}).get("evaluation_id")==result.get("source_evaluation_id"),"Cached fit source identity differs")
 require(result.get("learner_params")==started.get("learner_params") and result.get("seed")==started.get("seed"),"Cached fit learner/seed differs")
 params=result["learner_params"]
 require(all(params.get(k)==v for k,v in dict(n_estimators=32,n_jobs=1,max_features="sqrt").items())
         and params.get("random_state")==result["seed"] and result["seed"] in (155,156,157,158),"Cached RF recipe differs")
 require(finite(result.get("value")) and result["value"]<=1,"Invalid cached metric value")
 check_confusion(result["confusion_matrix"],result["n_dev"],result["value"])
 require(input_path.is_file() and spec_path.is_file(),"Completed cached fit lacks its frozen spec/input manifest")
 inputs=optional(input_path)
 require((inputs.get("matrix_sha256") or {}).get(result["candidate_id"])==result.get("matrix_sha256")
         and inputs.get("target_sha256")==result.get("target_sha256"),"Cached fit matrix/target identity differs from its batch manifest")
 require(all(finite(result.get("costs",{}).get(key)) for key in ("fit_seconds","scoring_seconds","model_artifact_seconds")),"Completed cached fit lacks valid stage costs")
 model=_model(result["model_artifact"],folder/"model.joblib",model_cache,verify_models)
 return {**row,"status":"complete","result":resultp,"model":model,"candidate_id":result.get("candidate_id"),
     "seed":result["seed"],"learner_params":params,"protocol_id":result.get("protocol_id"),"source_evaluation_id":result.get("source_evaluation_id"),
     "physical_identity":result["repeat_id"],"physical_completed_fits":1,"new_fit_in_scope":True,"fit_attempt_ceiling":1,
     "metric_value":result["value"],"costs":{k:v for k,v in result.get("costs",{}).items() if finite(v)},
     "matrix_sha256":result["matrix_sha256"],"target_sha256":result["target_sha256"],
     "source_pins":dict(started=pin(started_path),source=started.get("source"),batch_sources=spec.get("sources"))}


def expected_cached_pairs(spec):
 seeds=spec.get("seeds")
 require(isinstance(seeds,list) and len(seeds)==len(set(seeds)) and all(type(seed) is int for seed in seeds),"Cached spec lacks exact planned seeds")
 schema=spec.get("schema")
 if schema in {"semanticurban.fresh-discovery-repeats.v1","semanticurban.sequential-discovery-repeats.v1"}:identities=[row["candidate_id"] for row in spec["sources"]]
 elif schema=="semanticurban.chromatic-context-control.v1":identities=list(spec["representation_ids"].values())
 elif schema=="semanticurban.discovery-revision-confirmation.v1":identities=[row["candidate_id"] for row in spec["fit_sources"]]
 elif schema=="semanticurban.chromatic-joint-control.v1":identities=[spec["representation_id"]]
 else:raise ValueError("Unrecognized cached production batch spec")
 require(len(identities)==len(set(identities)),"Cached spec repeats a representation identity")
 return {(identity,seed) for identity in identities for seed in seeds}


def collect_cached(root,kind,scope,model_cache,verify_models):
 root=Path(root);rows=[]
 if not root.is_dir():return rows,dict(kind=kind,root=str(root),status="not_run_or_not_selected",physical_completed_fits=0)
 spec_path=root/"spec.snapshot.json";spec=optional(spec_path)
 input_path=root/"input_manifest.json";summary=optional(root/"summary.json")
 batch_progress=optional(root/"progress.json")
 starts=sorted((root/"fits").glob("*/*/started.json"))
 results=set((root/"fits").glob("*/*/result.json"))
 folders={p.parent for p in starts}|{p.parent for p in results}
 for folder in sorted(folders):
  try:rows.append(_cached_fit(folder,kind,scope,spec_path,input_path,spec,batch_progress,root,model_cache,verify_models))
  except (OSError,ValueError,KeyError,TypeError) as error:
   rows.append(dict(kind=kind,output_dir=str(folder),status="needs_review",physical_completed_fits=0,new_fit_in_scope=False,
       fit_attempt_ceiling=1,error=dict(error_type=type(error).__name__,message=str(error))))
 expected=expected_cached_pairs(spec) if spec else None
 complete_rows=[row for row in rows if row.get("new_fit_in_scope")]
 complete_pairs={(row["candidate_id"],row["seed"]) for row in complete_rows}
 missing=[] if expected is None else [dict(candidate_id=cid,seed=seed) for cid,seed in sorted(expected-complete_pairs)]
 extra=[] if expected is None else [dict(candidate_id=cid,seed=seed) for cid,seed in sorted(complete_pairs-expected)]
 declared=summary.get("physical_new_fits")
 count_ok=expected is not None and type(declared) is int and declared>=0 and declared==len(expected)==len(complete_rows)==len(complete_pairs)
 all_results_ok=count_ok and not missing and not extra
 successful_supervision=batch_progress.get("status")=="completed" and batch_progress.get("returncode")==0 and batch_progress.get("guard") is None
 began=_created(spec_path,root/"supervisor.started.json") if spec_path.is_file() else None
 if began is not None and began>utc(scope["user_limit_utc"]):status="outside_released_window"
 elif summary.get("status")=="complete" and all_results_ok and successful_supervision:status="complete"
 elif batch_progress.get("status") not in TERMINAL:status=_terminal_status(batch_progress,(root/"supervisor.started.json").is_file())
 else:status="failed_or_stopped" if batch_progress.get("status")!="completed" else "incomplete_outputs"
 return rows,dict(kind=kind,root=str(root),status=status,summary=pin(root/"summary.json") if (root/"summary.json").is_file() else None,
   declared_physical_fits=declared,expected_physical_fits=None if expected is None else len(expected),verified_fit_records=len(complete_rows),
   missing_expected_fits=missing,unexpected_fit_records=extra,successful_supervision=successful_supervision,
   complete_result_set=all_results_ok,costs=summary.get("costs",{}),result_records=len(results))


def deduplicate(rows):
 """Join aliases by either physical evaluation/repeat identity or model path."""
 groups=[];issues=[]
 for row in rows:
  if not row.get("new_fit_in_scope"):continue
  identity=row["physical_identity"];model=str(Path(row["model"]["path"]).resolve()).casefold()
  hit=[group for group in groups if identity in group["identities"] or model in group["model_paths"]]
  if not hit:
   groups.append(dict(identities={identity},model_paths={model},records=[row]));continue
  first=hit[0];first["identities"].add(identity);first["model_paths"].add(model);first["records"].append(row)
  for other in hit[1:]:
   first["identities"]|=other["identities"];first["model_paths"]|=other["model_paths"];first["records"].extend(other["records"]);groups.remove(other)
 result=[]
 for group in groups:
  representative=group["records"][0]
  if len(group["identities"])>1 or len(group["model_paths"])>1:issues.append("Aliased model/fit identities require provenance review")
  result.append(dict(physical_identities=sorted(group["identities"]),model_paths=sorted(group["model_paths"]),
       representative=representative,aliases=[row.get("result",row.get("job")) for row in group["records"]]))
 return result,issues


def collect(scope,*,now=None,verify_models=True):
 now=now or datetime.now(timezone.utc);found=discover(scope);cache={};rows=[];errors=list(found["problems"]);batches=[]
 for path in found["shared_jobs"]:
  try:rows.append(collect_shared_job(path,scope,cache,verify_models))
  except (OSError,ValueError,KeyError,TypeError) as error:
   errors.append(dict(artifact=str(path),error_type=type(error).__name__,message=str(error)))
   rows.append(dict(kind="primary_or_D",job=pin(path),output_dir=str(path),status="needs_review",
       new_fit_in_scope=False,physical_completed_fits=0,fit_attempt_ceiling=1))
 for item in scope["cached_diagnostic_roots"]:
  try:
   base=Path(item["path"])
   roots=[base] if (base/"spec.snapshot.json").is_file() else sorted({p.parent for p in base.rglob("spec.snapshot.json")}) if base.is_dir() else []
   for root in roots or [base]:
    more,batch=collect_cached(root,item["kind"],scope,cache,verify_models);rows.extend(more);batches.append(batch)
  except (OSError,ValueError,KeyError,TypeError) as error:
   errors.append(dict(artifact=item["path"],error_type=type(error).__name__,message=str(error)))
 unique,alias_errors=deduplicate(rows);errors.extend(alias_errors)
 try:api=api_accounting(scope["api_ledger"]) if Path(scope["api_ledger"]).is_file() else dict(pending_requests=0,errors=["API ledger absent"])
 except (OSError,ValueError,KeyError,TypeError) as error:api=dict(pending_requests=0,errors=[dict(error_type=type(error).__name__,message=str(error))])
 errors.extend(api["errors"])
 errors.extend(dict(artifact=row["output_dir"],**row["error"]) for row in rows if row.get("error"))
 pending=[dict(kind=row["kind"],status=row["status"],output_dir=row["output_dir"]) for row in rows
           if row["status"] in {"planned","running_or_interrupted","incomplete_outputs"}]
 pending.extend(dict(kind="D_trajectory",name=row["name"],status=row["status"]) for row in found["trajectories"] if row["status"]!="completed")
 pending.extend(dict(kind="secondary_study",name=row["name"],status=row["status"]) for row in found["secondary_studies"]
                if row["status"] not in {"complete","not_started","not_eligible"})
 pending.extend(dict(kind=row["kind"],status=row["status"],output_dir=row["root"]) for row in batches
                if row["status"] in {"planned","running_or_interrupted","incomplete_outputs"})
 if api.get("pending_requests"):pending.append(dict(kind="API",reserved_requests=api["pending_requests"]))
 evaluated_ids={row.get("candidate_id") for row in rows if row["status"]!="outside_released_window"}
 pending.extend(dict(kind="sealed_candidate",trial_id=row["trial_id"],candidate_id=row["candidate_id"],status="evaluation_not_materialized")
                for row in found["formations"] if row["status"] in {"qualified","constructed"} and row["candidate_id"] not in evaluated_ids)
 costs=Counter()
 for group in unique:
  for key,value in group["representative"].get("costs",{}).items():
   if key not in {"physical_new_learner_fits","physical_new_fits","reference_outcome_reused"}:costs[key]+=value
 source_files=[Path(__file__),ROOT/"experiments/feature_workflow/supervise_afternoon_20261204.py"]+[
    ROOT/"experiments/semanticurban"/(name+".py") for name in ("discovery_study","discovery_construction","discovery_judgment",
      "discovery_revision","discovery_repeats","chromatic_context_control","chromatic_joint_control","discovery_revision_confirmation","sequential_discovery","sequential_discovery_repeats")]
 artifact_links=found["artifact_links"]+[pin(path) for path in [Path(scope["study"])/name for name in
    ("authorization.json","PLAN.md","HANDOFF.md","FORMATION_COMPARISON.md","FORMATION_COMPARISON_INVENTORY.json")] if path.is_file()]
 incomplete=[row for row in rows if not row.get("new_fit_in_scope") and row["status"] not in {"historical_reference","reused_reference","outside_released_window","not_started","planned"}]
 incomplete_batches=[row for row in batches if row["status"] not in {"complete","not_run_or_not_selected","outside_released_window"}]
 inventory=dict(schema=SCHEMA,recorded_utc=now.isoformat(),start_utc=scope["start_utc"],user_limit_utc=scope["user_limit_utc"],
    elapsed_wall_seconds=(now-utc(scope["start_utc"])).total_seconds(),scope=scope,
    count_scope="Production RF32 study jobs in the explicit released namespaces/window; engineering fixtures and historical fits excluded",
    physical_new_fits_verified=len(unique),physical_fit_count_exact=not incomplete and not incomplete_batches and not errors,
    unresolved_fit_attempt_ceiling=sum(row.get("fit_attempt_ceiling",0) for row in incomplete),
    unique_physical_fits=unique,all_job_and_fit_records=rows,reused_or_historical_records=[row for row in rows if row["status"] in {"historical_reference","reused_reference","outside_released_window"}],
    formations=found["formations"],trajectories=found["trajectories"],secondary_studies=found["secondary_studies"],cached_batches=batches,
    API=api,summed_completed_fit_stage_costs=dict(costs),cost_interpretation="Stage costs are summed work, not elapsed pass wall time; batch preparation is recorded separately in cached_batches.",
    pending=pending,errors=errors,sources=[pin(path) for path in source_files if path.is_file()],artifact_links=artifact_links,
    model_hash_verification_enabled=verify_models,raw_array_loads=0,model_deserializations=0,new_API_calls=0,new_learner_fits=0)
 completion=dict(schema=SCHEMA+".completion",recorded_utc=now.isoformat(),
    status="needs_review" if errors else "pending_or_interrupted" if pending else "terminal_with_partial_artifacts" if incomplete or incomplete_batches else "saved_artifacts_complete",
    saved_artifacts_complete=not errors and not pending and not incomplete and not incomplete_batches,physical_new_fits_verified=len(unique),
    physical_fit_count_exact=inventory["physical_fit_count_exact"],pending=pending,errors=errors,
    uncertain_API_requests=api.get("uncertain_requests",0),uncertain_API_accounting_is_not_provider_billing=True,
    process_cleanup_verified=False,process_cleanup="Not inspected or changed by this collector; root verifies owned processes separately.",
    scientific_scope="Inventory of the released work, not completion of the paper or proof of the central hypothesis.")
 return inventory,completion


def publish(inventory,completion,output):
 output=Path(output).resolve();repo=Path(inventory["scope"]["repo"]).resolve()
 require(output.is_relative_to(repo/"temp_content"),"Inventory publication must stay under ignored temp_content")
 require(not output.exists(),"Use a new publication directory; preserve previous inventories")
 output.mkdir(parents=True,exist_ok=False)
 for name,value in (("FIT_INVENTORY.json",inventory),("COMPLETION.json",completion)):
  with (output/name).open("x",encoding="utf-8") as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write("\n")
 return dict(output_dir=str(output),FIT_INVENTORY=pin(output/"FIT_INVENTORY.json"),COMPLETION=pin(output/"COMPLETION.json"))


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--scope",type=Path,help="Optional explicit production namespace scope")
 mode=parser.add_mutually_exclusive_group();mode.add_argument("--plan",action="store_true");mode.add_argument("--collect",action="store_true")
 parser.add_argument("--output",type=Path);args=parser.parse_args(argv)
 scope=read(args.scope)[0] if args.scope else default_scope()
 if not args.collect:
  require(args.output is None,"Only --collect publishes outputs");result=describe(scope)
 else:
  require(args.output is not None,"Collection requires a new output directory")
  inventory,completion=collect(scope);result=dict(status=completion["status"],physical_new_fits_verified=inventory["physical_new_fits_verified"],
      pending=len(completion["pending"]),errors=len(completion["errors"]),**publish(inventory,completion,args.output))
 print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())

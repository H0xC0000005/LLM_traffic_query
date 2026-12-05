"""Afternoon inventory fixtures; no real RF, API, arrays or model loading."""
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow import collect_afternoon_pass as c


def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,sort_keys=True,indent=2)+"\n",encoding="utf-8")
 return path


def confusion():
 result=[[0]*23 for _ in range(23)]
 for n in range(23):result[n][n]=1
 result[0][0]+=247827-23
 return result


class AfternoonCollectorTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(prefix="afternoon-inventory-",dir=c.ROOT/"temp_content")
  self.addCleanup(self.temp.cleanup)
  self.root=Path(self.temp.name);self.scope=c.default_scope(self.root)
  self.scope.update(expected_primary_trials=[],expected_auxiliary_trials=[])
  write(self.scope["formation_seal"],dict(all_formations_frozen=True,formations=[],auxiliary_formations=[]))
  write(self.scope["api_ledger"],dict(limit_usd=80,accounting="conservative",requests=[]))

 def shared(self,identity="a"*64,physical=1,created="2026-12-04T05:50:00Z",complete=True,progress="completed"):
  base=Path(self.scope["default_shared"])/"eval"
  folder=base/identity[:16];output=folder/"result"
  params=dict(random_state=155,n_estimators=32,n_jobs=1,max_features="sqrt")
  job=dict(schema="semanticurban.development-job.v1",candidate_id=identity,output_dir=str(output),learner_params=params,
           n_fit=420000,n_dev=247827,protocol_id="protocol",versions=dict(sklearn="fixture"))
  job["evaluation_id"]=c.digest(job)
  path=write(base/(identity[:16]+".job.json"),job)
  write(folder/"supervisor.started.json",dict(created_utc=created))
  write(folder/"progress.json",dict(status=progress,returncode=0 if progress=="completed" else 1,guard=None,worker_pid=123))
  if complete:
   output.mkdir(parents=True,exist_ok=True);model=output/"learner.joblib";model.write_bytes(b"synthetic-model-metadata-fixture")
   evidence=dict(candidate_id=identity,evaluation_id=job["evaluation_id"],status="complete",metric_name="pooled_miou",direction="maximize",
       value=1.,n_fit=420000,n_dev=247827,costs=dict(physical_new_learner_fits=physical,fit_seconds=2.,preparation_seconds=1.,scoring_seconds=.2))
   write(output/"learner_result.json",dict(job_id=job["evaluation_id"],evidence=evidence,confusion_matrix=confusion(),model_artifact=c.pin(model)))
  return path,job

 def cached(self,kind="fresh_repeats",root=None,cid="b"*64,seed=156):
  item=next(x for x in self.scope["cached_diagnostic_roots"] if x["kind"]==kind)
  base=Path(root or item["path"]);folder=base/"fits"/cid[:16]/("seed-"+str(seed));folder.mkdir(parents=True,exist_ok=True)
  params=dict(random_state=seed,n_estimators=32,n_jobs=1,max_features="sqrt")
  start=dict(repeat_id="repeat-"+cid[:4]+str(seed),seed=seed,learner_params=params,source=dict(candidate_id=cid,evaluation_id="source-eval"))
  write(folder/"started.json",start)
  model=folder/"model.joblib";model.write_bytes(b"synthetic-cache-model-metadata-fixture")
  hashes=dict(fit="fitmatrix",score="scorematrix");targets=dict(fit="fittarget",score="scoretarget")
  result=dict(repeat_id=start["repeat_id"],seed=seed,learner_params=params,status="complete",physical_new_fits=1,
    candidate_id=cid,source_evaluation_id="source-eval",n_fit=420000,n_dev=247827,metric_name="pooled_miou",direction="maximize",value=1.,
    confusion_matrix=confusion(),model_artifact=c.pin(model),matrix_sha256=hashes,target_sha256=targets,
    costs=dict(fit_seconds=2.,scoring_seconds=.2,model_artifact_seconds=.1))
  write(folder/"result.json",result)
  write(base/"supervisor.started.json",dict(created_utc="2026-12-04T05:55:00Z"))
  write(base/"spec.snapshot.json",dict(schema="semanticurban.fresh-discovery-repeats.v1",seeds=[seed],sources=[dict(candidate_id=cid)]))
  write(base/"input_manifest.json",dict(matrix_sha256={cid:hashes},target_sha256=targets))
  write(base/"progress.json",dict(status="completed",returncode=0,guard=None))
  write(base/"summary.json",dict(status="complete",physical_new_fits=1,costs=dict(preparation_seconds_recording_invocation=.1)))
  return folder,result

 def test_duplicate_fit_records_are_deduplicated_by_evaluation_and_model(self):
  path,job=self.shared()
  row=c.collect_shared_job(path,self.scope,{},True)
  groups,issues=c.deduplicate([row,deepcopy(row)])
  self.assertEqual(len(groups),1);self.assertEqual(issues,[])
  self.assertEqual(len(groups[0]["aliases"]),2)

 def test_reference_reuse_and_historical_fit_are_not_new_fits(self):
  path,_=self.shared(physical=0)
  reused=c.collect_shared_job(path,self.scope,{},True)
  oldpath,_=self.shared(identity="c"*64,created="2026-12-03T20:00:00Z")
  old=c.collect_shared_job(oldpath,self.scope,{},True)
  groups,_=c.deduplicate([reused,old])
  self.assertEqual(groups,[])
  self.assertEqual(reused["status"],"reused_reference")
  self.assertEqual(old["status"],"historical_reference")

 def test_completed_production_primary_and_cached_fit_are_counted_once_each(self):
  self.shared();self.cached()
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],2)
  self.assertTrue(completion["saved_artifacts_complete"])
  self.assertFalse(completion["process_cleanup_verified"])

 def test_dummy_outside_explicit_namespaces_is_not_discovered(self):
  self.cached(root=self.root/"temp_content/dummy_test")
  inventory,_=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],0)
  self.assertFalse(inventory["all_job_and_fit_records"])

 def test_failed_partial_work_is_preserved_without_inventing_a_completed_fit(self):
  self.shared(complete=False,progress="stopped_or_failed")
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],0)
  self.assertFalse(inventory["physical_fit_count_exact"])
  self.assertEqual(inventory["unresolved_fit_attempt_ceiling"],1)
  self.assertEqual(inventory["all_job_and_fit_records"][0]["status"],"failed_or_stopped")
  self.assertEqual(completion["status"],"terminal_with_partial_artifacts")
  self.assertFalse(completion["saved_artifacts_complete"])
  self.assertFalse(completion["process_cleanup_verified"])

 def test_one_corrupted_cached_fit_does_not_hide_other_completed_fits(self):
  self.shared();folder,_=self.cached()
  data=c.optional(folder/"result.json");data["model_artifact"]["sha256"]="bad"
  write(folder/"result.json",data)
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  self.assertEqual(completion["status"],"needs_review")
  self.assertTrue(inventory["errors"])

 def test_running_D_and_API_reservations_prevent_false_closure(self):
  folder=Path(self.scope["trajectory_dirs"][0]);folder.mkdir(parents=True)
  write(self.scope["api_ledger"],dict(requests=[dict(request_id="pending",status="reserved",accounted_usd=10.)]))
  inventory,completion=c.collect(self.scope)
  self.assertFalse(completion["saved_artifacts_complete"])
  self.assertEqual(completion["status"],"pending_or_interrupted")
  self.assertEqual(inventory["API"]["pending_requests"],1)

 def test_api_known_uncertain_pending_and_tokens_stay_separate(self):
  write(self.scope["api_ledger"],dict(requests=[
   dict(request_id="known",status="completed",accounted_usd=1.5,usage=dict(input_tokens=10,output_tokens=20,total_tokens=30,
      output_tokens_details=dict(reasoning_tokens=5),input_tokens_details=dict(cached_tokens=2))),
   dict(request_id="uncertain",status="failed_charge_uncertain_full_reservation_retained",accounted_usd=11.),
   dict(request_id="pending",status="reserved",accounted_usd=11.)]))
  value=c.api_accounting(self.scope["api_ledger"])
  self.assertEqual(value["known_accounted_usd"],1.5)
  self.assertEqual(value["uncertain_accounted_usd"],11.)
  self.assertEqual(value["pending_accounted_usd"],11.)
  self.assertEqual(value["conservative_accounted_total_usd"],23.5)
  self.assertEqual(value["reported_token_usage"]["total_tokens"],30)
  self.assertEqual(value["reported_token_usage"]["reasoning_tokens"],5)
  self.assertFalse(value["provider_balance_observed"])

 def test_plan_writes_nothing_and_publication_requires_new_directory(self):
  output=Path(self.scope["study"])/"publication"
  before=set(self.root.rglob("*"))
  plan=c.describe(self.scope)
  self.assertEqual(plan["new_learner_fits"],0)
  self.assertEqual(before,set(self.root.rglob("*")))
  inventory,completion=c.collect(self.scope)
  c.publish(inventory,completion,output)
  self.assertTrue((output/"FIT_INVENTORY.json").is_file())
  with self.assertRaises(ValueError):c.publish(inventory,completion,output)

 def test_sealed_qualified_candidate_without_an_evaluation_is_pending(self):
  primary=write(Path(self.scope["study"])/"configs/o1.json",dict(shared_dir=self.scope["default_shared"]))
  result=write(Path(self.scope["study"])/"o1_formation.json",dict(status="qualified",selected_id="q"*64))
  self.scope["expected_primary_trials"]=["o1"]
  write(self.scope["formation_seal"],dict(all_formations_frozen=True,auxiliary_formations=[],formations=[
   dict(trial_id="o1",config=c.pin(primary),result=c.pin(result))]))
  _,completion=c.collect(self.scope)
  self.assertEqual(completion["status"],"pending_or_interrupted")
  self.assertTrue(any(row.get("status")=="evaluation_not_materialized" for row in completion["pending"]))

 def test_versioned_batch_under_explicit_root_is_discovered(self):
  base=Path(self.scope["cached_diagnostic_roots"][0]["path"])/"v1"
  self.cached(root=base)
  inventory,_=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)

 def test_complete_summary_cannot_hide_an_entire_missing_fit_folder(self):
  folder,_=self.cached();base=folder.parents[2]
  spec=c.optional(base/"spec.snapshot.json");spec["seeds"].append(157)
  write(base/"spec.snapshot.json",spec)
  write(base/"summary.json",dict(status="complete",physical_new_fits=2))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  batch=inventory["cached_batches"][0]
  self.assertEqual(batch["status"],"incomplete_outputs")
  self.assertEqual(batch["missing_expected_fits"],[dict(candidate_id="b"*64,seed=157)])
  self.assertFalse(completion["saved_artifacts_complete"])
  self.assertFalse(inventory["physical_fit_count_exact"])

 def test_failed_batch_keeps_completed_fits_but_cannot_look_closed(self):
  folder,_=self.cached();base=folder.parents[2]
  spec=c.optional(base/"spec.snapshot.json");spec["seeds"].append(157)
  write(base/"spec.snapshot.json",spec)
  (base/"summary.json").unlink()
  write(base/"progress.json",dict(status="stopped_or_failed",returncode=1,guard="fixture"))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  self.assertEqual(inventory["cached_batches"][0]["status"],"failed_or_stopped")
  self.assertEqual(completion["status"],"terminal_with_partial_artifacts")
  self.assertFalse(completion["saved_artifacts_complete"])

 def test_complete_summary_does_not_override_nonterminal_supervisor(self):
  folder,_=self.cached();base=folder.parents[2]
  write(base/"progress.json",dict(status="running",worker_pid=123))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  self.assertEqual(inventory["cached_batches"][0]["status"],"running_or_interrupted")
  self.assertEqual(completion["status"],"pending_or_interrupted")

 def test_zero_fit_confirmation_with_all_references_reused_is_complete(self):
  base=Path(self.scope["cached_diagnostic_roots"][2]["path"])
  write(base/"spec.snapshot.json",dict(schema="semanticurban.discovery-revision-confirmation.v1",seeds=[156,157,158],fit_sources=[]))
  write(base/"summary.json",dict(status="complete",physical_new_fits=0))
  write(base/"supervisor.started.json",dict(created_utc="2026-12-04T06:00:00Z"))
  write(base/"progress.json",dict(status="completed",returncode=0,guard=None))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],0)
  self.assertEqual(inventory["cached_batches"][2]["status"],"complete")
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_later_shared_and_cached_work_is_not_part_of_five_hour_pass(self):
  self.shared(created="2026-12-04T11:00:00Z")
  folder,_=self.cached();base=folder.parents[2]
  write(base/"supervisor.started.json",dict(created_utc="2026-12-04T11:00:00Z"))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],0)
  self.assertTrue(all(row["status"]=="outside_released_window" for row in inventory["all_job_and_fit_records"]))
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_stale_D_result_requires_completed_checkpoint_binding(self):
  folder=Path(self.scope["trajectory_dirs"][0]);selected="d"*64
  state=dict(done=False,initial_id=selected,incumbent_id=selected,incumbent_evaluation="evaluation",decisions=[],stopped_reason="")
  record=dict(sequence=1,previous_id=None,stage="evaluation_started",state=state)
  record["checkpoint_id"]=c.content_hash(record)
  write(folder/"revision/checkpoints/000001.json",record)
  write(folder/"selected_candidate.json",dict(candidate_id=selected))
  write(folder/"followup_manifest.json",dict(initial_candidate_id=selected))
  write(folder/"result.json",dict(schema="semanticurban.discovery-revision.v1.result",selected_id=selected,
    decisions=[],stopped_reason="",outcome=dict(candidate_id=selected,evaluation_id="evaluation",status="complete")))
  _,completion=c.collect(self.scope)
  self.assertEqual(completion["status"],"needs_review")
  self.assertFalse(completion["saved_artifacts_complete"])

 def test_completed_D_result_is_bound_to_selected_checkpoint(self):
  folder=Path(self.scope["trajectory_dirs"][0]);selected="d"*64
  state=dict(done=True,initial_id=selected,incumbent_id=selected,incumbent_evaluation="evaluation",decisions=[],stopped_reason="complete")
  record=dict(sequence=1,previous_id=None,stage="complete",state=state)
  record["checkpoint_id"]=c.content_hash(record)
  write(folder/"revision/checkpoints/000001.json",record)
  write(folder/"selected_candidate.json",dict(candidate_id=selected))
  write(folder/"followup_manifest.json",dict(initial_candidate_id=selected))
  write(folder/"result.json",dict(schema="semanticurban.discovery-revision.v1.result",selected_id=selected,
    decisions=[],stopped_reason="complete",outcome=dict(candidate_id=selected,evaluation_id="evaluation",status="complete")))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["trajectories"][0]["status"],"completed")
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_explicit_sequential_repeat_namespace_counts_physical_fits(self):
  item=next(row for row in self.scope["cached_diagnostic_roots"] if row["kind"]=="sequential_repeats")
  folder,_=self.cached(kind="sequential_repeats",cid="e"*64)
  base=Path(item["path"]);spec=c.optional(base/"spec.snapshot.json")
  spec["schema"]="semanticurban.sequential-discovery-repeats.v1"
  write(base/"spec.snapshot.json",spec)
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  self.assertEqual(next(row for row in inventory["cached_batches"] if row["kind"]=="sequential_repeats")["status"],"complete")
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_sequential_missing_seed_cannot_close_secondary_stage(self):
  folder,_=self.cached(kind="sequential_repeats",cid="e"*64);base=folder.parents[2]
  spec=c.optional(base/"spec.snapshot.json");spec.update(schema="semanticurban.sequential-discovery-repeats.v1",seeds=[156,157,158])
  write(base/"spec.snapshot.json",spec)
  write(base/"summary.json",dict(status="complete",physical_new_fits=3))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  batch=next(row for row in inventory["cached_batches"] if row["kind"]=="sequential_repeats")
  self.assertEqual(batch["expected_physical_fits"],3)
  self.assertEqual(len(batch["missing_expected_fits"]),2)
  self.assertFalse(completion["saved_artifacts_complete"])
  self.assertFalse(inventory["physical_fit_count_exact"])

 def test_three_new_shared_secondary_jobs_count_one_per_model(self):
  paths=[self.shared(identity=letter*64)[0] for letter in ("e","f","g")]
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],3)
  self.assertTrue(completion["saved_artifacts_complete"])
  rows=[c.collect_shared_job(path,self.scope,{},True) for path in paths]
  unique,issues=c.deduplicate([*rows,deepcopy(rows[0])])
  self.assertEqual(len(unique),3);self.assertEqual(issues,[])

 def test_eligible_secondary_study_without_frozen_formations_stays_pending(self):
  base=Path(self.scope["secondary_studies"][0]["study"])
  write(base/"ELIGIBILITY.json",dict(status="eligible"))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["secondary_studies"][0]["status"],"formations_pending")
  self.assertEqual(completion["status"],"pending_or_interrupted")
  self.assertFalse(completion["saved_artifacts_complete"])

 def test_secondary_complete_collection_must_cover_every_sealed_attempt(self):
  base=Path(self.scope["secondary_studies"][0]["study"])
  write(base/"ELIGIBILITY.json",dict(status="eligible"))
  formations=[];rows=[]
  for number,letter in enumerate(("e","f","g"),1):
   trial="n"+str(number);_,job=self.shared(identity=letter*64)
   config=write(base/"configs"/(trial+".json"),dict(trial_id=trial,shared_dir=self.scope["default_shared"]))
   result=write(base/"results"/(trial+".json"),dict(trial_id=trial,status="qualified",selected_id=job["candidate_id"]))
   formations.append(dict(trial_id=trial,config=c.pin(config),result=c.pin(result)))
   rows.append(dict(trial_id=trial,formation_status="qualified",selected_id=job["candidate_id"],failure=False,score=dict(value=1.)))
  write(base/"COHORT_SEAL.json",dict(schema="semanticurban.fresh-discovery.v1.cohort-seal",all_formations_frozen=True,formations=formations))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],3)
  self.assertEqual(completion["status"],"pending_or_interrupted")
  write(base/"collection_v1/comparison.json",dict(schema="semanticurban.sequential-discovery.v1.collection",status="complete",rows=rows))
  inventory,completion=c.collect(self.scope)
  self.assertTrue(completion["saved_artifacts_complete"])
  self.assertEqual(inventory["physical_new_fits_verified"],3)
  write(base/"collection_v1/comparison.json",dict(schema="semanticurban.sequential-discovery.v1.collection",status="complete",rows=rows[:-1]))
  _,completion=c.collect(self.scope)
  self.assertEqual(completion["status"],"needs_review")

 def test_deferred_secondary_eligibility_does_not_invent_required_jobs(self):
  base=Path(self.scope["secondary_studies"][0]["study"])
  write(base/"ELIGIBILITY.json",dict(status="defer"))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["secondary_studies"][0]["status"],"not_eligible")
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_joint_control_exact_four_seed_namespace_is_counted(self):
  for seed in (155,156,157,158):folder,_=self.cached(kind="joint_chromatic_control",cid="j"*64,seed=seed)
  base=folder.parents[2]
  write(base/"spec.snapshot.json",dict(schema="semanticurban.chromatic-joint-control.v1",representation_id="j"*64,seeds=[155,156,157,158]))
  write(base/"summary.json",dict(status="complete",physical_new_fits=4))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],4)
  self.assertTrue(completion["saved_artifacts_complete"])

 def test_joint_control_missing_seed_does_not_look_complete(self):
  folder,_=self.cached(kind="joint_chromatic_control",cid="j"*64,seed=155);base=folder.parents[2]
  write(base/"spec.snapshot.json",dict(schema="semanticurban.chromatic-joint-control.v1",representation_id="j"*64,seeds=[155,156,157,158]))
  write(base/"summary.json",dict(status="complete",physical_new_fits=4))
  inventory,completion=c.collect(self.scope)
  self.assertEqual(inventory["physical_new_fits_verified"],1)
  self.assertFalse(completion["saved_artifacts_complete"])
  batch=next(row for row in inventory["cached_batches"] if row["kind"]=="joint_chromatic_control")
  self.assertEqual(batch["expected_physical_fits"],4);self.assertEqual(len(batch["missing_expected_fits"]),3)


if __name__=="__main__":unittest.main()

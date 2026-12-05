"""Final-output confirmation checks; no API, real RF fit or production arrays."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.semanticurban import discovery_revision_confirmation as c
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact,StageStore


class RevisionConfirmationTests(unittest.TestCase):
    def test_planned_fixed_order_and_incomplete_reasons_are_required(self):
        with tempfile.TemporaryDirectory(prefix="D-confirm-plan-",dir=c.b.REPO/"temp_content") as temporary:
            folder=Path(temporary)
            rows=[dict(initial_trial_id=trial,status="not_completed",result=str(folder/(trial+".json")),reason="Not released")
                  for trial in ("o1","c1")]
            self.assertEqual(c.validate_planned(rows),rows)
            with self.assertRaises(ValueError):c.validate_planned(list(reversed(rows)))
            bad=deepcopy(rows);bad[0]["reason"]=""
            with self.assertRaises(ValueError):c.validate_planned(bad)
            (folder/"o1.json").write_text("{}",encoding="utf-8")
            with self.assertRaises(ValueError):c.validate_planned(rows)

    def test_only_shared_base_is_fixed_and_D_may_remove_rich_features(self):
        reference=np.arange(74,dtype=np.float32).reshape(2,37)
        selected=np.column_stack((reference[:,:11],np.full((2,2),99,dtype=np.float32)))
        matrices=dict(r=dict(fit=reference,score=reference),s=dict(fit=selected,score=selected))
        c.validate_base_matrices(matrices,"r")
        bad=selected.copy();bad[0,4]+=1
        with self.assertRaises(ValueError):c.validate_base_matrices(dict(r=matrices["r"],s=dict(fit=bad,score=selected)),"r")

    def trace_fixture(self,folder):
        initial=CandidateArtifact("urban","fixture",("initial",),{}, {"delta.py":"x=1\n"},{})
        selected=CandidateArtifact("urban","fixture",("selected",),{}, {"delta.py":"x=2\n"},{},parent_id=initial.candidate_id)
        initial.save(folder/"initial.json");selected.save(folder/"selected_candidate.json")
        trace=folder/"revision"
        manifest=dict(initial_candidate_id=initial.candidate_id,module_flags=dict(construction=False,development_revision=True))
        store=StageStore(trace,manifest)
        store.write_record("candidates",selected.candidate_id,selected.to_dict())
        decisions=[dict(opportunity=1,disposition="adopt",candidate_id=selected.candidate_id)]
        state=dict(done=True,initial_id=initial.candidate_id,incumbent_id=selected.candidate_id,
            initial_evaluation_id="initial-eval",incumbent_evaluation="selected-eval",decisions=decisions,
            stopped_reason="opportunity_allowance_exhausted",opportunities=[dict(phase="decided")])
        store.checkpoint(state,"study_completed")
        followup=dict(selected_primary_trial="o1",initial_candidate_id=initial.candidate_id,
            construction_enabled=False,max_challenger_opportunities=2)
        (folder/"followup_manifest.json").write_text(json.dumps(followup),encoding="utf-8")
        result=dict(schema="semanticurban.discovery-revision.v1.result",selected_primary_trial="o1",
            adaptive_outcome_guided=True,primary_study_unchanged=True,selected_id=selected.candidate_id,
            output_dir=str(trace),decisions=decisions,stopped_reason=state["stopped_reason"],
            outcome=dict(candidate_id=selected.candidate_id,evaluation_id="selected-eval",metric_name="pooled_miou",
                         direction="maximize",status="complete",value=.26))
        path=folder/"result.json";path.write_text(json.dumps(result),encoding="utf-8")
        return path,initial,selected,store,result

    def test_done_trace_and_actual_selected_program_are_bound(self):
        with tempfile.TemporaryDirectory(prefix="D-confirm-trace-",dir=c.b.REPO/"temp_content") as temporary:
            path,initial,selected,store,_=self.trace_fixture(Path(temporary))
            result=c.trajectory(path,initial.candidate_id,"o1")
            self.assertEqual(result["selected_id"],selected.candidate_id)
            self.assertEqual(result["final_evaluation_id"],"selected-eval")
            self.assertTrue(result["trace_files"])
            self.assertEqual(result["decisions"][0]["disposition"],"adopt")

    def test_unfinished_or_mismatched_trace_cannot_be_confirmed(self):
        with tempfile.TemporaryDirectory(prefix="D-confirm-bad-",dir=c.b.REPO/"temp_content") as temporary:
            path,initial,selected,store,result=self.trace_fixture(Path(temporary))
            bad={**result,"selected_id":initial.candidate_id}
            path.write_text(json.dumps(bad),encoding="utf-8")
            with self.assertRaises(ValueError):c.trajectory(path,initial.candidate_id,"o1")
            path.write_text(json.dumps(result),encoding="utf-8")
            state=store.load_state();state["done"]=False;store.checkpoint(state,"incomplete")
            with self.assertRaises(ValueError):c.trajectory(path,initial.candidate_id,"o1")

    def test_three_seed_jobs_only_for_new_final_sources(self):
        params=dict(random_state=155,n_estimators=32,n_jobs=1,max_features="sqrt")
        source=dict(candidate_id="selected",evaluation_id="primary",source_job=dict(path="job",sha256="fixture"))
        spec=dict(fit_sources=[source],confirmation_spec_id="spec",source_protocol_id="protocol")
        with patch.object(c.b,"checked",return_value="job"),patch.object(c,"load",return_value=dict(learner_params=params)):
            jobs=c.fit_jobs(spec)
        self.assertEqual([row["seed"] for row in jobs],[156,157,158])
        for job in jobs:self.assertEqual(job["learner_params"],{**params,"random_state":job["seed"]})
        self.assertEqual(c.fit_jobs({**spec,"fit_sources":[]}),[])

    def test_four_seed_comparison_confirms_selection_not_rejection_rankings(self):
        ref=lambda value:dict(primary=dict(seed=155,value=value),rows=[dict(seed=s,value=value) for s in (156,157,158)])
        spec=dict(reference_candidate_id="r",references=dict(r=ref(.2),i=ref(.25),s=dict(primary=dict(seed=155,value=.26),rows=[])),
            trajectories=[dict(initial_trial_id="o1",status="completed",initial_id="i",selected_id="s",unchanged_initial=False,
                selected_total_width=25,effective_mtry=5),dict(initial_trial_id="c1",status="not_completed",reason="Time")])
        results=[dict(candidate_id="s",seed=s,value=.26) for s in (156,157,158)]
        rows=c.comparisons(spec,results)
        self.assertEqual(len(rows[0]["seeds"]),4)
        self.assertAlmostEqual(rows[0]["mean_selected_minus_initial"],.01)
        self.assertEqual(rows[0]["effective_mtry"],5)
        self.assertEqual(rows[1]["status"],"not_completed")
        same=deepcopy(spec);same["trajectories"][0].update(selected_id="i",unchanged_initial=True)
        self.assertEqual(c.comparisons(same,[])[0]["mean_selected_minus_initial"],0)

    def test_partial_fit_is_preserved_before_loading_inputs(self):
        with tempfile.TemporaryDirectory(prefix="D-confirm-stop-",dir=c.b.REPO/"temp_content") as temporary:
            source=dict(candidate_id="s",evaluation_id="eval",source_job=dict(path="job",sha256="fixture"))
            spec=dict(fit_sources=[source],confirmation_spec_id="spec",source_protocol_id="protocol",output_dir=temporary)
            with patch.object(c.b,"checked",return_value="job"),patch.object(c,"load",return_value=dict(learner_params=dict(random_state=155))):
                first=c.fit_jobs(spec)[0]
            folder=c.repeat._fit_directory(spec,first);folder.mkdir(parents=True)
            (folder/"started.json").write_text("{}",encoding="utf-8")
            with patch.object(c,"verify_spec"),patch.object(c.fresh,"deadline"),patch.object(c,"fit_jobs",return_value=[first]), \
                    patch.object(c.repeat,"_load_matrices",side_effect=AssertionError("Loaded after interrupted fit")),self.assertRaises(ValueError):
                c.run_spec(spec)

    def test_dummy_selected_fit_runs_three_seeds_and_replays_without_reference_refits(self):
        calls=[]
        class DummyForest:
            def __init__(self,**params):self.params=params
            def get_params(self,deep=False):return self.params
            def fit(self,x,y):calls.append(self.params["random_state"])
            def predict(self,x):return np.arange(1,24,dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="D-confirm-dummy-",dir=c.b.REPO/"temp_content") as temporary:
            folder=Path(temporary);job_path=folder/"job.json"
            job_path.write_text(json.dumps(dict(learner_params=dict(random_state=155,n_estimators=32,n_jobs=1,max_features="sqrt"))),encoding="utf-8")
            ids=dict(r="r"*64,i="i"*64,s="s"*64)
            base=np.arange(23*11,dtype=np.float32).reshape(23,11)
            matrices={ids[key]:{role:np.column_stack((base,np.ones((23,width-11),dtype=np.float32))) for role in ("fit","score")}
                      for key,width in (("r",37),("i",41),("s",13))}
            targets={role:np.arange(1,24,dtype=np.uint8) for role in ("fit","score")}
            identities=dict(matrix_sha256={cid:{role:c.b._raw(x) for role,x in values.items()} for cid,values in matrices.items()},
                target_sha256={role:c.b._raw(x) for role,x in targets.items()})
            references={ids[key]:dict(primary=dict(seed=155,value=value),rows=[dict(seed=seed,value=value,
                matrix_sha256=identities["matrix_sha256"][ids[key]],target_sha256=identities["target_sha256"])
                for seed in (156,157,158)] if key != "s" else []) for key,value in (("r",.2),("i",.25),("s",.26))}
            source=dict(candidate_id=ids["s"],evaluation_id="selected-eval",source_job=c.b.pin(job_path))
            spec=dict(output_dir=str(folder/"out"),fit_sources=[source],sources=[],confirmation_spec_id="spec",source_protocol_id="protocol",
                reference_candidate_id=ids["r"],references=references,trajectories=[dict(initial_trial_id="o1",status="completed",
                    initial_id=ids["i"],selected_id=ids["s"],unchanged_initial=False,selected_total_width=13,effective_mtry=3)])
            with patch.object(c,"verify_spec"),patch.object(c.fresh,"deadline"),patch.object(c.repeat,"COUNTS",dict(n_fit=23,n_dev=23)), \
                    patch.object(c.repeat,"_load_matrices",return_value=(matrices,targets,identities)), \
                    patch("sklearn.ensemble.RandomForestClassifier",DummyForest), \
                    patch("joblib.dump",side_effect=lambda model,path:Path(path).write_bytes(b"dummy-model")),redirect_stdout(io.StringIO()):
                first=c.run_spec(spec);second=c.run_spec(spec)
            self.assertEqual(calls,[156,157,158])
            self.assertEqual(first["physical_new_fits"],3)
            self.assertEqual(first["reference_new_fits"],0)
            self.assertEqual(second["new_fits_this_invocation"],0)


if __name__ == "__main__":
    unittest.main()

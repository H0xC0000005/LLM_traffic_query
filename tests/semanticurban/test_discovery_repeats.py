"""Cached-repeat contract countercases; no production arrays, API or RF fit."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.semanticurban import discovery_repeats as d


class DiscoveryRepeatTests(unittest.TestCase):
    def test_every_qualified_changed_attempt_is_required_regardless_of_gain(self):
        attempts=[dict(trial_id="o1",selected_id="a",needs_repeat=True),dict(trial_id="c1",selected_id="b",needs_repeat=True),
                  dict(trial_id="o2",selected_id="r",needs_repeat=False)]
        d.require_complete_sources(attempts,[dict(candidate_id="a"),dict(candidate_id="b")],"r")
        for sources in ([dict(candidate_id="a")],[dict(candidate_id="a"),dict(candidate_id="b"),dict(candidate_id="x")]):
            with self.assertRaises(ValueError):d.require_complete_sources(attempts,sources,"r")

    def test_duplicate_generation_artifacts_share_repeat_fits_but_keep_attempts(self):
        attempts=[dict(trial_id="o1",selected_id="a",needs_repeat=True),dict(trial_id="c1",selected_id="a",needs_repeat=True)]
        d.require_complete_sources(attempts,[dict(candidate_id="a")],"r")
        with self.assertRaises(ValueError):d.require_complete_sources(attempts,[dict(candidate_id="a"),dict(candidate_id="a")],"r")

    def test_only_learner_seed_changes_and_no_recipient_fit_is_scheduled(self):
        params=dict(n_estimators=32,n_jobs=1,random_state=155,max_features="sqrt",max_depth=None)
        source=dict(candidate_id="a",source_job=dict(path="job.json",sha256="fixture"))
        spec=dict(sources=[source],repeat_spec_id="spec",source_protocol_id="protocol")
        with patch.object(d.b,"checked",return_value="job.json"),patch.object(d,"load",return_value=dict(learner_params=params)):
            jobs=d.fit_jobs(spec)
        self.assertEqual([row["seed"] for row in jobs],[156,157,158])
        for job in jobs:
            changed={key for key in params if params[key]!=job["learner_params"][key]}
            self.assertEqual(changed,{"random_state"})
            self.assertEqual(job["source"]["candidate_id"],"a")

    def test_full_cached_parent_values_and_order_must_be_identical(self):
        root=np.arange(148,dtype=np.float32).reshape(4,37)
        added=np.column_stack((root,np.ones(4,dtype=np.float32)))
        matrices=dict(r=dict(fit=root,score=root),a=dict(fit=added,score=added))
        d.validate_parent_matrices(matrices,"r")
        bad=added.copy();bad[3,12]+=1
        with self.assertRaises(ValueError):d.validate_parent_matrices(dict(r=matrices["r"],a=dict(fit=bad,score=added)),"r")
        with self.assertRaises(ValueError):d.validate_parent_matrices(dict(r=matrices["r"],a=dict(fit=added[:3],score=added)),"r")

    def test_partial_and_excess_width_are_rejected(self):
        root=np.ones((3,37),dtype=np.float32)
        for width in (37,42):
            with self.assertRaises(ValueError):d.validate_parent_matrices(dict(r=dict(fit=root,score=root),a=dict(fit=np.ones((3,width)),score=np.ones((3,width)))),"r")

    def test_summary_keeps_negative_and_positive_candidates_and_trial_mapping(self):
        spec=dict(historical_reference=dict(rows=[dict(seed=x,value=.25) for x in d.SEEDS]),
            sources=[dict(candidate_id="a"),dict(candidate_id="b")],attempts=[dict(trial_id="o1",selected_id="a",needs_repeat=True),
            dict(trial_id="c1",selected_id="b",needs_repeat=True),dict(trial_id="c2",selected_id="b",needs_repeat=True)])
        results=[dict(candidate_id=cid,seed=seed,value=value) for cid,value in (("a",.24),("b",.26)) for seed in d.SEEDS]
        summary=d.paired_summary(spec,results)
        self.assertEqual(len(summary),2)
        self.assertEqual(summary[0]["negative_seeds"],3)
        self.assertEqual(summary[1]["positive_seeds"],3)
        self.assertEqual(summary[1]["trial_ids"],["c1","c2"])

    def test_expired_and_excessive_deadlines_block_work(self):
        past=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
        for value in (past,"2026-12-04T10:40:00Z"):
            with self.assertRaises(ValueError):d.deadline(dict(due_utc=value))

    def run_fixture(self, folder):
        parent=np.arange(23*37,dtype=np.float32).reshape(23,37)
        added=np.column_stack((parent,np.ones(23,dtype=np.float32)))
        source_job=folder/"source.json"
        source_job.write_text(json.dumps(dict(learner_params=dict(n_estimators=32,n_jobs=1,random_state=155,max_features="sqrt"))),encoding="utf-8")
        reference_id,candidate_id="r"*64,"a"*64
        source=dict(candidate_id=candidate_id,evaluation_id="primary",source_job=d.b.pin(source_job))
        matrices={reference_id:dict(fit=parent,score=parent),candidate_id:dict(fit=added,score=added)}
        targets={role:np.arange(1,24,dtype=np.uint8) for role in ("fit","score")}
        identities=dict(matrix_sha256={cid:{role:d.b._raw(value) for role,value in values.items()} for cid,values in matrices.items()},
                        target_sha256={role:d.b._raw(value) for role,value in targets.items()})
        spec=dict(repeat_spec_id="fixture",source_protocol_id="fixture",sources=[source],reference={},
            reference_candidate_id=reference_id,output_dir=str(folder/"out"),
            historical_reference=dict(rows=[dict(seed=seed,value=.5,matrix_sha256=identities["matrix_sha256"][reference_id],
                target_sha256=identities["target_sha256"]) for seed in d.SEEDS]),
            attempts=[dict(trial_id="o1",selected_id=candidate_id,needs_repeat=True)])
        return spec,matrices,targets,identities

    def test_dummy_fit_path_reuses_reference_and_resumes_completed_fits(self):
        calls=[]
        class DummyForest:
            def __init__(self,**params):self.params=params
            def get_params(self,deep=False):return self.params
            def fit(self,x,y):calls.append(self.params["random_state"])
            def predict(self,x):return np.arange(1,24,dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="discovery-repeats-",dir=d.b.REPO/"temp_content") as temporary:
            spec,matrices,targets,identities=self.run_fixture(Path(temporary))
            with patch.object(d,"verify_spec"),patch.object(d,"deadline"),patch.object(d.repeat,"COUNTS",dict(n_fit=23,n_dev=23)), \
                    patch.object(d.repeat,"_load_matrices",return_value=(matrices,targets,identities)), \
                    patch("sklearn.ensemble.RandomForestClassifier",DummyForest), \
                    patch("joblib.dump",side_effect=lambda model,path:Path(path).write_bytes(b"dummy-model")):
                first=d.run_spec(spec)
                second=d.run_spec(spec)
            self.assertEqual(calls,[156,157,158])
            self.assertEqual(first["physical_new_fits"],3)
            self.assertEqual(first["reference_new_fits"],0)
            self.assertEqual(second["new_fits_this_invocation"],0)
            self.assertEqual(len(first["scores"]),3)

    def test_interrupted_fit_is_preserved_before_loading_any_matrix(self):
        with tempfile.TemporaryDirectory(prefix="discovery-repeat-stop-",dir=d.b.REPO/"temp_content") as temporary:
            spec,_,_,_=self.run_fixture(Path(temporary))
            job=d.fit_jobs(spec)[0]
            folder=d.repeat._fit_directory(spec,job)
            folder.mkdir(parents=True)
            (folder/"started.json").write_text("{}",encoding="utf-8")
            with patch.object(d,"verify_spec"),patch.object(d,"deadline"), \
                    patch.object(d.repeat,"_load_matrices",side_effect=AssertionError("Loaded matrix after interrupted fit")), \
                    self.assertRaises(ValueError):
                d.run_spec(spec)
            self.assertTrue((folder/"started.json").exists())


if __name__ == "__main__":
    unittest.main()

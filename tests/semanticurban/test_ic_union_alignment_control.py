"""Rich38 follow-up uses tiny cached fixtures and a spy forest only."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import ic_union_alignment_control as rich
from tests.semanticurban import test_ic_alignment_control as fixtures

FakeForest,save=fixtures.FakeForest,fixtures.save


class RichAlignmentTests(unittest.TestCase):
    def setUp(self):
        parent=fixtures.AlignmentControlTests(methodName="runTest");parent.setUp();self.addCleanup(parent.doCleanups)
        self.parent,self.folder=parent,parent.folder
        self.root_spec_path=self.folder/"root-alignment-spec.json";save(self.root_spec_path,parent.spec)
        parent.execute()
        save(Path(parent.spec["output_dir"])/"progress.json",dict(status="completed",returncode=0,guard=None))
        self.spec=self.build();FakeForest.calls=[]

    def build(self,name="rich-alignment"):
        return rich.build_spec(self.parent.union_path,self.root_spec_path,self.folder/name)

    def execute(self,spec=None):
        with self.parent.fixture.spies(),redirect_stdout(io.StringIO()):return rich.run_spec(spec or self.spec)

    def test_exact_rich37_and_identical_original_partition_permutation(self):
        matrices,targets,identity,permutations=rich._matrices(self.spec)
        uspec=rich.union.load(self.parent.union_path)
        actual,_,_=rich.union._matrices(uspec)
        original=rich.load(self.spec["root_control_batch"]["inputs"]["path"])
        self.assertEqual(permutations,original["permutations"])
        for role in("fit","score"):
            self.assertEqual(matrices[role].shape,(23,38))
            np.testing.assert_array_equal(matrices[role][:,:37],actual["manual_union"][role][:,:37])
            indices=np.random.Generator(np.random.PCG64(rich.core.PERMUTATION_SEEDS[role])).permutation(23)
            np.testing.assert_array_equal(matrices[role][:,37],actual["input_scalar"][role][indices,27])
            np.testing.assert_array_equal(np.sort(matrices[role][:,37]),np.sort(actual["manual_union"][role][:,37]))
            self.assertEqual(rich.b._raw(targets[role]),original["target_sha256"][role])
            self.assertFalse(matrices[role].flags.writeable)

    def test_four_seed_only_fits_and_four_saved_actual_union_comparisons(self):
        result=self.execute()
        self.assertEqual([(w,p["random_state"])for w,p in FakeForest.calls],[(38,s)for s in rich.core.SEEDS])
        source=rich.load(self.parent.fixture.profile_job)["learner_params"]
        for _,params in FakeForest.calls:
            self.assertEqual({k:v for k,v in params.items()if k!="random_state"},{k:v for k,v in source.items()if k!="random_state"})
        self.assertEqual(result["effective_mtry"],6)
        self.assertTrue(result["outcome_informed_followup"])
        self.assertEqual(result["new_fits_this_invocation"],4)
        for row in result["comparisons"]:self.assertEqual(row["aligned_minus_permuted"],row["actual_union"]-row["permuted_union"])
        self.assertEqual(result["permutations"],rich.load(self.spec["root_control_batch"]["inputs"]["path"])["permutations"])

    def test_permutation_receipt_model_and_rich_value_drift_fail_before_fit(self):
        receipt=Path(self.spec["root_control_batch"]["inputs"]["path"]);prior=receipt.read_bytes()
        changed=rich.load(receipt);changed["permutations"]["fit"]["seed"]=3;save(receipt,changed)
        with self.assertRaises(ValueError):self.execute()
        receipt.write_bytes(prior);self.assertEqual(FakeForest.calls,[])
        model=Path(self.spec["actual_union_records"][0]["model"]["path"]);prior=model.read_bytes();model.write_bytes(b"changed comparator")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        model.write_bytes(prior);self.assertEqual(FakeForest.calls,[])
        original=rich.union._matrices
        def drift(spec):
            values,target,identity=original(spec);matrix=values["manual_union"]["fit"].copy();matrix[0,30]+=1
            values["manual_union"]["fit"]=matrix;return values,target,identity
        with patch.object(rich.union,"_matrices",side_effect=drift),self.assertRaisesRegex(ValueError,"row identities"):
            self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_partial_refusal_completed_zero_fit_reuse_and_model_pins(self):
        first=rich.fit_jobs(self.spec)[0];folder=rich.core._folder(self.spec,first);folder.mkdir(parents=True)
        save(folder/"started.json",dict(preserved=True))
        with patch.object(rich,"_matrices",side_effect=AssertionError("No partial arrays")),self.assertRaisesRegex(ValueError,"Incomplete rich"):
            self.execute()
        self.assertEqual(FakeForest.calls,[])
        self.spec=self.build("other-rich");result=self.execute();FakeForest.calls=[]
        with patch.object(FakeForest,"fit",side_effect=AssertionError("No completed refit")):
            self.assertEqual(self.execute()["new_fits_this_invocation"],0)
            (Path(self.spec["output_dir"])/"summary.json").unlink();recovered=self.execute()
        self.assertEqual(recovered["physical_new_fits"],4)
        for key in("fit_seconds","model_artifact_seconds","scoring_seconds"):self.assertEqual(result["costs"][key],recovered["costs"][key])
        model=rich.core._folder(self.spec,rich.fit_jobs(self.spec)[0])/"model.joblib";model.write_bytes(b"changed control")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_completed_root_dependency_plan_only_and_honest_followup_scope(self):
        progress=Path(self.parent.spec["output_dir"])/"progress.json";prior=progress.read_bytes()
        save(progress,dict(status="running",returncode=None,guard=None))
        with self.assertRaisesRegex(ValueError,"root alignment must be complete"):self.build("premature")
        progress.write_bytes(prior)
        path=self.folder/"rich-spec.json";save(path,self.spec)
        with patch.object(rich,"_matrices",side_effect=AssertionError("No plan arrays")),self.parent.fixture.spies(),redirect_stdout(io.StringIO())as out:
            self.assertEqual(rich.main(["--spec",str(path)]),0)
        self.assertIn('"planned_new_fits": 4',out.getvalue())
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        self.assertEqual(FakeForest.calls,[])
        altered=deepcopy(self.spec);altered["outcome_informed_followup"]=False
        with self.assertRaisesRegex(ValueError,"contract changed"):rich.verify_spec(altered)


if __name__=="__main__":unittest.main()

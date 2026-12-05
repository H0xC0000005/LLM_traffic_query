"""Fixed joint-control contracts; synthetic matrices and dummy forest only."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.semanticurban import chromatic_joint_control as j


class JointControlTests(unittest.TestCase):
    def pair(self):
        rich=np.arange(4*37,dtype=np.float32).reshape(4,37)
        return np.column_stack((rich,np.array([[.1,.2]]*4,dtype=np.float32))),np.column_stack((rich,np.array([[.3,.4]]*4,dtype=np.float32)))

    def test_exact_context_prefix_and_focal_suffix_are_preserved(self):
        context,focal=self.pair();matrix=j.joint_from_controls(context,focal)
        self.assertEqual(matrix.shape,(4,41));self.assertEqual(matrix.dtype,np.float32)
        self.assertEqual(matrix[:,:39].tobytes(),context.tobytes())
        self.assertEqual(matrix[:,39:].tobytes(),focal[:,37:].tobytes())
        self.assertFalse(matrix.flags.writeable)

    def test_changed_rows_wrong_width_dtype_nan_or_signed_zero_are_rejected(self):
        context,focal=self.pair();bad=focal.copy();bad[2,4]+=1
        for value in (bad,focal[:3],focal[:,:38],focal.astype(np.float64)):
            with self.assertRaises(ValueError):j.joint_from_controls(context,value)
        bad=focal.copy();bad[0,38]=np.nan
        with self.assertRaises(ValueError):j.joint_from_controls(context,bad)
        context[0,0]=0.;focal[0,0]=-0.
        with self.assertRaises(ValueError):j.joint_from_controls(context,focal)

    def test_fixed_four_jobs_change_only_random_state(self):
        params=dict(n_estimators=32,n_jobs=1,max_features="sqrt",random_state=155,max_depth=None)
        spec=dict(joint_spec_id="fixed",representation_id="x"*64,source_protocol_id="source",learner_params=params)
        jobs=j.fit_jobs(spec)
        self.assertEqual([row["seed"] for row in jobs],[155,156,157,158])
        self.assertEqual(len({row["source"]["candidate_id"] for row in jobs}),1)
        for row in jobs:self.assertEqual(row["learner_params"],{**params,"random_state":row["seed"]})

    def test_all_reused_comparisons_remain_paired_without_selection(self):
        refs={name:[dict(seed=s,value=value) for s in j.SEEDS] for name,value in
              (("rich37",.2),("focal39",.22),("context39",.24),("full_o1_41",.25))}
        rows=j.comparisons(dict(references=refs),[dict(seed=s,value=.23) for s in j.SEEDS])
        self.assertEqual(len(rows),4)
        for row in rows:
            self.assertAlmostEqual(row["joint_minus_context"],-.01)
            self.assertAlmostEqual(row["joint_minus_focal"],.01)
            self.assertAlmostEqual(row["joint_minus_full"],-.02)

    def test_input_manifest_target_or_control_mismatch_blocks_before_fit(self):
        context,focal=self.pair();controls={"context_centers":dict(fit=context,score=context),"focal_chromaticity":dict(fit=focal,score=focal)}
        identities=dict(matrix_sha256=dict(old=dict(fit="a",score="a")),target_sha256=dict(fit="target",score="target"))
        spec=dict(control_spec=dict(path="spec",sha256="x"),control_input_manifest=dict(path="inputs",sha256="y"),representation_id="joint")
        parent=dict(control_spec_id="parent")
        for manifest in (dict(control_spec_id="parent",matrix_sha256=identities["matrix_sha256"],target_sha256={}),
                         dict(control_spec_id="parent",matrix_sha256={},target_sha256=identities["target_sha256"])):
            with patch.object(j.b,"checked",side_effect=lambda pin:pin["path"]), \
                 patch.object(j,"load",side_effect=lambda path:parent if path=="spec" else manifest), \
                 patch.object(j.control,"verify_spec",return_value=parent), \
                 patch.object(j.control,"_inputs",return_value=(controls,{},identities)),self.assertRaises(ValueError):j._inputs(spec)

    def fixture(self,output):
        references={arm:[dict(seed=s,value=value) for s in j.SEEDS] for arm,value in
                    (("rich37",.2),("focal39",.22),("context39",.24),("full_o1_41",.25))}
        spec=dict(joint_spec_id="fixture",representation_id="x"*64,source_protocol_id="protocol",output_dir=str(output),
                  learner_params=dict(n_estimators=32,n_jobs=1,max_features="sqrt",random_state=155),references=references)
        matrix={role:np.zeros((23,41),dtype=np.float32) for role in ("fit","score")}
        targets={role:np.arange(1,24,dtype=np.uint8) for role in ("fit","score")}
        identities=dict(matrix_sha256={spec["representation_id"]:{role:j.b._raw(x) for role,x in matrix.items()}},
                        target_sha256={role:j.b._raw(x) for role,x in targets.items()})
        return spec,matrix,targets,identities

    def test_interrupted_fit_preserves_artifacts_and_blocks_before_cache_read(self):
        with tempfile.TemporaryDirectory(prefix="joint-interrupted-",dir=j.b.REPO/"temp_content") as temporary:
            spec,_,_,_=self.fixture(Path(temporary));folder=j.repeat._fit_directory(spec,j.fit_jobs(spec)[0]);folder.mkdir(parents=True)
            (folder/"started.json").write_text("{}",encoding="utf-8")
            with patch.object(j,"verify_spec"),patch.object(j.fresh,"deadline"), \
                 patch.object(j,"_inputs",side_effect=AssertionError("Premature cache read")),self.assertRaisesRegex(ValueError,"Interrupted"):
                j.run_spec(spec)
            self.assertTrue((folder/"started.json").exists())

    def test_dummy_four_fits_and_replay_without_reference_refits(self):
        calls=[]
        class DummyForest:
            def __init__(self,**params):self.params=params
            def get_params(self,deep=False):return self.params
            def fit(self,x,y):calls.append(self.params["random_state"])
            def predict(self,x):return np.arange(1,24,dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="joint-dummy-",dir=j.b.REPO/"temp_content") as temporary:
            spec,matrix,targets,identities=self.fixture(Path(temporary))
            with patch.object(j,"verify_spec"),patch.object(j.fresh,"deadline"), \
                 patch.object(j.repeat,"COUNTS",dict(n_fit=23,n_dev=23)), \
                 patch.object(j,"_inputs",return_value=(matrix,targets,identities)), \
                 patch("sklearn.ensemble.RandomForestClassifier",DummyForest), \
                 patch("joblib.dump",side_effect=lambda model,path:Path(path).write_bytes(b"dummy-model")),redirect_stdout(io.StringIO()):
                first=j.run_spec(spec);second=j.run_spec(spec)
        self.assertEqual(calls,[155,156,157,158]);self.assertEqual(first["physical_new_fits"],4)
        self.assertEqual(first["reference_new_fits"],0);self.assertEqual(second["new_fits_this_invocation"],0)


if __name__=="__main__":unittest.main()

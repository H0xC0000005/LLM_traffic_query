"""Pointwise/context control checks; no real RF fit, API or production arrays."""
from pathlib import Path
from contextlib import redirect_stdout
import io
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.semanticurban import chromatic_context_control as c


class ChromaticControlTests(unittest.TestCase):
    def test_focal_ratios_gate_and_neutral_placeholder(self):
        rgb=np.array([[30,0,0],[0,30,0],[0,0,30],[10,10,10],[0,0,0],[29,0,0]],dtype=np.float32)
        got=c.focal_chromaticity(rgb)
        expected=np.array([[1,0],[0,1],[0,0],[1/3,1/3],[1/3,1/3],[1/3,1/3]],dtype=np.float32)
        self.assertTrue(np.array_equal(got,expected))
        self.assertEqual(got.dtype,np.float32)

    def test_malformed_or_nonrecorded_rgb_is_rejected(self):
        for value in (np.ones((3,2)),np.array([[np.nan,0,0]]),np.array([[256,0,0]]),np.array([[-1,0,0]])):
            with self.assertRaises(ValueError):c.focal_chromaticity(value)

    def test_context_controls_use_exact_cached_columns_and_preserve_all_parent_values(self):
        root=np.zeros((4,37),dtype=np.float32);root[:,:3]=[[30,0,0],[0,30,0],[0,0,0],[20,20,20]]
        full=np.column_stack((root,np.arange(16,dtype=np.float32).reshape(4,4)))
        got=c.matrices_from_cached(root,full)
        for matrix in got.values():
            self.assertEqual(matrix.shape,(4,39))
            self.assertTrue(np.array_equal(matrix[:,:37],root))
            self.assertFalse(matrix.flags.writeable)
        self.assertTrue(np.array_equal(got["context_centers"][:,37:],full[:,37:39]))
        self.assertTrue(np.array_equal(got["focal_chromaticity"][:,37:],c.focal_chromaticity(root[:,:3])))

    def test_wrong_parent_row_values_or_width_are_rejected(self):
        root=np.zeros((4,37),dtype=np.float32);full=np.zeros((4,41),dtype=np.float32)
        full[2,15]=1
        with self.assertRaises(ValueError):c.matrices_from_cached(root,full)
        with self.assertRaises(ValueError):c.matrices_from_cached(root,np.zeros((4,40),dtype=np.float32))

    def test_exact_o1_column_names_and_order_are_required(self):
        root=["parent_"+str(x) for x in range(26)]
        result=c.validate_schema(root,root+c.ALL_O1_COLUMNS)
        self.assertEqual(result["absolute_context_indices"],[37,38])
        with self.assertRaises(ValueError):c.validate_schema(root,root+list(reversed(c.ALL_O1_COLUMNS)))

    def test_eight_jobs_change_only_seed_with_equal_width_recipes(self):
        params=dict(n_estimators=32,n_jobs=1,max_features="sqrt",random_state=155)
        spec=dict(representation_ids=dict(context_centers="a"*64,focal_chromaticity="b"*64),
            control_spec_id="spec",source_protocol_id="protocol",learner_params=params)
        jobs=c.fit_jobs(spec)
        self.assertEqual(len(jobs),8)
        self.assertEqual({job["arm"] for job in jobs},{"context_centers","focal_chromaticity"})
        for job in jobs:
            expected={**params,"random_state":job["seed"]}
            self.assertEqual(job["learner_params"],expected)
            self.assertIn(job["seed"],(155,156,157,158))

    def test_comparisons_retain_both_controls_and_reused_four_seed_references(self):
        ref=lambda value:dict(primary=dict(seed=155,value=value),rows=[dict(seed=s,value=value) for s in (156,157,158)])
        spec=dict(references=dict(rich37=ref(.2),full_o1_41=ref(.25)))
        results=[dict(arm=arm,seed=s,value=value) for arm,value in (("context_centers",.24),("focal_chromaticity",.22)) for s in c.SEEDS]
        rows=c.comparisons(spec,results)
        self.assertEqual(len(rows),4)
        for row in rows:
            self.assertAlmostEqual(row["context_minus_focal"],.02)
            self.assertAlmostEqual(row["full_minus_context"],.01)

    def test_interrupted_control_fit_blocks_before_loading_any_cache(self):
        spec=dict(representation_ids=dict(context_centers="a"*64,focal_chromaticity="b"*64),
            control_spec_id="spec",source_protocol_id="protocol",learner_params=dict(random_state=155))
        with tempfile.TemporaryDirectory(prefix="chromatic-stop-",dir=c.b.REPO/"temp_content") as temporary:
            spec["output_dir"]=temporary
            first=c.fit_jobs(spec)[0]
            folder=c.repeat._fit_directory(spec,first);folder.mkdir(parents=True)
            (folder/"started.json").write_text("{}",encoding="utf-8")
            with patch.object(c,"verify_spec"),patch.object(c.fresh,"deadline"), \
                    patch.object(c,"_inputs",side_effect=AssertionError("Read cache after interrupted fit")),self.assertRaises(ValueError):
                c.run_spec(spec)
            self.assertTrue((folder/"started.json").exists())

    def test_dummy_run_saves_eight_controls_reuses_references_and_resumes_without_refits(self):
        calls=[]
        class DummyForest:
            def __init__(self,**params):self.params=params
            def get_params(self,deep=False):return self.params
            def fit(self,x,y):calls.append(self.params["random_state"])
            def predict(self,x):return np.arange(1,24,dtype=np.uint8)
        reference=lambda value:dict(primary=dict(seed=155,value=value),rows=[dict(seed=s,value=value) for s in (156,157,158)])
        spec=dict(representation_ids=dict(context_centers="a"*64,focal_chromaticity="b"*64),control_spec_id="fixture",
            source_protocol_id="fixture",learner_params=dict(n_estimators=32,n_jobs=1,random_state=155,max_features="sqrt"),
            references=dict(rich37=reference(.2),full_o1_41=reference(.25)))
        matrices={arm:{role:np.zeros((23,39),dtype=np.float32) for role in ("fit","score")} for arm in spec["representation_ids"]}
        targets={role:np.arange(1,24,dtype=np.uint8) for role in ("fit","score")}
        identities=dict(matrix_sha256={cid:{role:c.b._raw(value) for role,value in matrices[arm].items()}
            for arm,cid in spec["representation_ids"].items()},target_sha256={role:c.b._raw(value) for role,value in targets.items()})
        with tempfile.TemporaryDirectory(prefix="chromatic-dummy-",dir=c.b.REPO/"temp_content") as temporary:
            spec["output_dir"]=temporary
            with patch.object(c,"verify_spec"),patch.object(c.fresh,"deadline"), \
                    patch.object(c.repeat,"COUNTS",dict(n_fit=23,n_dev=23)), \
                    patch.object(c,"_inputs",return_value=(matrices,targets,identities)), \
                    patch("sklearn.ensemble.RandomForestClassifier",DummyForest), \
                    patch("joblib.dump",side_effect=lambda model,path:Path(path).write_bytes(b"dummy-model")),redirect_stdout(io.StringIO()):
                first=c.run_spec(spec)
                second=c.run_spec(spec)
        self.assertEqual(calls,[155,156,157,158,155,156,157,158])
        self.assertEqual(first["physical_new_fits"],8)
        self.assertEqual(first["reference_new_fits"],0)
        self.assertEqual(second["new_fits_this_invocation"],0)
        self.assertEqual(len(first["comparisons"]),4)


if __name__ == "__main__":
    unittest.main()

"""Synthetic cached matrices and spy learners; no production arrays or fits."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import ic_alignment_control as control
from tests.semanticurban import test_union_complementarity as fixtures

FakeForest, save = fixtures.FakeForest, fixtures.save


class AlignmentControlTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.CachedUnionTests(methodName="runTest")
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        self.fixture, self.folder = fixture, fixture.folder
        for name, value in (("ROOT_ID", "a"*64), ("IC_ID", "d"*64)):
            changed = patch.object(control, name, value); changed.start(); self.addCleanup(changed.stop)
        self.union_path = self.folder / "union-spec.json"; save(self.union_path, fixture.spec)
        with fixture.spies(), redirect_stdout(io.StringIO()): control.union.run_spec(fixture.spec)
        save(Path(fixture.spec["output_dir"])/"progress.json", dict(status="completed", returncode=0, guard=None))
        self.spec = self.build()
        FakeForest.calls = []

    def build(self, name="alignment"):
        return control.build_spec(self.fixture.root_job, self.fixture.ic_job, self.union_path, self.folder/name)

    def execute(self, spec=None):
        with self.fixture.spies(), redirect_stdout(io.StringIO()): return control.run_spec(spec or self.spec)

    def test_partition_only_fixed_permutation_preserves_multiset_sentinels_and_root(self):
        root = {role: np.arange(23*27, dtype=np.float32).reshape(23,27) for role in ("fit", "score")}
        scalar = np.array([-1,-1,-1,0,0,*range(1,19)], dtype=np.float32)
        actual = {role: np.column_stack((values, scalar)) for role, values in root.items()}
        before = {role: value.tobytes() for role,value in actual.items()}
        changed, meta = control.permute_scalar(root, actual)
        again, repeated = control.permute_scalar(root, actual)
        self.assertEqual(meta,repeated)
        for role,seed in control.PERMUTATION_SEEDS.items():
            indices = np.random.Generator(np.random.PCG64(seed)).permutation(23)
            np.testing.assert_array_equal(changed[role][:,27],scalar[indices])
            np.testing.assert_array_equal(changed[role][:,:27],root[role])
            np.testing.assert_array_equal(np.sort(changed[role][:,27]),np.sort(scalar))
            self.assertEqual(actual[role].tobytes(),before[role])
            self.assertEqual(changed[role].tobytes(),again[role].tobytes())
            self.assertFalse(changed[role].flags.writeable)
            self.assertEqual(meta[role]["original_scalar_summary"],meta[role]["permuted_scalar_summary"])
            self.assertEqual(meta[role]["original_scalar_summary"]["n_finite"],23)
            self.assertEqual(meta[role]["original_scalar_summary"]["sentinel_count"],3)
            self.assertEqual(meta[role]["changed_scalar_rows"],int((scalar[indices]!=scalar).sum()))
            self.assertEqual(meta[role]["max_absolute_scalar_change"],float(np.abs(scalar[indices]-scalar).max()))
        self.assertNotEqual(meta["fit"]["permutation_sha256"],meta["score"]["permutation_sha256"])
        # A bijection need not change repeated scalar values; do not reroll it.
        for values in actual.values(): values[:,27]=-1
        _,constant=control.permute_scalar(root,actual)
        for role in constant:
            self.assertEqual(constant[role]["changed_scalar_fraction"],0)
            self.assertEqual(constant[role]["max_absolute_scalar_change"],0)
            self.assertEqual(constant[role]["permutation_sha256"],meta[role]["permutation_sha256"])

    def test_exact_four_seed_only_fits_reuse_actual_comparators_and_preserve_sources(self):
        originals={path:path.read_bytes() for path in (self.fixture.root_job,self.fixture.ic_job,self.union_path)}
        matrices,targets,identities,permutations=control._matrices(self.spec)
        self.assertTrue(all(not x.flags.writeable for x in targets.values()))
        self.assertEqual(matrices["fit"].shape,(23,28))
        result=self.execute()
        self.assertEqual(result["new_fits_this_invocation"],4)
        self.assertEqual([(width,params["random_state"]) for width,params in FakeForest.calls],[(28,seed)for seed in control.SEEDS])
        source=control.load(self.fixture.ic_job)["learner_params"]
        for _,params in FakeForest.calls:
            self.assertEqual({k:v for k,v in params.items()if k!="random_state"},{k:v for k,v in source.items()if k!="random_state"})
        self.assertEqual(result["permutations"],permutations)
        for row in result["comparisons"]:
            self.assertEqual(row["actual_minus_permuted"],row["actual_ic"]-row["permuted_ic"])
        for job in control.fit_jobs(self.spec):
            saved=control.load(control._folder(self.spec,job)/"result.json")
            self.assertEqual(saved["target_sha256"],identities["target_sha256"])
            self.assertEqual(saved["matrix_sha256"],identities["matrix_sha256"][self.spec["representation_id"]])
        self.assertTrue(all(path.read_bytes()==value for path,value in originals.items()))

    def test_missing_union_comparator_model_or_shared_value_drift_fails_before_fit(self):
        progress=Path(self.fixture.spec["output_dir"])/"progress.json"
        prior=progress.read_bytes();save(progress,dict(status="running",returncode=None,guard=None))
        with self.assertRaisesRegex(ValueError,"complete"):self.build("incomplete")
        progress.write_bytes(prior)
        first=self.spec["union_batch"]["actual_repeats"][0]
        model=Path(first["model"]["path"]);prior=model.read_bytes();model.write_bytes(b"tampered comparator")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        self.assertEqual(FakeForest.calls,[]);model.write_bytes(prior)
        original=control.repeat._load_matrices
        def drift(spec):
            matrices,target,identity=original(spec)
            values=matrices["d"*64]["fit"].copy();values[0,12]+=1
            matrices["d"*64]["fit"]=values
            return matrices,target,identity
        with patch.object(control.repeat,"_load_matrices",side_effect=drift),self.assertRaisesRegex(ValueError,"Shared27"):
            self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_partial_fail_closed_completed_reuse_model_pin_and_recovered_costs(self):
        first=control.fit_jobs(self.spec)[0];folder=control._folder(self.spec,first);folder.mkdir(parents=True)
        save(folder/"started.json",dict(preserved=True))
        with patch.object(control,"_matrices",side_effect=AssertionError("No arrays after partial")),self.assertRaisesRegex(ValueError,"Incomplete alignment"):
            self.execute()
        self.assertEqual(FakeForest.calls,[])
        self.spec=self.build("other");result=self.execute();costs=result["costs"]
        FakeForest.calls=[]
        with patch.object(FakeForest,"fit",side_effect=AssertionError("No completed refit")):
            self.assertEqual(self.execute()["new_fits_this_invocation"],0)
            (Path(self.spec["output_dir"])/"summary.json").unlink()
            recovered=self.execute()
        self.assertEqual(recovered["physical_new_fits"],4)
        self.assertEqual(recovered["new_fits_this_invocation"],0)
        for key in ("fit_seconds","model_artifact_seconds","scoring_seconds"):self.assertEqual(recovered["costs"][key],costs[key])
        model=control._folder(self.spec,control.fit_jobs(self.spec)[0])/"model.joblib";model.write_bytes(b"changed own model")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_plan_never_loads_arrays_and_jobs_do_not_depend_on_comparator_sign(self):
        path=self.folder/"alignment-spec.json";save(path,self.spec)
        with patch.object(control,"_matrices",side_effect=AssertionError("No plan arrays")),self.fixture.spies(),redirect_stdout(io.StringIO())as output:
            self.assertEqual(control.main(["--spec",str(path)]),0)
        self.assertIn('"planned_new_fits": 4',output.getvalue())
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        self.assertEqual(FakeForest.calls,[])
        # Valid hypothetical zero-valued comparators cannot prune any fit.
        original=control._comparators
        def low_values(*args):return[{**row,"value":0.0}for row in original(*args)]
        with patch.object(control,"_comparators",side_effect=low_values):result=self.execute()
        self.assertEqual(len(FakeForest.calls),4)
        self.assertTrue(all(row["actual_ic"]==0 for row in result["comparisons"]))
        altered=deepcopy(self.spec);altered["permutation_policy"]["seeds"]["fit"]=7
        with self.assertRaisesRegex(ValueError,"identity"):control.verify_spec(altered)


if __name__=="__main__":unittest.main()

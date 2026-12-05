"""Cache/provenance and fit-boundary fixtures; no real RF fit or extraction."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban import repeat_semantic_seeds as r


class FakeForest:
    calls=[]

    def __init__(self,**params):self.params=params
    def get_params(self,deep=False):return self.params
    def fit(self,matrix,y):
        if matrix.flags.writeable or y.flags.writeable:raise AssertionError("Frozen training arrays must stay immutable")
        if not np.array_equal(matrix[:,11].astype(np.uint8),y):raise AssertionError("Fit query/target alignment")
        self.width=matrix.shape[1]
        self.calls.append((self.width,dict(self.params)))
        return self
    def predict(self,matrix):
        if matrix.flags.writeable:raise AssertionError("Frozen score cache mutated")
        y=matrix[:,11].astype(np.uint8)
        if self.width==27:y[0]=2
        return y


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data),encoding="utf-8")


class CachedSeedRepeatTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="seedqa-",dir=b.REPO/"temp_content")
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.patch_counts=patch.object(r,"COUNTS",{"n_fit":23,"n_dev":23});self.patch_counts.start();self.addCleanup(self.patch_counts.stop)
        FakeForest.calls=[]
        self.rootid,self.childid="a"*64,"b"*64
        root_source=self.folder/"root.py";root_source.write_text("raise AssertionError('No extractor imports')\n")
        child_source=self.folder/"child.py";child_source.write_text("raise AssertionError('No child extractor imports')\n")
        sample=self.folder/"sample.json";manifest={"fit":[],"score":[]};records=[]
        for role in ("fit","score"):
            ids=np.arange(23,dtype="<i8");y=np.arange(1,24,dtype=np.uint8)
            labels=self.folder/(role+"-labels.npy");np.save(labels,y)
            manifest[role].append(dict(scene_id=role,point_indices=ids.tolist()))
            matrix=np.zeros((23,11),dtype=np.float32)
            meta=dict(scene=role,block="specialist",columns=list(r.BASE_COLUMNS),implementation="fixture",
                sample_manifest_sha256="fixture",observation_arrays={},row_ids_sha256=b._raw(ids))
            text=b.canonical(meta);cache=self.folder/(role+"-base.npz")
            np.savez(cache,metadata=text,matrix=matrix,point_indices=ids,matrix_sha256=b._raw(matrix))
            base=dict(path=str(cache),file_sha256=b.file_hash(cache),metadata_sha256=b.sha256(text.encode()).hexdigest(),
                block="specialist",columns=list(r.BASE_COLUMNS),implementation="fixture",sample_manifest_sha256="fixture",
                full_width=11,matrix_sha256=b._raw(matrix))
            records.append(dict(scene_id=role,role=role,role_index=0,query_count=23,context_points=23,
                query_ids_sha256=b._raw(ids),observations={},label_file=str(labels),label_file_sha256=b.file_hash(labels),
                selected_labels_sha256=b._raw(y),reference_caches={"specialist":base}))
        save(sample,manifest)
        reference=self.folder/"reference.json"
        root_names=["g"+str(i) for i in range(16)]
        save(reference,dict(dataset_root=str(self.folder),reference_results=str(self.folder),records=records,
            pinned_files=dict(manifest=b.pin(sample),generated_source=b.pin(root_source)),generated_columns=root_names))
        versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__)
        params=RandomForestClassifier(n_estimators=32,random_state=155,n_jobs=1,max_features="sqrt").get_params(deep=False)
        self.paths=[]
        for identity,width,source in [(self.rootid,16,root_source),(self.childid,17,child_source)]:
            names=["g"+str(i) for i in range(width)]
            mapping=self.folder/(identity[0]+"-mapping.json")
            save(mapping,[dict(feature_names=names,feature_indices=dict(start=0,end=width))])
            output=self.folder/"primary/eval"/identity[:16]/"result"
            job=dict(schema=b.SCHEMA,candidate_id=identity,extractor=b.pin(source),mapping=b.pin(mapping),dependencies=[],
                reference_plan=b.pin(reference),reference_plan_id="reference",interpreter=b.pin(sys.executable),adapter=b.pin(b.__file__),
                versions=versions,runtime_sources=[],learner_params=params,n_fit=23,n_dev=23,split="official-development",
                arm="base_plus_generated",query_chunk=4096,output_dir=str(output),dataset_root=str(self.folder),reference_results=str(self.folder),
                parent_job=None,parent_feature_manifest=None)
            keys=("reference_plan","reference_plan_id","versions","learner_params","n_fit","n_dev","split","arm","query_chunk")
            job["protocol_id"]=b.digest({key:job[key] for key in keys});job["evaluation_id"]=b.digest(job)
            path=output.parent.with_suffix(".job.json");save(path,job);self.paths.append(path)
            frozen=dict(schema="semanticurban.feature-manifest.v1",candidate_id=identity,evaluation_id=job["evaluation_id"],columns=names,scenes={})
            for record in records:
                ids=np.arange(23,dtype="<i8");values=np.ones((23,width),dtype=np.float32);values[:,0]=np.arange(1,24)
                cache=output/(record["scene_id"]+".npz");cache.parent.mkdir(parents=True,exist_ok=True)
                np.savez(cache,metadata=b.canonical(b._feature_meta(job,record,names)),query_indices=ids,matrix=values,matrix_sha256=b._raw(values))
                frozen["scenes"][record["scene_id"]]={**b.pin(cache),"matrix_sha256":b._raw(values)}
            save(output/"feature_manifest.json",frozen)
            model=output/"learner.joblib";model.write_bytes(b"Pinned original model; never deserialize")
            evidence={**{key:job[key] for key in ["candidate_id","evaluation_id","protocol_id","split","arm","n_fit","n_dev"]},
                "metric_name":"pooled_miou","direction":"maximize","metric_scope":b.METRIC_SCOPE,"units":"fraction","value_bounds":[0,1],
                "status":"complete","value":1.,"costs":{"physical_new_learner_fits":1}}
            save(output/"learner_result.json",dict(job_id=job["evaluation_id"],evidence=evidence,
                confusion_matrix=np.eye(23,dtype=int).tolist(),model_artifact=b.pin(model)))
            save(output.parent/"progress.json",dict(status="completed",returncode=0,guard=None))
        self.spec=r.build_spec(self.paths,self.folder/"repeats")

    def execute(self,spec=None):
        with ExitStack() as stack,redirect_stdout(io.StringIO()):
            for name in ("run_job","_load_extractor","_scene_values","_parent_features","_root_identity"):
                stack.enter_context(patch.object(b,name,side_effect=AssertionError("No preparation/extraction: "+name)))
            stack.enter_context(patch("sklearn.ensemble.RandomForestClassifier",FakeForest))
            return r.run_spec(spec or self.spec)

    def test_plan_dedup_only_seed_changes_and_fresh_root_fit_for_each_seed(self):
        spec=r.build_spec([*self.paths,self.paths[0]],self.folder/"repeats")
        self.assertEqual(spec,self.spec)
        before={path:path.read_bytes() for path in self.paths}
        plan=r.describe(spec)
        self.assertEqual((plan["planned_new_fits"],plan["root_fresh_fits"]),(6,3))
        original=r.load(self.paths[0])["learner_params"]
        for job in r.repeat_jobs(spec):
            self.assertEqual({key:value for key,value in job["learner_params"].items() if key!="random_state"},
                             {key:value for key,value in original.items() if key!="random_state"})
        summary=self.execute(spec)
        self.assertEqual(summary["new_fits_this_invocation"],6)
        self.assertEqual(len(FakeForest.calls),6)
        self.assertTrue((Path(spec["output_dir"])/"input_manifest.json").is_file())
        self.assertEqual([p["random_state"] for width,p in FakeForest.calls if width==27],[156,157,158])
        self.assertTrue(all(pair["gain"]>0 for pair in summary["paired_vs_same_seed_root"][0]["paired_gains"]))
        self.assertTrue(all(path.read_bytes()==value for path,value in before.items()))
        with patch.object(FakeForest,"fit",side_effect=AssertionError("No completed refit")):
            cached=self.execute()
        self.assertEqual(cached["new_fits_this_invocation"],0)
        (Path(spec["output_dir"])/"summary.json").unlink()
        with patch.object(FakeForest,"fit",side_effect=AssertionError("No summary-recovery refit")):
            recovered=self.execute()
        self.assertEqual(recovered["physical_new_fits"],6)
        self.assertEqual(recovered["new_fits_in_recording_invocation"],0)
        self.assertEqual(recovered["costs"]["completed_fit_seconds"],summary["costs"]["completed_fit_seconds"])
        self.assertIn("not multi-invocation batch wall time",recovered["timing_scope"])

    def test_source_partial_and_repeat_partial_fail_before_any_fit(self):
        job=r.load(self.paths[0]);progress=Path(job["output_dir"]).parent/"progress.json"
        save(progress,dict(status="running",returncode=None,guard=None))
        with self.assertRaisesRegex(ValueError,"incomplete"):r.build_spec(self.paths,self.folder/"other")
        save(progress,dict(status="completed",returncode=0,guard=None))
        self.spec=r.build_spec(self.paths,self.folder/"repeats")
        folder=r._fit_directory(self.spec,r.repeat_jobs(self.spec)[0]);folder.mkdir(parents=True)
        save(folder/"started.json",{"attempt":"preserved"})
        with self.assertRaisesRegex(RuntimeError,"Incomplete repeat preserved"):self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_completed_input_hashes_and_source_identity_cannot_drift(self):
        self.execute();FakeForest.calls=[]
        first=r.repeat_jobs(self.spec)[0];path=r._fit_directory(self.spec,first)/"result.json"
        original=r.load(path)
        changed=deepcopy(original);changed["source_evaluation_id"]="wrong-source";save(path,changed)
        with self.assertRaisesRegex(ValueError,"repeat identity"):self.execute()
        changed=deepcopy(original);changed["matrix_sha256"]["fit"]="wrong-matrix";save(path,changed)
        with self.assertRaisesRegex(ValueError,"input hashes"):self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_pinned_cache_payload_and_reordered_rows_fail_before_fit(self):
        job=r.load(self.paths[1]);manifest_path=Path(job["output_dir"])/"feature_manifest.json"
        manifest=r.load(manifest_path);item=manifest["scenes"]["fit"];path=Path(item["path"])
        with np.load(path,allow_pickle=False) as archive:arrays={key:archive[key].copy() for key in archive.files}
        arrays["query_indices"]=arrays["query_indices"][::-1];np.savez(path,**arrays)
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        self.assertEqual(FakeForest.calls,[])
        manifest["scenes"]["fit"].update(b.pin(path));save(manifest_path,manifest)
        spec=r.build_spec(self.paths,self.folder/"repeats")
        with self.assertRaisesRegex(ValueError,"identity/alignment/payload"):self.execute(spec)
        self.assertEqual(FakeForest.calls,[])

    def test_fixed_seed_contract_cohort_and_model_pin_fail_closed(self):
        bad=deepcopy(self.spec);bad["seeds"]=[155,156,157];bad["repeat_spec_id"]=b.digest({k:v for k,v in bad.items() if k!="repeat_spec_id"})
        with self.assertRaisesRegex(ValueError,"contract changed"):self.execute(bad)
        with patch.object(r,"COUNTS",{"n_fit":420000,"n_dev":247827}):
            with self.assertRaisesRegex(ValueError,"released counts"):r.build_spec(self.paths,self.folder/"other")
        self.execute();FakeForest.calls=[]
        first=r.repeat_jobs(self.spec)[0];model=r._fit_directory(self.spec,first)/"model.joblib";model.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):self.execute()
        self.assertEqual(FakeForest.calls,[])

    def test_cli_default_plans_without_loading_caches_or_fitting(self):
        spec_path=self.folder/"spec.json";save(spec_path,self.spec)
        with patch.object(r,"_load_matrices",side_effect=AssertionError("No cache load")),redirect_stdout(io.StringIO()) as out:
            self.assertEqual(r.main(["--spec",str(spec_path)]),0)
        self.assertEqual(json.loads(out.getvalue())["status"],"plan")
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        self.assertEqual(FakeForest.calls,[])


if __name__=="__main__":unittest.main()

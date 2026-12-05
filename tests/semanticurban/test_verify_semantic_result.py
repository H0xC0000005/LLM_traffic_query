"""Saved-only parity fixtures: no RF fit or feature extraction, including setup."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
import sys

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban import verify_semantic_result as verify


class SavedForestFixture:
    """A prediction-only test artifact; no fitting is needed to construct it."""
    def __init__(self, params):
        self.params=params
        self.estimators_=[None]*32
        self.n_features_in_=12
        self.classes_=np.arange(1,24,dtype=np.uint8)

    def get_params(self,deep=False):return self.params

    def predict(self,values):
        if values.shape[1]!=12 or values.dtype!=np.float32:raise AssertionError("saved matrix schema")
        return values[:,-1].astype(np.uint8)

    def fit(self,*args,**kwargs):raise AssertionError("No verification fit")


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data),encoding="utf-8")


class SavedPredictionVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="uv-")
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.out=self.folder/"result"
        self.out.mkdir()
        source=self.folder/"feature.py"
        source.write_text("raise AssertionError('Never import or extract this source')\n",encoding="utf-8")
        mapping=self.folder/"mapping.json"
        save(mapping,[dict(feature_names=["fixture"],feature_indices=dict(start=0,end=1))])
        sample=self.folder/"sample.json"
        manifest={"score":[]}
        records=[]
        ref_rows=[]
        self.confusion=np.zeros((23,23),dtype=np.int64)
        root_total=np.zeros((23,23),dtype=np.int64)
        for index in range(2):
            scene="private-scene-"+str(index)
            ids=np.arange(23,dtype="<i8")
            y=np.arange(1,24,dtype=np.uint8)
            label=self.folder/(scene+"-segment.npy");np.save(label,y)
            manifest["score"].append(dict(scene_id=scene,point_indices=ids.tolist()))
            # Both scenes have all classes. The candidate corrects two of the
            # reference's three errors, without fitting any fixture model.
            pred=y.copy();pred[0]=2
            old=y.copy();old[:3]=[2,3,4]
            newcm=np.bincount((y.astype(int)-1)*23+pred.astype(int)-1,minlength=529).reshape(23,23)
            oldcm=np.bincount((y.astype(int)-1)*23+old.astype(int)-1,minlength=529).reshape(23,23)
            self.confusion+=newcm;root_total+=oldcm
            ref_rows.append(dict(scene_id=scene,score_points=23,arms={"base_plus_generated":{"confusion_matrix":oldcm.tolist()}}))
            path=self.folder/(scene+"-base.npz")
            values=np.zeros((23,11),dtype=np.float32)
            meta=dict(scene=scene,block="specialist",columns=list(verify.BASE_COLUMNS),implementation="fixture",
                      sample_manifest_sha256="sample",observation_arrays={},row_ids_sha256=bridge._raw(ids))
            text=bridge.canonical(meta)
            np.savez(path,metadata=text,matrix=values,point_indices=ids,matrix_sha256=bridge._raw(values))
            info=dict(path=str(path),file_sha256=bridge.file_hash(path),metadata_sha256=bridge.sha256(text.encode()).hexdigest(),
                block="specialist",columns=list(verify.BASE_COLUMNS),implementation="fixture",sample_manifest_sha256="sample",
                full_width=11,matrix_sha256=bridge._raw(values))
            records.append(dict(scene_id=scene,role="score",role_index=index,query_count=23,context_points=23,
                query_ids_sha256=bridge._raw(ids),observations={},label_file=str(label),label_file_sha256=bridge.file_hash(label),
                selected_labels_sha256=bridge._raw(y),reference_caches={"specialist":info}))
        save(sample,manifest)
        validation=self.folder/"validation.json"
        save(validation,dict(sample_manifest_sha256=bridge.file_hash(sample),score_class_ids=list(range(1,24)),
             fit_points=23,score_points=46,feature_columns={"base":list(verify.BASE_COLUMNS)},by_scene=ref_rows,
             pooled={"base_plus_generated":{"confusion_matrix":root_total.tolist()}}))
        reference=self.folder/"reference.json"
        save(reference,dict(dataset_root=str(self.folder),reference_results=str(self.folder),
            pinned_files={"manifest":bridge.pin(sample),"validation":bridge.pin(validation)},records=records))
        versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__)
        params=RandomForestClassifier(n_estimators=32,random_state=155,n_jobs=1,max_features="sqrt").get_params(deep=False)
        pin=bridge.pin(source)
        self.job=dict(schema=bridge.SCHEMA,candidate_id="candidate",extractor=pin,mapping=bridge.pin(mapping),dependencies=[],
            reference_plan=bridge.pin(reference),interpreter=bridge.pin(sys.executable),adapter=bridge.pin(bridge.__file__),
            runtime_sources=[],parent_job=None,parent_feature_manifest=None,versions=versions,learner_params=params,
            output_dir=str(self.out),dataset_root=str(self.folder),reference_results=str(self.folder),
            protocol_id="fixed",split="official-development",arm="base_plus_generated",n_fit=23,n_dev=46)
        self.job["evaluation_id"]=bridge.digest(self.job)
        self.job_path=self.folder/"job.json";save(self.job_path,self.job)
        frozen=dict(schema="semanticurban.feature-manifest.v1",candidate_id="candidate",evaluation_id=self.job["evaluation_id"],
                    columns=["fixture"],scenes={})
        for record in records:
            values=np.arange(1,24,dtype=np.float32)[:,None];values[0]=2
            ids=np.arange(23,dtype="<i8")
            path=self.out/(record["scene_id"]+".npz")
            np.savez(path,metadata=bridge.canonical(bridge._feature_meta(self.job,record,["fixture"])),query_indices=ids,
                     matrix=values,matrix_sha256=bridge._raw(values))
            frozen["scenes"][record["scene_id"]]={**bridge.pin(path),"matrix_sha256":bridge._raw(values)}
        save(self.out/"feature_manifest.json",frozen)
        joblib.dump(SavedForestFixture(params),self.out/"learner.joblib")
        evidence={**{key:self.job[key] for key in ("candidate_id","evaluation_id","protocol_id","split","arm","n_fit","n_dev")},
            "metric_name":"pooled_miou","direction":"maximize","metric_scope":bridge.METRIC_SCOPE,"units":"fraction",
            "value_bounds":[0,1],"status":"complete","value":bridge.pooled_miou(self.confusion),"costs":{"physical_new_learner_fits":1}}
        save(self.out/"learner_result.json",dict(job_id=self.job["evaluation_id"],evidence=evidence,confusion_matrix=self.confusion.tolist(),
             model_artifact=bridge.pin(self.out/"learner.joblib")))

    def verify(self,target="verify"):
        with ExitStack() as stack:
            for name in ("run_job","_scene_values","_parent_features","_load_extractor"):
                stack.enter_context(patch.object(bridge,name,side_effect=AssertionError("No fit/extraction path: "+name)))
            stack.enter_context(patch("sklearn.ensemble.RandomForestClassifier",SavedForestFixture))
            return verify.verify_saved_result(self.job_path,self.folder/target)

    def test_saved_prediction_parity_scene_class_comparison_and_no_extraction(self):
        report=self.verify()
        self.assertTrue(report["pooled_confusion_exact"])
        self.assertTrue(report["pooled_value_exact"])
        self.assertEqual(report["work"],dict(new_fits=0,feature_extractions=0,api_requests=0,new_queries=0,prediction_calls=2))
        self.assertEqual(report["query_count"],46)
        self.assertGreater(report["gain"],0)
        self.assertEqual(report["scene_gain_counts"],dict(higher=2,tied=0,lower=0))
        private=verify.load(self.folder/"verify/private_comparison.json")
        self.assertEqual(len(private["by_scene"]),2)
        self.assertEqual(len(private["per_class"]),23)
        self.assertNotIn("private-scene",json.dumps(report))
        self.assertNotIn("private-scene",(self.folder/"verify/verification.md").read_text())
        self.assertNotIn("predictions",json.dumps(private))
        with self.assertRaisesRegex(ValueError,"already exists"):self.verify()

    def test_prediction_mismatch_is_rejected_before_publication(self):
        result=verify.load(self.out/"learner_result.json")
        result["confusion_matrix"]=np.eye(23,dtype=int).__mul__(2).tolist()
        result["evidence"]["value"]=1.0
        save(self.out/"learner_result.json",result)
        with self.assertRaisesRegex(ValueError,"prediction confusion parity"):
            self.verify()
        self.assertFalse((self.folder/"verify").exists())

    def test_cache_row_order_model_and_target_pins_rejected(self):
        frozen=verify.load(self.out/"feature_manifest.json")
        item=next(iter(frozen["scenes"].values()))
        path=Path(item["path"])
        with np.load(path,allow_pickle=False) as archive:
            arrays={key:archive[key].copy() for key in archive.files}
        arrays["query_indices"]=arrays["query_indices"][::-1]
        np.savez(path,**arrays)
        frozen["scenes"]["private-scene-0"].update(bridge.pin(path))
        save(self.out/"feature_manifest.json",frozen)
        with self.assertRaisesRegex(ValueError,"identity/alignment/payload"):
            self.verify()
        (self.out/"learner.joblib").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):
            self.verify()

    def test_archived_root_scene_support_and_global_confusion_must_match(self):
        with patch.object(bridge,"_reference_cache",side_effect=AssertionError("must stop before prediction")):
            reference=bridge._reference(self.job)
            path=Path(reference["pinned_files"]["validation"]["path"])
            old=verify.load(path)
            old["by_scene"][0]["score_points"]=22
            # Trusted file pins reject this even before its inconsistent count.
            save(path,old)
            with self.assertRaisesRegex(ValueError,"Pinned file changed"):
                self.verify()

    def test_cli_defaults_to_plan_without_model_or_array_access(self):
        with patch.object(verify,"verify_saved_result",side_effect=AssertionError("no verification")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(verify.main(["--job",str(self.job_path),"--output-dir",str(self.folder/"unused")]),0)
        self.assertEqual(json.loads(out.getvalue())["status"],"plan")
        self.assertFalse((self.folder/"unused").exists())


if __name__=="__main__":unittest.main()

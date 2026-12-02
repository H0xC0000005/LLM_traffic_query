"""Meaningful offline qualification of the additive LLM-FE task interface."""
from __future__ import annotations

import json
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.semanticurban.data import Scene
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.llmfe_adapter import execute_worker, prepare_data, selected_plan
from experiments.semanticurban.llmfe_run import run_search, sample_body
from experiments.semanticurban.llmfe_worker import candidate_additions, qualify_application
from experiments.semanticurban.generated import load_generated


def synthetic_dataset(root):
    npy = root / "npy_05"
    npy.mkdir()
    (root/"Univ_train.txt").write_text("fit_a\nfit_b\n")
    (root/"Univ_val.txt").write_text("val_a\n")
    (root/"Univ_test.txt").write_text("test_never_opened\n")
    rng = np.random.default_rng(155)
    records = []
    for index, name in enumerate(["fit_a", "fit_b", "val_a"]):
        xyz = rng.normal(size=(96+index*8, 3)).astype(np.float32)
        xyz[:, 2] += index*5
        arrays = {"coord": xyz, "color": rng.integers(0, 256, size=xyz.shape).astype(np.float32),
                  "strength": rng.normal(size=len(xyz)).astype(np.float32), "segment": (1+(xyz[:, 2]>np.median(xyz[:, 2]))).astype(np.uint8)}
        for field, array in arrays.items():
            np.save(npy/f"{name}_{field}.npy", array, allow_pickle=False)
        records.append({"scene_id": name, "point_indices": list(range(len(xyz)))})
    manifest = root/"samples.json"
    manifest.write_text(json.dumps({"fit": records[:2], "score": records[2:]}))
    return manifest


class UrbanLLMFE(unittest.TestCase):
    def test_selection_uses_no_labels_and_plan_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = synthetic_dataset(root)
            first = selected_plan(root, manifest, file_sha256(manifest), fit_scenes=1, score_scenes=1, points_per_scene=32, seed=155)
            for path in (root/"npy_05").glob("*_segment.npy"):
                np.save(path, np.zeros_like(np.load(path)), allow_pickle=False)
            second = selected_plan(root, manifest, file_sha256(manifest), fit_scenes=1, score_scenes=1, points_per_scene=32, seed=155)
            self.assertEqual(first, second)
            self.assertFalse(first["held_out_test_used"])
            self.assertEqual([r["scene_id"] for r in first["scenes"]], ["fit_a", "val_a"])

    def test_native_search_literal_attempts_and_invalid_output(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = synthetic_dataset(root)
            plan = selected_plan(root, manifest, file_sha256(manifest), fit_scenes=2, score_scenes=1, points_per_scene=32, seed=155)
            prepared = prepare_data(plan, root/"prepared")
            samples = iter(["return np.full((len(query_indices),1),np.nan)",
                            "return xyz[query_indices,2:3]-np.median(xyz[:,2])",
                            "raise RuntimeError('must not request beyond budget')"])
            requested = []
            def provider(prompt, context):
                requested.append(context["attempt"])
                self.assertIn("Then Result is", prompt)
                self.assertNotIn("val_a", prompt)
                return next(samples)
            result = run_search(prepared, root/"search", candidate_limit=3, provider=provider, timeout_seconds=15)
            self.assertEqual(requested, [2, 3])
            self.assertEqual(result["attempts_consumed"], 3)
            self.assertEqual(result["rf_worker_calls"], 3)
            self.assertEqual([r["status"] for r in result["attempts"]], ["passed", "rejected", "passed"])
            self.assertEqual(result["best"]["worker"]["response"]["learner_settings"], {"n_estimators":32,"random_state":155,"n_jobs":1})
            self.assertEqual(result["prompt_labels_from"], "fit records only")

    def test_source_and_prepared_provenance_rejection(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = synthetic_dataset(root)
            plan = selected_plan(root, manifest, file_sha256(manifest), fit_scenes=1, score_scenes=1, points_per_scene=16, seed=155)
            prepared = prepare_data(plan, root/"prepared")
            source = root/"candidate.py"
            source.write_text("def modify_features(xyz,rgb,intensity,query_indices,cache=None):\n    return np.empty((len(query_indices),0))\n")
            result = execute_worker({"prepared":str(prepared),"prepared_sha256":file_sha256(prepared),"candidate_source":str(source),"candidate_sha256":"0"*64,"max_new_columns":32},root/"bad-source",timeout_seconds=15,memory_limit_bytes=3*2**30)
            self.assertEqual(result["status"], "rejected")
            self.assertIn("Candidate source changed",result["response"]["error"])
            self.assertIsNotNone(result["actual_priority"])
            self.assertEqual(result["device"],"cpu")
            self.assertEqual(result["actual_priority"],psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 10)

    def test_resource_deferral_preserves_request_without_launch(self):
        with tempfile.TemporaryDirectory() as scratch, patch("experiments.semanticurban.llmfe_adapter.psutil.virtual_memory",return_value=SimpleNamespace(available=9*2**30)):
            output=Path(scratch)/"deferred"
            result=execute_worker({"candidate_source":"preserved.py"},output,timeout_seconds=10,memory_limit_bytes=3*2**30)
            self.assertEqual(result["status"],"resource_deferred")
            self.assertFalse(result["settings_changed"])
            self.assertEqual(json.loads((output/"request.json").read_text())["candidate_source"],"preserved.py")
            self.assertFalse((output/"stdout.log").exists())

    def test_official_test_role_injection_rejected_before_prompt(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = synthetic_dataset(root)
            plan = selected_plan(root, manifest, file_sha256(manifest), fit_scenes=1, score_scenes=1, points_per_scene=16, seed=155)
            prepared = prepare_data(plan, root/"prepared")
            state = json.loads(prepared.read_text())
            state["records"][0]["scene_id"] = "test_never_opened"
            state["selection"]["scenes"][0]["scene_id"] = "test_never_opened"
            state["selection_sha256"] = sha256(json.dumps(state["selection"],sort_keys=True).encode()).hexdigest()
            prepared.write_text(json.dumps(state))
            def forbidden_provider(*args):
                raise AssertionError("Must reject before constructing an LLM prompt")
            with self.assertRaisesRegex(ValueError,"official development role"):
                run_search(prepared,root/"search",candidate_limit=2,provider=forbidden_provider)

    def test_wall_timeout_stops_worker_descendant(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            pid = root/"child.pid"
            child = "import time; time.sleep(60)"
            script = root/"spawner.py"
            script.write_text("import subprocess,sys,time\nfrom pathlib import Path\np=subprocess.Popen([sys.executable,'-c',"+repr(child)+"])\nPath("+repr(str(pid))+").write_text(str(p.pid))\ntime.sleep(60)\n")
            result = execute_worker({},root/"timeout",timeout_seconds=1,memory_limit_bytes=3*2**30,worker_command=[sys.executable,str(script)])
            self.assertEqual(result["status"], "timeout")
            self.assertTrue(pid.is_file())
            self.assertFalse(psutil.pid_exists(int(pid.read_text())))

    def test_feature_boundary_checks_and_body_normalization(self):
        scene = Scene("fixture",np.zeros((5,3)),np.zeros((5,3)),np.zeros(5))
        ids = np.array([0,3])
        with self.assertRaisesRegex(ValueError,"width"):
            candidate_additions(lambda *a,**k: np.zeros((2,3)),scene,ids,max_new_columns=2)
        with self.assertRaisesRegex(ValueError,"finite"):
            candidate_additions(lambda *a,**k: np.full((2,1),np.nan),scene,ids,max_new_columns=2)
        with self.assertRaisesRegex(ValueError,"width"):
            candidate_additions(lambda *a,**k: np.zeros((2,1)),scene,ids,max_new_columns=2,expected_width=2)
        compiled = sample_body("    if cache is None:\n        cache = {}\n    return np.empty((len(query_indices),0))\n")
        self.assertIn("        cache = {}",compiled)

    def test_application_rejects_batch_and_warm_cache_dependence(self):
        scene=Scene("fixture",np.arange(30,dtype=float).reshape(10,3),np.zeros((10,3)),np.zeros(10))
        ids=np.array([0,2,4,6,8])
        def batch_mean(xyz,rgb,intensity,query_indices,cache=None):
            return xyz[query_indices,2:3]-np.mean(xyz[query_indices,2])
        full=candidate_additions(batch_mean,scene,ids,max_new_columns=2)
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            qualify_application(batch_mean,scene,ids,full,{},max_new_columns=2)
        def warm_shift(xyz,rgb,intensity,query_indices,cache=None):
            previous=cache.get("seen",False)
            cache["seen"]=True
            return np.full((len(query_indices),1),int(previous),dtype=float)
        cache={}
        full=candidate_additions(warm_shift,scene,ids,max_new_columns=2,cache=cache)
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            qualify_application(warm_shift,scene,ids,full,cache,max_new_columns=2)

    def test_frozen_export_loads_with_scene_extractor(self):
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch)
            manifest=synthetic_dataset(root)
            plan=selected_plan(root,manifest,file_sha256(manifest),fit_scenes=1,score_scenes=1,points_per_scene=16,seed=155)
            prepared=prepare_data(plan,root/"prepared")
            def evaluated(request,*args,**kwargs):
                baseline="np.empty" in Path(request["candidate_source"]).read_text()
                return {"status":"passed","response":{"score":0.0 if baseline else .1,"new_columns":0 if baseline else 1}}
            with patch("experiments.semanticurban.llmfe_run.execute_worker",side_effect=evaluated):
                result=run_search(prepared,root/"search",candidate_limit=2,provider=lambda *args:"return xyz[query_indices,2:3]-np.mean(xyz[:,2])")
            frozen=result["best"]
            self.assertFalse(frozen["no_additions"])
            source,mapping=Path(frozen["source"]),Path(frozen["mapping"])
            generated=load_generated(source,mapping,file_sha256(source),file_sha256(mapping))
            scene=Scene("fresh",np.arange(15,dtype=float).reshape(5,3),np.zeros((5,3)),np.zeros(5))
            extractor=generated.for_scene(scene)
            expected=scene.xyz[[3,1],2:3]-np.mean(scene.xyz[:,2])
            np.testing.assert_array_equal(extractor.transform(np.array([3,1])),expected)
            np.testing.assert_array_equal(extractor.transform(np.array([1,3])),expected[::-1])


if __name__ == "__main__":
    unittest.main()

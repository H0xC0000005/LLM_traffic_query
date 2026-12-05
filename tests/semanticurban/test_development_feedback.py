"""Behavioral checks for strict Urban reuse, scope and query application."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.generated import GeneratedExtractor
from experiments.semanticurban.qualify_semantic_candidate import check_application


class UrbanFeedbackTests(unittest.TestCase):
    def test_pinned_source_loader_accepts_serialized_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.py"
            source.write_text("import numpy as np\ndef extract_expert_features(points, colors, intensity, query_indices, *, cache=None):\n    return points[query_indices,:1].astype(np.float32)\n")
            mapping = Path(tmp) / "map.json"
            mapping.write_text(json.dumps([{"feature_indices": {"start": 0, "end": 1}, "feature_names": ["new"]}]))
            e = bridge._load_extractor({"extractor": bridge.pin(source), "mapping": bridge.pin(mapping)})
            self.assertEqual(e.names, ("new",))

    def test_pooled_metric_is_not_scene_average(self):
        c = np.eye(23, dtype=np.int64) * 2
        c[0, 1] = 8
        expected = ((2/10) + (2/10) + 21) / 23
        self.assertAlmostEqual(bridge.pooled_miou(c), expected)
        with self.assertRaises(ValueError):
            bridge.pooled_miou(np.zeros((23, 23), dtype=np.int64))

    def test_batch_means_fail_despite_order_invariance(self):
        def bad(points, colors, intensity, ids, *, cache):
            return np.full((len(ids), 1), points[ids, 0].mean() if len(ids) else 0, dtype=np.float32)
        e = GeneratedExtractor(bad, ("new",), Path("x"), Path("y"), "x", "y")
        obs = (np.arange(24, dtype=np.float32).reshape(8, 3), np.zeros((8, 3), dtype=np.float32), np.zeros(8, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "batch composition"):
            check_application(e, obs, np.arange(8))

    def test_rowwise_fixture_passes_and_no_inputs_mutate(self):
        def good(points, colors, intensity, ids, *, cache):
            return points[ids, :1].astype(np.float32)
        e = GeneratedExtractor(good, ("new",), Path("x"), Path("y"), "x", "y")
        points = np.arange(24, dtype=np.float32).reshape(8, 3)
        before = points.copy()
        obs = (points, np.zeros((8, 3), dtype=np.float32), np.zeros(8, dtype=np.float32))
        matrix, checks = check_application(e, obs, np.arange(8))
        self.assertTrue(all(checks.values()))
        np.testing.assert_array_equal(matrix[:, 0], points[:, 0])
        np.testing.assert_array_equal(points, before)

    def test_cache_tampering_and_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = np.arange(4, dtype="<i8")
            values = np.ones((4, 1), dtype=np.float32)
            job = {"candidate_id": "c", "evaluation_id": "e", "extractor": {}, "mapping": {}, "dependencies": [], "versions": {}}
            record = {"scene_id": "s", "role": "fit", "query_ids_sha256": bridge._raw(ids), "observations": {}}
            meta = bridge._feature_meta(job, record, ["x"])
            path = Path(tmp) / "cache.npz"
            np.savez(path, metadata=bridge.canonical(meta), query_indices=ids, matrix=values, matrix_sha256=bridge._raw(values))
            item = {**bridge.pin(path), "matrix_sha256": bridge._raw(values)}
            np.testing.assert_array_equal(bridge._saved_features(item, job, record, ids, ["x"]), values)
            with self.assertRaises(ValueError):
                bridge._saved_features(item, job, record, ids[::-1], ["x"])
            wrong = {**item, "matrix_sha256": "wrong"}
            with self.assertRaises(ValueError):
                bridge._saved_features(wrong, job, record, ids, ["x"])

    def test_ingestion_whitelists_and_recomputes_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = {"candidate_id": "c", "evaluation_id": "e", "protocol_id": "p", "split": "official-development",
                   "arm": "base_plus_generated", "n_fit": 50, "n_dev": 23, "output_dir": tmp}
            evidence = {**{k: job[k] for k in ("candidate_id", "evaluation_id", "protocol_id", "split", "arm", "n_fit", "n_dev")},
                        "metric_name": "pooled_miou", "direction": "maximize", "metric_scope": bridge.METRIC_SCOPE,
                        "units": "fraction", "value_bounds": [0, 1], "status": "complete", "value": 1., "costs": {"physical_new_learner_fits": 1, "importance": [1, 2]},
                        "private_predictions": [1, 2]}
            model = Path(tmp) / "learner.joblib"; model.write_bytes(b"fixture model")
            result = {"job_id": "e", "evidence": evidence, "confusion_matrix": np.eye(23, dtype=int).tolist(),
                      "model_artifact": bridge.pin(model)}
            path = Path(tmp) / "learner_result.json"; path.write_text(json.dumps(result))
            with patch.object(bridge, "verify_job"):
                actual = bridge.ingest_result(job)
                self.assertNotIn("private_predictions", actual)
                self.assertEqual(actual["metric_name"], "pooled_miou")
                self.assertNotIn("rmsle", actual)
                self.assertNotIn("importance", actual["costs"])
                result["evidence"]["value"] = .9; path.write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    bridge.ingest_result(job)

    def test_worker_end_to_end_with_fake_fit_exports_only_column_statistics(self):
        from sklearn.ensemble import RandomForestClassifier
        from experiments.semanticurban.features import BASE_COLUMNS
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "segment.npy"
            np.save(labels, np.arange(1, 24, dtype=np.uint8))
            job = {"candidate_id": "c", "evaluation_id": "e", "protocol_id": "p", "split": "official-development",
                   "arm": "base_plus_generated", "n_fit": 23, "n_dev": 23, "output_dir": str(Path(tmp)/"out"),
                   "extractor": {}, "mapping": {}, "dependencies": [], "versions": {}, "export_feature_statistics": True,
                   "learner_params": RandomForestClassifier(n_estimators=32, random_state=155, n_jobs=1).get_params()}
            records = [{"role": role, "scene_id": role, "query_ids_sha256": bridge._raw(np.arange(23, dtype='<i8')),
                        "observations": {}, "label_file": str(labels), "label_file_sha256": bridge.file_hash(labels),
                        "selected_labels_sha256": bridge._raw(np.arange(1,24,dtype=np.uint8)),
                        "reference_caches": {"specialist": {"columns": list(BASE_COLUMNS)}}} for role in ("fit","score")]
            fake_calls = []
            def fake_fit(self, values, y):
                fake_calls.append((values.shape, y.copy()));return self
            with ExitStack() as stack:
                for name, value in {"verify_job": None, "_native": {}, "_reference": {"records": records}, "_manifest": {},
                                    "_ids": np.arange(23, dtype='<i8'), "_root_identity": False,
                                    "_load_extractor": SimpleNamespace(names=("addition",)),
                                    "_scene_values": np.ones((23,1),dtype=np.float32),
                                    "_reference_cache": np.zeros((23,len(BASE_COLUMNS)),dtype=np.float32)}.items():
                    stack.enter_context(patch.object(bridge,name,return_value=value))
                stack.enter_context(patch.object(bridge,"reference_path",side_effect=lambda j,p:Path(p)))
                stack.enter_context(patch.object(RandomForestClassifier,"fit",fake_fit))
                stack.enter_context(patch.object(RandomForestClassifier,"predict",return_value=np.ones(23,dtype=np.uint8)))
                stack.enter_context(patch("joblib.dump", side_effect=lambda forest,path: Path(path).write_bytes(b"fixture model")))
                outcome = bridge.run_job(job)
                ingested = bridge.ingest_result(job)
                # Completed outcome replay must not fit again.
                self.assertEqual(bridge.run_job(job), ingested)
            self.assertEqual(len(fake_calls),1)
            self.assertEqual(fake_calls[0][0],(23,len(BASE_COLUMNS)+1))
            self.assertEqual(outcome['metric_name'],'pooled_miou')
            stats=json.loads((Path(job['output_dir'])/'feature_statistics.json').read_text())
            self.assertEqual(set(stats['columns']),{'addition'})
            self.assertNotIn('value',stats)
            self.assertEqual(stats['n_rows'],23)
            for field in ('preparation_seconds','fit_seconds','scoring_seconds','model_artifact_seconds'):
                self.assertGreaterEqual(outcome['costs'][field],0)

    def test_saved_model_tampering_rejected_by_ingestion_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = {"candidate_id": "c", "evaluation_id": "e", "protocol_id": "p", "split": "official-development",
                   "arm": "base_plus_generated", "n_fit": 23, "n_dev": 23, "output_dir": tmp}
            evidence = {**{k: job[k] for k in ("candidate_id","evaluation_id","protocol_id","split","arm","n_fit","n_dev")},
                        "metric_name": "pooled_miou", "direction": "maximize", "metric_scope": bridge.METRIC_SCOPE,
                        "units": "fraction", "value_bounds": [0,1], "status": "complete", "value": 1.,
                        "costs": {"physical_new_learner_fits": 1}}
            model = Path(tmp) / "learner.joblib"; model.write_bytes(b"original model")
            result = {"job_id": "e", "evidence": evidence, "confusion_matrix": np.eye(23,dtype=int).tolist(),
                      "model_artifact": bridge.pin(model)}
            (Path(tmp)/"learner_result.json").write_text(json.dumps(result))
            with patch.object(bridge,"verify_job"), patch.object(bridge,"_native"):
                self.assertEqual(bridge.ingest_result(job)['value'],1.)
                model.write_bytes(b"modified model")
                for read in (lambda:bridge.ingest_result(job), lambda:bridge.reusable_result(job,job),
                             lambda:bridge.run_job(job)):
                    with self.assertRaisesRegex(ValueError,"Pinned file changed"):
                        read()

    def test_completed_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            bridge.write_new(path, {"x": 1}); bridge.write_new(path, {"x": 1})
            with self.assertRaises(FileExistsError):
                bridge.write_new(path, {"x": 2})


if __name__ == "__main__":
    unittest.main()

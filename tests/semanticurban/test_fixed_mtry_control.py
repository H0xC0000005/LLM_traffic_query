"""Cached matrix/alignment and learner spies; no real RF fit or extractor."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import fixed_mtry_control as control
from tests.semanticurban import test_repeat_semantic_seeds as fixture_support

FakeForest, save = fixture_support.FakeForest, fixture_support.save


class FixedMtryControlTests(unittest.TestCase):
    def setUp(self):
        fixture = fixture_support.CachedSeedRepeatTests(methodName="runTest")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.folder, self.root_job = fixture.folder, fixture.paths[0]
        self.full_job = self._source(fixture.paths[1], "c" * 64, 26)
        self.counts_job = self._source(fixture.paths[1], "d" * 64, 18)
        self.repeat_spec = control.repeat.build_spec([self.root_job, self.full_job, self.counts_job], self.folder / "repeats-v2")
        self.repeat_path = self.folder / "repeat-spec.json"
        save(self.repeat_path, self.repeat_spec)
        with self.spies(), redirect_stdout(io.StringIO()):
            control.repeat.run_spec(self.repeat_spec)
        self.spec = control.build_spec(self.full_job, self.counts_job, self.repeat_path, self.folder / "fixed-mtry")
        FakeForest.calls = []

    def _source(self, template, identity, width):
        b = control.b
        job = deepcopy(control.load(template))
        source = self.folder / (identity[0] + ".py")
        source.write_text("raise AssertionError('No extractor imports')\n", encoding="utf-8")
        names = ["g" + str(i) for i in range(width)]
        mapping = self.folder / (identity[0] + "-mapping.json")
        save(mapping, [dict(feature_names=names, feature_indices=dict(start=0, end=width))])
        output = self.folder / "primary/eval" / identity[:16] / "result"
        job.update(candidate_id=identity, extractor=b.pin(source), mapping=b.pin(mapping), output_dir=str(output))
        job.pop("evaluation_id")
        job["evaluation_id"] = b.digest(job)
        path = output.parent.with_suffix(".job.json")
        save(path, job)
        manifest = dict(schema="semanticurban.feature-manifest.v1", candidate_id=identity,
                        evaluation_id=job["evaluation_id"], columns=names, scenes={})
        for record in b._reference(job)["records"]:
            ids = np.arange(23, dtype="<i8")
            matrix = np.ones((23, width), dtype=np.float32)
            matrix[:, 0] = np.arange(1, 24)
            cache = output / (record["scene_id"] + ".npz")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, metadata=b.canonical(b._feature_meta(job, record, names)), query_indices=ids,
                     matrix=matrix, matrix_sha256=b._raw(matrix))
            manifest["scenes"][record["scene_id"]] = {**b.pin(cache), "matrix_sha256": b._raw(matrix)}
        save(output / "feature_manifest.json", manifest)
        result = deepcopy(control.load(Path(control.load(template)["output_dir"]) / "learner_result.json"))
        result["job_id"] = job["evaluation_id"]
        result["evidence"].update(candidate_id=identity, evaluation_id=job["evaluation_id"])
        model = output / "learner.joblib"
        model.write_bytes(b"Pinned original model; no deserialization")
        result["model_artifact"] = b.pin(model)
        save(output / "learner_result.json", result)
        save(output.parent / "progress.json", dict(status="completed", returncode=0, guard=None))
        return path

    def spies(self):
        stack = ExitStack()
        for name in ("run_job", "_load_extractor", "_scene_values", "_parent_features", "_root_identity"):
            stack.enter_context(patch.object(control.b, name, side_effect=AssertionError("No extraction/worker: " + name)))
        stack.enter_context(patch("sklearn.ensemble.RandomForestClassifier", FakeForest))
        return stack

    def execute(self):
        with self.spies(), redirect_stdout(io.StringIO()):
            return control.run_spec(self.spec)

    def test_four_seeds_change_only_mtry_and_reuse_complete_without_fit(self):
        source_before = {p: p.read_bytes() for p in (self.root_job, self.full_job, self.counts_job, self.repeat_path)}
        source_params = control.load(self.full_job)["learner_params"]
        jobs = control.control_jobs(self.spec)
        self.assertEqual([job["seed"] for job in jobs], [155, 156, 157, 158])
        for job in jobs:
            corresponding_sqrt = {**source_params, "random_state": job["seed"]}
            changed = {key for key in corresponding_sqrt if corresponding_sqrt[key] != job["learner_params"][key]}
            self.assertEqual(changed, {"max_features"})
            self.assertEqual(job["learner_params"]["max_features"], 5)
        result = self.execute()
        self.assertEqual(result["new_fits_this_invocation"], 4)
        self.assertEqual([(width, params["random_state"], params["max_features"]) for width, params in FakeForest.calls],
                         [(37, seed, 5) for seed in (155, 156, 157, 158)])
        self.assertEqual(len(result["comparisons"]), 4)
        self.assertTrue(all(p.read_bytes() == content for p, content in source_before.items()))
        with patch.object(FakeForest, "fit", side_effect=AssertionError("No completed refit")):
            again = self.execute()
        self.assertEqual(again["new_fits_this_invocation"], 0)
        (Path(self.spec["output_dir"]) / "summary.json").unlink()
        with patch.object(FakeForest, "fit", side_effect=AssertionError("No recovery refit")):
            recovered = self.execute()
        self.assertEqual(recovered["new_fits_in_recording_invocation"], 0)
        self.assertEqual(recovered["costs"]["fit_seconds"], result["costs"]["fit_seconds"])

    def test_partial_control_and_missing_sqrt_comparator_fail_before_fit(self):
        first = control.control_jobs(self.spec)[0]
        folder = control._folder(self.spec, first)
        folder.mkdir(parents=True)
        save(folder / "started.json", {"preserved": True})
        with patch.object(control.repeat, "_load_matrices", side_effect=AssertionError("No arrays before partial check")):
            with self.assertRaisesRegex(RuntimeError, "Incomplete control preserved"):
                self.execute()
        self.assertEqual(FakeForest.calls, [])
        # Use an independent clean namespace, preserving the interrupted directory.
        self.spec = control.build_spec(self.full_job, self.counts_job, self.repeat_path, self.folder / "fixed-mtry-other")
        comparator = next(job for job in control.repeat.repeat_jobs(self.repeat_spec)
                          if job["source"]["candidate_id"] == "c" * 64)
        (control.repeat._fit_directory(self.repeat_spec, comparator) / "result.json").unlink()
        with self.assertRaisesRegex(ValueError, "comparator is incomplete"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_completed_model_input_and_comparator_tampering_refuse(self):
        self.execute()
        FakeForest.calls = []
        first = control.control_jobs(self.spec)[0]
        result_path = control._folder(self.spec, first) / "result.json"
        result = control.load(result_path)
        changed = deepcopy(result)
        changed["matrix_sha256"]["fit"] = "changed"
        save(result_path, changed)
        with self.assertRaisesRegex(ValueError, "input hashes differ"):
            self.execute()
        save(result_path, result)
        model = control._folder(self.spec, first) / "model.joblib"
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Pinned file changed"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_source_cache_payload_and_shared_column_drift_refuse(self):
        job = control.load(self.counts_job)
        manifest_path = Path(job["output_dir"]) / "feature_manifest.json"
        manifest = control.load(manifest_path)
        item = manifest["scenes"]["fit"]
        cache = Path(item["path"])
        with np.load(cache, allow_pickle=False) as archive:
            values = {key: archive[key].copy() for key in archive.files}
        values["matrix"][0, 1] = 9
        np.savez(cache, **values)
        with self.assertRaisesRegex(ValueError, "Pinned file changed"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_shared_values_and_saved_sqrt_matrix_hashes_are_checked(self):
        original_loader = control.repeat._load_matrices

        def changed_shared_values(spec):
            matrices, targets, identities = original_loader(spec)
            altered = matrices["d" * 64]["fit"].copy()
            altered[0, 12] += 1
            altered.flags.writeable = False
            matrices["d" * 64]["fit"] = altered
            identities["matrix_sha256"]["d" * 64]["fit"] = control.b._raw(altered)
            return matrices, targets, identities

        with patch.object(control.repeat, "_load_matrices", side_effect=changed_shared_values):
            with self.assertRaisesRegex(ValueError, "preserve shared full-matrix values"):
                self.execute()
        self.assertEqual(FakeForest.calls, [])
        comparator = next(job for job in control.repeat.repeat_jobs(self.repeat_spec)
                          if job["source"]["candidate_id"] == "c" * 64)
        result_path = control.repeat._fit_directory(self.repeat_spec, comparator) / "result.json"
        result = control.load(result_path)
        result["matrix_sha256"]["fit"] = "changed"
        save(result_path, result)
        with self.assertRaisesRegex(ValueError, "Comparator input hashes differ"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_plan_no_arrays_or_fit_and_helper_or_seed_drift_refuse(self):
        path = self.folder / "fixed-spec.json"
        save(path, self.spec)
        with patch.object(control.repeat, "_load_matrices", side_effect=AssertionError("No planning arrays")), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(control.main(["--spec", str(path)]), 0)
        plan = json.loads(stream.getvalue())
        self.assertEqual((plan["planned_new_fits"], plan["api_requests"], plan["feature_extractions"], plan["new_queries"]), (4, 0, 0, 0))
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        bad = deepcopy(self.spec)
        bad["seeds"] = [155, 156, 157, 159]
        bad["control_spec_id"] = control.b.digest({k: v for k, v in bad.items() if k != "control_spec_id"})
        with self.assertRaisesRegex(ValueError, "contract changed"):
            control.verify_spec(bad)
        with patch.object(control, "HELPER_SHA256", "wrong"):
            with self.assertRaisesRegex(ValueError, "cache helper changed"):
                control.verify_spec(self.spec)
        self.assertEqual(FakeForest.calls, [])


if __name__ == "__main__":
    unittest.main()

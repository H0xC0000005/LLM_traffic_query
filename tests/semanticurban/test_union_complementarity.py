"""Small cached-union fixtures with spy learners; no real fit/API/extractor."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import union_complementarity as union
from tests.semanticurban import test_repeat_semantic_seeds as fixtures

FakeForest, save = fixtures.FakeForest, fixtures.save


class CachedUnionTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.CachedSeedRepeatTests(methodName="runTest")
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        self.folder, self.root_job = fixture.folder, fixture.paths[0]
        self.root_names = ["g" + str(index) for index in range(16)]
        self.profile_names = self.root_names + ["profile" + str(index) for index in range(10)]
        self.ic_names = self.root_names + ["neighbor_rgb_relation"]
        for name, value in (("ROOT_ID", "a" * 64), ("PROFILE_ID", "c" * 64)):
            changed = patch.object(union, name, value); changed.start(); self.addCleanup(changed.stop)
        self.profile_job = self.source("c" * 64, self.profile_names)
        self.ic_job = self.source("d" * 64, self.ic_names)
        self.repeat_spec = union.repeat.build_spec([self.root_job, self.profile_job], self.folder / "repeat")
        self.repeat_path = self.folder / "repeat-spec.json"; save(self.repeat_path, self.repeat_spec)
        with self.spies(), redirect_stdout(io.StringIO()): union.repeat.run_spec(self.repeat_spec)
        save(Path(self.repeat_spec["output_dir"]) / "progress.json", dict(status="completed", returncode=0, guard=None))
        candidate = self.folder / "candidate.json"; save(candidate, dict(candidate_id="d"*64, parent_id="a"*64))
        audit = self.folder / "audit.json"; save(audit, dict(status="qualified"))
        self.formation = self.folder / "formation.json"
        save(self.formation, dict(schema="semanticurban.input-coverage.v1.result", status="qualified", selected_id="d"*64,
            evaluated=False, new_learner_fits=0, selected_candidate=union.b.pin(candidate), audit=union.b.pin(audit)))
        qjob = union.load(self.ic_job)
        self.qjob = self.folder / "qualification.job.json"; save(self.qjob, qjob)
        observation = self.folder / "observation.json"; save(observation, {})
        self.receipt = self.folder / "qualification_receipt.json"
        save(self.receipt, dict(status="qualified", job=dict(evaluation_id=qjob["evaluation_id"]),
            worker=union.b.pin(union.b.REPO / "experiments/semanticurban/qualify_semantic_candidate.py"), fixture=union.b.pin(observation),
            computation_evidence=dict(candidate_id="d"*64, valid=True, label_access=False, learner_fits=0, columns=self.ic_names)))
        self.spec = self.build()
        FakeForest.calls = []

    def source(self, identity, names):
        b = union.b; root = union.load(self.root_job)
        code = self.folder / (identity[0] + ".py")
        code.write_text("raise AssertionError('No extractor imports')\n")
        mapping = self.folder / (identity[0] + "-mapping.json")
        save(mapping, [dict(feature_names=names, feature_indices=dict(start=0, end=len(names)))])
        output = self.folder / "primary/eval" / identity[:16] / "result"
        job = {**root, "candidate_id": identity, "extractor": b.pin(code), "mapping": b.pin(mapping),
            "output_dir": str(output), "parent_job": root,
            "parent_feature_manifest": b.pin(Path(root["output_dir"]) / "feature_manifest.json")}
        job.pop("evaluation_id"); job["evaluation_id"] = b.digest(job)
        path = output.parent.with_suffix(".job.json"); save(path, job)
        manifest = dict(schema="semanticurban.feature-manifest.v1", candidate_id=identity,
            evaluation_id=job["evaluation_id"], columns=names, scenes={})
        for record in b._reference(job)["records"]:
            ids = np.arange(23, dtype="<i8")
            matrix = np.ones((23, len(names)), dtype=np.float32); matrix[:, 0] = np.arange(1, 24)
            for column in range(16, len(names)):
                matrix[:, column] = np.arange(23, dtype=np.float32) + 100 * column
            cache = output / (record["scene_id"] + ".npz"); cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, metadata=b.canonical(b._feature_meta(job, record, names)), query_indices=ids,
                matrix=matrix, matrix_sha256=b._raw(matrix))
            manifest["scenes"][record["scene_id"]] = {**b.pin(cache), "matrix_sha256": b._raw(matrix)}
        save(output / "feature_manifest.json", manifest)
        result = deepcopy(union.load(Path(root["output_dir"]) / "learner_result.json"))
        result["job_id"] = job["evaluation_id"]
        result["evidence"].update(candidate_id=identity, evaluation_id=job["evaluation_id"])
        model = output / "learner.joblib"; model.write_bytes(b"Pinned fixture primary model; never load")
        result["model_artifact"] = b.pin(model)
        save(output / "learner_result.json", result)
        save(output.parent / "progress.json", dict(status="completed", returncode=0, guard=None))
        return path

    def build(self, name="union"):
        return union.build_spec(self.root_job, self.profile_job, self.ic_job, self.repeat_path,
            self.formation, self.qjob, self.receipt, self.folder / name)

    def spies(self):
        stack = ExitStack()
        for name in ("run_job", "_load_extractor", "_scene_values", "_parent_features", "_root_identity"):
            stack.enter_context(patch.object(union.b, name, side_effect=AssertionError("No extraction/worker: " + name)))
        stack.enter_context(patch("joblib.load", side_effect=AssertionError("No comparator model prediction")))
        stack.enter_context(patch("sklearn.ensemble.RandomForestClassifier", FakeForest))
        return stack

    def execute(self):
        with self.spies(), redirect_stdout(io.StringIO()): return union.run_spec(self.spec)

    def test_exact_union_values_seven_seed_only_fits_and_paired_arithmetic(self):
        matrices, target, identities = union._matrices(self.spec)
        self.assertEqual(matrices["manual_union"]["fit"].shape, (23, 38))
        self.assertFalse(matrices["manual_union"]["fit"].flags.writeable)
        self.assertFalse(target["fit"].flags.writeable)
        np.testing.assert_array_equal(matrices["manual_union"]["fit"][:, 37], np.arange(23) + 1600)
        np.testing.assert_array_equal(matrices["manual_union"]["fit"][:, :27], matrices["input_scalar"]["fit"][:, :27])
        originals = {path: path.read_bytes() for path in (self.root_job, self.profile_job, self.ic_job, self.formation, self.receipt)}
        result = self.execute()
        self.assertEqual(result["new_fits_this_invocation"], 7)
        self.assertEqual([(width, p["random_state"]) for width, p in FakeForest.calls],
            [(28, seed) for seed in (156, 157, 158)] + [(38, seed) for seed in (155, 156, 157, 158)])
        original = union.load(self.root_job)["learner_params"]
        for _, params in FakeForest.calls:
            self.assertEqual({key: value for key, value in params.items() if key != "random_state"},
                {key: value for key, value in original.items() if key != "random_state"})
        for row in result["comparisons"]:
            self.assertEqual(row["descriptive_interaction"], row["manual_union"] - row["rich_profile"] - row["input_scalar"] + row["original16"])
        self.assertTrue(all(path.read_bytes() == value for path, value in originals.items()))

    def test_wrong_scalar_scope_or_shared_value_drift_fails_before_fit(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            union.union_schema(self.root_names, self.profile_names, self.ic_names + ["extra"])
        with self.assertRaisesRegex(ValueError, "already occurs"):
            union.union_schema(self.root_names, self.profile_names, self.root_names + [self.profile_names[16]])
        actual = union.repeat._load_matrices
        def corrupt(spec):
            matrices, target, identities = actual(spec)
            changed = matrices["d"*64]["fit"].copy(); changed[0, 12] += 1
            matrices["d"*64]["fit"] = changed
            return matrices, target, identities
        with patch.object(union.repeat, "_load_matrices", side_effect=corrupt), self.assertRaisesRegex(ValueError, "shared baseline11"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_missing_or_changed_source_comparator_and_qualification_fail_closed(self):
        first = next(job for job in union.repeat.repeat_jobs(self.repeat_spec) if job["source"]["candidate_id"] == "c"*64)
        model = union.repeat._fit_directory(self.repeat_spec, first) / "model.joblib"
        prior = model.read_bytes(); model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Pinned file changed"): self.execute()
        self.assertEqual(FakeForest.calls, []); model.write_bytes(prior)
        receipt = union.load(self.receipt); receipt["computation_evidence"]["label_access"] = True
        save(self.receipt, receipt)
        with self.assertRaisesRegex(ValueError, "qualification"): self.build("wrong-label-boundary")
        receipt["computation_evidence"]["label_access"] = False; save(self.receipt, receipt)
        progress = Path(union.load(self.ic_job)["output_dir"]).parent / "progress.json"
        save(progress, dict(status="running", returncode=None, guard=None))
        with self.assertRaisesRegex(ValueError, "incomplete"): self.build("incomplete-IC")
        self.assertEqual(FakeForest.calls, [])

    def test_partial_refusal_completed_reuse_and_own_model_pins(self):
        first = union.fit_jobs(self.spec)[0]
        folder = union._folder(self.spec, first); folder.mkdir(parents=True)
        save(folder / "started.json", dict(preserved=True))
        with patch.object(union, "_matrices", side_effect=AssertionError("No arrays for partial")), self.assertRaisesRegex(ValueError, "Incomplete union fit"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])
        self.spec = self.build("union-other"); self.execute(); FakeForest.calls = []
        with patch.object(FakeForest, "fit", side_effect=AssertionError("No completed refit")):
            self.assertEqual(self.execute()["new_fits_this_invocation"], 0)
        model = union._folder(self.spec, union.fit_jobs(self.spec)[0]) / "model.joblib"
        model.write_bytes(b"changed own model")
        with self.assertRaisesRegex(ValueError, "Pinned file changed"): self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_default_plan_never_loads_arrays_or_fits(self):
        path = self.folder / "union-spec.json"; save(path, self.spec)
        with patch.object(union, "_matrices", side_effect=AssertionError("No plan arrays")), self.spies(), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(union.main(["--spec", str(path)]), 0)
        self.assertIn('"planned_new_fits": 7', output.getvalue())
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        self.assertEqual(FakeForest.calls, [])


if __name__ == "__main__":
    unittest.main()

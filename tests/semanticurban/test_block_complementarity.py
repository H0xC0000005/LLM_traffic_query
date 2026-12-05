"""Closed cached block comparisons with spy learners; no real fit or extractor."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import block_complementarity as block
from tests.semanticurban import test_repeat_semantic_seeds as fixture_support

FakeForest, save = fixture_support.FakeForest, fixture_support.save


class BlockComplementarityTests(unittest.TestCase):
    def setUp(self):
        fixture = fixture_support.CachedSeedRepeatTests(methodName="runTest")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.folder, self.root_job = fixture.folder, fixture.paths[0]
        self.root_names = ["g" + str(i) for i in range(16)]
        self.full_names = ["g" + str(i) for i in range(26)]
        self.full_names[20], self.full_names[25] = block.COUNT_NAMES
        self.counts_names = self.root_names + list(block.COUNT_NAMES)
        self.full_job = self._source(fixture.paths[1], "c" * 64, self.full_names)
        self.counts_job = self._source(fixture.paths[1], "d" * 64, self.counts_names)
        self.repeat_spec = block.repeat.build_spec([self.root_job, self.full_job, self.counts_job], self.folder / "repeats-v2")
        self.repeat_path = self.folder / "repeat-spec.json"
        save(self.repeat_path, self.repeat_spec)
        with self.spies(), redirect_stdout(io.StringIO()):
            block.repeat.run_spec(self.repeat_spec)
        save(Path(self.repeat_spec["output_dir"]) / "progress.json", dict(status="completed", returncode=0, guard=None))
        self.fixed_spec = block.fixed.build_spec(self.full_job, self.counts_job, self.repeat_path, self.folder / "fixed-five")
        self.fixed_path = self.folder / "fixed-spec.json"
        save(self.fixed_path, self.fixed_spec)
        with self.spies(), redirect_stdout(io.StringIO()):
            block.fixed.run_spec(self.fixed_spec)
        save(Path(self.fixed_spec["output_dir"]) / "progress.json", dict(status="completed", returncode=0, guard=None))
        self.spec = block.build_spec(self.repeat_path, self.fixed_path, self.folder / "block")
        FakeForest.calls = []

    def _source(self, template, identity, names):
        b = block.b
        job = deepcopy(block.load(template))
        source = self.folder / (identity[0] + ".py")
        source.write_text("raise AssertionError('No source imports or fallback extraction')\n", encoding="utf-8")
        mapping = self.folder / (identity[0] + "-mapping.json")
        save(mapping, [dict(feature_names=names, feature_indices=dict(start=0, end=len(names)))])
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
            full = np.ones((23, 26), dtype=np.float32)
            full[:, 0] = np.arange(1, 24)
            for column in range(16, 26):
                full[:, column] = column * 100 + np.arange(23, dtype=np.float32)
            matrix = full[:, [self.full_names.index(name) for name in names]].copy()
            cache = output / (record["scene_id"] + ".npz")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, metadata=b.canonical(b._feature_meta(job, record, names)), query_indices=ids,
                     matrix=matrix, matrix_sha256=b._raw(matrix))
            manifest["scenes"][record["scene_id"]] = {**b.pin(cache), "matrix_sha256": b._raw(matrix)}
        save(output / "feature_manifest.json", manifest)
        result = deepcopy(block.load(Path(block.load(template)["output_dir"]) / "learner_result.json"))
        result["job_id"] = job["evaluation_id"]
        result["evidence"].update(candidate_id=identity, evaluation_id=job["evaluation_id"])
        model = output / "learner.joblib"
        model.write_bytes(b"Pinned primary model; never deserialize")
        result["model_artifact"] = b.pin(model)
        save(output / "learner_result.json", result)
        save(output.parent / "progress.json", dict(status="completed", returncode=0, guard=None))
        return path

    def spies(self):
        stack = ExitStack()
        for name in ("run_job", "_load_extractor", "_scene_values", "_parent_features", "_root_identity"):
            stack.enter_context(patch.object(block.b, name, side_effect=AssertionError("No worker/extraction: " + name)))
        stack.enter_context(patch("sklearn.ensemble.RandomForestClassifier", FakeForest))
        return stack

    def execute(self):
        with self.spies(), redirect_stdout(io.StringIO()):
            return block.run_spec(self.spec)

    def test_named_projection_and_four_fixed5_fits_preserve_every_shared_value(self):
        projection = self.spec["projection"]
        self.assertEqual(projection["drop_names"], list(block.COUNT_NAMES))
        self.assertEqual(projection["drop_absolute_indices"], [31, 36])
        self.assertEqual(projection["kept_absolute_indices"], [i for i in range(37) if i not in (31, 36)])
        matrix, target, identity = block._projection(self.spec)
        self.assertEqual(matrix["fit"].shape, (23, 35))
        self.assertFalse(matrix["fit"].flags.writeable)
        self.assertFalse(target["fit"].flags.writeable)
        expected = [index * 100 for index in (16, 17, 18, 19, 21, 22, 23, 24)]
        np.testing.assert_array_equal(matrix["fit"][0, 27:], expected)
        np.testing.assert_array_equal(matrix["fit"][:, 11], np.arange(1, 24))
        before = {path: path.read_bytes() for path in (self.root_job, self.full_job, self.counts_job, self.repeat_path, self.fixed_path)}
        original = block.load(self.full_job)["learner_params"]
        result = self.execute()
        self.assertEqual(result["new_fits_this_invocation"], 4)
        self.assertEqual([(width, p["random_state"], p["max_features"]) for width, p in FakeForest.calls],
                         [(35, seed, 5) for seed in (155, 156, 157, 158)])
        for _, params in FakeForest.calls:
            self.assertEqual({key: value for key, value in params.items() if key not in {"random_state", "max_features"}},
                             {key: value for key, value in original.items() if key not in {"random_state", "max_features"}})
        for row in result["comparisons"]:
            self.assertEqual(row["descriptive_interaction"], row["original16_plus_both"] - row["original16_plus_arrangement"]
                             - row["original16_plus_counts"] + row["original16"])
        self.assertTrue(all(path.read_bytes() == value for path, value in before.items()))

    def test_missing_names_wrong_positions_and_counts_order_fail_without_fallback(self):
        missing = list(self.full_names); missing[20] = "wrong-count"
        with self.assertRaisesRegex(ValueError, "name is missing"):
            block.projection_schema(self.root_names, missing, self.counts_names)
        shifted = list(self.full_names); shifted[19], shifted[20] = shifted[20], shifted[19]
        with self.assertRaisesRegex(ValueError, "positions"):
            block.projection_schema(self.root_names, shifted, self.counts_names)
        with self.assertRaisesRegex(ValueError, "Counts-only schema"):
            block.projection_schema(self.root_names, self.full_names, self.root_names + list(reversed(block.COUNT_NAMES)))
        self.assertEqual(FakeForest.calls, [])

    def test_comparator_model_and_result_pins_fail_before_first_fit(self):
        first = block.fixed.control_jobs(self.fixed_spec)[0]
        folder = block.fixed._folder(self.fixed_spec, first)
        model = folder / "model.joblib"
        original = model.read_bytes();model.write_bytes(b"tampered comparator")
        with self.assertRaisesRegex(ValueError, "Pinned file changed"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])
        model.write_bytes(original)
        result_path = folder / "result.json"
        result = block.load(result_path)
        result["matrix_sha256"]["fit"] = "changed"
        save(result_path, result)
        with self.assertRaisesRegex(ValueError, "input hashes differ"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_shared_root_or_counts_drift_is_rejected_before_fit(self):
        actual = block.repeat._load_matrices
        for identity in ("a" * 64, "d" * 64):
            def corrupt(spec, identity=identity):
                matrices, target, identities = actual(spec)
                changed = matrices[identity]["fit"].copy()
                changed[0, 12] += 1
                changed.flags.writeable = False
                matrices[identity]["fit"] = changed
                identities["matrix_sha256"][identity]["fit"] = block.b._raw(changed)
                return matrices, target, identities
            with self.subTest(identity=identity), patch.object(block.repeat, "_load_matrices", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, "shared"):
                    self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_partial_refusal_completed_zero_fit_reuse_and_input_model_hashes(self):
        first = block.fit_jobs(self.spec)[0]
        folder = block._folder(self.spec, first)
        folder.mkdir(parents=True)
        save(folder / "started.json", {"preserved": True})
        with patch.object(block, "_projection", side_effect=AssertionError("No source arrays for partial")):
            with self.assertRaisesRegex(RuntimeError, "Incomplete arrangement fit preserved"):
                self.execute()
        self.assertEqual(FakeForest.calls, [])
        self.spec = block.build_spec(self.repeat_path, self.fixed_path, self.folder / "block-other")
        result = self.execute();FakeForest.calls = []
        with patch.object(FakeForest, "fit", side_effect=AssertionError("No completed refit")):
            again = self.execute()
        self.assertEqual(again["new_fits_this_invocation"], 0)
        (Path(self.spec["output_dir"]) / "summary.json").unlink()
        with patch.object(FakeForest, "fit", side_effect=AssertionError("No recovery refit")):
            recovered = self.execute()
        self.assertEqual(recovered["new_fits_in_recording_invocation"], 0)
        self.assertEqual(recovered["costs"]["fit_seconds"], result["costs"]["fit_seconds"])
        first = block.fit_jobs(self.spec)[0]
        model = block._folder(self.spec, first) / "model.joblib"
        model.write_bytes(b"tampered arrangement model")
        with self.assertRaisesRegex(ValueError, "Pinned file changed"):
            self.execute()
        self.assertEqual(FakeForest.calls, [])

    def test_default_cli_plans_without_arrays_and_incomplete_batches_refuse(self):
        path = self.folder / "block-spec.json";save(path, self.spec)
        with patch.object(block, "_projection", side_effect=AssertionError("No arrays")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(block.main(["--spec", str(path)]), 0)
        self.assertEqual(json.loads(out.getvalue())["planned_new_fits"], 4)
        self.assertFalse(Path(self.spec["output_dir"]).exists())
        progress = Path(self.fixed_spec["output_dir"]) / "progress.json"
        save(progress, dict(status="running", returncode=None, guard=None))
        with self.assertRaisesRegex(ValueError, "incomplete or guarded"):
            block.build_spec(self.repeat_path, self.fixed_path, self.folder / "other")
        self.assertEqual(FakeForest.calls, [])


if __name__ == "__main__":
    unittest.main()

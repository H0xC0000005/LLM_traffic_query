"""Bounded checks of nested sampling, frozen rows, caches and target-free stats."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import sys
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import laststand_data as data
from experiments.semanticurban import laststand_eval as evaluate


class NestedSampling(unittest.TestCase):
    def test_retains_prior_and_is_independent_of_nonzero_label_values(self):
        labels = np.array([0] + [1] * 39, dtype=np.uint8)
        retained = [2, 8, 19, 31]
        first, intermediate = data.nested_ids(labels, retained, 16, seed=155, scene_id="fixture")
        second, _ = data.nested_ids(labels, retained, 16, seed=155, scene_id="fixture")
        altered = labels.copy(); altered[altered != 0] = np.arange(39) % 23 + 1
        third, _ = data.nested_ids(altered, retained, 16, seed=155, scene_id="fixture")
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, third)
        self.assertEqual(len(first), 16)
        self.assertTrue(set(retained).issubset(first))
        self.assertNotIn(0, first)
        self.assertTrue(np.all(first[1:] > first[:-1]))

    def test_rejects_invalid_retained_or_insufficient_eligible_rows(self):
        labels = np.array([0, 1, 2, 1])
        for retained, count in [([0], 2), ([1, 1], 3), ([1], 4), ([1, 2, 3], 2)]:
            with self.assertRaises(ValueError):
                data.nested_ids(labels, retained, count, seed=155, scene_id="fixture")

    def test_validation_rows_must_be_exact_not_merely_same_count(self):
        old = {"fit": [{"scene_id": "fit", "point_indices": [1, 3]}],
               "score": [{"scene_id": "val", "point_indices": [4, 7]}]}
        expanded = {"schema": data.SCHEMA, "test_used": False, "fit_points_per_scene": 4,
                    "fit": [{"scene_id": "fit", "point_indices": [1, 2, 3, 6], "retained_point_indices": [1, 3]}],
                    "score": deepcopy(old["score"])}
        splits = {"train": ("fit",), "val": ("val",), "test": ("test",)}
        self.assertTrue(data.validate_manifest(expanded, old, splits, expected_scenes=1, expected_validation_points=2))
        expanded["score"][0]["point_indices"] = [4, 8]
        with self.assertRaisesRegex(ValueError, "Validation"):
            data.validate_manifest(expanded, old, splits, expected_scenes=1, expected_validation_points=2)


class PageIntegrity(unittest.TestCase):
    def fixture(self):
        ids = np.array([1, 5, 8], dtype="<i8")
        metadata = {"columns": ["first", "second"], "queries": len(ids), "kind": "fixture"}
        matrix = np.arange(6, dtype=np.float32).reshape(3, 2)
        return ids, metadata, matrix

    def test_saved_page_rejects_changed_row_order_or_metadata(self):
        ids, metadata, matrix = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "page.npz"
            evaluate.save_page(p, metadata, ids, matrix)
            np.testing.assert_array_equal(evaluate.read_page(p, metadata, ids), matrix)
            with self.assertRaises(ValueError):
                evaluate.read_page(p, metadata, ids[::-1])
            with self.assertRaises(ValueError):
                evaluate.read_page(p, {**metadata, "kind": "changed"}, ids)
            with self.assertRaises(FileExistsError):
                evaluate.save_page(p, metadata, ids, matrix + 1)

    def test_rejects_nonfinite_values_before_caching(self):
        ids, metadata, matrix = self.fixture()
        matrix[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            evaluate.save_page(Path(directory) / "page.npz", metadata, ids, matrix)

    def test_source_equivalence_accepts_only_verified_line_endings(self):
        source = Path(evaluate.__file__).with_name("features.py").read_bytes()
        active = evaluate.file_sha256(Path(evaluate.__file__).with_name("features.py"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.py"
            path.write_bytes(source.replace(b"\r\n", b"\n"))
            old = evaluate.file_sha256(path)
            proof = evaluate._legacy_feature_equivalence({"source_versions": {str(path): old}}, old, active)
            self.assertIn(proof["kind"], {"newline_only_source_equivalence", "exact_source_bytes"})
            path.write_bytes(source.replace(b"\r\n", b"\n") + b"\nDIFFERENT=True\n")
            altered = evaluate.file_sha256(path)
            with self.assertRaisesRegex(ValueError, "beyond line endings"):
                evaluate._legacy_feature_equivalence({"source_versions": {str(path): altered}}, altered, active)


class FrozenProvider(unittest.TestCase):
    def test_observation_objects_stay_identical_across_chunks_and_warm_calls(self):
        scene = SimpleNamespace(xyz=np.arange(18000, dtype=np.float32).reshape(6000, 3),
                                rgb=np.ones((6000, 3), np.float32), intensity=np.ones(6000, np.float32))
        identities, builds = [], []
        def identity_aware(xyz, rgb, intensity, query_indices, cache=None):
            identities.append((id(xyz), id(rgb), id(intensity)))
            self.assertFalse(xyz.flags.writeable)
            self.assertFalse(rgb.flags.writeable)
            self.assertFalse(intensity.flags.writeable)
            if cache.get('points') is not xyz:
                cache['points'] = xyz
                builds.append(id(cache))
            return xyz[query_indices, :1]
        arm = {'addition_columns': ['x']}
        ids = np.arange(5000, dtype='<i8')
        with patch.object(evaluate, '_load_function', return_value=identity_aware):
            result = evaluate.compute_generated(scene, ids, arm)
        np.testing.assert_array_equal(result, scene.xyz[ids, :1])
        self.assertEqual(len(set(identities)), 1)
        self.assertEqual(len(builds), 2)  # First scene cache and intentional cold-cache check.

    def test_generated_provider_has_full_context_and_stable_rows(self):
        scene = SimpleNamespace(xyz=np.arange(120, dtype=np.float32).reshape(40, 3),
                                rgb=np.ones((40, 3), np.float32), intensity=np.ones(40, np.float32))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "source.py"
            p.write_text("import numpy as np\ndef extract_expert_features(xyz,rgb,intensity,query_indices,cache=None):\n    return xyz[query_indices,:1] - np.mean(xyz[:,0])\n")
            arm = {"source_record": evaluate.pin(p), "feature_id": "fixture", "function_name": "extract_expert_features", "addition_columns": ["relative_x"]}
            ids = np.array([2, 4, 7, 19], dtype="<i8")
            values = evaluate.compute_generated(scene, ids, arm)
            np.testing.assert_array_equal(values[:, 0], scene.xyz[ids, 0] - np.mean(scene.xyz[:, 0]))

    def test_query_batch_dependent_program_fails_qualification(self):
        scene = SimpleNamespace(xyz=np.arange(120, dtype=np.float32).reshape(40, 3),
                                rgb=np.ones((40, 3), np.float32), intensity=np.ones(40, np.float32))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "source.py"
            p.write_text("import numpy as np\ndef extract_expert_features(xyz,rgb,intensity,query_indices,cache=None):\n    if len(query_indices)==0:return np.empty((0,1))\n    return xyz[query_indices,:1] - np.mean(xyz[query_indices,0])\n")
            arm = {"source_record": evaluate.pin(p), "feature_id": "fixture", "function_name": "extract_expert_features", "addition_columns": ["relative_x"]}
            ids = np.arange(35, dtype="<i8")
            with self.assertRaisesRegex(ValueError, "batching"):
                evaluate.compute_generated(scene, ids, arm)


class StatisticsBoundary(unittest.TestCase):
    def test_statistics_never_open_targets_and_emit_no_paths_or_scene_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"score": [{"scene_id": "private-scene", "point_indices": [1, 3]}]}))
            plan = {"manifest": evaluate.pin(manifest), "dataset_root": "private-dataset", "output_root": str(root), "stop_file": None}
            arm = {"id": "fixture", "kind": "generated", "columns": list(evaluate.BASE_COLUMNS) + ["semantic"], "addition_columns": ["semantic"], "feature_id": "fixed"}
            scene = SimpleNamespace(xyz=np.zeros((4,3)),rgb=np.zeros((4,3)),intensity=np.zeros(4))
            def page(*args, **kwargs):
                selected = args[1]
                width = len(evaluate.BASE_COLUMNS) if selected["kind"] == "base" else 1
                return np.ones((2, width), dtype=np.float32), {}
            with patch.object(evaluate, "load_scene", return_value=scene), patch.object(evaluate, "scene_observations", return_value={}), patch.object(evaluate, "materialize_page", side_effect=page), patch.object(evaluate, "load_labels", side_effect=AssertionError("targets opened")):
                result = evaluate.statistics(plan, arm)
            text = json.dumps(result)
            self.assertNotIn("private-scene", text)
            self.assertNotIn("private-dataset", text)
            self.assertEqual(result["rows"], 2)
            self.assertEqual(len(result["columns"]), 12)
            # Exercise the actual legacy Phase 3 parser, not a mirrored CSV reader.
            sys.path.insert(0, str(evaluate.REPO / "tests" / "auto_prompting"))
            from aprompt.phase3_orchestrator import Phase3Orchestrator
            parser = object.__new__(Phase3Orchestrator)
            output = root / "statistics" / "fixture"
            base = parser._read_stats_csv(output / "baseline_stats.csv")
            expert = parser._read_stats_csv(output / "expert_stats.csv")
            self.assertEqual([r["idx"] for r in base], list(range(11)))
            self.assertEqual([r["idx"] for r in expert], [0])
            self.assertEqual(expert[0]["n_samples"], 2)
            self.assertIn("q99", expert[0])
            self.assertIn("zero_fraction", expert[0])


class EndToEndFixture(unittest.TestCase):
    def test_compressed_model_roundtrip_preserves_predictions_and_tree_values(self):
        x = np.random.default_rng(155).normal(size=(40, 5)).astype(np.float32)
        y = np.where(x[:, 0] > 0, 1, 2)
        model = evaluate.RandomForestClassifier(**evaluate.SETTINGS, random_state=155).fit(x, y)
        expected = model.predict(x)
        temporary_root = evaluate.REPO / "temp_content"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            path = Path(directory) / "compressed.joblib"
            evaluate.joblib.dump(model, path, compress=3)
            restored = evaluate.joblib.load(path)
            np.testing.assert_array_equal(restored.predict(x), expected)
            for before, after in zip(model.estimators_, restored.estimators_, strict=True):
                np.testing.assert_array_equal(before.tree_.value, after.tree_.value)

    def test_one_complete_frozen_extractor_fit_score_and_resume(self):
        temporary_root = evaluate.REPO / "temp_content"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            old = {"fit": [{"scene_id": "fixture_fit", "point_indices": list(range(24))}],
                   "score": [{"scene_id": "fixture_val", "point_indices": list(range(16))}]}
            prior = root / "prior.json"; prior.write_text(json.dumps(old))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({**old, "parent_manifest": str(prior), "parent_manifest_sha256": evaluate.file_sha256(prior)}))
            source = root / "source.py"
            source.write_text("import numpy as np\ndef extract_expert_features(xyz,rgb,intensity,query_indices,cache=None):\n    return xyz[query_indices,2:3].astype(np.float32)\n")
            mapping = root / "mapping.json"
            mapping.write_text(json.dumps([{"feature_indices": {"start": 0, "end": 1}, "feature_names": ["height_descriptor"]}]))
            coordinates = np.random.default_rng(155).normal(size=(40, 3)).astype(np.float32)
            scene = SimpleNamespace(xyz=coordinates, rgb=np.ones((40, 3), np.float32),
                                    intensity=np.ones(40, np.float32), scene_id="unused")
            labels = np.where(coordinates[:, 2] > 0, 1, 2).astype(np.uint8)
            with patch.object(evaluate, "validate_manifest", return_value=True), patch.object(evaluate, "read_splits", return_value={}), patch.object(evaluate, "load_scene", side_effect=lambda _, name: SimpleNamespace(**{**vars(scene), "scene_id": name})), patch.object(evaluate, "load_labels", return_value=labels):
                plan = evaluate.freeze_plan(root, manifest, [{"id": "fresh", "kind": "generated", "source": str(source), "mapping": str(mapping)}], root / "run", root / "cache", seeds=(155,))
                arm = plan["arms"][0]
                stats = evaluate.statistics(plan, arm)
                self.assertEqual(stats["rows"], 16)
                fit = evaluate.fit_arm(plan, arm, 155)
                self.assertEqual(fit["fit_points"], 24)
                self.assertEqual(fit["settings"]["max_features"], "sqrt")
                self.assertEqual(fit["settings"]["n_estimators"], 32)
                score = evaluate.score_arm(plan, arm, 155)
                self.assertEqual(score["score_points"], 16)
                self.assertEqual(evaluate.fit_arm(plan, arm, 155), fit)
                self.assertEqual(evaluate.score_arm(plan, arm, 155), score)
                summary = evaluate.aggregate(plan)
                self.assertTrue(summary["complete"])


if __name__ == "__main__":
    unittest.main()

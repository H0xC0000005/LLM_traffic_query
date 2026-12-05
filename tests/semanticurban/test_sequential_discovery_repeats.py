"""All-arm cached-repeat invariants and complete dummy persistence path."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from experiments.semanticurban import sequential_discovery_repeats as s


class SequentialRepeatTests(unittest.TestCase):
    def test_automatic_request_uses_all_changed_qualified_ids_no_score_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); (folder / "configs").mkdir()
            request_path = folder / "request.json"
            request_path.write_text(json.dumps(dict(study_dir=str(folder), output_base=str(folder / "out"))), encoding="utf-8")
            for trial in s.study.TRIALS:
                (folder / "configs" / (trial + ".json")).write_text(json.dumps(dict(trial_id=trial, shared_dir=str(folder / "shared"))), encoding="utf-8")
            results = [(dict(status="qualified"), SimpleNamespace(candidate_id="a" * 64)),
                       (dict(status="qualified"), SimpleNamespace(candidate_id="b" * 64)),
                       (dict(status="retain"), SimpleNamespace(candidate_id=s.study.PARENT_ID))]
            with patch.object(s.study, "check_config"), patch.object(s.study.d, "verify_cohort_seal"), \
                    patch.object(s.study.d, "_completed", side_effect=results), \
                    patch.object(s.b, "ingest_result", side_effect=AssertionError("Source selection read a score")):
                request = s.request_from_study(request_path)
            self.assertEqual([Path(path).name for path in request["source_jobs"]], ["a" * 16 + ".job.json", "b" * 16 + ".job.json"])

    def test_every_changed_arm_is_required_even_if_primary_gain_negative(self):
        attempts = [dict(trial_id="n1", selected_id="a", needs_repeat=True), dict(trial_id="n2", selected_id="b", needs_repeat=True),
                    dict(trial_id="n3", selected_id="o1", needs_repeat=False)]
        s.fresh.require_complete_sources(attempts, [dict(candidate_id="a"), dict(candidate_id="b")], "o1")
        with self.assertRaises(ValueError): s.fresh.require_complete_sources(attempts, [dict(candidate_id="a")], "o1")

    def test_only_seed_changes_and_reference_is_never_refit(self):
        params = dict(n_estimators=32, n_jobs=1, random_state=155, max_features="sqrt")
        source = dict(candidate_id="a", source_job={})
        spec = dict(sources=[source], repeat_spec_id="identity", source_protocol_id="protocol")
        with patch.object(s.b, "checked", return_value="job"), patch.object(s, "load", return_value=dict(learner_params=params)):
            jobs = s.fit_jobs(spec)
        self.assertEqual([row["seed"] for row in jobs], [156, 157, 158])
        for row in jobs:
            self.assertEqual({key for key in params if params[key] != row["learner_params"][key]}, {"random_state"})
            self.assertEqual(row["schema"], s.SCHEMA + ".fit")

    def test_all_41_parent_columns_and_rows_must_stay_bitwise_equal(self):
        parent = np.arange(3 * 41, dtype=np.float32).reshape(3, 41)
        for width in (42, 43, 44, 45):
            child = np.column_stack((parent, np.ones((3, width - 41), dtype=np.float32)))
            s.validate_parent_matrices(dict(o1=dict(fit=parent, score=parent), child=dict(fit=child, score=child)), "o1")
        for width in (41, 46):
            with self.assertRaises(ValueError):
                s.validate_parent_matrices(dict(o1=dict(fit=parent, score=parent), child=dict(fit=np.zeros((3, width)), score=np.zeros((3, width)))), "o1")
        bad = np.column_stack((parent, np.ones(3))); bad[1, 30] += 1
        with self.assertRaises(ValueError):
            s.validate_parent_matrices(dict(o1=dict(fit=parent, score=parent), child=dict(fit=bad, score=bad)), "o1")

    def fixture(self, folder):
        parent = np.arange(23 * 41, dtype=np.float32).reshape(23, 41)
        child = np.column_stack((parent, np.ones(23, dtype=np.float32)))
        source_path = folder / "source.json"
        source_path.write_text(json.dumps(dict(learner_params=dict(n_estimators=32, n_jobs=1, random_state=155, max_features="sqrt"))), encoding="utf-8")
        rid, cid = "r" * 64, "c" * 64
        source = dict(candidate_id=cid, evaluation_id="primary", source_job=s.b.pin(source_path))
        matrices = {rid: dict(fit=parent, score=parent), cid: dict(fit=child, score=child)}
        targets = {role: np.arange(1, 24, dtype=np.uint8) for role in ("fit", "score")}
        identities = dict(matrix_sha256={key: {role: s.b._raw(value) for role, value in values.items()} for key, values in matrices.items()},
                          target_sha256={role: s.b._raw(value) for role, value in targets.items()})
        spec = dict(repeat_spec_id="fixture", source_protocol_id="fixture", sources=[source], reference={}, reference_candidate_id=rid,
            output_dir=str(folder / "out"), historical_reference=dict(primary=dict(seed=155, value=.5),
                rows=[dict(seed=seed, value=.5, matrix_sha256=identities["matrix_sha256"][rid], target_sha256=identities["target_sha256"]) for seed in s.SEEDS]),
            attempts=[dict(trial_id="n1", selected_id=cid, needs_repeat=True)])
        return spec, matrices, targets, identities

    def test_dummy_fits_save_models_and_resume_without_more_fits(self):
        calls = []
        class DummyForest:
            def __init__(self, **params): self.params = params
            def get_params(self, deep=False): return self.params
            def fit(self, x, y): calls.append(self.params["random_state"])
            def predict(self, x): return np.arange(1, 24, dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="sequential-repeat-", dir=s.b.REPO / "temp_content") as temporary:
            spec, matrices, targets, identities = self.fixture(Path(temporary))
            with patch.object(s, "verify_spec"), patch.object(s.fresh, "deadline"), patch.object(s.repeat, "COUNTS", dict(n_fit=23, n_dev=23)), \
                    patch.object(s.repeat, "_load_matrices", return_value=(matrices, targets, identities)), \
                    patch.object(s.b, "ingest_result", return_value=dict(value=.6)), patch("sklearn.ensemble.RandomForestClassifier", DummyForest), \
                    patch("joblib.dump", side_effect=lambda model, path: Path(path).write_bytes(b"dummy-model")):
                first, second = s.run_spec(spec), s.run_spec(spec)
            self.assertEqual(calls, [156, 157, 158])
            self.assertEqual(first["reference_new_fits"], 0)
            self.assertEqual(first["physical_new_fits"], 3)
            self.assertEqual(second["new_fits_this_invocation"], 0)
            self.assertEqual([row["seed"] for row in first["paired_vs_same_seed_recipient"][0]["paired_gains"]], [155, 156, 157, 158])

    def test_partial_fit_is_preserved_before_matrices_or_learner_are_opened(self):
        with tempfile.TemporaryDirectory(prefix="sequential-partial-", dir=s.b.REPO / "temp_content") as temporary:
            spec, _, _, _ = self.fixture(Path(temporary))
            folder = s.repeat._fit_directory(spec, s.fit_jobs(spec)[0]); folder.mkdir(parents=True)
            (folder / "started.json").write_text("{}", encoding="utf-8")
            with patch.object(s, "verify_spec"), patch.object(s.fresh, "deadline"), \
                    patch.object(s.repeat, "_load_matrices", side_effect=AssertionError("Loaded after interrupted fit")), self.assertRaises(ValueError):
                s.run_spec(spec)
            self.assertTrue((folder / "started.json").exists())

    def test_no_new_source_needs_no_reference_refit(self):
        self.assertEqual(s.fit_jobs(dict(sources=[])), [])
        s.fresh.require_complete_sources([dict(trial_id="n1", selected_id="o1", needs_repeat=False)], [], "o1")


if __name__ == "__main__": unittest.main()

"""Bounded real-extractor checks and saved-result boundary tests; no model fits."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ashrae import development_feedback as bridge
from experiments.ashrae import qualify_semantic_candidate as worker
from experiments.ashrae.context_provider import SuppliedContext
from experiments.ashrae.data import PREPARED_COLUMNS, prepare_table
from experiments.ashrae.run_refinement import parse_args, run


SOURCE = '''import numpy as np
import pandas as pd
def extract_expert_features(frame, *, cache, mode, label_col, exclude_building_id):
    assert "building_id" not in frame
    assert "provided_context" in cache
    if mode == "fit_transform":
        assert label_col in frame
        # Fixture kWh values are deliberately much larger than log1p values.
        assert frame[label_col].max() < 10
        cache["fitted_mean"] = float(frame[label_col].mean())
        cache["n_fit"] = len(frame)
    else:
        assert label_col not in frame
    calendar = cache["provided_context"]["calendar"]
    assert "meter_reading" not in calendar
    return pd.DataFrame({"temperature_departure": frame.air_temperature - cache["fitted_mean"],
                         "fit_support": np.full(len(frame), cache["n_fit"], dtype=float)}, index=frame.index)
'''


def fixture():
    dates = pd.to_datetime(["2016-08-01", "2016-08-02", "2016-08-03", "2016-09-13",
                            "2016-09-15", "2016-09-27", "2016-10-01", "2016-11-10"])
    frame = pd.DataFrame({name: np.ones(len(dates)) for name in PREPARED_COLUMNS})
    frame["timestamp"] = dates
    frame["building_id"] = np.arange(len(dates))
    frame["site_id"] = 0
    frame["primary_use"] = "Office"
    frame["air_temperature"] = np.arange(len(dates)) + 20.
    frame["meter_reading"] = np.arange(len(dates)) * 100. + 100.
    frame["is_holiday_any"] = 0
    return prepare_table(frame)


class DevelopmentFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frame = fixture()
        self.source = self.root / "extractor.py"
        self.source.write_text(SOURCE, encoding="utf-8")
        self.mapping = self.root / "mapping.json"
        self.mapping.write_text(json.dumps([{"expert_id": "expert_01", "feature_indices": {"start": 0, "end": 2},
                                              "feature_names": ["temperature_departure", "fit_support"]}]))
        self.bindings = self.root / "bindings.json"
        self.binding_document = {"schema_version": "ashrae.context_bindings.v1", "bindings": [{
            "kind": "calendar", "format": "dataframe", "columns": ["timestamp", "IsHoliday"],
            "cache_path": ["provided_context", "calendar"]}]}
        self.bindings.write_text(json.dumps(self.binding_document))
        self.context = SuppliedContext.from_frame(self.frame, self.binding_document)
        self.manifest = self.context.save(self.root / "context")
        self.data = self.root / "cohort.parquet"
        self.data.write_bytes(b"metadata-only placeholder: never read as observations")
        self.rows = {"inner_fit": 3, "early_stop": 2, "fit": 5, "score": 3}

    def job(self, **overrides):
        options = dict(candidate_id="candidate_01", extractor=self.source, mapping=self.mapping,
                       context_bindings=self.bindings, context_artifact=self.manifest,
                       data_parquet=self.data, output_dir=self.root / "evaluation", interpreter=Path(sys.executable),
                       expected_rows=self.rows)
        options.update(overrides)
        return bridge.build_job(**options)

    def save_result(self, job, **metric_overrides):
        output = Path(job["output_dir"])
        output.mkdir()
        settings = deepcopy(job["plan"])
        settings.update(status="complete", elapsed_seconds=12.5, rows=self.rows,
                        interpreter=sys.executable, python=job["environment"]["python"],
                        packages=job["environment"]["packages"], columns=job["environment"]["columns"])
        settings["supplied_context"]["manifest"] = {"path": "private copied context", "sha256": "private"}
        metrics = {"rmsle": 0.9, "n_fit": 5, "n_score": 3, "best_iteration": 19,
                   "columns": [*job["environment"]["columns"]["base"], "temperature_departure", "fit_support"], "predictions": [101., 102.],
                   "targets": [999., 888.], "feature_importance": {"bad": 1}}
        metrics.update(metric_overrides)
        (output / "evaluation_settings.json").write_text(json.dumps(settings))
        (output / "feature_mapping.json").write_text(self.mapping.read_text())
        (output / "metrics.json").write_text(json.dumps({"metrics": {"base_plus": metrics}, "new_model_fits": 2,
                                                        "row_errors": ["must never export"]}))
        return output

    def test_plan_uses_development_two_fits_and_creates_no_output(self):
        with patch("pandas.read_parquet", side_effect=AssertionError("planning read cohort")):
            job = self.job()
        self.assertEqual(job["plan"]["evaluation"], "development")
        self.assertEqual(job["plan"]["expected_model_fits"], 2)
        self.assertEqual(job["plan"]["expected_learner_widths"], {"base_plus": 30})
        self.assertEqual(job["plan"]["windows"]["score"], ["2016-09-27T00:00:00", "2016-11-11T00:00:00"])
        self.assertEqual(job["run_command"][-1], "--run")
        self.assertFalse(job["plan"]["export_correction_stats"])
        self.assertNotIn("--export-correction-stats", job["run_command"])
        self.assertFalse(Path(job["output_dir"]).exists())

    def test_real_code_bounded_qualification_enforces_fit_units_and_fresh_state(self):
        job = self.job()
        with patch("lightgbm.train", side_effect=AssertionError("qualification trained")):
            evidence = bridge.qualify_candidate(job, self.frame)
        self.assertEqual(evidence["new_model_fits"], 0)
        self.assertEqual(evidence["stage_rows"]["inner"]["n_fit"], 3)
        self.assertEqual(evidence["stage_rows"]["outer"]["n_fit"], 5)
        self.assertTrue(all(evidence["checks"].values()))
        self.assertEqual(bridge.module2_evidence(computation=evidence)["computation"]["status"], "qualified")

    def test_bounded_qualification_rejects_wrong_mapping_and_context_mutation(self):
        self.mapping.write_text(json.dumps([{"feature_indices": {"start": 0, "end": 2},
                                             "feature_names": ["wrong", "fit_support"]}]))
        with self.assertRaisesRegex(ValueError, "mapping names"):
            bridge.qualify_candidate(self.job(), self.frame)
        self.source.write_text(SOURCE.replace('calendar = cache["provided_context"]["calendar"]',
                                             'calendar = cache["provided_context"]["calendar"]; calendar.iloc[0, 1] = 1'))
        with self.assertRaisesRegex(ValueError, "mutated caller-owned context"):
            bridge.qualify_candidate(self.job(), self.frame)

    def test_saved_aggregate_projection_excludes_all_learner_and_row_fields(self):
        job = self.job()
        output = self.save_result(job)
        outcome = bridge.ingest_result(job, output)
        self.assertEqual(outcome["rmsle"], 0.9)
        self.assertEqual((outcome["n_fit"], outcome["n_dev"]), (5, 3))
        rendered = json.dumps(outcome)
        for forbidden in ("predictions", "targets", "row_errors", "best_iteration", "importance", "columns", "private"):
            self.assertNotIn(forbidden, rendered)
        self.assertEqual(outcome["costs"]["physical_new_learner_fits"], 2)
        incumbent = {**outcome, "candidate_id": "incumbent", "rmsle": 1.0}
        self.assertAlmostEqual(bridge.ingest_result(job, output, incumbent=incumbent)["paired_gain"], 0.1)

    def test_saved_metrics_reject_wrong_split_counts_environment_or_nonfinite_score(self):
        job = self.job()
        output = self.save_result(job)
        path = output / "evaluation_settings.json"
        original = json.loads(path.read_text())
        for key, wrong in (("evaluation", "final"), ("rows", {**self.rows, "score": 999}),
                           ("packages", {})):
            path.write_text(json.dumps({**original, key: wrong}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                bridge.ingest_result(job)
        path.write_text(json.dumps(original))
        metrics = json.loads((output / "metrics.json").read_text())
        metrics["metrics"]["base_plus"]["rmsle"] = float("nan")
        (output / "metrics.json").write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "Invalid aggregate"):
            bridge.ingest_result(job)

    def test_reuse_requires_full_identity_and_rejects_changed_bytes(self):
        job = self.job()
        self.save_result(job)
        same = self.job(candidate_id="candidate_02", output_dir=self.root / "reuse")
        reused = bridge.reusable_result(same, job)
        self.assertEqual(reused["candidate_id"], "candidate_02")
        self.assertEqual(reused["costs"]["physical_new_learner_fits"], 0)
        self.assertEqual(reused["costs"]["learner_fits"], 2)
        different = self.job(extractor_options={})
        self.source.write_text(SOURCE + "\n# changed frozen source\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            bridge.verify_job(different)
        changed = self.job(candidate_id="changed")
        self.assertNotEqual(job["evaluation_id"], changed["evaluation_id"])
        self.assertEqual(job["protocol_id"], changed["protocol_id"])
        self.assertIsNone(bridge.reusable_result(changed, job))

    def test_running_or_failed_attempt_exports_no_error_values_or_fake_score(self):
        job = self.job()
        output = self.save_result(job)
        path = output / "evaluation_settings.json"
        original = json.loads(path.read_text())
        for status in ("failed", "running"):
            path.write_text(json.dumps({**original, "status": status, "error": "target=123; prediction=456"}))
            result = bridge.ingest_result(job)
            self.assertIsNone(result["rmsle"])
            self.assertNotIn("error", result)
            self.assertEqual(result["costs"]["learner_fits_attempted_upper_bound"], 2)
            self.assertIsNone(bridge.reusable_result(job, job))

    def test_composed_source_dependencies_are_pinned_and_affect_fit_reuse_only(self):
        dependency = self.root / "parent_extractor.py"
        dependency.write_text("PARENT_VERSION = 1\n")
        first = self.job(dependency_files=[dependency])
        dependency.write_text("PARENT_VERSION = 2\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            bridge.verify_job(first)
        changed = self.job(dependency_files=[dependency])
        self.assertNotEqual(first["evaluation_id"], changed["evaluation_id"])
        self.assertEqual(first["protocol_id"], changed["protocol_id"])
        self.assertEqual(changed["transform"]["dependencies"][0]["path"], "parent_extractor.py")
        self.assertNotIn("dependencies", self.job()["transform"])

    def test_statistics_only_real_integration_never_trains_or_exports_scores(self):
        job = self.job(stage="statistics")
        args = parse_args(job["run_command"][3:])
        with patch("lightgbm.train", side_effect=AssertionError("statistics trained")):
            result = run(args, loader=lambda _: self.frame)
        self.assertEqual(result["new_model_fits"], 0)
        projected = bridge.distribution_evidence(job["output_dir"])
        self.assertEqual(len(projected["distributions"]), 30)
        self.assertNotIn("rmsle", json.dumps(projected))
        self.assertFalse(list(Path(job["output_dir"]).rglob("*booster*")))
        with self.assertRaisesRegex(ValueError, "Statistics-only"):
            bridge.ingest_result(job)

    def test_fit_statistics_export_reuses_evaluator_outputs_without_additional_fits(self):
        job = self.job(export_feature_statistics=True)
        plain = self.job(candidate_id="plain", output_dir=self.root / "plain")
        self.assertTrue(job["plan"]["export_correction_stats"])
        self.assertIn("--export-correction-stats", job["run_command"])
        self.assertEqual(job["plan"]["expected_model_fits"], 2)
        self.assertNotEqual(job["evaluation_id"], plain["evaluation_id"])
        args = parse_args(job["run_command"][3:])

        def fake_fit(frame, **options):
            # Only the learner is replaced. Real generated code/context, target
            # units, saved mapping and distribution export remain integrated.
            from experiments.ashrae.evaluation import _extract_stage, _target_log1p
            fit, score = frame.loc[options["fit"]], frame.loc[options["score"]]
            _, additions = _extract_stage(fit, score, options["extractor"], options["extractor_columns"],
                                         _target_log1p(fit), options["extractor_fit_target"])
            self.assertTrue(options["return_score_features"])
            return {"metrics": {"base_plus": {"rmsle": 0.9, "n_fit": len(fit), "n_score": len(score),
                    "best_iteration": 1, "columns": [*options["base_columns"], *additions.columns]}},
                    "score_base": score.loc[:, options["base_columns"]], "score_additions": additions}

        with patch("experiments.ashrae.run_refinement.evaluate_fold", side_effect=fake_fit) as learner, \
             patch("lightgbm.train", side_effect=AssertionError("fixture trained a learner")):
            result = run(args, loader=lambda _: self.frame)
        self.assertEqual(learner.call_count, 1)
        self.assertEqual(result["correction_stats"]["n_samples"], 3)
        self.assertEqual(len(bridge.distribution_evidence(job["output_dir"])["distributions"]), 30)
        self.assertEqual(bridge.ingest_result(job)["rmsle"], 0.9)
        path = Path(job["output_dir"]) / "evaluation_settings.json"
        settings = json.loads(path.read_text())
        settings["export_correction_stats"] = False
        path.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "export_correction_stats"):
            bridge.ingest_result(job)

    def test_module2_rejects_outcomes_and_nested_score_smuggling(self):
        with self.assertRaises(ValueError):
            bridge.module2_evidence(computation={"rmsle": 0.1})
        with self.assertRaises(ValueError):
            bridge.module2_evidence(distributions=[{"feature": "x", "view": "additions", "rmsle": 0.1}])
        payload = {"schema_version": "ashrae.computation_evidence.v1", "candidate_id": "c",
                   "status": "qualified", "feature_count": 2, "new_model_fits": 0, "checks": {},
                   "stage_rows": {"outer": {"n_fit": 5, "n_predict": 3, "rmsle": 0.1}}}
        with self.assertRaisesRegex(ValueError, "sample counts"):
            bridge.module2_evidence(computation=payload)

    def test_worker_selects_reproducible_rows_across_all_stages(self):
        path = self.root / "bounded.parquet"
        # Add a final-fold row: bounded development qualification must omit it.
        frame = self.frame.copy()
        extra = frame.iloc[[-1]].copy()
        extra["timestamp"] = pd.Timestamp("2016-11-20")
        pd.concat([frame, extra], ignore_index=True).to_parquet(path, index=False)
        left, selection = worker.select_bounded_frame(path, max_rows=6)
        right, second = worker.select_bounded_frame(path, max_rows=6)
        pd.testing.assert_frame_equal(left, right)
        self.assertEqual(selection, second)
        self.assertEqual(selection["selected_rows"], 6)
        self.assertEqual(selection["stage_rows"], {"inner_fit": 2, "early_stop": 2, "fit": 4, "score": 2})
        self.assertLess(left.timestamp.max(), pd.Timestamp("2016-11-11"))

    def test_worker_rejects_large_fixture_metadata_before_loading(self):
        path = self.root / "large.parquet"
        path.write_bytes(b"metadata inspected by bounded mock")
        with patch("pyarrow.parquet.ParquetFile") as metadata, patch("pandas.read_parquet") as read:
            metadata.return_value.metadata.num_rows = 50001
            with self.assertRaisesRegex(ValueError, "50000-row"):
                worker.select_bounded_frame(path)
            read.assert_not_called()
        with self.assertRaisesRegex(ValueError, "one explicit"):
            worker.select_bounded_frame(self.root)

    def test_worker_writes_only_aggregate_receipts_and_distributions_without_fits(self):
        job = self.job()
        job_path = self.root / "job.json"
        job_path.write_text(json.dumps(job))
        path = self.root / "bounded.parquet"
        self.frame.to_parquet(path, index=False)
        output = self.root / "qualification"
        with patch("lightgbm.train", side_effect=AssertionError("worker trained")):
            receipt = worker.run_qualification(job_path=job_path, fixture=path, output_dir=output,
                                              max_rows=6, export_distributions=True)
        self.assertEqual(receipt["status"], "qualified")
        self.assertEqual(receipt["new_model_fits"], 0)
        self.assertEqual(receipt["distribution_sample_count"], 2)
        self.assertTrue(receipt["extra_checks"]["batch_composition_invariant"])
        self.assertEqual(receipt["extra_check_helper"]["symbol"], "check_batch_composition")
        construction = json.loads((output / "construction_evidence.json").read_text())
        self.assertEqual(len(construction["distributions"]), 30)
        for forbidden in ("meter_reading", "predictions", "residual", "rmsle", "booster"):
            self.assertNotIn(forbidden, json.dumps(construction))
        self.assertEqual(list(output.rglob("*.parquet")), [])
        with self.assertRaises(FileExistsError):
            worker.run_qualification(job_path=job_path, fixture=path, output_dir=output)

    def test_worker_rejects_query_group_reference_that_passes_order_reversal(self):
        # Group means of the current query are order invariant, but a split batch
        # silently changes the reference. The pre-existing bridge misses this.
        self.source.write_text(SOURCE.replace(
            'frame.air_temperature - cache["fitted_mean"]',
            'frame.air_temperature - frame.groupby("primary_use").air_temperature.transform("mean")'))
        job = self.job()
        self.assertEqual(bridge.qualify_candidate(job, self.frame)["status"], "qualified")
        job_path = self.root / "bad_batch_job.json"
        job_path.write_text(json.dumps(job))
        path = self.root / "bounded.parquet"
        self.frame.to_parquet(path, index=False)
        output = self.root / "batch_composition_failure"
        with patch("lightgbm.train", side_effect=AssertionError("batch check trained")), \
             self.assertRaisesRegex(worker.BatchCompositionError, "query-batch composition"):
            worker.run_qualification(job_path=job_path, fixture=path, output_dir=output)
        receipt = json.loads((output / "qualification_receipt.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertFalse(receipt["extra_checks"]["batch_composition_invariant"])
        self.assertEqual(receipt["error_type"], "BatchCompositionError")
        self.assertFalse((output / "computation_evidence.json").exists())
        self.assertNotIn("meter_reading", json.dumps(receipt))



if __name__ == "__main__":
    unittest.main()

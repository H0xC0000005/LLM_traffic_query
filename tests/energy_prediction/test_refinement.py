"""Bounded synthetic checks for diagnostic plumbing, not ASHRAE results."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from experiments.ashrae import refinement_variants as variants
from experiments.ashrae.correction import _verify_mapping
from experiments.ashrae.data import BASE_COLUMNS, PREPARED_COLUMNS, feature_views, fold_masks, prepare_table
from experiments.ashrae.evaluation import DEFAULT_LEARNER, _extract_stage, _target_log1p, evaluate_fold
from experiments.ashrae.refinement_evidence import DiagnosticEvidence
from experiments.ashrae.run_refinement import parse_args, run


def fixture() -> pd.DataFrame:
    timestamps = pd.date_range("2016-08-29", "2016-10-07", freq="h", inclusive="left").repeat(2)
    n = len(timestamps)
    frame = pd.DataFrame({name: np.zeros(n) for name in PREPARED_COLUMNS})
    frame["timestamp"] = timestamps
    frame["site_id"] = np.tile([0, 1], n // 2)
    frame["building_id"] = frame["site_id"]
    frame["meter"] = np.zeros(n, dtype=np.int8)
    frame["primary_use"] = "Office"
    frame["air_temperature"] = 17 + 10 * np.sin(np.arange(n) // 2 / 17.0) + frame["site_id"]
    frame["dew_temperature"] = frame["air_temperature"] - 6
    frame["sea_level_pressure"] = 1013.0
    frame["wind_speed"] = 3.0
    frame["cloud_coverage"] = 2.0
    frame["square_feet"] = 10000.0
    frame["year_built"] = 1980.0
    frame["floor_count"] = 3.0
    frame["is_holiday_any"] = timestamps.normalize().isin(pd.to_datetime(["2016-09-26", "2016-09-29"])).astype(np.int8)
    frame["is_weekend"] = timestamps.dayofweek >= 5
    frame["dayofweek"] = timestamps.dayofweek
    frame["hour_sin"] = np.sin(timestamps.hour * np.pi / 12)
    frame["hour_cos"] = np.cos(timestamps.hour * np.pi / 12)
    frame["meter_reading"] = (40 + frame["air_temperature"] ** 2 + np.arange(n) % 7).astype(np.float64)
    return prepare_table(frame)


def extracts(extractor, frame, *, cache=None):
    masks = fold_masks(frame, evaluation="development")
    fit = frame.loc[masks["fit"]].reset_index(drop=True)
    score = frame.loc[masks["score"]].reset_index(drop=True)
    _, _, admitted = feature_views(frame)
    if extractor.condition.startswith("L") and extractor.legacy_input_view == "historical":
        admitted = [name for name in PREPARED_COLUMNS if name not in {"building_id", "meter_reading"}]
    fit_input = fit.loc[:, admitted].assign(meter_reading=fit["meter_reading"])
    score_input = score.loc[:, admitted]
    state = {} if cache is None else cache
    fit_output = extractor(fit_input, cache=state, mode="fit_transform")
    score_output = extractor(score_input, cache=state, mode="transform")
    return fit_output, score_output, state, fit_input, score_input


class RefinementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()

    def test_s0_is_exact_archived_binding(self):
        current = variants.VariantExtractor("S0")
        fit_now, score_now, _, fit_input, score_input = extracts(current, self.frame)
        adapter = variants.ROOT / "temp_content/milestones/m2_replay_fixture/sol_high_092731_ashrae_adapter.py"
        spec = importlib.util.spec_from_file_location("sol_delivered_binding_fixture", adapter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cache = {}
        fit_input = fit_input.assign(meter_reading=np.log1p(fit_input["meter_reading"]).astype(np.float32))
        fit_old = module.extract_expert_features(fit_input, cache=cache, fit=True)
        score_old = module.extract_expert_features(score_input, cache=cache, fit=False)
        assert_frame_equal(fit_now, fit_old, check_exact=True)
        assert_frame_equal(score_now, score_old, check_exact=True)

    def test_calendar_repair_only_changes_adjacency(self):
        original = variants.VariantExtractor("S0")
        repaired = variants.VariantExtractor("S-calendar")
        repaired.bind_calendar_context(self.frame)
        fit_old, score_old, _, _, score_input = extracts(original, self.frame)
        fit_new, score_new, _, _, _ = extracts(repaired, self.frame)
        assert_frame_equal(fit_old, fit_new, check_exact=True)
        assert_frame_equal(score_old.iloc[:, 4:], score_new.iloc[:, 4:], check_exact=True)
        friday = score_input["timestamp"].dt.normalize().eq(pd.Timestamp("2016-09-30"))
        self.assertTrue(score_new.loc[friday, "friday_holiday_bridge"].eq(1).all())
        self.assertTrue(score_old.loc[friday, "friday_holiday_bridge_unknown"].eq(1).all())

    def test_calendar_context_is_fixed_across_chunks_and_reordering(self):
        repaired = variants.VariantExtractor("S-calendar")
        repaired.bind_calendar_context(self.frame)
        _, full, _, fit_input, score_input = extracts(repaired, self.frame)
        cache = {}
        repaired(fit_input, cache=cache, mode="fit_transform")
        parts = []
        for ids in np.array_split(np.arange(len(score_input)), 3):
            subset = score_input.iloc[ids]
            parts.append(repaired(subset, cache=deepcopy(cache), mode="transform").iloc[:, :4])
        assert_frame_equal(full.iloc[:, :4], pd.concat(parts), check_exact=True)
        reordered = score_input.sample(frac=1, random_state=29)
        output = repaired(reordered, cache=deepcopy(cache), mode="transform").sort_index()
        assert_frame_equal(full.iloc[:, :4], output.iloc[:, :4], check_exact=True)

    def test_calendar_conflicts_and_future_events_remain_bounded(self):
        context = pd.DataFrame({"site_id": [0, 0, 0], "timestamp": pd.to_datetime(["2016-09-29 01:00", "2016-09-29 20:00", "2016-10-05 00:00"]), "IsHoliday": [1, 0, 1]})
        evidence = variants.calendar_evidence(context)
        zero, one = evidence[(0, pd.Timestamp("2016-09-29").date(), False)]
        self.assertEqual(one, pd.Timestamp("2016-09-29 01:00").value)
        self.assertEqual(zero, pd.Timestamp("2016-09-29 20:00").value)
        repaired = variants.VariantExtractor("S-calendar")
        with self.assertRaisesRegex(ValueError, "explicit target-free"):
            extracts(repaired, self.frame)
        repaired.bind_calendar_context(self.frame)
        _, reference, _, _, score_input = extracts(repaired, self.frame)
        friday = score_input["timestamp"].dt.normalize().eq(pd.Timestamp("2016-09-30"))
        # An absent prior date stays unknown; the repair cannot invent evidence.
        missing_day = self.frame["timestamp"].dt.normalize().eq(pd.Timestamp("2016-09-29"))
        repaired.bind_calendar_context(self.frame.loc[~missing_day])
        _, missing, _, _, _ = extracts(repaired, self.frame)
        self.assertTrue(missing.loc[friday, "friday_holiday_bridge_unknown"].eq(1).all())
        # Both zero and one flags for yesterday remain an explicit conflict.
        conflicting = self.frame.loc[missing_day].copy()
        conflicting["IsHoliday"] = 0
        repaired.bind_calendar_context(pd.concat([self.frame, conflicting], ignore_index=True))
        _, conflict, _, _, _ = extracts(repaired, self.frame)
        self.assertTrue(conflict.loc[friday, "friday_holiday_bridge_unknown"].eq(1).all())
        # Calendar events after a query's origin cannot change its adjacency.
        future_changed = self.frame.copy()
        future_changed.loc[future_changed["timestamp"].ge("2016-10-01"), "IsHoliday"] = 1
        repaired.bind_calendar_context(future_changed)
        _, future, _, _, _ = extracts(repaired, self.frame)
        assert_frame_equal(reference.loc[friday].iloc[:, :4], future.loc[friday].iloc[:, :4], check_exact=True)
        # Perturbing score targets cannot change the bound context or features.
        perturbed = self.frame.copy()
        perturbed.loc[perturbed["timestamp"].ge("2016-09-27"), "meter_reading"] *= 7
        repaired.bind_calendar_context(perturbed)
        _, changed_targets, _, _, _ = extracts(repaired, perturbed)
        assert_frame_equal(reference, changed_targets, check_exact=True)

    def test_drop_conditions_keep_identical_surviving_features_and_valid_mapping(self):
        _, original, _, _, _ = extracts(variants.VariantExtractor("S0"), self.frame)
        _, dropped, _, _, _ = extracts(variants.VariantExtractor("S-no-adjacency"), self.frame)
        assert_frame_equal(original.iloc[:, 4:], dropped, check_exact=True)
        repaired = variants.VariantExtractor("S-calendar")
        repaired.bind_calendar_context(self.frame)
        dropped_repaired = variants.VariantExtractor("S-calendar-no-sameday")
        dropped_repaired.bind_calendar_context(self.frame)
        _, original, _, _, _ = extracts(repaired, self.frame)
        _, dropped, _, _, _ = extracts(dropped_repaired, self.frame)
        assert_frame_equal(original.iloc[:, :12], dropped, check_exact=True)
        for condition in variants.CONDITIONS[1:]:
            mapping = variants.mapping_for(condition)
            columns = [name for block in mapping for name in block["feature_names"]]
            _verify_mapping(json.dumps(mapping).encode(), columns)

    def test_component_units_and_cache_are_separate(self):
        condition = variants.VariantExtractor("T-plus-BP")
        observed = []

        def component_loader(path):
            def invoke(frame, *, cache, **options):
                observed.append((path, cache, frame.get("meter_reading"), options))
                cache["seen"] = True
                mapping = variants.mapping_for("T" if path == variants.TERRA_SOURCE else "L-full")
                names = [name for block in mapping for name in block["feature_names"]]
                return pd.DataFrame(0.0, index=frame.index, columns=names)
            return invoke

        with patch.object(variants, "_load", side_effect=component_loader):
            _, _, _, fit_input, _ = extracts(condition, self.frame)
        self.assertIsNot(observed[0][1], observed[1][1])
        np.testing.assert_array_equal(observed[0][2], np.log1p(fit_input["meter_reading"]).astype(np.float32))
        np.testing.assert_array_equal(observed[1][2], fit_input["meter_reading"])
        self.assertIsNone(observed[2][2])
        self.assertIsNone(observed[3][2])
        self.assertIs(observed[0][1], observed[2][1])
        self.assertEqual({name: observed[0][3][name] for name in variants.TERRA_OPTIONS}, variants.TERRA_OPTIONS)

    def test_actual_legacy_subtraction_and_transfer_match_original_bp(self):
        fit_full, score_full, _, fit_input, score_input = extracts(variants.VariantExtractor("L-full"), self.frame)
        cache = {}
        legacy = variants._load(variants.LEGACY_SOURCE)
        assert_frame_equal(fit_full, legacy(fit_input, cache=cache, bp_random_state=42), check_exact=True)
        assert_frame_equal(score_full, legacy(score_input, cache=cache, bp_random_state=42), check_exact=True)
        fit_drop, score_drop, _, _, _ = extracts(variants.VariantExtractor("L-no-BP"), self.frame)
        assert_frame_equal(fit_full.iloc[:, :12], fit_drop, check_exact=True)
        assert_frame_equal(score_full.iloc[:, :12], score_drop, check_exact=True)
        fit_plus, score_plus, _, _, _ = extracts(variants.VariantExtractor("T-plus-BP"), self.frame)
        assert_frame_equal(fit_plus.loc[:, list(variants.BP_COLUMNS)], fit_full.loc[:, list(variants.BP_COLUMNS)], check_exact=True)
        assert_frame_equal(score_plus.loc[:, list(variants.BP_COLUMNS)], score_full.loc[:, list(variants.BP_COLUMNS)], check_exact=True)
        fit_t, score_t, _, _, _ = extracts(variants.VariantExtractor("T"), self.frame)
        assert_frame_equal(fit_plus.iloc[:, :14], fit_t, check_exact=True)
        assert_frame_equal(score_plus.iloc[:, :14], score_t, check_exact=True)

    def test_legacy_input_bridge_detects_calendar_difference_but_preserves_bp(self):
        fit_full, score_full, _, _, _ = extracts(variants.VariantExtractor("L-full", legacy_input_view="historical"), self.frame)
        fit_raw, score_raw, _, _, _ = extracts(variants.VariantExtractor("L-full", legacy_input_view="common"), self.frame)
        self.assertFalse(fit_full.equals(fit_raw))
        self.assertFalse(score_full.equals(score_raw))
        assert_frame_equal(fit_full.loc[:, list(variants.BP_COLUMNS)], fit_raw.loc[:, list(variants.BP_COLUMNS)], check_exact=True)
        assert_frame_equal(score_full.loc[:, list(variants.BP_COLUMNS)], score_raw.loc[:, list(variants.BP_COLUMNS)], check_exact=True)

    def test_predict_target_rejected_and_inner_outer_cache_fresh(self):
        condition = variants.VariantExtractor("S0")
        fit, score, _, _, score_input = extracts(condition, self.frame)
        with self.assertRaisesRegex(ValueError, "must not contain targets"):
            condition(score_input.assign(meter_reading=0), cache={}, mode="transform")
        calls = []

        def spy(frame, *, cache, mode, **options):
            calls.append((cache, mode, "meter_reading" in frame))
            return pd.DataFrame({"x": frame["air_temperature"]}, index=frame.index)

        masks = fold_masks(self.frame, evaluation="development")
        admitted = feature_views(self.frame)[2]
        for fit_mask, score_mask in [(masks["inner_fit"], masks["early_stop"]), (masks["fit"], masks["score"])]:
            fit_frame = self.frame.loc[fit_mask]
            _extract_stage(fit_frame, self.frame.loc[score_mask], spy, admitted, _target_log1p(fit_frame), "kwh")
        self.assertIs(calls[0][0], calls[1][0])
        self.assertIs(calls[2][0], calls[3][0])
        self.assertIsNot(calls[0][0], calls[2][0])
        self.assertEqual([item[2] for item in calls], [True, False, True, False])

    def test_plan_does_not_load_or_create_run_and_statistics_never_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "fixture.txt"
            data.write_text("No observations here. Test loader supplies a bounded synthetic fixture.")
            output = root / "run"
            planned = parse_args(["--condition", "S-calendar", "--data-parquet", str(data), "--output-dir", str(output), "--statistics-only", "--plan"])
            plan = run(planned, loader=lambda _: self.fail("Plan loaded data"))
            self.assertEqual(plan["expected_model_fits"], 0)
            self.assertFalse(output.exists())
            args = parse_args(["--condition", "S-calendar", "--data-parquet", str(data), "--output-dir", str(output), "--statistics-only", "--run"])
            with patch("lightgbm.train", side_effect=AssertionError("Statistics-only called training")):
                result = run(args, loader=lambda _: self.frame)
            self.assertEqual(result["new_model_fits"], 0)
            self.assertEqual(result["correction_stats"]["n_samples"], int(fold_masks(self.frame, evaluation="development")["score"].sum()))
            self.assertTrue((output / "expert_stats.csv").exists())
            self.assertFalse(list(output.rglob("*booster*")))
            manifest = json.loads((output / "feature_stats_manifest.json").read_text())
            self.assertEqual(len(manifest["baseline_features"]), 28)
            self.assertEqual(len(manifest["expert_features"]), 15)

    def test_optional_evidence_does_not_change_fits(self):
        import lightgbm as lgb
        masks = fold_masks(self.frame, evaluation="development")
        raw, base, admitted = feature_views(self.frame)
        settings = {**DEFAULT_LEARNER, "num_threads": 1, "n_estimators": 12, "min_data_in_leaf": 8, "early_stopping_rounds": 3}
        options = dict(**masks, raw_columns=raw, base_columns=base, learner=settings, arms=["base"])
        predictions = []
        original_predict = lgb.Booster.predict

        def capture_predict(booster, *args, **kwargs):
            values = original_predict(booster, *args, **kwargs)
            predictions.append(values.copy())
            return values

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(lgb.Booster, "predict", new=capture_predict):
                normal = evaluate_fold(self.frame, **options)
                instrumented = evaluate_fold(self.frame, **options, observer=DiagnosticEvidence(Path(directory)))
            self.assertEqual(normal, instrumented)
            np.testing.assert_array_equal(predictions[0], predictions[1])
            lines = (Path(directory) / "inner_base_learning_curve.jsonl").read_text().splitlines()
            self.assertIn("training:rmse", json.loads(lines[0]))
            self.assertTrue((Path(directory) / "outer_base_predictions.parquet").exists())
            self.assertTrue((Path(directory) / "outer_base_booster.txt").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

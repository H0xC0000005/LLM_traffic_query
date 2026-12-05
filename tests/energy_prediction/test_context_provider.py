"""Caller-context identity and information-boundary checks, without cohort fits."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from experiments.ashrae.context_provider import (
    SuppliedContext, ContextBoundExtractor, frame_digest, parquet_batches, validate_bindings,
)


def binding(kind="calendar", columns=None, path=None):
    return {"schema_version": "ashrae.context_bindings.v1", "bindings": [{
        "expert_id": "expert_01", "name": "independent_calendar_context", "kind": kind,
        "columns": columns or ["timestamp", "IsHoliday"], "format": "dataframe",
        "cache_path": path or ["expert_01.holiday.v1", "calendar_context"],
    }]}


def source():
    return pd.DataFrame({"site_id": [0, 0, 0, 0],
                         "timestamp": pd.to_datetime(["2016-09-26 00:00", "2016-09-26 01:00", "2016-09-27 00:00", "2016-09-27 01:00"]),
                         "IsHoliday": [1, 1, 0, 0], "air_temperature": [20., 20., 22., 22.],
                         "meter_reading": [10., 20., 30., 40.], "building_id": [1, 2, 1, 2]})


class ContextTests(unittest.TestCase):
    def test_target_and_source_order_do_not_change_materialized_context(self):
        a = SuppliedContext.from_frame(source(), binding(), chunk_rows=1)
        changed = source().sample(frac=1, random_state=155)
        changed["meter_reading"] *= 1e9
        changed["building_id"] += 500
        b = SuppliedContext.from_frame(changed, binding(), chunk_rows=3)
        assert_frame_equal(next(iter(a.tables.values())), next(iter(b.tables.values())))
        self.assertEqual(len(next(iter(a.tables.values()))), 2)
        self.assertEqual(a.receipt["source_columns"], ["IsHoliday", "timestamp"])

    def test_literal_dotted_path_separate_stages_and_immutable_provider(self):
        spec = binding()
        context = SuppliedContext.from_frame(source(), spec)
        left, right = {}, {}
        context.bind(left, spec)
        context.bind(right, spec)
        self.assertIn("expert_01.holiday.v1", left)
        self.assertNotIn("expert_01", left)
        left["expert_01.holiday.v1"]["calendar_context"].iloc[0, 1] = 0
        self.assertEqual(right["expert_01.holiday.v1"]["calendar_context"].iloc[0, 1], 1)
        with self.assertRaisesRegex(ValueError, "mutated"):
            context.verify_bindings(left, spec)

    def test_shared_path_with_reordered_column_declarations(self):
        spec = binding()
        second = deepcopy(spec["bindings"][0])
        second["expert_id"] = "expert_02"
        second["columns"].reverse()
        spec["bindings"].append(second)
        context = SuppliedContext.from_frame(source(), spec)
        cache = {}
        context.bind(cache, spec)
        context.verify_bindings(cache, spec)
        self.assertEqual(list(cache["expert_01.holiday.v1"]["calendar_context"]), ["timestamp", "IsHoliday"])

    def test_labels_unresolved_bindings_and_conflicting_paths_rejected(self):
        for name in ("meter_reading", "building_id", "score"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_bindings(binding(columns=["timestamp", "IsHoliday", name]))
        bad = binding()
        bad["unresolved"] = [{"name": "unknown context"}]
        with self.assertRaises(ValueError):
            validate_bindings(bad)
        bad = binding()
        child = deepcopy(bad["bindings"][0]); child["cache_path"].append("child")
        bad["bindings"].append(child)
        with self.assertRaises(ValueError):
            validate_bindings(bad)

    def test_conflicting_calendar_evidence_is_retained(self):
        frame = source()
        frame.loc[1, "IsHoliday"] = 0
        context = SuppliedContext.from_frame(frame, binding(), chunk_rows=1)
        self.assertEqual(len(next(iter(context.tables.values()))), 3)
        self.assertEqual(next(iter(context.receipt["tables"].values()))["conflicting_calendar_keys_preserved"], 1)

    def test_weather_preserves_missingness_and_rejects_conflicting_values(self):
        spec = binding("weather", ["site_id", "timestamp", "air_temperature"])
        frame = source()
        frame.loc[0, "air_temperature"] = np.nan
        frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]
        context = SuppliedContext.from_frame(frame, spec, chunk_rows=1)
        self.assertEqual(next(iter(context.tables.values())).iloc[0].air_temperature, 20.)
        frame.loc[0, "air_temperature"] = 25.
        with self.assertRaisesRegex(ValueError, "Conflicting supplied weather"):
            SuppliedContext.from_frame(frame, spec, chunk_rows=2)

    def test_artifact_roundtrip_and_tamper(self):
        context = SuppliedContext.from_frame(source(), binding())
        with TemporaryDirectory() as tmp:
            manifest = context.save(Path(tmp) / "context")
            restored = SuppliedContext.load(manifest)
            self.assertEqual(restored.receipt["tables"], context.load(manifest).receipt["tables"])
            table = next(iter(restored.tables.values()))
            assert_frame_equal(table, next(iter(context.tables.values())))
            path = manifest.parent / "context-000.parquet"
            path.write_bytes(path.read_bytes() + b"tampered")
            with self.assertRaises(ValueError):
                SuppliedContext.load(manifest)

    def test_parquet_projection_reads_no_target_or_identity(self):
        with TemporaryDirectory() as tmp:
            frame = source().rename(columns={"IsHoliday": "is_holiday_any"})
            path = Path(tmp) / "source.parquet"
            frame.to_parquet(path, index=False)
            batches = list(parquet_batches(path, binding(), batch_rows=2))
            self.assertEqual(set(batches[0].columns), {"timestamp", "IsHoliday"})
            context = SuppliedContext.from_batches(batches, binding())
            self.assertEqual(context.receipt["source_rows_consumed"], 4)

    def test_artifact_rejects_forbidden_or_inconsistent_provenance(self):
        context = SuppliedContext.from_frame(source(), binding())
        with TemporaryDirectory() as tmp:
            manifest = context.save(Path(tmp) / "context")
            original = json.loads(manifest.read_text())
            variants = []
            changed = deepcopy(original); changed["target_values_consumed"] = True; variants.append(changed)
            changed = deepcopy(original); del changed["target_values_consumed"]; variants.append(changed)
            changed = deepcopy(original); changed["source_columns"].append("meter_reading"); variants.append(changed)
            changed = deepcopy(original); next(iter(changed["tables"].values()))["kind"] = "weather"; variants.append(changed)
            for changed in variants:
                with self.subTest(document=changed), self.assertRaises(ValueError):
                    manifest.write_text(json.dumps(changed))
                    SuppliedContext.load(manifest)

    def test_wrapper_supplies_context_before_fit_and_detects_mutation(self):
        spec = binding()
        context = SuppliedContext.from_frame(source(), spec)
        seen = []
        def extractor(frame, *, cache, mode, **kwargs):
            table = cache["expert_01.holiday.v1"]["calendar_context"]
            seen.append((mode, frame_digest(table)))
            return pd.DataFrame({"out": np.ones(len(frame))}, index=frame.index)
        wrapped = ContextBoundExtractor(extractor, context, spec)
        cache = {}
        wrapped(source().iloc[:2], cache=cache, mode="fit_transform")
        wrapped(source().iloc[2:], cache=cache, mode="transform")
        self.assertEqual(seen[0][1], seen[1][1])
        def mutator(frame, *, cache, mode, **kwargs):
            cache["expert_01.holiday.v1"]["calendar_context"].iloc[0, 1] = 0
            return pd.DataFrame({"out": np.ones(len(frame))}, index=frame.index)
        with self.assertRaisesRegex(ValueError, "mutated"):
            ContextBoundExtractor(mutator, context, spec)(source(), cache={}, mode="fit_transform")


if __name__ == "__main__":
    unittest.main()

"""Tiny target-free shard checks; never scan the real cohort or fit a learner."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.ashrae import prepare_semantic_observations as m


class SemanticObservationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "shards"
        self.source.mkdir()
        dates = list(pd.date_range("2016-01-01", periods=60, freq="h"))
        dates += list(pd.date_range("2016-09-14", periods=10, freq="h"))
        dates += list(pd.date_range("2016-10-01", periods=3, freq="h"))
        dates += [pd.Timestamp("2015-12-31T23:00:00"), pd.Timestamp("2016-11-11T00:00:00")]
        self.frame = pd.DataFrame({name:np.ones(len(dates)) for name in m.SOURCE_COLUMNS})
        self.frame["timestamp"] = dates
        self.frame["primary_use"] = ["Common"]*60 + ["Other"]*10 + ["Rare"]*3 + ["Outside"]*2
        self.frame["meter"] = [0]*60 + [1]*10 + [3]*3 + [2]*2
        self.frame["site_id"] = 0
        self.frame["is_holiday_any"] = 0
        self.frame["year_built"] = 2010
        self.frame["floor_count"] = 2
        self.frame["meter_reading"] = 987654321.0
        self.frame["building_id"] = np.arange(len(dates))
        self.frame["row_id"] = np.arange(len(dates)) + 100000
        self.write()

    def write(self):
        self.frame.iloc[:40].to_parquet(self.source / "a.parquet", index=False, row_group_size=7)
        self.frame.iloc[40:].to_parquet(self.source / "b.parquet", index=False, row_group_size=7)

    def prepare(self, name, **kwargs):
        return m.prepare(self.source, self.root / name, expected_file_count=2, max_rows=12, **kwargs)

    def test_projection_filter_and_rare_strata_are_explicit(self):
        dataset_factory = m.ds.dataset
        calls = []
        def wrapped(*args, **kwargs):
            dataset = dataset_factory(*args, **kwargs)
            class AuditedDataset:
                schema = dataset.schema
                def scanner(self, **options):
                    calls.append(options)
                    self_test.assertEqual(options["columns"], list(m.SOURCE_COLUMNS))
                    self_test.assertTrue(set(options["columns"]).isdisjoint(m.FORBIDDEN))
                    self_test.assertIs(options["use_threads"], False)
                    self_test.assertIsNotNone(options["filter"])
                    return dataset.scanner(**options)
            return AuditedDataset()
        self_test = self
        with patch.object(m.ds, "dataset", side_effect=wrapped):
            result = self.prepare("first", batch_size=2)
        sample = pd.read_parquet(result["sample"]["path"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(sample), list(m.SOURCE_COLUMNS))
        self.assertEqual(len(sample), 12)
        self.assertTrue(sample.timestamp.ge(m.START).all() and sample.timestamp.lt(m.END).all())
        self.assertEqual((sample.primary_use == "Rare").sum(), 3)
        self.assertGreaterEqual((sample.primary_use == "Common").sum(), 4)
        self.assertGreaterEqual((sample.primary_use == "Other").sum(), 4)
        self.assertEqual(result["source_rows_from_metadata"], 75)
        self.assertEqual(result["scanned_rows"], 73)
        self.assertEqual(result["eligible_rows"], 73)
        self.assertLessEqual(result["largest_returned_batch"], 2)
        self.assertEqual(result["stratum_count"], 3)
        self.assertFalse(result["target_values_read"])
        self.assertFalse(result["building_identity_read"])
        self.assertIn("not an unbiased", result["scope"])

    def test_batch_size_and_forbidden_values_cannot_change_the_sample(self):
        first = self.prepare("one", batch_size=2)
        second = self.prepare("two", batch_size=17)
        assert_frame_equal(pd.read_parquet(first["sample"]["path"]), pd.read_parquet(second["sample"]["path"]))
        self.assertEqual(first["sample"]["sha256"], second["sample"]["sha256"])
        self.frame["meter_reading"] = -999.0
        self.frame["building_id"] += 90000
        self.frame["row_id"] *= 1000
        self.write()
        changed = self.prepare("three", batch_size=9)
        self.assertEqual(first["sample"]["sha256"], changed["sample"]["sha256"])

    def test_aliases_match_the_existing_calendar_semantics(self):
        result = self.prepare("aliases", batch_size=11, include_aliases=True)
        sample = pd.read_parquet(result["sample"]["path"])
        self.assertEqual(list(sample), [*m.SOURCE_COLUMNS, *m.ALIASES])
        self.assertTrue(sample.day.equals(sample.timestamp.dt.day.astype("int8")))
        self.assertTrue(sample.hour.equals(sample.timestamp.dt.hour.astype("int8")))
        self.assertTrue(sample.weekday.equals(sample.timestamp.dt.weekday.astype("int8")))
        self.assertTrue(sample.IsHoliday.equals(sample.is_holiday_any))
        self.assertTrue(sample.is_day_off_or_holiday.equals(sample.weekday.ge(5) | sample.IsHoliday.eq(1)))
        self.assertTrue(sample.year_built_cat.equals(sample.year_built))

    def test_plan_does_not_scan_and_impossible_quota_or_overwrite_fails(self):
        with patch.object(m.ds, "dataset", side_effect=AssertionError("Plan must not scan values")):
            result = m.plan(self.source, expected_file_count=2, max_rows=12)
        self.assertFalse(result["field_values_read"])
        self.assertFalse((self.root / "plan").exists())
        with self.assertRaisesRegex(ValueError, "minimum exceeds"):
            m.prepare(self.source, self.root / "too-small", expected_file_count=2, max_rows=4)
        self.assertFalse((self.root / "too-small").exists())
        self.prepare("existing")
        with self.assertRaises(FileExistsError):
            self.prepare("existing")

    def test_hive_partition_keys_are_projected_without_reading_identity(self):
        hive = self.root / "hive"
        pq.write_to_dataset(pa.Table.from_pandas(self.frame, preserve_index=False), root_path=hive,
                            partition_cols=["site_id", "meter"])
        result = m.prepare(hive, self.root / "hive_sample", expected_file_count=4, max_rows=12, batch_size=3)
        sample = pd.read_parquet(result["sample"]["path"])
        self.assertEqual(set(sample.meter), {0,1,3})
        self.assertEqual(set(sample.site_id), {0})
        self.assertEqual((sample.primary_use == "Rare").sum(), 3)
        self.assertTrue(set(sample).isdisjoint(m.FORBIDDEN))


if __name__ == "__main__":
    unittest.main()

"""Bounded synthetic probe checks; no API, learner or real cohort/context read."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ashrae import semantic_probe as probe
from experiments.ashrae.context_provider import SuppliedContext
from experiments.ashrae.data import EXTRACTOR_COLUMNS, OBSERVATION_COLUMNS


GOOD = '''import numpy as np
def observe(frame, context):
    return {"temperature_support": frame["air_temperature"].notna().astype(float),
            "thermal_difference": frame["air_temperature"] - frame["dew_temperature"],
            "calendar_share": np.repeat(context["calendar"]["IsHoliday"].mean(), len(frame))}
'''


def fixture_frame():
    times = pd.to_datetime(["2016-08-01", "2016-08-02", "2016-09-14", "2016-09-15", "2016-10-01", "2016-10-02", "2016-12-01"])
    frame = pd.DataFrame({name: np.zeros(len(times)) for name in OBSERVATION_COLUMNS})
    frame["timestamp"] = times
    frame["site_id"] = 0
    frame["primary_use"] = "Office"
    frame["air_temperature"] = [10., np.nan, 20., 30., 40., 50., 1000000.]
    frame["dew_temperature"] = 5.
    frame["year_built"] = 1980.
    frame["is_holiday_any"] = [0, 1, 0, 0, 1, 0, 0]
    # Sentinel targets/identities are physically present but never loaded.
    frame["meter_reading"] = 987654321.
    frame["building_id"] = 9999999
    frame["row_id"] = 1234567
    return frame


class SemanticProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="probe-fixture-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = self.root / "fixture.parquet"
        frame = fixture_frame()
        frame.to_parquet(self.fixture, index=False)
        calendar_source = frame.assign(IsHoliday=frame["is_holiday_any"])
        self.context = SuppliedContext.from_frame(calendar_source, {"schema_version": "ashrae.context_bindings.v1", "bindings": [
            {"kind": "calendar", "format": "dataframe", "columns": ["timestamp", "IsHoliday"],
             "cache_path": ["provided_context", "calendar"]}
        ]}).save(self.root / "context")

    def test_spec_limits_and_forbidden_data_access(self):
        for setting in ({"max_rows": 4097}, {"max_rows": True}, {"max_seconds": 61}, {"max_seconds": float("nan")}):
            with self.subTest(setting=setting), self.assertRaises(probe.ProbeValidationError):
                probe.ProbeSpec("limit", "Why?", GOOD, **setting)
        bad_sources = (
            'import os\ndef observe(frame, context):\n    return os.environ\n',
            'def observe(frame, context):\n    return {"bad": frame["meter_reading"]}\n',
            'def observe(frame, context):\n    return {"bad": frame["building_id"]}\n',
            'def observe(frame, context):\n    return pd.read_csv("other.csv")\n',
            'from pandas import read_csv\ndef observe(frame, context):\n    return read_csv("other.csv")\n',
            'from numpy import *\ndef observe(frame, context):\n    return load("other.npy")\n',
            'def observe(frame, context):\n    exec("x=1")\n',
            'def observe(frame, context):\n    return frame.__class__\n',
            'def observe(frame, context):\n    return np.lib.npyio.DataSource().open("other.csv")\n',
            'def observe(frame, context):\n    print(frame)\n    return {}\n',
        )
        for code in bad_sources:
            with self.subTest(code=code), self.assertRaises(probe.ProbeValidationError):
                probe.ProbeSpec("forbidden", "Why?", code)

    def test_fixture_read_projects_out_targets_keys_and_final_rows(self):
        original_read = pd.read_parquet
        columns_read = []
        def read(*args, **kwargs):
            columns_read.extend(kwargs["columns"])
            return original_read(*args, **kwargs)
        with patch.object(pd, "read_parquet", side_effect=read):
            frame, selection = probe.load_probe_frame(self.fixture, max_rows=3)
        self.assertEqual(tuple(frame.columns), EXTRACTOR_COLUMNS)
        self.assertFalse({"meter_reading", "building_id", "row_id"}.intersection(columns_read))
        self.assertEqual(selection["stage_rows"], {"inner_fit": 1, "early_stop": 1, "score": 1})
        self.assertEqual(selection["selected_rows"], 3)
        self.assertLess(frame["timestamp"].max(), pd.Timestamp("2016-11-11"))
        self.assertFalse(selection["target_columns_read"])
        one, _ = probe.load_probe_frame(self.fixture, max_rows=1)
        self.assertEqual(len(one), 1)

    def test_in_memory_conversions_work_without_allowing_serialization(self):
        source = '''import pandas as pd
def observe(frame, context):
    temperature = pd.to_numeric(frame["air_temperature"], errors="coerce")
    times = pd.to_datetime(frame["timestamp"])
    day = pd.to_timedelta(1, unit="D")
    return {"temperature": temperature.to_numpy(), "next_day": (times + day).dt.day.astype(float)}
'''
        spec = probe.ProbeSpec("conversions", "Can admitted values be converted without external access?", source)
        namespace = {}
        exec(compile(probe.validate_probe_code(spec.code), "fixture", "exec"), namespace)
        outputs = namespace["observe"](fixture_frame(), {})
        self.assertEqual(len(outputs["temperature"]), 7)
        self.assertEqual(outputs["next_day"].iloc[0], 2)
        for method in ("to_csv", "to_parquet", "to_json", "to_pickle", "to_file"):
            with self.subTest(method=method), self.assertRaises(probe.ProbeValidationError):
                probe.validate_probe_code('def observe(frame, context):\n    frame.' + method + '("out")\n    return {}')

    def test_fixture_metadata_blocks_full_cohort_before_read(self):
        with patch("pyarrow.parquet.ParquetFile") as parquet, patch.object(pd, "read_parquet") as read:
            parquet.return_value.metadata.num_rows = 50001
            with self.assertRaises(probe.ProbeValidationError):
                probe.load_probe_frame(self.fixture, max_rows=32)
            read.assert_not_called()
        with self.assertRaises(probe.ProbeValidationError):
            probe.load_probe_frame(self.root, max_rows=32)

    def test_vector_output_summary_has_no_rows_and_finite_json(self):
        result = probe.summarize_outputs({"support": pd.Series([1., np.nan, np.inf, 3.])}, max_rows=4)
        self.assertEqual(set(result["support"]), {"shape", "dtype", "statistics"})
        self.assertEqual(result["support"]["statistics"]["count"], 4)
        self.assertEqual(result["support"]["statistics"]["finite"], 2)
        self.assertEqual(result["support"]["statistics"]["nan"], 1)
        self.assertEqual(result["support"]["statistics"]["inf"], 1)
        self.assertEqual(result["support"]["statistics"]["mean"], 2)
        empty = probe.summarize_outputs({"missing": np.array([np.nan, np.inf])}, max_rows=2)
        self.assertIsNone(empty["missing"]["statistics"]["mean"])
        json.dumps(empty, allow_nan=False)

    def test_nested_raw_nonnumeric_and_oversized_outputs_are_rejected(self):
        for output in ({"raw": {"rows": [1, 2]}}, {"raw": [1, 2]}, {"raw": 1},
                       {"raw": np.zeros(5)}, {"raw": np.zeros((2, 2))}, {"raw": np.array(["a"])},
                       {"raw": np.array([1j])}, {str(i): np.ones(1) for i in range(33)},
                       {"raw": np.array([1e308, 1e308])}):
            with self.subTest(kind=str(type(output))), self.assertRaises(probe.ProbeOutputError):
                probe.summarize_outputs(output, max_rows=4)

    def test_good_child_exports_only_aggregate_receipt_and_preserves_attempt(self):
        spec = probe.ProbeSpec("support", "Is temperature support available across admitted stages?", GOOD, max_rows=6, max_seconds=20)
        receipt = probe.execute_probe(spec, fixture=self.fixture, context_artifact=self.context,
                                      output_dir=self.root / "successful")
        self.assertEqual(receipt["status"], "complete", receipt)
        self.assertEqual(receipt["new_api_calls"], 0)
        self.assertEqual(receipt["new_model_fits"], 0)
        self.assertEqual(receipt["selection"]["selected_rows"], 6)
        self.assertEqual(receipt["observations"]["temperature_support"]["statistics"]["mean"], 5 / 6)
        serialized = json.dumps(receipt, allow_nan=False)
        self.assertNotIn("987654321", serialized)
        def scalar_numbers(value):
            if isinstance(value, dict):
                return [number for child in value.values() for number in scalar_numbers(child)]
            if isinstance(value, list):
                return [number for child in value for number in scalar_numbers(child)]
            return [value] if type(value) in (int, float) else []
        # Compare scalar values, since an elapsed-time decimal can coincidentally
        # contain a sentinel's digit sequence without disclosing that identity.
        self.assertFalse({987654321, 9999999, 1234567}.intersection(scalar_numbers(receipt)))
        self.assertEqual((self.root / "successful" / "probe_source.py").read_text(), GOOD)
        self.assertFalse((self.root / "successful" / "stdout.log").exists())
        with self.assertRaises(FileExistsError):
            probe.execute_probe(spec, fixture=self.fixture, context_artifact=self.context,
                                output_dir=self.root / "successful")

    def test_worker_failure_exports_error_type_without_values(self):
        source = 'def observe(frame, context):\n    raise ValueError("987654321 secret row")\n'
        receipt = probe.execute_probe(probe.ProbeSpec("failure", "Check failure privacy", source, max_seconds=20),
            fixture=self.fixture, context_artifact=self.context, output_dir=self.root / "failed")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["error_type"], "ValueError")
        self.assertNotIn("987654321", json.dumps(receipt))
        self.assertNotIn("987654321", (self.root / "failed" / "worker_result.json").read_text())

    def test_real_child_timeout_is_stopped_without_retry(self):
        source = 'def observe(frame, context):\n    while True:\n        pass\n'
        receipt = probe.execute_probe(probe.ProbeSpec("timeout", "Bound execution", source, max_seconds=0.05),
            fixture=self.fixture, context_artifact=self.context, output_dir=self.root / "timeout")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["guard"]["status"], "timeout")
        self.assertLess(receipt["elapsed_seconds"], 5)

    def test_resource_monitor_uses_fixed_rss_and_desktop_limits(self):
        for available, rss, expected in ((probe.MIN_AVAILABLE - 1, 1, "desktop_reserve"),
                                         (probe.MIN_AVAILABLE, probe.MAX_WORKER_RSS + 1, "worker_rss")):
            process = unittest.mock.Mock(returncode=-9)
            process.poll.return_value = None
            with self.subTest(expected=expected), patch.object(probe, "_stop") as stop:
                result = probe._monitor(process, max_seconds=1, clock=lambda: 0,
                                        sleep=lambda _: None, available=lambda: available, tree_rss=lambda: rss)
                self.assertEqual(result["status"], expected)
                stop.assert_called_once_with(process)

    def test_input_mutation_is_failed_and_tampered_worker_envelopes_are_rejected(self):
        spec = probe.ProbeSpec("mutation", "Verify immutable observation", 'def observe(frame, context):\n    frame["square_feet"] = 0\n    return {"support": frame["square_feet"]}\n', max_seconds=20)
        receipt = probe.execute_probe(spec, fixture=self.fixture, context_artifact=self.context, output_dir=self.root / "mutated")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["error_type"], "ProbeValidationError")
        with self.assertRaises(probe.ProbeOutputError):
            probe._validate_worker_result({"status": "complete", "raw_rows": [987654321]}, spec)


if __name__ == "__main__":
    unittest.main()

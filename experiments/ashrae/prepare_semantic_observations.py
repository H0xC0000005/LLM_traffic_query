"""Prepare a target-free stratified support sample; default is metadata plan only.

This is a support fixture, not an unbiased estimate of cohort frequencies.
Running the full prepared cohort requires the coordinator's explicit release.
No feature extractor, target, learner, API or row identifier is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.ashrae.data import OBSERVATION_COLUMNS

SOURCE_COLUMNS = (*OBSERVATION_COLUMNS, "timestamp", "site_id", "is_holiday_any")
ALIASES = ("day", "hour", "weekday", "IsHoliday", "is_day_off_or_holiday", "year_built_cat")
FORBIDDEN = {"meter_reading", "building_id", "row_id", "pair_id", "source_index", "index", "ts_idx"}
START = datetime(2016, 1, 1)
END = datetime(2016, 11, 11)
SCOPE = "Stratified covariate support sample; not an unbiased frequency estimate or learner-outcome evidence"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def inventory(source, expected_file_count=39):
    source = Path(source).resolve(strict=True)
    files = [source] if source.is_file() else sorted(source.rglob("*.parquet"))
    if not files or (expected_file_count is not None and len(files) != expected_file_count):
        raise ValueError("Source Parquet count differs from the declared cohort")
    base = source.parent if source.is_file() else source
    rows = []
    for path in files:
        if not path.resolve().is_relative_to(base):
            raise ValueError("Parquet partition resolves outside its cohort")
        stat = path.stat()
        rows.append(dict(path=str(path), relative_path=str(path.relative_to(base)).replace("\\", "/"),
                         bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                         rows=pq.ParquetFile(path).metadata.num_rows))
    return source, base, files, rows


def plan(source, *, expected_file_count=39, max_rows=4096, batch_size=131072, include_aliases=False):
    if type(max_rows) is not int or not 4 <= max_rows <= 4096:
        raise ValueError("max_rows must be an integer between 4 and 4096")
    if type(batch_size) is not int or not 1 <= batch_size <= 131072:
        raise ValueError("batch_size must be between 1 and 131072")
    source, _, _, files = inventory(source, expected_file_count)
    identity = dict(path=str(source), files=files, identity_kind="ordered_parquet_file_metadata")
    return dict(schema_version="ashrae.semantic_observation_plan.v1", source=str(source),
        source_columns=list(SOURCE_COLUMNS), output_columns=[*SOURCE_COLUMNS, *(ALIASES if include_aliases else ())],
        cutoff=dict(start_inclusive=START.isoformat(), end_exclusive=END.isoformat()),
        source_file_count=len(files), source_rows_from_metadata=sum(row["rows"] for row in files),
        cohort_identity=identity, cohort_identity_sha256=sha256(canonical(identity).encode()).hexdigest(),
        seed=155, max_rows=max_rows, minimum_per_stratum=4, batch_size=batch_size, use_threads=False,
        stratum_fields=["primary_use", "meter", "month"], scope=SCOPE,
        field_values_read=False, API_calls=0, learner_fits=0)


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def _best(frame, count):
    if len(frame) <= count:
        return frame.copy()
    # The internal ordinal is only a deterministic tie breaker, never a read
    # source row ID or a persisted observation column.
    return frame.nsmallest(count, ["_priority", "_ordinal"]).copy()


def _aliases(frame):
    times = pd.to_datetime(frame["timestamp"])
    if times.isna().any() or times.dt.tz is not None:
        raise ValueError("Require known site-local naive timestamps")
    frame["day"] = times.dt.day.astype("int8")
    frame["hour"] = times.dt.hour.astype("int8")
    frame["weekday"] = times.dt.weekday.astype("int8")
    frame["IsHoliday"] = frame["is_holiday_any"]
    frame["is_day_off_or_holiday"] = frame["weekday"].ge(5) | frame["IsHoliday"].eq(1)
    frame["year_built_cat"] = frame["year_built"]
    return frame


def prepare(source, output_dir, *, expected_file_count=39, max_rows=4096,
            batch_size=131072, include_aliases=False):
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Preserve the existing observation artifact; choose a fresh directory")
    selected_plan = plan(source, expected_file_count=expected_file_count, max_rows=max_rows,
                         batch_size=batch_size, include_aliases=include_aliases)
    source, base, files, before = inventory(source, expected_file_count)
    dataset = ds.dataset([str(path) for path in files], format="parquet", partitioning="hive", partition_base_dir=str(base))
    if set(SOURCE_COLUMNS).intersection(FORBIDDEN) or set(SOURCE_COLUMNS).difference(dataset.schema.names):
        raise ValueError("Source lacks the exact admitted target-free projection")
    scanner = dataset.scanner(columns=list(SOURCE_COLUMNS), batch_size=batch_size,
        filter=(ds.field("timestamp") >= START) & (ds.field("timestamp") < END),
        use_threads=False, batch_readahead=1, fragment_readahead=1)
    rng = np.random.default_rng(155)
    strata, counts, descriptions = {}, Counter(), {}
    global_best = None
    scanned = eligible = batches = largest_batch = quota_required = 0
    for batch in scanner.to_batches():
        batches += 1
        largest_batch = max(largest_batch, batch.num_rows)
        if batch.num_rows > batch_size or batch.num_rows > 131072:
            raise ValueError("Arrow returned an oversized batch")
        if list(batch.schema.names) != list(SOURCE_COLUMNS):
            raise ValueError("Scanner broadened the admitted projection")
        scanned += batch.num_rows
        frame = batch.to_pandas().reset_index(drop=True)
        times = pd.to_datetime(frame["timestamp"], errors="raise")
        if times.dt.tz is not None:
            raise ValueError("Prepared timestamps must use the supplied naive local clock")
        frame = frame.loc[times.ge(START) & times.lt(END)].copy().reset_index(drop=True)
        if frame.empty:
            continue
        frame["_priority"] = rng.random(len(frame))
        frame["_ordinal"] = np.arange(eligible, eligible + len(frame), dtype=np.int64)
        eligible += len(frame)
        months = pd.to_datetime(frame["timestamp"]).dt.month
        grouped = frame.groupby([frame["primary_use"], frame["meter"], months],
                                observed=True, sort=False, dropna=False).indices
        for values, indices in grouped.items():
            use, meter, month = (scalar(value) for value in values)
            description = dict(primary_use=use, meter=meter, month=month)
            key = canonical(description)
            descriptions[key] = description
            quota_required += min(4, counts[key] + len(indices)) - min(4, counts[key])
            if quota_required > max_rows:
                raise ValueError("Four-per-stratum minimum exceeds max_rows; a scientific sampling amendment is required")
            counts[key] += len(indices)
            local = frame.iloc[indices]
            local = _best(local, 4)
            if key in strata:
                local = pd.concat([strata[key], local], ignore_index=True)
            strata[key] = _best(local, 4)
        batch_best = _best(frame, max_rows)
        global_best = batch_best if global_best is None else _best(pd.concat([global_best, batch_best], ignore_index=True), max_rows)
    if not eligible or global_best is None:
        raise ValueError("No admitted covariate observations fall inside the fixed cutoff")
    quotas = pd.concat([strata[key] for key in sorted(strata)], ignore_index=True)
    if len(quotas) > max_rows:
        raise ValueError("Four-per-stratum minimum exceeds max_rows; a scientific sampling amendment is required")
    retained = set(quotas["_ordinal"].tolist())
    remaining = _best(global_best.loc[~global_best["_ordinal"].isin(retained)], max_rows - len(quotas))
    sample = pd.concat([quotas, remaining], ignore_index=True).sort_values("_ordinal", kind="mergesort")
    sample = sample.loc[:, list(SOURCE_COLUMNS)].copy().reset_index(drop=True)
    if include_aliases:
        sample = _aliases(sample)
    for name in sample.select_dtypes(include="category").columns:
        sample[name] = sample[name].cat.remove_unused_categories()
    if not len(sample) <= max_rows or set(sample).intersection(FORBIDDEN):
        raise AssertionError("Observation sample violated its size/information contract")
    _, _, _, after = inventory(source, expected_file_count)
    if before != after:
        raise ValueError("Source cohort metadata changed during sampling; preserve no claimed frozen sample")
    sample_counts = Counter()
    for values, indices in sample.groupby([sample["primary_use"], sample["meter"], pd.to_datetime(sample["timestamp"]).dt.month],
                                          observed=True, sort=False, dropna=False).indices.items():
        use, meter, month = (scalar(value) for value in values)
        sample_counts[canonical(dict(primary_use=use, meter=meter, month=month))] = len(indices)
    output.mkdir(parents=True, exist_ok=False)
    parquet = output / "observations.parquet"
    sample.to_parquet(parquet, index=False)
    numeric = {name:pd.to_numeric(sample[name], errors="coerce") for name in
               ("square_feet", "floor_count", "air_temperature", "dew_temperature", "wind_speed")}
    coverage = dict(sampled_rows=len(sample), first_timestamp=pd.to_datetime(sample.timestamp).min().isoformat(),
        last_timestamp=pd.to_datetime(sample.timestamp).max().isoformat(),
        selected_strata=len(sample_counts), valid_geometry_rows=int((np.isfinite(numeric["square_feet"]) & numeric["square_feet"].gt(0)
            & np.isfinite(numeric["floor_count"]) & numeric["floor_count"].ge(1)).sum()),
        stage_rows={"inner_fit":int(pd.to_datetime(sample.timestamp).lt("2016-09-13").sum()),
                    "early_stop":int((pd.to_datetime(sample.timestamp).ge("2016-09-13") & pd.to_datetime(sample.timestamp).lt("2016-09-27")).sum()),
                    "score":int(pd.to_datetime(sample.timestamp).ge("2016-09-27").sum())},
        finite_weather_rows={name:int(np.isfinite(numeric[name]).sum()) for name in ("air_temperature", "dew_temperature", "wind_speed")},
        missing_by_column={name:int(sample[name].isna().sum()) for name in sample},
        strata=[{**descriptions[key], "eligible_rows":counts[key], "sample_rows":sample_counts[key],
                 "minimum_quota":min(4,counts[key])} for key in sorted(counts)])
    manifest = dict(selected_plan)
    manifest.update(schema_version="ashrae.semantic_observations.v1", created_utc=datetime.now(timezone.utc).isoformat(),
        field_values_read=True,
        source_columns_read=list(SOURCE_COLUMNS), output_columns=list(sample.columns),
        forbidden_columns_read=[], target_values_read=False, building_identity_read=False,
        scanned_rows=scanned, eligible_rows=eligible,
        scanned_rows_definition="Rows returned by the projected date-filtered scanner; total physical source rows are separately recorded from Parquet metadata",
        scanner_batches=batches, largest_returned_batch=largest_batch, stratum_count=len(counts),
        sampling="Seed155 uniform priorities: retain min(4,count) best rows in each stratum, then fill from global best remaining priorities; internal tie-break counters are not stored",
        sample={"path":str(parquet),"rows":len(sample),"bytes":parquet.stat().st_size,"sha256":sha256(parquet.read_bytes()).hexdigest()},
        coverage=coverage, interpreter=sys.executable,
        packages={name:importlib.metadata.version(name) for name in ("numpy","pandas","pyarrow")})
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-parquet", type=Path, default=ROOT / "tests/energy_prediction/dataset/ashrae-energy-prediction/processed_features/ashrae_train_cleaned_plus_manual_features")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=131072)
    parser.add_argument("--include-aliases", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    options = dict(max_rows=args.max_rows, batch_size=args.batch_size, include_aliases=args.include_aliases)
    result = prepare(args.data_parquet, args.output_dir, **options) if args.run else plan(args.data_parquet, **options)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

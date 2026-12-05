"""Prepare and bind permitted target-free context independently of learner queries.

No interpolation, target summaries, inferred calendar or natural-language path
parsing occurs here. Historical extractors remain unchanged. A binding path is a
list of literal dictionary keys, so a dotted namespace remains one key.
Binding column lists specify named fields. Installed table columns use canonical
site_id/timestamp/measurement order; consumers should select fields by name.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEATHER_COLUMNS = (
    "air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr",
    "sea_level_pressure", "wind_direction", "wind_speed",
)
FORBIDDEN = {"meter_reading", "building_id", "row_id", "pair_id", "prediction", "reward", "score"}
RESERVED_CACHE = {"label_col", "exclude_building_id"}
BINDING_SCHEMA = "ashrae.context_bindings.v1"
ARTIFACT_SCHEMA = "ashrae.supplied_context.v1"


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_bindings(document):
    if not isinstance(document, dict) or document.get("schema_version") != BINDING_SCHEMA:
        raise ValueError("Unsupported context-binding schema")
    if document.get("unresolved"):
        raise ValueError("Caller context bindings are unresolved; qualify explicit binding paths before execution")
    rows = document.get("bindings")
    if not isinstance(rows, list) or not rows:
        raise ValueError("At least one explicit context binding is required")
    paths = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each binding must be a mapping")
        kind, columns, path = row.get("kind"), row.get("columns"), row.get("cache_path")
        if row.get("format") != "dataframe" or kind not in {"calendar", "weather"}:
            raise ValueError("Context kind/format is not admitted")
        if (not isinstance(columns, list) or not columns or any(not isinstance(c, str) for c in columns)
                or len(columns) != len(set(columns)) or FORBIDDEN.intersection(columns)):
            raise ValueError("Context columns must be unique admitted target-free fields")
        allowed = {"timestamp", "IsHoliday", "site_id"} if kind == "calendar" else {"timestamp", "site_id", *WEATHER_COLUMNS}
        required = {"timestamp", "IsHoliday"} if kind == "calendar" else {"timestamp", "site_id"}
        if set(columns).difference(allowed) or not required.issubset(columns):
            raise ValueError("Missing or unapproved context fields")
        if kind == "weather" and not set(columns).intersection(WEATHER_COLUMNS):
            raise ValueError("Weather context needs a weather measurement")
        if (not isinstance(path, list) or not path or any(not isinstance(k, str) or not k for k in path)
                or path[0] in RESERVED_CACHE):
            raise ValueError("cache_path must list nonempty literal keys outside reserved cache fields")
        signature = (kind, tuple(sorted(columns)))
        key = tuple(path)
        for previous, previous_signature in paths.items():
            prefix = min(len(previous), len(key))
            if previous[:prefix] == key[:prefix] and (previous != key or previous_signature != signature):
                raise ValueError("Conflicting or parent/child context binding paths")
        paths[key] = signature
    return deepcopy(rows)


def _table_key(kind, columns):
    return kind + ":" + ",".join(sorted(columns))


def _canonical_columns(kind, columns):
    order = ("site_id", "timestamp", "IsHoliday") if kind == "calendar" else ("site_id", "timestamp", *WEATHER_COLUMNS)
    return [c for c in order if c in columns]


def _normalize(frame, kind, columns):
    if not frame.columns.is_unique or set(columns).difference(frame.columns):
        raise ValueError("Context source has duplicate or missing columns")
    out = frame.loc[:, columns].copy()
    times = pd.to_datetime(out["timestamp"], errors="raise")
    if times.isna().any() or times.dt.tz is not None:
        raise ValueError("Context uses nonmissing, naive prepared site-local timestamps")
    out["timestamp"] = (times.dt.normalize() if kind == "calendar" else times).astype("datetime64[ns]")
    if "site_id" in out and out["site_id"].isna().any():
        raise ValueError("Context site identifiers cannot be missing")
    if kind == "calendar":
        flags = pd.to_numeric(out["IsHoliday"], errors="raise")
        if (~flags.isin([0, 1]) & flags.notna()).any():
            raise ValueError("Calendar flags must be zero, one or missing")
        out["IsHoliday"] = flags.astype(float)
    else:
        for c in columns:
            if c in WEATHER_COLUMNS:
                out[c] = pd.to_numeric(out[c], errors="raise")
    return out.drop_duplicates(ignore_index=True)


def frame_digest(frame):
    schema = []
    for name, series in frame.items():
        item = {"name": name, "dtype": str(series.dtype)}
        if isinstance(series.dtype, pd.CategoricalDtype):
            item.update(categories=series.cat.categories.tolist(), ordered=series.cat.ordered)
        schema.append(item)
    h = sha256(json.dumps(schema, sort_keys=True, default=str).encode())
    h.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return h.hexdigest()


class SuppliedContext:
    def __init__(self, tables, receipt):
        self.tables = tables
        self.receipt = receipt

    @classmethod
    def from_batches(cls, batches, binding_document, *, source_provenance=None):
        bindings = validate_bindings(binding_document)
        specs = {_table_key(r["kind"], r["columns"]): (r["kind"], _canonical_columns(r["kind"], r["columns"])) for r in bindings}
        tables = {key: pd.DataFrame(columns=columns) for key, (_, columns) in specs.items()}
        source_fields = sorted({c for _, columns in specs.values() for c in columns})
        source_h = sha256(json.dumps(source_fields).encode())
        source_rows = 0
        for batch in batches:
            if batch.empty:
                continue
            # Only these columns are consumed; targets/identities are neither
            # read into context nor hashed as part of its source identity.
            admitted = batch.loc[:, source_fields]
            source_h.update(pd.util.hash_pandas_object(admitted, index=False).values.tobytes())
            source_rows += len(batch)
            for key, (kind, columns) in specs.items():
                normalized = _normalize(admitted, kind, columns)
                if tables[key].empty:
                    tables[key] = normalized
                else:
                    tables[key] = pd.concat([tables[key], normalized], ignore_index=True).drop_duplicates(ignore_index=True)
        table_receipts = {}
        for key, (kind, columns) in specs.items():
            frame = tables[key]
            keys = [c for c in ("site_id", "timestamp") if c in columns]
            if kind == "weather" and not frame.empty:
                measurements = [c for c in columns if c in WEATHER_COLUMNS]
                # Equal observations coalesce; NaN is preserved if every record
                # is missing. Conflicting known values are not averaged/chosen.
                groups = frame.groupby(keys, observed=True, dropna=False, sort=True)
                if (groups[measurements].nunique(dropna=True) > 1).any().any():
                    raise ValueError("Conflicting supplied weather for the same site/hour")
                frame = groups[measurements].first().reset_index().loc[:, columns]
            frame = frame.sort_values(keys + (["IsHoliday"] if kind == "calendar" else []), kind="mergesort", na_position="last").reset_index(drop=True)
            tables[key] = frame
            conflicting_dates = 0
            if kind == "calendar" and not frame.empty:
                conflicting_dates = int((frame.groupby(keys, observed=True, dropna=False)["IsHoliday"].nunique(dropna=True) > 1).sum())
            table_receipts[key] = {"kind": kind, "columns": columns, "rows": len(frame),
                "payload_sha256": frame_digest(frame), "conflicting_calendar_keys_preserved": conflicting_dates,
                "first_timestamp": None if frame.empty else frame.timestamp.min().isoformat(),
                "last_timestamp": None if frame.empty else frame.timestamp.max().isoformat()}
        receipt = {"schema_version": ARTIFACT_SCHEMA, "source_rows_consumed": source_rows,
                   "source_columns": source_fields, "source_values_sha256": source_h.hexdigest(),
                   "source_provenance": source_provenance or {}, "tables": table_receipts,
                   "policy": "Fixed supplied target-free context, prepared independently of fit/score queries; no additional interpolation or inferred calendar",
                   "target_values_consumed": False}
        return cls(tables, receipt)

    @classmethod
    def from_frame(cls, frame, bindings, *, chunk_rows=65536, source_provenance=None):
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        return cls.from_batches((frame.iloc[i:i + chunk_rows] for i in range(0, len(frame), chunk_rows)), bindings, source_provenance=source_provenance)

    def bind(self, cache, binding_document):
        bindings = validate_bindings(binding_document)
        installed = []
        for row in bindings:
            key = _table_key(row["kind"], row["columns"])
            if key not in self.tables:
                raise ValueError("The supplied artifact lacks a requested context table")
            target = cache
            for segment in row["cache_path"][:-1]:
                if segment not in target:
                    target[segment] = {}
                if not isinstance(target[segment], dict):
                    raise ValueError("Context binding collides with an existing cache value")
                target = target[segment]
            name = row["cache_path"][-1]
            # Bindings declare named fields, not an ordering contract. A shared
            # path may be declared by several experts with the same field set
            # in different orders; install the canonical table consistently.
            expected = self.tables[key]
            if name in target:
                if not isinstance(target[name], pd.DataFrame) or frame_digest(target[name]) != frame_digest(expected):
                    raise ValueError("Context binding would overwrite different caller state")
            else:
                target[name] = expected.copy(deep=True)
            installed.append({"cache_path": row["cache_path"], "table": key, "payload_sha256": frame_digest(expected)})
        return installed

    def verify_bindings(self, cache, binding_document):
        for row in validate_bindings(binding_document):
            target = cache
            for segment in row["cache_path"]:
                if not isinstance(target, dict) or segment not in target:
                    raise ValueError("Generated code removed caller-owned context")
                target = target[segment]
            expected = self.tables[_table_key(row["kind"], row["columns"])]
            if not isinstance(target, pd.DataFrame) or frame_digest(target) != frame_digest(expected):
                raise ValueError("Generated code mutated caller-owned context")

    def save(self, directory):
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        doc = deepcopy(self.receipt)
        doc["created_utc"] = datetime.now(timezone.utc).isoformat()
        for i, (key, frame) in enumerate(self.tables.items()):
            path = directory / f"context-{i:03d}.parquet"
            frame.to_parquet(path, index=False)
            doc["tables"][key].update(file=path.name, file_sha256=file_hash(path))
        path = directory / "manifest.json"
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, manifest):
        manifest = Path(manifest).resolve()
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if doc.get("schema_version") != ARTIFACT_SCHEMA:
            raise ValueError("Unsupported supplied-context artifact")
        if doc.get("target_values_consumed") is not False:
            raise ValueError("Context artifact must explicitly declare target-free preparation")
        if not isinstance(doc.get("tables"), dict) or not doc["tables"]:
            raise ValueError("Context artifact needs admitted table metadata")
        declared_columns = set()
        for index, (key, row) in enumerate(doc["tables"].items()):
            validate_bindings({"schema_version": BINDING_SCHEMA, "bindings": [
                {"kind": row.get("kind"), "columns": row.get("columns"),
                 "format": "dataframe", "cache_path": ["table", str(index)]}
            ]})
            if key != _table_key(row["kind"], row["columns"]) or row["columns"] != _canonical_columns(row["kind"], row["columns"]):
                raise ValueError("Context table kind/key/canonical schema differs from its metadata")
            declared_columns.update(row["columns"])
        source_columns = doc.get("source_columns")
        if (not isinstance(source_columns, list) or any(not isinstance(c, str) for c in source_columns)
                or len(set(source_columns)) != len(source_columns) or set(source_columns) != declared_columns):
            raise ValueError("Context source fields must exactly match its admitted target-free tables")
        tables = {}
        for key, row in doc["tables"].items():
            path = (manifest.parent / row["file"]).resolve()
            if not path.is_relative_to(manifest.parent) or file_hash(path) != row["file_sha256"]:
                raise ValueError("Context table path/hash differs from its artifact")
            frame = pd.read_parquet(path)
            if list(frame.columns) != row["columns"] or len(frame) != row["rows"] or frame_digest(frame) != row["payload_sha256"]:
                raise ValueError("Context table payload/schema differs from its artifact")
            tables[key] = frame
        return cls(tables, doc)


class ContextBoundExtractor:
    def __init__(self, extractor, context, binding_document):
        self.extractor, self.context = extractor, context
        self.bindings = deepcopy(binding_document)
        validate_bindings(self.bindings)

    def __call__(self, frame, *, cache, mode, **kwargs):
        if mode == "fit_transform":
            self.context.bind(cache, self.bindings)
        else:
            self.context.verify_bindings(cache, self.bindings)
        result = self.extractor(frame, cache=cache, mode=mode, **kwargs)
        self.context.verify_bindings(cache, self.bindings)
        return result


def parquet_batches(source, binding_document, *, batch_rows=65536):
    import pyarrow.dataset as ds
    columns = sorted({c for row in validate_bindings(binding_document) for c in row["columns"]})
    dataset = ds.dataset(source, format="parquet", partitioning="hive")
    actual = ["is_holiday_any" if c == "IsHoliday" and "IsHoliday" not in dataset.schema.names else c for c in columns]
    scanner = dataset.scanner(columns=actual, batch_size=batch_rows, use_threads=False)
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        frame.columns = columns
        yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    bindings = json.loads(args.bindings.read_text(encoding="utf-8"))
    rows = validate_bindings(bindings)
    plan = {"source": str(args.source_parquet.resolve(strict=True)), "bindings_sha256": file_hash(args.bindings),
            "columns": sorted({c for r in rows for c in r["columns"]}), "output": str(args.output_dir.resolve()),
            "source_policy": "Complete supplied target-free exogenous view; no query-dependent context construction", "learner_fits": 0}
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    context = SuppliedContext.from_batches(parquet_batches(args.source_parquet, bindings), bindings, source_provenance=plan)
    manifest = context.save(args.output_dir)
    print(json.dumps({"manifest": str(manifest), "sha256": file_hash(manifest), "context": context.receipt}, indent=2))


if __name__ == "__main__":
    main()

"""Export development feature distributions in the existing Phase 3 format."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


_STAT_FIELDS = (
    "idx", "mean", "std", "min", "max", "p5", "p50", "p95", "dead_frac", "nan", "inf", "n_samples",
)
_ROW_FIELDS = {"building_id", "site_id", "pair_id", "row_id", "timestamp", "ts_idx", "meter_reading"}
_ZERO_THRESHOLD = 1e-8


def _summarize(frame: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Development statistics require rows and unique feature columns.")
    if forbidden := _ROW_FIELDS.intersection(frame.columns):
        raise ValueError(f"Development statistics received row keys or targets: {sorted(forbidden)}")

    rows = []
    features = []
    for index, name in enumerate(frame.columns):
        series = frame[name]
        dtype = series.dtype
        feature = {"idx": index, "feature": str(name), "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series):
            category = series.astype("category").cat
            values = category.codes.where(category.codes >= 0).to_numpy(dtype=float, na_value=np.nan)
            feature["category_codes_for_summary"] = {
                str(code): str(label) for code, label in enumerate(category.categories)
            }
        else:
            if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
                raise TypeError(f"Feature {name!r} needs a numeric or categorical dtype, got {dtype}.")
            values = series.to_numpy(dtype=float, na_value=np.nan)

        finite = values[np.isfinite(values)]
        if finite.size:
            percentiles = np.percentile(finite, [5, 50, 95])
            summary = [float(value) for value in (finite.mean(), finite.std(), finite.min(), finite.max(), *percentiles)]
        else:
            summary = [0.0] * 7
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        near_zero_fraction = float((np.abs(finite) < _ZERO_THRESHOLD).sum() / len(values))
        statistics = (index, *summary, near_zero_fraction, nan_count, inf_count, len(values))
        rows.append(dict(zip(_STAT_FIELDS, statistics)))
        features.append({**feature, "finite": int(finite.size), "nan": nan_count, "inf": inf_count})

    return rows, features


def _file_record(path: Path, content: bytes) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(content).hexdigest()}


def _verify_mapping(content: bytes, columns: list[str]) -> None:
    try:
        mapping = json.loads(content)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as error:
            raise ValueError("Use a JSON mapping or run with PyYAML to load a YAML mapping.") from error
        mapping = yaml.safe_load(content)
    if not isinstance(mapping, list):
        raise ValueError("The expert mapping must contain a list of feature blocks.")
    covered = set()
    for block in mapping:
        try:
            start = block["feature_indices"]["start"]
            end = block["feature_indices"]["end"]
        except (TypeError, KeyError) as error:
            raise ValueError("Each expert mapping block needs feature_indices.start and end.") from error
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(columns):
            raise ValueError(f"Invalid expert feature mapping range [{start}, {end}).")
        indices = set(range(start, end))
        if covered.intersection(indices):
            raise ValueError(f"Overlapping expert feature mapping range [{start}, {end}).")
        covered.update(indices)
        names = block.get("feature_names")
        if names is not None and names != columns[start:end]:
            raise ValueError(f"Expert feature mapping names disagree with the output at [{start}, {end}).")
        for dimension in block.get("dimensions") or []:
            if not isinstance(dimension, dict):
                raise ValueError("Each expert feature mapping dimension must be a mapping.")
            index = dimension.get("index")
            name = dimension.get("name")
            if type(index) is not int or index not in indices or (name is not None and columns[index] != name):
                raise ValueError(f"Expert feature mapping dimension disagrees with the output at index {index}.")
    if covered != set(range(len(columns))):
        raise ValueError("The expert feature mapping must cover all output columns.")


def write_development_stats(
    out_dir: Path,
    *,
    base: pd.DataFrame,
    additions: pd.DataFrame,
    extractor_path: Path,
    mapping_path: Path | None = None,
) -> dict:
    """Write Phase 3 inputs for aligned development rows and the exact extractor."""
    if not base.index.equals(additions.index):
        raise ValueError("Baseline and expert development rows must have the same index and order.")

    extractor_path = Path(extractor_path)
    extractor_record = _file_record(extractor_path, extractor_path.read_bytes())
    mapping_record = None
    if mapping_path is not None:
        mapping_path = Path(mapping_path)
        content = mapping_path.read_bytes()
        _verify_mapping(content, list(map(str, additions.columns)))
        mapping_record = _file_record(mapping_path, content)

    baseline_rows, baseline_features = _summarize(base)
    expert_rows, expert_features = _summarize(additions)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "baseline_stats_csv": str(out_dir / "baseline_stats.csv"),
        "expert_stats_csv": str(out_dir / "expert_stats.csv"),
        "baseline_feature_description": str(out_dir / "baseline_description.json"),
        "manifest_path": str(out_dir / "feature_stats_manifest.json"),
        "extractor": extractor_record,
        "mapping": mapping_record,
        "n_samples": len(base),
        "baseline_features": baseline_features,
        "expert_features": expert_features,
        "statistics": {
            "summaries": "Finite values only. A column without finite values uses zero for numeric summaries.",
            "dead_frac": f"Fraction of all rows with a finite absolute value below {_ZERO_THRESHOLD:g}.",
        },
    }
    for path_key, rows in (("baseline_stats_csv", baseline_rows), ("expert_stats_csv", expert_rows)):
        with Path(manifest[path_key]).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_STAT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    baseline_description = {
        "features": baseline_features,
        "category_codes": "Category codes are nominal values used only to summarize the observed distribution.",
    }
    Path(manifest["baseline_feature_description"]).write_text(
        json.dumps(baseline_description, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    Path(manifest["manifest_path"]).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest

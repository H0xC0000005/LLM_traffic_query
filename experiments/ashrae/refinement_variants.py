"""Pinned, additive ASHRAE diagnostic conditions; archived feature code stays intact.

The composite adapter accepts raw kWh fitting labels. Each component receives its
own declared units and cache. Scoring inputs must never contain meter_reading.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

from experiments.ashrae.data import PREPARED_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
SOL_SOURCE = Path("launch_runs/ashrae_m2/20261130T092731Z_f3c74eb4/jobs/ashrae-sol-high-phase12/result/assembled_feature_function.py")
SOL_MAPPING = Path("launch_runs/ashrae_m2/20261130T094444Z_994ee318/jobs/ashrae-development-mapping/feature_mapping.json")
TERRA_SOURCE = Path("launch_runs/ashrae_m2/20261130T055851Z_60817107/jobs/ashrae-terra-phase12/result/assembled_feature_function.py")
TERRA_MAPPING = Path("launch_runs/ashrae_m2/20261130T062348Z_bcb81c2f/jobs/ashrae-development-mapping/feature_mapping.json")
LEGACY_SOURCE = Path("tests/energy_prediction/expert_feature_extractor.py")
PINNED_HASHES = {
    SOL_SOURCE: "fa31fa9bea92ab6ca2c5c60a855fbeadaeaf24a906fe9fc4c44c7ec1cadaf84c",
    TERRA_SOURCE: "1c20b06ee745cf2ebc8cee1e3dd752e6ea7a8f019a94c3b7fac7a4f96ad69c96",
    LEGACY_SOURCE: "8ffbc802738b1f7e32c2af8d0327641e3a6c2c951de3cf2a1ef670970b84d9b7",
    SOL_MAPPING: "24471689a620552fa2a399893878922477b68d7e9b68d1cb3d9367506cdaa687",
    TERRA_MAPPING: "b3ae45e31b076f01a78a9a213e2dd932d3b62b8006c0d586efc3e5309c4c6c92",
}
CALENDAR_HISTORY = "holiday_adjacent__site_daily_holiday_evidence"
CALENDAR_CUTOFF = "holiday_adjacent__forecast_issuance_cutoff"
THERMAL_PROTOCOL = "thermal_temperature_memory_protocol"
THERMAL_SNAPSHOT = "thermal_site_hour_history"
TERRA_OPTIONS = {
    "allow_within_batch_weather": True,
    "weather_known_at_forecast_origin": True,
    "weather_available_at_forecast_origin": True,
}
BP_COLUMNS = ("bp_heat_drive", "bp_cool_drive", "bp_latent_drive", "bp_thermal_position")
LEGACY_FAMILIES = {
    "thermal": ("thermal_heat_stress", "thermal_cool_stress", "moisture_infiltration_stress", "thermal_memory_shock"),
    "psychrometric": ("wx_cooling_response", "wx_heating_response", "wx_latent_response", "wx_envelope_response"),
    "reliability": ("meta_missing_score", "weather_implausibility_score", "contextual_weather_anomaly", "contextual_structure_anomaly"),
    "balance_point": BP_COLUMNS,
}
CONDITIONS = ("base", "S0", "S-calendar", "S-no-adjacency", "S-calendar-no-sameday", "L-full", "L-no-BP", "L-no-BP-no-reliability", "T", "T-plus-BP")


def file_record(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _load(relative: Path):
    source = ROOT / relative
    record = file_record(source)
    if record["sha256"] != PINNED_HASHES[relative]:
        raise ValueError(f"Pinned feature source has changed: {source}")
    name = "ashrae_improve1_" + record["sha256"]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, source)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].extract_expert_features


def _remap(blocks: list[dict], keep: set[str] | None = None) -> list[dict]:
    """Filter at the learner interface, retaining ownership and contiguous indices."""
    output, offset = [], 0
    for original in blocks:
        block = deepcopy(original)
        names = [name for name in block["feature_names"] if keep is None or name in keep]
        if not names:
            continue
        dimensions = {dim["name"]: dim for dim in block.get("dimensions", [])}
        block["feature_names"] = names
        block["feature_indices"] = {"start": offset, "end": offset + len(names)}
        block["dimensions"] = [
            {**dimensions.get(name, {"name": name}), "index": offset + i}
            for i, name in enumerate(names)
        ]
        output.append(block)
        offset += len(names)
    return output


def _legacy_mapping(*, bp_only: bool = False) -> list[dict]:
    return _remap([
        {"expert_id": "legacy_" + family, "feature_group_name": "legacy_" + family,
         "feature_names": list(names), "aspect": f"Frozen legacy {family} family"}
        for family, names in LEGACY_FAMILIES.items()
        if not bp_only or family == "balance_point"
    ])


def condition_record(condition: str, *, legacy_input_view: str = "historical", legacy_execution: str = "original") -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}")
    if legacy_input_view not in {"historical", "common"}:
        raise ValueError("Choose explicit historical or common legacy inputs.")
    if legacy_execution not in {"original", "scoped"}:
        raise ValueError("Choose original or explicitly qualified scoped legacy execution")
    if condition == "L-no-BP-no-reliability" and (legacy_input_view != "historical" or legacy_execution != "scoped"):
        raise ValueError("L-no-BP-no-reliability requires historical inputs and explicit scoped legacy execution")
    components = []
    if condition.startswith("S"):
        components.append(("sol", SOL_SOURCE, "log1p_float32", {}))
    if condition.startswith("T"):
        components.append(("terra", TERRA_SOURCE, "log1p_float32", TERRA_OPTIONS))
    if condition.startswith("L") or condition == "T-plus-BP":
        components.append(("legacy", LEGACY_SOURCE, "raw_kwh", {"bp_random_state": 42}))
    records = []
    for name, path, units, options in components:
        record = file_record(ROOT / path)
        if record["sha256"] != PINNED_HASHES[path]:
            raise ValueError(f"Pinned feature source has changed: {path}")
        records.append({"name": name, **record, "fit_target": units, "options": options})
    mappings = []
    if condition.startswith("S"):
        mappings.append(file_record(ROOT / SOL_MAPPING))
    if condition.startswith("T"):
        mappings.append(file_record(ROOT / TERRA_MAPPING))
    for mapping in mappings:
        relative = Path(mapping["path"]).relative_to(ROOT)
        if mapping["sha256"] != PINNED_HASHES[relative]:
            raise ValueError(f"Pinned feature mapping has changed: {relative}")
    record = {
        "condition": condition, "components": records, "source_mappings": mappings,
        "adapter": file_record(Path(__file__)), "evaluator_fit_target": "kwh",
        "cache_policy": "fresh per inner/outer stage; separate component namespaces; reused fit-to-transform",
        "calendar_policy": "strict-before row origin, explicit supplied calendar context" if condition.startswith("S-calendar") else "delivered binding",
        "input_view": f"legacy_{legacy_input_view}_covariates" if condition.startswith("L") else "common_raw_and_context",
        "correction_stage": "phase12_pre_correction" if condition.startswith("S") else ("one_correction_unchanged_code" if condition.startswith("T") else "historical_frozen"),
        "scope": "historical prepared covariates, excluding unused row-key/UTC auxiliaries" if condition.startswith("L") and legacy_input_view == "historical" else "shared admitted raw/context view",
        "legacy_execution": ("unchanged full legacy program, select BP outputs afterwards" if condition == "T-plus-BP" else "unchanged full legacy program; omit BP outputs only for L-no-BP") if any(c[0] == "legacy" for c in components) else None,
    }
    if legacy_execution == "scoped" and any(c[0] == "legacy" for c in components):
        from experiments.ashrae.legacy_components import FAMILIES, execution_record
        families = ("balance_point",) if condition == "T-plus-BP" else (FAMILIES[:2] if condition == "L-no-BP-no-reliability" else (FAMILIES[:-1] if condition == "L-no-BP" else FAMILIES))
        record["legacy_execution"] = execution_record(families)
        record["ablation_scope"] = "Selected learner outputs only; unused family execution elided after equivalence qualification, without a computational-saving claim"
    return record


def mapping_for(condition: str) -> list[dict]:
    condition_record(condition, legacy_execution="scoped" if condition == "L-no-BP-no-reliability" else "original")  # Verify both source and requested condition.
    if condition == "base":
        return []
    if condition.startswith("S"):
        blocks = json.loads((ROOT / SOL_MAPPING).read_text(encoding="utf-8"))
        if condition == "S-no-adjacency":
            return _remap(blocks[1:])
        if condition == "S-calendar-no-sameday":
            return _remap(blocks[:-1])
        return _remap(blocks)
    if condition.startswith("L"):
        blocks = _legacy_mapping()
        return _remap(blocks[:2] if condition == "L-no-BP-no-reliability" else (blocks[:-1] if condition == "L-no-BP" else blocks))
    blocks = json.loads((ROOT / TERRA_MAPPING).read_text(encoding="utf-8"))
    if condition == "T-plus-BP":
        blocks += _legacy_mapping(bp_only=True)
    return _remap(blocks)


def calendar_evidence(frame: pd.DataFrame, *, mask: pd.Series | None = None, chunk_rows: int = 65536) -> dict:
    """Only supplied site/date calendar flags enter this target-free context.

    Keep the earliest zero and one separately. Conflicts remain unknown, just as
    in the archived expert. Later evidence remains invisible at earlier origins.
    ASHRAE's admitted clock is naive; timezone-bearing timestamps are rejected.
    """
    needed = ["site_id", "timestamp", "IsHoliday"]
    if chunk_rows < 1:
        raise ValueError("Calendar chunk_rows must be positive.")
    if mask is not None and (not mask.index.equals(frame.index) or mask.isna().any()):
        raise ValueError("Calendar selection must align with the supplied frame.")
    if not (pd.api.types.is_numeric_dtype(frame["IsHoliday"].dtype) or pd.api.types.is_bool_dtype(frame["IsHoliday"].dtype)):
        raise TypeError("Prepared ASHRAE calendar flags must be numeric or boolean.")
    history: dict = {}
    for start in range(0, len(frame), chunk_rows):
        context = frame.iloc[start:start + chunk_rows].loc[:, needed]
        if mask is not None:
            context = context.loc[mask.iloc[start:start + chunk_rows]]
        stamps = pd.to_datetime(context["timestamp"], errors="raise")
        if stamps.dt.tz is not None:
            raise ValueError("ASHRAE calendar context must use the prepared site-local clock.")
        events = pd.DataFrame({
            "site": context["site_id"].to_numpy(), "date": stamps.dt.date.to_numpy(),
            "flag": context["IsHoliday"].to_numpy(), "timestamp": stamps.to_numpy(),
        })
        events = events.loc[events["site"].notna() & events["timestamp"].notna() & events["flag"].isin([0, 1])]
        first = events.groupby(["site", "date", "flag"], sort=False, observed=True)["timestamp"].min()
        for (site, local_date, flag), observed in first.items():
            key = (site, local_date, False)
            values = list(history.get(key, (None, None)))
            observed_ns = pd.Timestamp(observed).value
            prior = values[int(flag)]
            values[int(flag)] = observed_ns if prior is None else min(prior, observed_ns)
            history[key] = tuple(values)
    return history


@dataclass
class VariantExtractor:
    condition: str
    legacy_input_view: str = "historical"
    legacy_execution: str = "original"

    def __post_init__(self):
        self.record = condition_record(self.condition, legacy_input_view=self.legacy_input_view, legacy_execution=self.legacy_execution)
        self.mapping = mapping_for(self.condition)
        self.columns = [name for block in self.mapping for name in block["feature_names"]]
        self._calendar: dict | None = None

    def bind_calendar_context(self, observations: pd.DataFrame, *, mask: pd.Series | None = None) -> None:
        self._calendar = calendar_evidence(observations, mask=mask)

    def _sol(self, frame: pd.DataFrame, cache: dict, fit: bool) -> pd.DataFrame:
        source = _load(SOL_SOURCE)
        if fit:
            cutoff = pd.Timestamp(frame["timestamp"].max())
            cache[CALENDAR_CUTOFF] = cutoff
            cache[THERMAL_PROTOCOL] = {"origin_mode": "row_origin", "batch_weather_known_at_timestamp": True}
        elif self.condition.startswith("S-calendar"):
            if self._calendar is None:
                raise ValueError("S-calendar requires an explicit target-free calendar context before extraction.")
            history = dict(cache.get(CALENDAR_HISTORY, {}))
            for key, times in self._calendar.items():
                old = history.get(key, (None, None))
                history[key] = tuple(
                    min(value for value in (a, b) if value is not None) if a is not None or b is not None else None
                    for a, b in zip(old, times)
                )
            cache[CALENDAR_HISTORY] = history
            cache[CALENDAR_CUTOFF] = frame["timestamp"].tolist()
        result = source(frame, cache=cache, fit=fit)
        if fit:
            recent = frame["timestamp"] >= cutoff - pd.Timedelta(hours=95)
            records = frame.loc[recent, ["timestamp", "site_id", "air_temperature"]].drop_duplicates()
            cache[THERMAL_SNAPSHOT] = {"as_of": cutoff, "records": records}
        return result

    def __call__(self, frame: pd.DataFrame, *, cache: dict, mode: str, label_col: str = "meter_reading", **_: Any) -> pd.DataFrame:
        if mode not in {"fit_transform", "transform"}:
            raise ValueError(f"Unknown extraction mode {mode!r}")
        fit = mode == "fit_transform"
        if fit and label_col not in frame:
            raise ValueError("Fitting requires raw kWh target values.")
        if not fit and label_col in frame:
            raise ValueError("Transform inputs must not contain targets.")
        if self.condition.startswith("L") and self.legacy_input_view == "historical":
            required = set(PREPARED_COLUMNS) - {"building_id", "meter_reading"}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Historical legacy covariates are missing: {sorted(missing)}")
        if fit:
            target = pd.to_numeric(frame[label_col], errors="raise").to_numpy()
            if not np.isfinite(target).all() or (target < 0).any():
                raise ValueError("Fitting targets must be finite nonnegative raw kWh.")
        parts = []
        for component in self.record["components"]:
            name = component["name"]
            state = cache.setdefault("improve1_components", {}).setdefault(name, {})
            supplied = frame.copy(deep=False)
            if fit and component["fit_target"] == "log1p_float32":
                supplied = supplied.assign(**{label_col: np.log1p(target).astype(np.float32)})
            if name == "sol":
                output = self._sol(supplied, state, fit)
            elif name == "terra":
                output = _load(TERRA_SOURCE)(supplied, cache=state, fit=fit, **TERRA_OPTIONS)
            else:
                # Keep the complete original implementation, including its legacy
                # within-batch transformations. This is not a rewritten BP model.
                if self.legacy_execution == "scoped":
                    from experiments.ashrae.legacy_components import FAMILIES, execute_legacy_families
                    families = ("balance_point",) if self.condition == "T-plus-BP" else (FAMILIES[:2] if self.condition == "L-no-BP-no-reliability" else (FAMILIES[:-1] if self.condition == "L-no-BP" else FAMILIES))
                    output = execute_legacy_families(supplied, cache=state, families=families, bp_random_state=42)
                else:
                    output = _load(LEGACY_SOURCE)(supplied, cache=state, bp_random_state=42)
                if self.condition == "T-plus-BP":
                    output = output.loc[:, list(BP_COLUMNS)]
            if not isinstance(output, pd.DataFrame) or not output.index.equals(frame.index):
                raise ValueError(f"{name} changed input row order/index.")
            parts.append(output)
        output = pd.concat(parts, axis=1)
        if not output.columns.is_unique:
            raise ValueError("Composite component names collide.")
        return output.loc[:, self.columns]

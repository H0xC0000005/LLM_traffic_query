"""Build a statistics-free ASHRAE task profile from the existing definitions."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.ashrae.data import BASE_COLUMNS, EXTRACTOR_COLUMNS


RAW_MEANINGS = {
    "meter": ("Meter type: 0 electricity, 1 chilled water, 2 steam, 3 hot water", "category"),
    "primary_use": ("Supplied building activity category", "category"),
    "square_feet": ("Gross building floor area; may be missing", "square_foot"),
    "year_built": ("Supplied construction/opening year; may be missing", "year"),
    "floor_count": ("Supplied number of floors; may be missing", "count"),
    "air_temperature": ("Prepared outdoor air temperature", "degC"),
    "cloud_coverage": ("Prepared cloud coverage, usually 0 to 8", "okta"),
    "dew_temperature": ("Prepared dew-point temperature", "degC"),
    "precip_depth_1_hr": ("Prepared one-hour precipitation depth", "mm"),
    "sea_level_pressure": ("Prepared sea-level air pressure", "hPa"),
    "wind_direction": ("Prepared circular wind bearing", "degree"),
    "wind_speed": ("Prepared wind speed", "m/s"),
    "timestamp": ("Supplied site-local hourly timestamp", "timestamp"),
    "site_id": ("Shared weather-site grouping key; do not emit as a feature", "category"),
    "day": ("Calendar day of month, 1 to 31", "category"),
    "hour": ("Hour of day, 0 to 23", "category"),
    "weekday": ("Weekday, Monday=0 to Sunday=6", "category"),
    "IsHoliday": ("Alias of is_holiday_any: union of US, Canada, UK and Ireland holiday flags, not a site-specific holiday flag", "boolean"),
    "is_day_off_or_holiday": ("weekday >= 5 or IsHoliday == 1", "boolean"),
    "year_built_cat": ("Categorical copy of supplied year_built; no observed category labels are supplied here", "category"),
    "meter_reading": ("Training-only fitting target; absent from transform data", "log1p(kWh)"),
}

# These definitions describe the actual historical notebook, not a new recipe.
DERIVED = {
    "hour_sin": ("sin(2*pi*hour/24)", "dimensionless", ["timestamp"]),
    "hour_cos": ("cos(2*pi*hour/24)", "dimensionless", ["timestamp"]),
    "dayofweek": ("timestamp.dayofweek, Monday=0 to Sunday=6", "category", ["timestamp"]),
    "doy_sin": ("sin(2*pi*dayofyear/365.25), with dayofyear starting at 1", "dimensionless", ["timestamp"]),
    "doy_cos": ("cos(2*pi*dayofyear/365.25), with dayofyear starting at 1", "dimensionless", ["timestamp"]),
    "is_weekend": ("timestamp.dayofweek >= 5", "boolean", ["timestamp"]),
    "is_na_holiday": ("timestamp.date in the union of holidays.US and holidays.Canada calendars", "boolean", ["timestamp", "fixed calendar definitions"]),
    "is_eu_holiday": ("timestamp.date in the union of holidays.UnitedKingdom and holidays.Ireland calendars", "boolean", ["timestamp", "fixed calendar definitions"]),
    "is_holiday_any": ("is_na_holiday == 1 or is_eu_holiday == 1; same date-based union for every site", "boolean", ["timestamp", "fixed calendar definitions"]),
    "is_business_hours": ("not weekend AND not is_holiday_any AND 8 <= hour <= 18; both hour endpoints included", "boolean", ["timestamp", "fixed calendar definitions"]),
    "CDH_18C": ("max(0, air_temperature - 18); a per-hour-row temperature deviation, not a rolling integral", "degC", ["air_temperature"]),
    "HDH_18C": ("max(0, 18 - air_temperature); a per-hour-row temperature deviation, not a rolling integral", "degC", ["air_temperature"]),
    "is_hot_24C": ("air_temperature > 24 (strict inequality)", "boolean", ["air_temperature"]),
    "is_cold_10C": ("air_temperature < 10 (strict inequality)", "boolean", ["air_temperature"]),
    "dewpoint_depression": ("air_temperature - dew_temperature", "degC", ["air_temperature", "dew_temperature"]),
    "log_sqft": ("log1p(square_feet)", "dimensionless", ["square_feet"]),
    "year_built_clipped": ("year_built when 1900 <= year_built <= 2018; otherwise missing. The historical operation masks invalid years, rather than clipping them to an endpoint", "year", ["year_built"]),
}


def static_baseline_manifest():
    rows = []
    for column in BASE_COLUMNS:
        if column in DERIVED:
            construction, unit, sources = DERIVED[column]
            meaning = construction
        else:
            meaning, unit = RAW_MEANINGS[column]
            construction, sources = "Supplied prepared column, unchanged", [column]
        rows.append({"name": column, "meaning": meaning, "unit": unit,
                     "construction": construction, "source_fields": sources})
    assert len(rows) == 28 and [r["name"] for r in rows] == list(BASE_COLUMNS)
    return rows


def baseline_text(rows):
    header = (
        "The downstream engineered baseline already contains the following 28 predictors. "
        "This is static semantic information, not observed distributions or learner settings. "
        "The baseline description does not make additional baseline columns available as extractor inputs. "
        "Experts should reason about supplementary information rather than merely passing through existing inputs."
    )
    return header + "\n" + "\n".join(
        f"- {row['name']} [{row['unit']}]: {row['meaning']}. Construction: {row['construction']}."
        for row in rows
    )


def build_profile(*, include_supplied_context=False):
    original = ROOT / "tests/auto_prompting/templates/energy.yaml"
    profile = deepcopy(yaml.safe_load(original.read_text(encoding="utf-8")))
    profile["task_id"] = "energy_forecasting_improve1"
    variables = profile["variables"]
    rows = static_baseline_manifest()
    text = baseline_text(rows)
    variables["baseline_feature_semantics"] = text
    variables["static_baseline_features"] = rows
    fields = {}
    for name in (*EXTRACTOR_COLUMNS, "meter_reading"):
        meaning, unit = RAW_MEANINGS[name]
        fields[name] = {"meaning": meaning, "unit": unit,
                        "allowed_availability": ["training_fit_only"] if name == "meter_reading" else ["same_row", "provided_context", "chronological_history"]}
    variables["information_contract"] = {
        "schema_version": "aprompt.information_contract.v1",
        "permitted_inputs": list(fields), "fields": fields,
        "target": {"name": "meter_reading", "unit": "log1p(kWh)", "fit_only": True},
        "context_policy": "The supplied preprocessed weather series and known calendar context may be provided independently of scoring rows. Fitted target state uses only the current training partition. Transform data never contain the target.",
    }
    inputs = "\n".join(f"- {name} [{fields[name]['unit']}]: {fields[name]['meaning']}." for name in fields)
    variables["scenario_instance"] = (
        "Each row is an anonymous building-meter observation. Only these extractor fields and explicitly supplied context/cache state are admitted:\n"
        + inputs + "\n\nBuilding identity is unavailable. The learner baseline and extractor input view are distinct.\n\n" + text
    )
    variables["scenario_prior"] = """The prepared dataset is evaluated chronologically. Earlier labels train the learner, and later labels remain on its scoring side. Experts receive no target values, learner predictions or scores.
The supplied preprocessed weather series is permitted exogenous context, including its established interpolation/backfill. Calendar context may span a split when supplied independently of scoring queries. This permission does not permit fitting on held-out targets or inferring context only from whichever transform rows happen to be batched together.
Runtime code may fit declared state on its training partition. Inner and outer fits have separate caches. meter_reading is log1p(kWh) during fitting and is absent during transform. A direct same-row target-derived output is forbidden.
The caller owns cache lifetime. Each algorithm namespaces its state and declares source fields, units, fit/transform behavior and fallback when context is genuinely unavailable. Keep row order and index unchanged.
Missing metadata/weather may remain after the shared preprocessing. Preserve meaningful missingness and documented fallback behavior; do not introduce a blanket zero-fill rule. The historical full-year cohort and preprocessing are unchanged.
"""
    variables["expert_code_synthesis_prior"] = """Implement the expert's coherent feature plan as procedural Python using only the admitted extractor fields, explicit defaults and supplied context/cache. Preserve the input index, row count and order; do not mutate inputs or append raw predictor columns as new outputs.
Preserve the declared information policy: supplied exogenous weather/calendar context is allowed; fitted target state is training-only; transform must work without meter_reading. Namespace state and preserve its intended lifetime across calls. Explicitly describe unavailable-context fallbacks.
Numeric scales, units, missingness and output names must be stable. Use safe arithmetic; retain missing values where the declared representation requires them. Do not silently reinterpret unknown context as observed negative evidence. Document assembler integration requirements.
"""
    variables["assembler_prior"] = """Assemble the expert code pieces while preserving their semantic algorithms and final canonical plans. Resolve shared utilities and interfaces without inventing unavailable data. Preserve expert ownership and output order. Merge true duplicated computation where behavior is unchanged, while retaining semantically distinct features.
The caller owns external cache lifetime. Do not clear the cache; namespace static, training-fitted and chronological state separately. Preserve explicit training-fit/target-free-transform boundaries and the permitted exogenous weather/calendar context. Do not derive the supplied context solely from transform batches.
Return a new feature-only DataFrame aligned exactly with the input index. Do not mutate inputs or return target/identity/raw timestamp columns. Preserve meaningful missingness, stable units, documented fallbacks and the final expert-to-column mapping.
"""
    # Keep the existing signatures and mapping schema, while removing the old
    # blanket finite-output requirement that conflicts with the accepted policy.
    for key in ("expert_feature_function_contract", "assembler_function_contract"):
        if key in variables:
            variables[key] = variables[key].replace(
                "Numeric outputs must be finite after safe handling of missing values, zero denominators, overflow, and invalid operations.",
                "Handle unsafe arithmetic explicitly. Missing outputs are permitted when their semantics and learner handling are documented; do not blanket-fill legitimate missing values.")
    if include_supplied_context:
        profile["task_id"] = "energy_forecasting_improve1_supplied_context"
        variables["context_interface_version"] = "ashrae.supplied_context.v1"
        context_text = """The caller supplies the same fixed target-free context opportunity to every compared recipe:
- cache["provided_context"]["calendar"] is an independent DataFrame with timestamp and IsHoliday, covering supplied dates under the exact four-country union convention. Calendar timestamp represents the local calendar date. Conflicting date flags remain conflicting/unknown; missing facts are not nonholidays.
- cache["provided_context"]["weather"] is an independent DataFrame with site_id, timestamp, air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction and wind_speed. It consolidates the supplied prepared site/hour observations, retaining missing values without further interpolation. No labels, building IDs, learner predictions or scores are included.
These tables are prepared once from the admitted supplied exogenous view, independently of learner fit/score query selection. They may span chronological splits under the accepted supplied-weather/calendar policy. Their existence does not permit using future targets or fitting supervised state on held-out rows.
Read caller-owned context without mutation. Keep private fitted state in each expert's own namespace and use separate inner/outer caches. Use the fixed context to interpret query rows; do not reconstruct it from transform batches. A genuine missing or conflicting source fact remains unknown.
For caller-provided context, declare a machine binding with kind=calendar or weather, format=dataframe, columns listing the admitted source fields, and cache_path as a list of literal dictionary keys. The common paths are ["provided_context", "calendar"] and ["provided_context", "weather"]. A declaration at a common path must preserve that supplied table's complete schema, even when the feature reads only some of its columns; a narrower table needs a distinct explicit path. A dotted namespace is one literal key, not a path to split. If a different binding is needed, make its exact path and table schema explicit for the caller adapter.
"""
        variables["provided_context_interface"] = context_text
        variables["scenario_instance"] += "\n\n" + context_text
        variables["information_contract"]["provided_context_interface"] = {
            "calendar": {"kind": "calendar", "cache_path": ["provided_context", "calendar"],
                         "format": "dataframe", "columns": ["timestamp", "IsHoliday"]},
            "weather": {"kind": "weather", "cache_path": ["provided_context", "weather"],
                        "format": "dataframe", "columns": ["site_id", "timestamp", "air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr", "sea_level_pressure", "wind_direction", "wind_speed"]},
        }
        variables["task_specific_phase3_policy"] = (
            "The caller independently supplies the declared fixed calendar/weather tables. "
            "Retain their binding paths, table schemas and missing/conflicting-fact semantics. "
            "A statistical correction may revise declared feature code but must not add label/score feedback or query-dependent context."
        )
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--with-supplied-context", action="store_true")
    args = parser.parse_args()
    profile = build_profile(include_supplied_context=args.with_supplied_context)
    content = yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    notebook = ROOT / "tests/energy_prediction/manual_feature_engineering.ipynb"
    sources = [Path(__file__), ROOT / "experiments/ashrae/data.py", notebook, ROOT / "tests/auto_prompting/templates/energy.yaml"]
    receipt = {"profile": str(args.output.resolve()), "sha256": sha256(args.output.read_bytes()).hexdigest(),
               "normalized_text_sha256": sha256(content.encode()).hexdigest(),
               "kind": "static-only task semantics; no dataset values or empirical summaries read",
               "baseline_columns": list(BASE_COLUMNS),
               "sources": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
               "baseline_definition_notebook_cells": [4, 5]}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

"""Prepared-table contract for the shared chronological ASHRAE evaluation."""

from pathlib import Path

import pandas as pd


ROW_KEYS = ("building_id", "meter", "timestamp")
TARGET_COLUMN = "meter_reading"
OBSERVATION_COLUMNS = (
    "meter",
    "primary_use",
    "square_feet",
    "year_built",
    "floor_count",
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
)
CALENDAR_COLUMNS = ("day", "hour", "weekday", "IsHoliday")
RAW_COLUMNS = (*OBSERVATION_COLUMNS, *CALENDAR_COLUMNS)
# Pin the 28 columns and ordering selected by the historical CV runner.
BASE_COLUMNS = tuple(column for column in OBSERVATION_COLUMNS if column != "year_built") + (
    "hour_sin",
    "hour_cos",
    "dayofweek",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_na_holiday",
    "is_eu_holiday",
    "is_holiday_any",
    "is_business_hours",
    "CDH_18C",
    "HDH_18C",
    "is_hot_24C",
    "is_cold_10C",
    "dewpoint_depression",
    "log_sqft",
    "year_built_clipped",
)
EXTRACTOR_COLUMNS = (
    *RAW_COLUMNS,
    "timestamp",
    "site_id",
    "is_day_off_or_holiday",
    "year_built_cat",
)
PREPARED_COLUMNS = tuple(
    dict.fromkeys((*ROW_KEYS, "site_id", TARGET_COLUMN, *OBSERVATION_COLUMNS, *BASE_COLUMNS))
)

FIRST_DATE = pd.Timestamp("2016-01-01")
WINDOWS = {
    # (early stopping begins, scoring begins, scoring ends)
    "development": (pd.Timestamp("2016-09-13"), pd.Timestamp("2016-09-27"), pd.Timestamp("2016-11-11")),
    "final": (pd.Timestamp("2016-10-28"), pd.Timestamp("2016-11-11"), pd.Timestamp("2016-12-26")),
}


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    if not frame.columns.is_unique:
        raise ValueError("ASHRAE input column names must be unique.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"ASHRAE input is missing required columns: {missing}")


def _timestamps(frame: pd.DataFrame) -> pd.Series:
    timestamps = pd.to_datetime(frame["timestamp"])
    if timestamps.isna().any() or timestamps.dt.tz is not None:
        raise ValueError("ASHRAE timestamps must be present and use the prepared site-local clock.")
    return timestamps


def prepare_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate prepared rows and derive only the declared calendar aliases."""
    _require_columns(frame, PREPARED_COLUMNS)
    if not frame.index.is_unique:
        raise ValueError("ASHRAE input row indexes must be unique.")
    for column in (*ROW_KEYS, "site_id"):
        if frame[column].isna().any():
            raise ValueError(f"ASHRAE row alignment requires a value for {column}.")

    prepared = frame.copy(deep=False)
    timestamps = _timestamps(frame)
    prepared["timestamp"] = timestamps
    if prepared.duplicated(subset=list(ROW_KEYS)).any():
        raise ValueError("ASHRAE building-meter-timestamp keys must be unique.")

    prepared["day"] = timestamps.dt.day.astype("int8")
    prepared["hour"] = timestamps.dt.hour.astype("int8")
    prepared["weekday"] = timestamps.dt.dayofweek.astype("int8")
    prepared["IsHoliday"] = prepared["is_holiday_any"]
    prepared["is_day_off_or_holiday"] = prepared["weekday"].ge(5) | prepared["IsHoliday"].eq(1)
    prepared["year_built_cat"] = prepared["year_built"]
    return prepared


def load_prepared_table(path: str | Path) -> pd.DataFrame:
    """Read an already prepared, labeled Parquet file or partitioned directory."""
    frame = pd.read_parquet(path, columns=list(PREPARED_COLUMNS), engine="pyarrow")
    prepared = prepare_table(frame)
    # The historical trainer used a stable time sort before seeded row sampling.
    return prepared.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def fold_masks(frame: pd.DataFrame, *, evaluation: str = "final") -> dict[str, pd.Series]:
    """Select declared half-open windows without inferring the calendar from the rows."""
    if evaluation not in WINDOWS:
        raise ValueError(f"Unknown ASHRAE evaluation {evaluation!r}. Choose development or final.")
    tail_start, cutoff, score_end = WINDOWS[evaluation]
    timestamps = _timestamps(frame)
    fit = timestamps.ge(FIRST_DATE) & timestamps.lt(cutoff)
    return {
        "inner_fit": fit & timestamps.lt(tail_start),
        "early_stop": fit & timestamps.ge(tail_start),
        "fit": fit,
        "score": timestamps.ge(cutoff) & timestamps.lt(score_end),
    }


def feature_views(frame: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return raw learner, engineered learner, and common extractor column lists."""
    _require_columns(frame, BASE_COLUMNS + EXTRACTOR_COLUMNS)
    return list(RAW_COLUMNS), list(BASE_COLUMNS), list(EXTRACTOR_COLUMNS)

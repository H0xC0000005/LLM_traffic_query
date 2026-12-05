"""Diagnostic transfer of the pinned legacy reliability outputs to a frozen design.

Only existing calendar aliases are restored. The original family source,
whole-batch statistics, output definitions and defaults are unchanged.
"""
from __future__ import annotations

import pandas as pd

from experiments.ashrae.data import EXTRACTOR_COLUMNS
from experiments.ashrae.legacy_components import NAMESPACES, execute_legacy_families
from experiments.ashrae.refinement_variants import LEGACY_FAMILIES, _legacy_mapping, _remap

RELIABILITY_COLUMNS = LEGACY_FAMILIES["reliability"]


def reliability_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct historical helper inputs from the admitted common view.

    IsHoliday is the existing NA/EU holiday union; weekday uses the same
    nominal-local timestamp as the historical weekend flag. The redundant
    regional flags are unnecessary for that helper's OR. No targets enter.
    """
    missing = set(EXTRACTOR_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Reliability transfer lacks admitted raw/calendar fields: {sorted(missing)}")
    admitted = frame.loc[:, list(EXTRACTOR_COLUMNS)]
    return admitted.assign(is_holiday_any=admitted["IsHoliday"],
                           is_weekend=admitted["weekday"].ge(5))


def transfer_mapping(mapping):
    reliability = [row for row in _legacy_mapping() if row["expert_id"] == "legacy_reliability"]
    return _remap([*mapping, *reliability])


class ReliabilityTransferExtractor:
    """Recipient keeps its existing log1p-F32 input; reliability is target-free.

    Wrap the recipient in its fixed-context adapter before composition. Only
    the recipient receives that context; reliability uses row observations
    and state fitted on the complete fitting partition, never query batches.
    """

    def __init__(self, frozen, mapping):
        self.frozen = frozen
        self.recipient_columns = [name for row in mapping for name in row["feature_names"]]
        self.mapping = transfer_mapping(mapping)
        self.columns = [*self.recipient_columns, *RELIABILITY_COLUMNS]
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Reliability outputs collide with the frozen recipient")

    def __call__(self, frame, *, cache, mode, label_col="meter_reading", exclude_building_id=True, **kwargs):
        if label_col != "meter_reading" or mode not in {"fit_transform", "transform"}:
            raise ValueError("Unsupported reliability-transfer label or mode")
        fit = mode == "fit_transform"
        if fit != (label_col in frame):
            raise ValueError("Reliability transfer requires fitting targets and forbids scoring targets")
        components = cache.setdefault("improve1_components", {})
        recipient_cache = components.setdefault("R0", {})
        reliability_cache = components.setdefault("legacy_reliability", {})
        if not fit:
            state = reliability_cache.get("extract_expert_features", {}).get(NAMESPACES["reliability"], {})
            if not {"weather_fit", "structure_fit"}.issubset(state):
                raise ValueError("Reliability transform requires its training-fitted state")
        recipient = self.frozen(frame, cache=recipient_cache, mode=mode, label_col=label_col,
                                exclude_building_id=exclude_building_id, **kwargs)
        reliability = execute_legacy_families(reliability_input(frame), cache=reliability_cache,
                                              families=("reliability",))
        for name, output, expected in (("R0", recipient, self.recipient_columns),
                                       ("reliability", reliability, list(RELIABILITY_COLUMNS))):
            if not isinstance(output, pd.DataFrame) or not output.index.equals(frame.index) or list(output.columns) != expected:
                raise ValueError(f"{name} changed its frozen row/column interface")
        return pd.concat([recipient, reliability], axis=1)

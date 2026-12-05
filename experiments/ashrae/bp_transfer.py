"""Frozen A plus the unchanged historical BP outputs, with separate fit contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.ashrae.legacy_components import execute_legacy_families
from experiments.ashrae.refinement_variants import BP_COLUMNS, _legacy_mapping, _remap


def transfer_mapping(mapping):
    return _remap([*mapping, *_legacy_mapping(bp_only=True)])


class BPTransferExtractor:
    """Evaluator input is raw kWh; A receives its unchanged float32 log1p labels.

    Wrap the fixed-context A callable before composing, so its supplied context
    lives only in A's own state. BP receives the same rows and raw observations.
    """

    def __init__(self, frozen, mapping):
        self.frozen = frozen
        self.a_columns = [name for row in mapping for name in row["feature_names"]]
        self.mapping = transfer_mapping(mapping)
        self.columns = [*self.a_columns, *BP_COLUMNS]
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("BP output names collide with the frozen recipient")

    def __call__(self, frame, *, cache, mode, label_col="meter_reading", exclude_building_id=True, **kwargs):
        if label_col != "meter_reading":
            raise ValueError("Historical BP uses literal meter_reading in raw-kWh units")
        if mode not in {"fit_transform", "transform"}:
            raise ValueError("Unsupported BP transfer mode")
        fit = mode == "fit_transform"
        if fit != (label_col in frame):
            raise ValueError("BP transfer requires fitting targets and forbids scoring targets")
        if fit:
            target = pd.to_numeric(frame[label_col], errors="raise").to_numpy()
            if not np.isfinite(target).all() or (target < 0).any():
                raise ValueError("BP fitting targets must be finite nonnegative raw kWh")
        components = cache.setdefault("improve1_components", {})
        a_cache = components.setdefault("A", {})
        bp_cache = components.setdefault("legacy_BP", {})
        a_frame = frame.assign(**{label_col: np.log1p(target).astype(np.float32)}) if fit else frame
        a = self.frozen(a_frame, cache=a_cache, mode=mode, label_col=label_col,
                        exclude_building_id=exclude_building_id, **kwargs)
        bp = execute_legacy_families(frame, cache=bp_cache, families=("balance_point",), bp_random_state=42)
        for name, output, expected in (("A", a, self.a_columns), ("BP", bp, list(BP_COLUMNS))):
            if not isinstance(output, pd.DataFrame) or not output.index.equals(frame.index) or list(output.columns) != expected:
                raise ValueError(f"{name} changed its frozen row/column interface")
        return pd.concat([a, bp], axis=1)

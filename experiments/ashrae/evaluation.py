from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from tests.energy_prediction.utility import common_set_seed, tree_prepare_tabular_matrices


# Match the existing energy launcher and the trainer's omitted defaults.
DEFAULT_LEARNER: dict[str, float | int] = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "seed": 155,
    "num_threads": 0,
    "n_estimators": 12000,
    "early_stopping_rounds": 200,
    "early_stopping_min_delta": 0.001,
}

TARGET = "meter_reading"
TIMESTAMP = "timestamp"
_NON_PREDICTORS = {
    TARGET, TIMESTAMP, "timestamp_gmt", "time_diff_hours", "building_id", "site_id",
    "pair_id", "row_id", "ts_idx",
}
_EXTRACTOR_CONTEXT = {TIMESTAMP, "site_id", "is_day_off_or_holiday", "year_built_cat"}
_CATEGORICAL = {"primary_use", "meter", "dayofweek"}
_ARMS = ("base", "raw_plus", "base_plus")
_FIT_CONTROL = {"n_estimators", "early_stopping_rounds", "early_stopping_min_delta"}
LOGGER = logging.getLogger(__name__)


def _validate_masks(frame: pd.DataFrame, **masks: pd.Series) -> None:
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Prepared table must have unique index and column labels.")
    for name, mask in masks.items():
        if not mask.index.equals(frame.index) or not pd.api.types.is_bool_dtype(mask.dtype):
            raise ValueError(f"{name} must be a boolean Series aligned to the prepared table.")
        if mask.isna().any() or not mask.any():
            raise ValueError(f"{name} must select rows without missing mask entries.")

    times = pd.to_datetime(frame[TIMESTAMP], errors="raise")
    if times.isna().any():
        raise ValueError("Prepared table contains missing timestamps.")
    fit, score = masks["fit"], masks["score"]
    inner_fit, early_stop = masks["inner_fit"], masks["early_stop"]
    if not fit.equals(inner_fit | early_stop):
        raise ValueError("Full fitting rows must be the union of the inner fit and early-stopping rows.")
    if times.loc[inner_fit].max() >= times.loc[early_stop].min():
        raise ValueError("Early stopping must use timestamps strictly after inner fitting.")
    if times.loc[fit | inner_fit | early_stop].max() >= times.loc[score].min():
        raise ValueError("Scoring must use timestamps strictly after all fitting and early stopping.")


def _validate_columns(
    frame: pd.DataFrame, columns: Sequence[str], *, view: str, forbidden: set[str],
) -> list[str]:
    selected = list(columns)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(f"{view} must specify at least one column with no duplicates.")
    unavailable = set(selected).difference(frame.columns)
    if unavailable:
        raise ValueError(f"{view} columns are missing from the prepared table: {sorted(unavailable)}")
    prohibited = forbidden.intersection(selected)
    if prohibited:
        raise ValueError(f"{view} cannot include {sorted(prohibited)}.")
    return selected


def _target_log1p(frame: pd.DataFrame) -> np.ndarray:
    values = pd.to_numeric(frame[TARGET], errors="raise").to_numpy(na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Selected meter readings must be finite and nonnegative kWh.")
    return np.log1p(values).astype(np.float32)


def _checked_additions(output: pd.DataFrame, source_index: pd.Index) -> pd.DataFrame:
    if not isinstance(output, pd.DataFrame) or not output.index.equals(pd.RangeIndex(len(source_index))):
        raise ValueError("An extractor must return a DataFrame preserving the input row order and index.")
    if not output.columns.is_unique or not all(isinstance(column, str) for column in output.columns):
        raise ValueError("Extractor feature names must be unique strings.")
    forbidden = _NON_PREDICTORS.intersection(output.columns)
    if forbidden:
        raise ValueError(f"Extractor returned forbidden predictor columns: {sorted(forbidden)}")
    return output.set_axis(source_index)


def _extract_stage(
    fit: pd.DataFrame,
    predict: pd.DataFrame,
    extractor: Callable[..., pd.DataFrame],
    columns: list[str],
    y_fit: np.ndarray,
    fit_target: str,
    observer: Callable[..., Any] | None = None,
    stage: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Supply a positional index so a persisted row key cannot enter the feature code.
    fit_input = fit.loc[:, columns].reset_index(drop=True)
    fit_input[TARGET] = y_fit if fit_target == "log1p" else fit[TARGET].to_numpy()
    predict_input = predict.loc[:, columns].reset_index(drop=True)
    cache: dict[str, Any] = {"label_col": TARGET, "exclude_building_id": True}
    fit_features = _checked_additions(
        extractor(fit_input, cache=cache, mode="fit_transform", label_col=TARGET, exclude_building_id=True),
        fit.index,
    )
    predict_features = _checked_additions(
        extractor(predict_input, cache=cache, mode="transform", label_col=TARGET, exclude_building_id=True),
        predict.index,
    )
    if fit_features.shape[1] == 0 or not fit_features.columns.equals(predict_features.columns):
        raise ValueError("Extractor must return the same nonempty feature schema during fit and transform.")
    if observer is not None:
        observer(
            "extracted", stage=stage, cache=cache, fit_features=fit_features,
            predict_features=predict_features, fit_frame=fit, predict_frame=predict,
        )
    return fit_features, predict_features


def _matrix(frame: pd.DataFrame, columns: list[str], additions: pd.DataFrame | None) -> pd.DataFrame:
    view = frame.loc[:, columns]
    if additions is None:
        return view.copy()
    collisions = additions.columns.intersection(view.columns)
    if not collisions.empty:
        raise ValueError(f"Extractor feature names collide with predictors: {collisions.tolist()}")
    return pd.concat([view, additions], axis=1)


def _learner_matrices(
    fit: pd.DataFrame, predict: pd.DataFrame, y_fit: np.ndarray,
) -> tuple[lgb.Dataset, pd.DataFrame, list[str]]:
    categories = [
        name for name, dtype in fit.dtypes.items()
        if name in _CATEGORICAL or isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype)
    ]
    for name in categories:
        fit[name] = fit[name].astype("category").cat.remove_unused_categories()
        predict[name] = pd.Categorical(predict[name], dtype=fit[name].dtype)

    fit[TARGET] = y_fit
    x_fit, labels, categories = tree_prepare_tabular_matrices(fit, TARGET, [], categories)
    dataset = lgb.Dataset(x_fit, label=labels, categorical_feature=categories)
    return dataset, predict, categories


def evaluate_fold(
    frame: pd.DataFrame,
    *,
    inner_fit: pd.Series,
    early_stop: pd.Series,
    fit: pd.Series,
    score: pd.Series,
    raw_columns: Sequence[str],
    base_columns: Sequence[str],
    learner: Mapping[str, float | int],
    extractor: Callable[..., pd.DataFrame] | None = None,
    extractor_columns: Sequence[str] | None = None,
    extractor_extra_context: Sequence[str] = (),
    extractor_fit_target: str = "log1p",
    arms: Iterable[str] | None = None,
    return_score_features: bool = False,
    observer: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fit matched LightGBM arms for one prepared chronological fold.

    Masks select eligible rows for inner fitting, early stopping, refitting, and
    scoring. The extractor gets only declared observations and training labels in
    its fit units. Its ordered output is reused in both augmented learner views.
    """
    _validate_masks(frame, inner_fit=inner_fit, early_stop=early_stop, fit=fit, score=score)
    if arms is None:
        selected = _ARMS if extractor is not None else ("base",)
    else:
        selected = tuple(arms)
    if not selected or len(set(selected)) != len(selected) or set(selected).difference(_ARMS):
        raise ValueError(f"Choose distinct arms from {_ARMS}.")
    needs_additions = any(arm != "base" for arm in selected)
    if needs_additions and extractor is None:
        raise ValueError("The requested feature arms require an extractor.")
    if extractor_fit_target not in {"log1p", "kwh"}:
        raise ValueError("Extractor fit target units must be 'log1p' or 'kwh'.")
    raw = _validate_columns(frame, raw_columns, view="raw learner view", forbidden=_NON_PREDICTORS)
    base = _validate_columns(frame, base_columns, view="engineered learner view", forbidden=_NON_PREDICTORS)
    if needs_additions:
        extra_context = set(extractor_extra_context)
        if extra_context:
            _validate_columns(frame, list(extractor_extra_context), view="explicit extra extractor context", forbidden=_NON_PREDICTORS)
        observed = _validate_columns(
            frame, raw if extractor_columns is None else extractor_columns,
            view="extractor inputs", forbidden=set(frame.columns).difference(set(raw) | _EXTRACTOR_CONTEXT | extra_context),
        )
    unknown = set(learner).difference(DEFAULT_LEARNER)
    if unknown:
        raise ValueError(f"Unknown LightGBM settings: {sorted(unknown)}")
    settings = {**DEFAULT_LEARNER, **learner}
    common_set_seed(int(settings["seed"]))
    params = {name: value for name, value in settings.items() if name not in _FIT_CONTROL}
    params.update(objective="regression", metric="rmse", verbosity=-1)

    iters: dict[str, int] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for fit_mask, predict_mask, stage in [(inner_fit, early_stop, "inner"), (fit, score, "outer")]:
        fit_frame = frame.loc[fit_mask]
        predict_frame = frame.loc[predict_mask]
        y_fit, y_predict = _target_log1p(fit_frame), _target_log1p(predict_frame)
        fit_features, predict_features = None, None
        if needs_additions:
            LOGGER.info("%s: extracting features for %s fit and %s evaluation rows", stage, len(fit_frame), len(predict_frame))
            fit_features, predict_features = _extract_stage(
                fit_frame, predict_frame, extractor, observed, y_fit, extractor_fit_target,
                observer=observer, stage=stage,
            )

        for arm in selected:
            LOGGER.info("%s: preparing LightGBM arm %s", stage, arm)
            columns = raw if arm == "raw_plus" else base
            train_set, x_predict, categories = _learner_matrices(
                _matrix(fit_frame, columns, None if arm == "base" else fit_features),
                _matrix(predict_frame, columns, None if arm == "base" else predict_features),
                y_fit,
            )
            if stage == "inner":
                validation = lgb.Dataset(x_predict, label=y_predict, categorical_feature=categories, reference=train_set)
                LOGGER.info("%s: training LightGBM arm %s", stage, arm)
                booster = lgb.train(
                    params, train_set, num_boost_round=int(settings["n_estimators"]),
                    valid_sets=[validation],
                    callbacks=(observer("callbacks", stage=stage, arm=arm) if observer else []) + [lgb.early_stopping(
                        stopping_rounds=int(settings["early_stopping_rounds"]), first_metric_only=True,
                        min_delta=float(settings["early_stopping_min_delta"]), verbose=False,
                    )],
                )
                iters[arm] = int(booster.best_iteration or settings["n_estimators"])
                if observer is not None:
                    observer("fitted", stage=stage, arm=arm, booster=booster, best_iteration=iters[arm])
                del validation
            else:
                LOGGER.info("%s: training LightGBM arm %s for %s rounds", stage, arm, iters[arm])
                booster = lgb.train(
                    params, train_set, num_boost_round=iters[arm],
                    callbacks=observer("callbacks", stage=stage, arm=arm) if observer else None,
                )
                predictions = booster.predict(x_predict, num_iteration=iters[arm], num_threads=int(settings["num_threads"]))
                metrics[arm] = {
                    "rmsle": float(np.sqrt(np.mean(np.square(y_predict - predictions)))),
                    "n_fit": len(fit_frame),
                    "n_score": len(predict_frame),
                    "best_iteration": iters[arm],
                    "columns": list(x_predict.columns),
                }
                if observer is not None:
                    observer(
                        "fitted", stage=stage, arm=arm, booster=booster,
                        best_iteration=iters[arm], score_frame=predict_frame,
                        predictions=predictions, target_log1p=y_predict,
                    )
            del booster, train_set, x_predict
        del fit_frame, fit_features, y_fit, y_predict

    result: dict[str, Any] = {"metrics": metrics}
    if return_score_features:
        result["score_base"] = predict_frame.loc[:, base].copy()
        result["score_additions"] = predict_features
    return result

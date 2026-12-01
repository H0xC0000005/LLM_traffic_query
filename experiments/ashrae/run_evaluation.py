"""Run one matched ASHRAE comparison on an explicitly supplied prepared table."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ashrae.data import feature_views, fold_masks, load_prepared_table
from experiments.ashrae.evaluation import DEFAULT_LEARNER, evaluate_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-parquet", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--evaluation", choices=("development", "final"), default="final")
    feature_source = parser.add_mutually_exclusive_group()
    feature_source.add_argument("--extractor", type=Path)
    feature_source.add_argument("--human-encoder", choices=("rank2", "rank4", "rank5", "rank25"))
    parser.add_argument("--extractor-symbol", default="extract_expert_features")
    parser.add_argument("--extractor-options", type=json.loads, default="{}")
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--export-correction-stats", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_LEARNER["seed"])
    parser.add_argument("--num-threads", type=int, default=DEFAULT_LEARNER["num_threads"])
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_LEARNER["n_estimators"])
    parser.add_argument(
        "--min-data-in-leaf", type=int, default=DEFAULT_LEARNER["min_data_in_leaf"]
    )
    parser.add_argument(
        "--early-stopping-rounds", type=int, default=DEFAULT_LEARNER["early_stopping_rounds"]
    )
    args = parser.parse_args()
    if not isinstance(args.extractor_options, dict):
        parser.error("Extractor options must be a JSON object.")
    if args.extractor_options and args.extractor is None:
        parser.error("Extractor options require a custom extractor file.")
    if args.export_correction_stats and (
        args.evaluation != "development" or args.extractor is None or args.mapping is None
    ):
        parser.error("Correction statistics require development evaluation, an extractor and its mapping.")
    if args.mapping is not None and args.extractor is None:
        parser.error("An extractor mapping requires an extractor file.")
    return args


def load_feature_source(args: argparse.Namespace, *, extractor_options: dict | None = None):
    if args.human_encoder is not None:
        legacy = REPO_ROOT / "tests" / "energy_prediction"
        sys.path.append(str(legacy))
        from supplementary_feature_registry import get_supplementary_extractor

        extractor = get_supplementary_extractor(args.human_encoder)
        source = Path(inspect.getfile(extractor))
        if args.human_encoder == "rank5":
            def rank5_with_historical_calendar(frame, **options):
                return extractor(frame.assign(is_holiday_any=frame["IsHoliday"]), **options)

            return rank5_with_historical_calendar, source, ("base_plus",), "kwh"
        return extractor, source, ("base_plus",), "kwh"

    if args.extractor is None:
        return None, None, ("base",), "log1p"

    source = args.extractor.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("ashrae_frozen_extractor", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import extractor from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    extractor = getattr(module, args.extractor_symbol)
    if not callable(extractor):
        raise TypeError(f"Extractor symbol {args.extractor_symbol!r} must be callable.")
    parameters = inspect.signature(extractor).parameters
    runtime_options = extractor_options or {}
    reserved = {"cache", "mode", "fit", "label_col", "exclude_building_id"}
    invalid = set(runtime_options).difference(parameters) | set(runtime_options).intersection(reserved)
    if invalid:
        raise ValueError(f"Unsupported extractor runtime options: {sorted(invalid)}")

    def invoke(frame, *, cache, mode, label_col, exclude_building_id):
        # Archives contain both the integrated mode protocol and generated fit flags.
        options = {
            "cache": cache,
            "mode": mode,
            "fit": mode == "fit_transform",
            "label_col": label_col,
            "exclude_building_id": exclude_building_id,
        }
        if "mode" not in parameters and "fit" not in parameters:
            # A stateless candidate gets observations in both passes.
            frame = frame.drop(columns=[label_col], errors="ignore")
        return extractor(frame, **{key: val for key, val in options.items() if key in parameters}, **runtime_options)

    return invoke, source, ("raw_plus", "base_plus"), "log1p"


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    input_path = args.data_parquet.resolve(strict=True)
    mapping = args.mapping.resolve(strict=True) if args.mapping else None
    extractor, source, arms, extractor_fit_target = load_feature_source(args, extractor_options=args.extractor_options)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    learner = {
        **DEFAULT_LEARNER,
        "seed": args.seed,
        "num_threads": args.num_threads,
        "n_estimators": args.n_estimators,
        "min_data_in_leaf": args.min_data_in_leaf,
        "early_stopping_rounds": args.early_stopping_rounds,
    }
    frame = load_prepared_table(input_path)
    masks = fold_masks(frame, evaluation=args.evaluation)
    raw_columns, base_columns, extractor_columns = feature_views(frame)
    record = {
        "data_parquet": str(input_path),
        "evaluation": args.evaluation,
        "learner": learner,
        "windows": {
            name: {
                "rows": int(mask.sum()),
                "first_timestamp": frame.loc[mask, "timestamp"].min().isoformat(),
                "last_timestamp": frame.loc[mask, "timestamp"].max().isoformat(),
            }
            for name, mask in masks.items()
        },
        "columns": {"raw": raw_columns, "base": base_columns, "extractor": extractor_columns},
        "arms": list(arms),
        "human_encoder": args.human_encoder,
        "extractor_fit_target": extractor_fit_target if source else None,
        "extractor_options": args.extractor_options,
        "extractor": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        if source else None,
        "mapping": {"path": str(mapping), "sha256": hashlib.sha256(mapping.read_bytes()).hexdigest()}
        if mapping else None,
    }
    (args.output_dir / "evaluation_settings.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )

    result = evaluate_fold(
        frame,
        **masks,
        raw_columns=raw_columns,
        base_columns=base_columns,
        learner=learner,
        extractor=extractor,
        extractor_columns=extractor_columns,
        arms=arms,
        extractor_fit_target=extractor_fit_target,
        return_score_features=args.export_correction_stats,
    )
    if args.export_correction_stats:
        from experiments.ashrae.correction import write_development_stats

        result["metrics"]["correction_stats"] = write_development_stats(
            args.output_dir,
            base=result["score_base"],
            additions=result["score_additions"],
            extractor_path=source,
            mapping_path=mapping,
        )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result["metrics"], indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

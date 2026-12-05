"""Plan or run one bounded-scope ASHRAE development diagnostic condition.

--plan does not load observations or create output directories. --run is required
for execution; a full-cohort invocation still needs the agreed batch approval.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ashrae.data import BASE_COLUMNS, FIRST_DATE, PREPARED_COLUMNS, RAW_COLUMNS, WINDOWS, feature_views, fold_masks, load_prepared_table
from experiments.ashrae.evaluation import DEFAULT_LEARNER, _extract_stage, _target_log1p, evaluate_fold
from experiments.ashrae.refinement_variants import CONDITIONS, VariantExtractor, condition_record, file_record, mapping_for

CUSTOM_CONDITIONS = {"custom", "A-plus-BP", "R0-plus-reliability"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=(*CONDITIONS, *sorted(CUSTOM_CONDITIONS)), required=True)
    parser.add_argument("--data-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("statistics", "fit"), default="fit")
    parser.add_argument("--statistics-only", dest="stage", action="store_const", const="statistics")
    parser.add_argument("--arms", nargs="+", choices=("base", "raw_plus", "base_plus"))
    parser.add_argument("--legacy-input-view", choices=("historical", "common"), default="historical")
    parser.add_argument("--legacy-execution", choices=("original", "scoped"), default="original")
    parser.add_argument("--export-correction-stats", action="store_true")
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--extractor-symbol", default="extract_expert_features")
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--extractor-fit-target", choices=("log1p", "kwh"), default="log1p")
    parser.add_argument("--extractor-options", type=json.loads, default={})
    parser.add_argument("--context-bindings", type=Path, help="Explicit target-free caller-cache binding manifest (JSON).")
    parser.add_argument("--context-artifact", type=Path, help="Frozen supplied-context manifest, prepared independently of query batches.")
    parser.add_argument("--context-source", type=Path, help="Independent prepared Parquet context source; default is the complete supplied evaluation input.")
    parser.add_argument("--seed", type=int, default=DEFAULT_LEARNER["seed"])
    parser.add_argument("--num-threads", type=int, default=DEFAULT_LEARNER["num_threads"])
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_LEARNER["n_estimators"])
    parser.add_argument("--min-data-in-leaf", type=int, default=DEFAULT_LEARNER["min_data_in_leaf"])
    parser.add_argument("--early-stopping-rounds", type=int, default=DEFAULT_LEARNER["early_stopping_rounds"])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if (args.context_artifact or args.context_source) and not args.context_bindings:
        parser.error("Context source/artifact requires --context-bindings")
    if args.context_artifact and args.context_source:
        parser.error("Choose a frozen context artifact or an independent context source")
    if args.condition == "L-no-BP-no-reliability" and (args.legacy_input_view != "historical" or args.legacy_execution != "scoped"):
        parser.error("L-no-BP-no-reliability requires its historical input contract and explicit scoped legacy execution")
    if args.context_bindings and args.condition not in CUSTOM_CONDITIONS:
        parser.error("Explicit supplied-context binding is opt-in for custom frozen programs; historical variants keep their original bindings")
    if args.condition in CUSTOM_CONDITIONS:
        if args.extractor is None or args.mapping is None or not isinstance(args.extractor_options, dict):
            parser.error("Custom frozen conditions require --extractor, --mapping and object-valued --extractor-options")
        if args.condition == "A-plus-BP" and (args.extractor_fit_target != "log1p" or not args.context_bindings or not args.context_artifact):
            parser.error("A-plus-BP preserves log1p recipient units and requires its frozen supplied-context bindings/artifact")
        if args.condition == "A-plus-BP" and args.legacy_execution != "scoped":
            parser.error("A-plus-BP requires explicit --legacy-execution scoped for its qualified BP-only component")
        if args.condition == "R0-plus-reliability" and (args.extractor_fit_target != "log1p" or not args.context_bindings or not args.context_artifact or args.legacy_execution != "scoped"):
            parser.error("R0-plus-reliability requires log1p recipient units, frozen context bindings/artifact and explicit scoped legacy execution")
    elif args.extractor or args.mapping or args.extractor_options:
        parser.error("Custom extractor settings require --condition custom")
    if args.condition == "base" and (args.stage == "statistics" or args.export_correction_stats):
        parser.error("Correction statistics require an addition-feature condition")
    args.arms = args.arms or (["base"] if args.condition == "base" else ["base_plus"])
    if len(set(args.arms)) != len(args.arms):
        parser.error("Each arm may be selected once")
    if args.condition == "base" and args.arms != ["base"]:
        parser.error("The base condition only supports the base arm")
    if args.condition != "base" and args.arms == ["base"]:
        parser.error("Select an addition arm or use --condition base")
    return args


def make_plan(args) -> dict:
    data = args.data_parquet.resolve(strict=True)
    if args.condition in CUSTOM_CONDITIONS:
        variant = {
            "condition": "custom", "components": [file_record(args.extractor)],
            "source_mappings": [file_record(args.mapping)],
            "extractor_fit_target": args.extractor_fit_target,
            "extractor_options": args.extractor_options,
            "symbol": args.extractor_symbol,
        }
        if args.condition == "A-plus-BP":
            from experiments.ashrae.legacy_components import execution_record
            from experiments.ashrae.bp_transfer import transfer_mapping
            mapping = transfer_mapping(json.loads(args.mapping.read_text(encoding="utf-8")))
            variant.update(condition="A-plus-BP", output_columns=[name for row in mapping for name in row["feature_names"]],
                output_mapping=mapping, output_width=sum(len(row["feature_names"]) for row in mapping),
                component_fit_targets={"A": "log1p_float32", "legacy_BP": "raw_kwh"}, evaluator_fit_target="kwh",
                composite_adapter=file_record(ROOT / "experiments/ashrae/bp_transfer.py"),
                legacy_execution=execution_record(("balance_point",)),
                cache_policy="Fresh inner/outer caches; independent A and legacy_BP components; A retains its fixed supplied weather")
        if args.condition == "R0-plus-reliability":
            from experiments.ashrae.legacy_components import execution_record
            from experiments.ashrae.reliability_transfer import transfer_mapping
            mapping = transfer_mapping(json.loads(args.mapping.read_text(encoding="utf-8")))
            variant.update(condition=args.condition, output_columns=[name for row in mapping for name in row["feature_names"]],
                output_mapping=mapping, output_width=sum(len(row["feature_names"]) for row in mapping),
                component_fit_targets={"R0": "log1p_float32", "legacy_reliability": "no_target_fitting"}, evaluator_fit_target="log1p",
                composite_adapter=file_record(ROOT / "experiments/ashrae/reliability_transfer.py"),
                legacy_execution=execution_record(("reliability",)),
                input_bridge={"is_holiday_any": "admitted IsHoliday", "is_weekend": "admitted weekday >= 5", "other_inputs": "unchanged admitted common view; no target"},
                cache_policy="Fresh inner/outer caches; independent R0 and legacy_reliability; fixed recipient context; reliability train-state frozen for score")
    else:
        variant = condition_record(args.condition, legacy_input_view=args.legacy_input_view, legacy_execution=args.legacy_execution)
        variant["output_columns"] = [name for block in mapping_for(args.condition) for name in block["feature_names"]]
    tail, cutoff, end = WINDOWS["development"]
    context = None
    if args.context_bindings:
        from experiments.ashrae.context_provider import validate_bindings
        document = json.loads(args.context_bindings.read_text(encoding="utf-8"))
        bindings = validate_bindings(document)
        if document.get("extractor_sha256") and document["extractor_sha256"] != variant["components"][0]["sha256"]:
            raise ValueError("Context bindings are for a different frozen extractor")
        context = {"bindings": file_record(args.context_bindings), "entries": bindings,
                   "policy": "Fixed permitted context prepared independently of fit/score query selection"}
        if args.context_artifact:
            context["artifact"] = file_record(args.context_artifact)
        elif args.context_source:
            context["source"] = str(args.context_source.resolve(strict=True))
        else:
            context["source"] = "complete supplied prepared input; target-free projection before fold/query selection"
    mapping_document = json.loads(args.mapping.read_text(encoding="utf-8")) if args.condition in CUSTOM_CONDITIONS else mapping_for(args.condition)
    if args.condition == "A-plus-BP":
        from experiments.ashrae.bp_transfer import transfer_mapping
        mapping_document = transfer_mapping(mapping_document)
    if args.condition == "R0-plus-reliability":
        from experiments.ashrae.reliability_transfer import transfer_mapping
        mapping_document = transfer_mapping(mapping_document)
    additions = sum(len(row["feature_names"]) for row in mapping_document)
    return {
        "data_parquet": str(data), "output_dir": str(args.output_dir.resolve()),
        "evaluation": "development", "stage": args.stage, "arms": args.arms,
        "variant": variant,
        "evaluator_fit_target": None if args.condition == "base" else (args.extractor_fit_target if args.condition in {"custom", "R0-plus-reliability"} else "kwh"),
        "expected_addition_features": additions,
        "expected_learner_widths": {arm: (len(BASE_COLUMNS) if arm != "raw_plus" else len(RAW_COLUMNS)) + (0 if arm == "base" else additions) for arm in args.arms},
        "supplied_context": context,
        "windows": {
            "inner_fit": [FIRST_DATE.isoformat(), tail.isoformat()],
            "early_stop": [tail.isoformat(), cutoff.isoformat()],
            "fit": [FIRST_DATE.isoformat(), cutoff.isoformat()],
            "score": [cutoff.isoformat(), end.isoformat()],
        },
        "window_convention": "start inclusive, end exclusive",
        "learner": {**DEFAULT_LEARNER, **{
            name: getattr(args, name) for name in ("seed", "num_threads", "n_estimators", "min_data_in_leaf", "early_stopping_rounds")
        }},
        "expected_model_fits": 0 if args.stage == "statistics" else 2 * len(args.arms),
        "statistics_rows": "development score observations, after fitting feature state on development fit rows; no score targets admitted",
        "export_correction_stats": args.export_correction_stats or args.stage == "statistics",
        "provenance": {
            "runner": file_record(Path(__file__)),
            "data_contract": file_record(ROOT / "experiments/ashrae/data.py"),
            "evaluator": file_record(ROOT / "experiments/ashrae/evaluation.py"),
            "statistics_writer": file_record(ROOT / "experiments/ashrae/correction.py"),
            "evidence_exporter": file_record(ROOT / "experiments/ashrae/refinement_evidence.py"),
            "context_provider": file_record(ROOT / "experiments/ashrae/context_provider.py") if args.context_bindings else None,
            "composite_adapter": (file_record(ROOT / "experiments/ashrae/bp_transfer.py") if args.condition == "A-plus-BP" else (file_record(ROOT / "experiments/ashrae/reliability_transfer.py") if args.condition == "R0-plus-reliability" else None)),
        },
    }


def _extractor(args):
    if args.condition == "base":
        return None, None, None, []
    if args.condition not in CUSTOM_CONDITIONS:
        extractor = VariantExtractor(args.condition, legacy_input_view=args.legacy_input_view, legacy_execution=args.legacy_execution)
        return extractor, "kwh", ROOT / "experiments/ashrae/refinement_variants.py", extractor.mapping
    from experiments.ashrae.run_evaluation import load_feature_source
    args.human_encoder = None
    extractor, source, _, _ = load_feature_source(args, extractor_options=args.extractor_options)
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    return extractor, args.extractor_fit_target, source, mapping


def run(args, *, loader=load_prepared_table) -> dict:
    """Execute one explicitly selected condition; loader injection is for bounded tests."""
    plan = make_plan(args)
    if args.plan:
        return plan
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    record = {**plan, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "interpreter": sys.executable, "python": platform.python_version(), "command": sys.argv,
              "resolved_arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}}

    def save_status(status, **extra):
        record.update(status=status, elapsed_seconds=time.monotonic() - started, **extra)
        (output / "evaluation_settings.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    save_status("running")
    try:
        import importlib.metadata
        record["packages"] = {name: importlib.metadata.version(name) for name in ("pandas", "numpy", "lightgbm", "pyarrow")}
        record["git"] = {
            name: subprocess.run(["git", "rev-parse", *command], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
            for name, command in (("branch", ["--abbrev-ref", "HEAD"]), ("commit", ["HEAD"]))
        }
        extractor, units, source, mapping = _extractor(args)
        mapping_path = None
        frame = loader(args.data_parquet)
        if args.context_bindings:
            from experiments.ashrae.context_provider import (
                SuppliedContext, ContextBoundExtractor, parquet_batches,
            )
            bindings = json.loads(args.context_bindings.read_text(encoding="utf-8"))
            if args.context_artifact:
                context = SuppliedContext.load(args.context_artifact)
            elif args.context_source:
                context = SuppliedContext.from_batches(
                    parquet_batches(args.context_source, bindings), bindings,
                    source_provenance={"source_parquet": str(args.context_source.resolve()), "bindings": file_record(args.context_bindings)},
                )
            else:
                context = SuppliedContext.from_frame(
                    frame, bindings, source_provenance={"source_parquet": str(args.data_parquet.resolve()), "bindings": file_record(args.context_bindings)},
                )
            # Preparation precedes fold selection. The context is immutable
            # caller input; generated state remains separate per evaluator stage.
            context_manifest = context.save(output / "supplied_context")
            (output / "runtime_bindings.json").write_text(json.dumps(bindings, indent=2) + "\n", encoding="utf-8")
            record["supplied_context"] = {**plan["supplied_context"], "manifest": file_record(context_manifest),
                                          "preparation": context.receipt}
            extractor = ContextBoundExtractor(extractor, context, bindings)
        if args.condition == "A-plus-BP":
            from experiments.ashrae.bp_transfer import BPTransferExtractor
            extractor = BPTransferExtractor(extractor, mapping)
            mapping = extractor.mapping
            units = "kwh"
        if args.condition == "R0-plus-reliability":
            from experiments.ashrae.reliability_transfer import ReliabilityTransferExtractor
            extractor = ReliabilityTransferExtractor(extractor, mapping)
            mapping = extractor.mapping
        if mapping:
            mapping_path = output / "feature_mapping.json"
            mapping_path.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
        masks = fold_masks(frame, evaluation="development")
        record["rows"] = {name: int(mask.sum()) for name, mask in masks.items()}
        raw, base, admitted = feature_views(frame)
        extra_context = []
        if args.condition.startswith("L") and args.legacy_input_view == "historical":
            admitted = [name for name in PREPARED_COLUMNS if name not in {"building_id", "meter_reading"}]
            extra_context = list(BASE_COLUMNS)
        record["columns"] = {"raw": raw, "base": base, "extractor": admitted}
        record["extractor_fit_target"] = units
        if isinstance(extractor, VariantExtractor) and args.condition.startswith("S-calendar"):
            context_rows = masks["fit"] | masks["score"]
            extractor.bind_calendar_context(frame, mask=context_rows)
            record["calendar_context"] = {"columns": ["site_id", "timestamp", "IsHoliday"],
                                          "site_day_entries": len(extractor._calendar), "visibility": "strictly before each row timestamp"}
        from experiments.ashrae.refinement_evidence import DiagnosticEvidence
        evidence = DiagnosticEvidence(output / "diagnostics")
        if args.stage == "statistics":
            fit_frame, score_frame = frame.loc[masks["fit"]], frame.loc[masks["score"]]
            _, additions = _extract_stage(
                fit_frame, score_frame, extractor, admitted, _target_log1p(fit_frame), units,
                observer=evidence, stage="statistics",
            )
            stats_base = score_frame.loc[:, base]
            result = {"metrics": {}, "new_model_fits": 0}
        else:
            result = evaluate_fold(
                frame, **masks, raw_columns=raw, base_columns=base, learner=plan["learner"],
                extractor=extractor, extractor_columns=admitted, extractor_extra_context=extra_context,
                extractor_fit_target=units or "log1p",
                arms=args.arms, return_score_features=args.export_correction_stats, observer=evidence,
            )
            if args.export_correction_stats:
                stats_base, additions = result.pop("score_base"), result.pop("score_additions")
            result["new_model_fits"] = 2 * len(args.arms)
        if plan["export_correction_stats"]:
            from experiments.ashrae.correction import write_development_stats
            result["correction_stats"] = write_development_stats(
                output, base=stats_base, additions=additions, extractor_path=source, mapping_path=mapping_path,
            )
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        save_status("complete")
        return result
    except Exception as error:
        save_status("failed", error=f"{type(error).__name__}: {error}")
        raise


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()

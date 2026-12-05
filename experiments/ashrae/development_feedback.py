"""Restricted bridge to the existing matched ASHRAE development evaluator.

Planning uses the declared energy interpreter and never reads cohort observations.
Execution is deliberately a subprocess recipe: the caller owns authorization,
serialization, resource guards and durable run supervision. Never give a model
the evaluator's diagnostics directory; export the small evidence records here.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("pandas", "numpy", "lightgbm", "pyarrow")
EXPECTED_ROWS = {"inner_fit": 13487272, "early_stop": 776650,
                 "fit": 14263922, "score": 2494235}
_CHECKS = {"mapping_matches", "input_unchanged", "fit_only_labels",
           "log1p_fit_units", "fresh_stage_state", "target_perturbation_invariant",
           "query_order_invariant", "supplied_context_immutable"}
_STATS = {"mean", "std", "min", "max", "p5", "p50", "p95", "dead_frac",
          "nan", "inf", "n_samples", "finite"}
_NON_FEATURES = {"meter_reading", "target", "prediction", "predictions", "residual",
                 "residuals", "building_id", "row_id", "pair_id", "timestamp"}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _file(path):
    path = Path(path).resolve(strict=True)
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _cohort_identity(path):
    """Metadata inventory only; preserve the prepared cohort without rescanning it."""
    path = Path(path).resolve(strict=True)
    files = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
    if not files:
        raise ValueError("Prepared cohort has no Parquet partitions")
    return {"path": str(path), "identity_kind": "prepared_partition_metadata",
            "files": [{"path": str(p), "bytes": p.stat().st_size,
                       "mtime_ns": p.stat().st_mtime_ns} for p in files]}


def _target_environment(interpreter):
    command = [str(interpreter), "-c", "import importlib.metadata,json,platform;"
               "from experiments.ashrae.data import RAW_COLUMNS,BASE_COLUMNS,EXTRACTOR_COLUMNS;"
               "print(json.dumps({'python':platform.python_version(),'packages':"
               "{n:importlib.metadata.version(n) for n in " + repr(PACKAGES) + "},"
               "'columns':{'raw':RAW_COLUMNS,'base':BASE_COLUMNS,'extractor':EXTRACTOR_COLUMNS}}))"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return {**json.loads(result.stdout), "interpreter": _file(interpreter)}


def build_job(*, candidate_id: str, extractor: Path, mapping: Path,
              context_bindings: Path, context_artifact: Path, data_parquet: Path,
              output_dir: Path, interpreter: Path,
              extractor_symbol="extract_expert_features", extractor_options=None,
              stage="fit", expected_rows=None, dependency_files=(),
              export_feature_statistics=False) -> dict:
    """Resolve a custom/base-plus recipe without loading cohort observations.

    ``expected_rows`` is an explicit fixture override; production defaults to the
    archived full-cohort development inventory. No learner knob is exposed here.
    The returned run_command is for a resource supervisor, not automatic launch.
    """
    if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", candidate_id):
        raise ValueError("Candidate identity must be a nonempty simple identifier")
    if stage not in {"fit", "statistics"}:
        raise ValueError("Choose fit or statistics stage")
    if type(export_feature_statistics) is not bool:
        raise ValueError("Feature-statistics export must be boolean")
    if extractor_options is None:
        extractor_options = {}
    if not isinstance(extractor_options, dict):
        raise ValueError("Extractor options must be an object")
    extractor, mapping, context_bindings, context_artifact, interpreter = (
        Path(p).resolve(strict=True) for p in
        (extractor, mapping, context_bindings, context_artifact, interpreter))
    output_dir = Path(output_dir).resolve()
    bindings = _json(context_bindings)
    if bindings.get("extractor_sha256") and bindings["extractor_sha256"] != _file(extractor)["sha256"]:
        raise ValueError("Context bindings refer to another extractor")
    context = _json(context_artifact)
    if context.get("schema_version") != "ashrae.supplied_context.v1" or context.get("target_values_consumed") is not False:
        raise ValueError("Require an existing frozen target-free supplied-context manifest")
    context_files = []
    for row in context.get("tables", {}).values():
        path = (context_artifact.parent / row["file"]).resolve(strict=True)
        if not path.is_relative_to(context_artifact.parent):
            raise ValueError("Context payload must be inside its artifact directory")
        # Hash the independently supplied context, never the labeled cohort.
        pin = _file(path)
        if pin["sha256"] != row["file_sha256"]:
            raise ValueError("Frozen context payload hash differs")
        context_files.append(pin)
    if not context_files:
        raise ValueError("Supplied context manifest has no tables")
    command = [str(interpreter), "-u", str(ROOT / "experiments/ashrae/run_refinement.py"),
               "--condition", "custom", "--data-parquet", str(Path(data_parquet).resolve(strict=True)),
               "--output-dir", str(output_dir), "--stage", stage, "--arms", "base_plus",
               "--extractor", str(extractor), "--mapping", str(mapping),
               "--extractor-symbol", extractor_symbol, "--extractor-fit-target", "log1p",
               "--extractor-options", json.dumps(extractor_options, sort_keys=True, allow_nan=False),
               "--context-bindings", str(context_bindings), "--context-artifact", str(context_artifact),
               "--seed", "155", "--num-threads", "0", "--n-estimators", "12000",
               "--min-data-in-leaf", "500", "--early-stopping-rounds", "200"]
    if export_feature_statistics:
        command.append("--export-correction-stats")
    planned = subprocess.run([*command, "--plan"], cwd=ROOT, capture_output=True, text=True,
                             check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads(planned.stdout)
    if plan["evaluation"] != "development" or plan["arms"] != ["base_plus"] or plan["evaluator_fit_target"] != "log1p":
        raise ValueError("Resolved evaluator does not preserve the development contract")
    if plan["expected_model_fits"] != (2 if stage == "fit" else 0):
        raise ValueError("Unexpected learner fit budget")
    if plan["export_correction_stats"] != (export_feature_statistics or stage == "statistics"):
        raise ValueError("Resolved feature-statistics export differs from the requested contract")
    mapping_document = _json(mapping)
    names = [name for block in mapping_document for name in block["feature_names"]]
    if not names or len(set(names)) != len(names) or _NON_FEATURES.intersection(names):
        raise ValueError("Mapping needs unique nonempty feature-only names")
    pins = [_file(p) for p in (extractor, mapping, context_bindings, context_artifact, Path(__file__))]
    dependencies = [_file(path) for path in dependency_files]
    if len({pin["path"] for pin in dependencies}) != len(dependencies):
        raise ValueError("Dependency files must be unique")
    pins += dependencies
    pins += context_files
    pins += [p for p in plan["provenance"].values() if p]
    # load_feature_source is part of execution although the older plan does not
    # list it. Pin it and the shared learner utility explicitly.
    pins += [_file(ROOT / p) for p in ("experiments/ashrae/run_evaluation.py",
                                      "tests/energy_prediction/utility.py")]
    environment = _target_environment(interpreter)
    rows = EXPECTED_ROWS if expected_rows is None else expected_rows
    if set(rows) != set(EXPECTED_ROWS) or any(type(v) is not int or v <= 0 for v in rows.values()):
        raise ValueError("Expected rows must name all four nonempty development masks")
    if rows["fit"] != rows["inner_fit"] + rows["early_stop"]:
        raise ValueError("Expected fitting count must equal inner plus stopping counts")
    cohort = _cohort_identity(data_parquet)
    protocol = {"cohort": cohort, "windows": plan["windows"], "learner": plan["learner"],
                "arm": "base_plus", "evaluation": "development", "expected_rows": rows,
                "environment": environment}
    # Candidate source paths are intentionally absent from the protocol shared
    # across candidates. Source bytes, runtime options and bindings belong to the
    # evaluation identity and must all match before any physical fit is reused.
    protocol["implementation"] = {Path(p["path"]).name: p["sha256"] for p in
                                  [*plan["provenance"].values(),
                                   _file(ROOT / "experiments/ashrae/run_evaluation.py"),
                                   _file(ROOT / "tests/energy_prediction/utility.py"), _file(Path(__file__))] if p}
    transform = {"extractor_sha256": _file(extractor)["sha256"], "mapping_sha256": _file(mapping)["sha256"],
                 "symbol": extractor_symbol, "options": extractor_options,
                 "bindings_sha256": _file(context_bindings)["sha256"],
                 "context_sha256": _file(context_artifact)["sha256"], "fit_target": "log1p",
                 "export_feature_statistics": export_feature_statistics}
    if dependencies:
        transform["dependencies"] = sorted([
            {"path": str(Path(pin["path"]).relative_to(extractor.parent))
             if Path(pin["path"]).is_relative_to(extractor.parent) else pin["path"],
             "sha256": pin["sha256"]} for pin in dependencies], key=lambda item: item["path"])
    protocol_id = _digest(protocol)
    evaluation_id = _digest({"protocol_id": protocol_id, "transform": transform, "stage": stage})
    result = {"schema_version": "ashrae.development_job.v1", "candidate_id": candidate_id,
            "evaluation_id": evaluation_id, "protocol_id": protocol_id,
            "split": "development", "arm": "base_plus", "stage": stage,
            "cwd": str(ROOT), "output_dir": str(output_dir),
            "plan_command": [*command, "--plan"], "run_command": [*command, "--run"],
            "plan": plan, "pins": pins, "cohort": cohort, "environment": environment,
            "expected_rows": dict(rows), "transform": transform,
            "reuse_policy": "Exact transformation, context, deterministic two-stage fitting, cohort, runtime and protocol identity only"}
    result["job_sha256"] = _digest(result)
    return result


def verify_job(job):
    """Fail closed when a frozen input, evaluator or environment has changed."""
    if job.get("schema_version") != "ashrae.development_job.v1" or job.get("split") != "development" or job.get("arm") != "base_plus":
        raise ValueError("Unsupported development job")
    if job.get("job_sha256") != _digest({key: value for key, value in job.items() if key != "job_sha256"}):
        raise ValueError("Frozen job record changed")
    for pin in job["pins"]:
        if _file(pin["path"]) != pin:
            raise ValueError("Frozen file changed: " + pin["path"])
    if _cohort_identity(job["cohort"]["path"]) != job["cohort"]:
        raise ValueError("Prepared cohort metadata changed")
    if _target_environment(job["environment"]["interpreter"]["path"]) != job["environment"]:
        raise ValueError("Target interpreter/package environment changed")


def qualify_candidate(job: dict, frame, *, context=None, max_rows=8192) -> dict:
    """Exercise real generated code on supplied bounded chronological rows.

    This is a computation check, with zero model fits. It cannot establish
    scientific meaning, full-data support, task benefit or arbitrary-code safety.
    """
    verify_job(job)
    import numpy as np
    import pandas as pd
    from pandas.testing import assert_frame_equal
    from experiments.ashrae.context_provider import SuppliedContext, ContextBoundExtractor
    from experiments.ashrae.correction import _verify_mapping
    from experiments.ashrae.data import feature_views, fold_masks
    from experiments.ashrae.evaluation import _extract_stage, _target_log1p
    from experiments.ashrae.run_refinement import parse_args, _extractor

    if not 0 < len(frame) <= max_rows:
        raise ValueError("Qualification requires a nonempty explicitly bounded frame")
    args = parse_args(job["plan_command"][3:])
    extractor, units, _, _ = _extractor(args)
    if units != "log1p":
        raise ValueError("Qualification requires retained log1p fit units")
    bindings = _json(args.context_bindings)
    context = context if context is not None else SuppliedContext.load(args.context_artifact)
    artifact = _json(args.context_artifact)
    for key, row in artifact["tables"].items():
        if context.receipt.get("tables", {}).get(key, {}).get("payload_sha256") != row["payload_sha256"]:
            raise ValueError("Injected context does not match the frozen supplied artifact")
    extractor = ContextBoundExtractor(extractor, context, bindings)
    masks = fold_masks(frame, evaluation="development")
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("Bounded fixture must cover all development stages")
    _, base, admitted = feature_views(frame)
    original = frame.copy(deep=True)
    calls, caches, stages = [], [], {}

    def observed(data, *, cache, mode, **kwargs):
        before = data.copy(deep=True)
        has_label = "meter_reading" in data
        if has_label != (mode == "fit_transform"):
            raise ValueError("Labels crossed fit/transform boundary")
        calls.append((mode, has_label))
        result = extractor(data, cache=cache, mode=mode, **kwargs)
        assert_frame_equal(data, before, check_exact=True)
        return result

    def stage_extract(local_frame, fit_mask, score_mask):
        state = []
        def observer(event, **items):
            state.append(items["cache"])
        fitted, predicted = _extract_stage(local_frame.loc[fit_mask], local_frame.loc[score_mask],
                                           observed, admitted, _target_log1p(local_frame.loc[fit_mask]),
                                           "log1p", observer=observer)
        _verify_mapping(Path(args.mapping).read_bytes(), list(fitted.columns))
        if set(predicted.columns).intersection(base):
            raise ValueError("Generated names collide with baseline predictors")
        values = predicted.select_dtypes(include="number").to_numpy(dtype=float)
        if values.size and np.isinf(values).any():
            raise ValueError("Generated additions contain infinite values")
        return fitted, predicted, state[0]

    for fit_name, predict_name, name in (("inner_fit", "early_stop", "inner"), ("fit", "score", "outer")):
        fitted, predicted, cache = stage_extract(frame, masks[fit_name], masks[predict_name])
        caches.append(cache)
        stages[name] = {"n_fit": len(fitted), "n_predict": len(predicted)}
        # Evaluation targets never enter transform; a second actual extraction
        # with perturbed prediction targets must preserve the complete output.
        changed = frame.copy(deep=True)
        changed.loc[masks[predict_name], "meter_reading"] = 1e12
        changed_fit, changed_predict, _ = stage_extract(changed, masks[fit_name], masks[predict_name])
        assert_frame_equal(fitted, changed_fit, check_exact=True)
        assert_frame_equal(predicted, changed_predict, check_exact=True)
        # Reversing query rows must not create caller-context or state drift.
        from copy import deepcopy
        query = frame.loc[masks[predict_name], admitted].iloc[::-1].reset_index(drop=True)
        reordered = observed(query, cache=deepcopy(cache), mode="transform", label_col="meter_reading", exclude_building_id=True)
        assert_frame_equal(predicted.reset_index(drop=True), reordered.iloc[::-1].reset_index(drop=True), check_exact=True)
    if caches[0] is caches[1]:
        raise ValueError("Inner and outer extraction reused mutable fit state")
    assert_frame_equal(frame, original, check_exact=True)
    return {"schema_version": "ashrae.computation_evidence.v1", "candidate_id": job["candidate_id"],
            "status": "qualified", "feature_count": predicted.shape[1], "stage_rows": stages,
            "checks": {key: True for key in sorted(_CHECKS)}, "new_model_fits": 0,
            "scope": "bounded computation and information-boundary checks"}


def _number(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid aggregate " + name)
    if integer and type(value) is not int:
        raise ValueError("Expected integer aggregate " + name)
    return value


def ingest_result(job: dict, result_dir=None, *, incumbent=None) -> dict:
    """Validate saved evaluator identity and create only admitted outcome fields."""
    verify_job(job)
    if job["stage"] != "fit":
        raise ValueError("Statistics-only runs cannot supply learner outcome feedback")
    directory = Path(result_dir or job["output_dir"]).resolve(strict=True)
    settings = _json(directory / "evaluation_settings.json")
    plan = job["plan"]
    for key in ("data_parquet", "evaluation", "stage", "arms", "variant", "evaluator_fit_target",
                "expected_addition_features", "expected_learner_widths", "windows", "learner", "provenance",
                "export_correction_stats"):
        if settings.get(key) != plan[key]:
            raise ValueError("Saved evaluation differs on " + key)
    for key in ("bindings", "artifact", "entries", "policy"):
        if settings.get("supplied_context", {}).get(key) != plan["supplied_context"][key]:
            raise ValueError("Saved context differs on " + key)
    if settings.get("packages") != job["environment"]["packages"] or settings.get("python") != job["environment"]["python"]:
        raise ValueError("Saved evaluation environment differs")
    if settings.get("columns") != job["environment"]["columns"]:
        raise ValueError("Saved predictor/extractor input views differ")
    if Path(settings.get("interpreter", "")).resolve() != Path(job["environment"]["interpreter"]["path"]).resolve():
        raise ValueError("Saved evaluation interpreter differs")
    status = settings.get("status")
    if status not in {"complete", "failed", "running"}:
        raise ValueError("Unsupported evaluation status")
    elapsed = _number(settings.get("elapsed_seconds", 0), "elapsed_seconds")
    result = {"schema_version": "ashrae.development_outcome.v1", "candidate_id": job["candidate_id"],
              "evaluation_id": job["evaluation_id"], "protocol_id": job["protocol_id"],
              "split": "development", "arm": "base_plus", "status": status,
              "rmsle": None, "n_fit": 0, "n_dev": 0,
              "costs": {"elapsed_seconds": elapsed, "learner_fits": None,
                        "physical_new_learner_fits": None, "reused": False}}
    if status != "complete":
        # Failed attempts are retained locally; arbitrary error text can contain
        # row values and is never copied into either module's evidence.
        result["costs"]["learner_fits_attempted_upper_bound"] = 2
        return result
    if settings.get("rows") != job["expected_rows"]:
        raise ValueError("Saved row counts differ from the frozen cohort inventory")
    payload = _json(directory / "metrics.json")
    if set(payload.get("metrics", {})) != {"base_plus"} or payload.get("new_model_fits") != 2:
        raise ValueError("Saved result is not one matched two-fit base-plus evaluation")
    metrics = payload["metrics"]["base_plus"]
    mapping = _json(job["plan"]["variant"]["source_mappings"][0]["path"])
    additions = [name for block in mapping for name in block["feature_names"]]
    if metrics.get("columns") != [*job["environment"]["columns"]["base"], *additions]:
        raise ValueError("Scored representation differs from the frozen feature mapping")
    if _json(directory / "feature_mapping.json") != mapping:
        raise ValueError("Saved output mapping differs from the frozen candidate")
    rmsle = _number(metrics["rmsle"], "rmsle")
    n_fit, n_dev = (_number(metrics[key], key, integer=True) for key in ("n_fit", "n_score"))
    if n_fit != job["expected_rows"]["fit"] or n_dev != job["expected_rows"]["score"]:
        raise ValueError("Saved metric counts disagree with cohort windows")
    if plan["export_correction_stats"]:
        manifest = _json(directory / "feature_stats_manifest.json")
        if (manifest.get("n_samples") != n_dev or
                manifest.get("extractor", {}).get("sha256") != job["transform"]["extractor_sha256"] or
                manifest.get("mapping", {}).get("sha256") != _file(directory / "feature_mapping.json")["sha256"]):
            raise ValueError("Saved feature statistics differ from this candidate or development observations")
        distributions = distribution_evidence(directory)["distributions"]
        if (len(distributions) != len(metrics["columns"]) or
                any(row.get("n_samples") != n_dev for row in distributions) or
                [row["feature"] for row in distributions if row["view"] == "additions"] != additions):
            raise ValueError("Saved feature statistics do not cover the frozen scored representation")
    result.update(rmsle=rmsle, n_fit=n_fit, n_dev=n_dev)
    result["costs"].update(learner_fits=2, physical_new_learner_fits=2)
    if incumbent is not None:
        if any(incumbent.get(key) != result[key] for key in ("protocol_id", "split", "arm", "n_fit", "n_dev")) or incumbent.get("status") != "complete":
            raise ValueError("Incumbent is not a matched completed development result")
        result["incumbent_id"] = incumbent["candidate_id"]
        result["paired_gain"] = _number(incumbent["rmsle"], "incumbent rmsle") - rmsle
    return result


def reusable_result(job, previous_job, result_dir=None):
    """Rebind a verified exact result to a candidate without a new physical fit."""
    if job["evaluation_id"] != previous_job["evaluation_id"] or job["stage"] != "fit":
        return None
    verify_job(job)
    result = ingest_result(previous_job, result_dir)
    if result["status"] != "complete":
        return None
    result.update(candidate_id=job["candidate_id"], reused_from_candidate_id=previous_job["candidate_id"])
    result["costs"].update(physical_new_learner_fits=0, reused=True)
    return result


def module2_evidence(*, computation=None, distributions=None):
    """Strict projection for independent construction; reject outcome payloads."""
    output = {"schema_version": "ashrae.construction_evidence.v1"}
    if computation is not None:
        allowed = {"schema_version", "candidate_id", "status", "feature_count", "stage_rows", "checks", "new_model_fits", "scope"}
        if set(computation).difference(allowed) or computation.get("schema_version") != "ashrae.computation_evidence.v1":
            raise ValueError("Only bounded computation evidence is admitted")
        if set(computation.get("checks", {})).difference(_CHECKS) or any(type(v) is not bool for v in computation.get("checks", {}).values()):
            raise ValueError("Unknown computation check")
        if computation.get("status") not in {"qualified", "failed"} or computation.get("new_model_fits") != 0:
            raise ValueError("Computation evidence cannot contain learner outcomes")
        if not isinstance(computation.get("candidate_id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", computation["candidate_id"]):
            raise ValueError("Invalid computation candidate identity")
        _number(computation.get("feature_count"), "feature count", integer=True)
        if set(computation.get("stage_rows", {})).difference({"inner", "outer"}):
            raise ValueError("Unknown computation stage")
        for counts in computation.get("stage_rows", {}).values():
            if set(counts) != {"n_fit", "n_predict"}:
                raise ValueError("Only computation sample counts are admitted")
            for value in counts.values():
                _number(value, "sample count", integer=True)
        output["computation"] = {key: computation[key] for key in ("candidate_id", "status", "feature_count", "stage_rows", "checks") if key in computation}
    if distributions is not None:
        projected = []
        for row in distributions:
            if set(row).difference({"feature", "dtype", "view", *_STATS}) or row.get("feature") in _NON_FEATURES:
                raise ValueError("Only aggregate feature-distribution fields are admitted")
            if (not isinstance(row.get("feature"), str) or not isinstance(row.get("dtype", ""), str)
                    or row.get("view") not in {"base", "additions"}):
                raise ValueError("Distribution needs a named feature and view")
            for key in set(row).intersection(_STATS):
                value = row[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("Distribution statistics must be finite numeric aggregates")
            projected.append(dict(row))
        output["distributions"] = projected
    return output


def distribution_evidence(result_dir):
    """Read only feature-statistics artifacts, never metrics or diagnostics."""
    directory = Path(result_dir).resolve(strict=True)
    manifest = _json(directory / "feature_stats_manifest.json")
    rows = []
    for view, key, filename in (("base", "baseline_features", "baseline_stats.csv"),
                                ("additions", "expert_features", "expert_stats.csv")):
        metadata = {int(item["idx"]): item for item in manifest[key]}
        with (directory / filename).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if set(row).difference({"idx", *_STATS}):
                    raise ValueError("Unexpected distribution columns")
                item = metadata[int(row["idx"])]
                rows.append({"view": view, "feature": item["feature"], "dtype": item["dtype"],
                             **{key: float(value) for key, value in row.items() if key in _STATS}})
    return module2_evidence(distributions=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    for key in ("extractor", "mapping", "context-bindings", "context-artifact", "data-parquet", "output-dir", "interpreter"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--extractor-symbol", default="extract_expert_features")
    parser.add_argument("--extractor-options", type=json.loads, default={})
    parser.add_argument("--stage", choices=("fit", "statistics"), default="fit")
    parser.add_argument("--export-feature-statistics", action="store_true",
                        help="Export target-free distributions from the existing score features, with no additional learner fits")
    parser.add_argument("--dependency-file", dest="dependency_files", type=Path, action="append", default=[],
                        help="Additional immutable runtime source or manifest; included in fit-reuse identity")
    parser.add_argument("--plan", action="store_true", help="Default: print plan and exact supervisor recipe; never execute training")
    args = vars(parser.parse_args(argv))
    args.pop("plan")
    print(json.dumps(build_job(**args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

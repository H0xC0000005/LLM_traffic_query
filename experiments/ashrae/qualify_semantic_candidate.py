"""Qualify a frozen ASHRAE job in the energy environment on an explicit fixture.

The input must be a single existing Parquet fixture of at most 50,000 rows.
At most 8,192 deterministic development rows enter generated code. There is no
full-cohort fallback, learner fit, diagnostic cache dump or row-level export.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ashrae import development_feedback as bridge

MAX_FIXTURE_ROWS = 50000
MAX_QUALIFICATION_ROWS = 8192


def select_bounded_frame(fixture: Path, *, max_rows=MAX_QUALIFICATION_ROWS):
    """Check Parquet metadata before loading, then cover three disjoint stages."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from experiments.ashrae.data import PREPARED_COLUMNS, fold_masks, prepare_table

    if type(max_rows) is not int or not 3 <= max_rows <= MAX_QUALIFICATION_ROWS:
        raise ValueError("Qualification row cap must be between 3 and 8192")
    fixture = Path(fixture).resolve(strict=True)
    if not fixture.is_file() or fixture.suffix.lower() != ".parquet":
        raise ValueError("Provide one explicit existing Parquet fixture file")
    metadata_rows = pq.ParquetFile(fixture).metadata.num_rows
    if not 0 < metadata_rows <= MAX_FIXTURE_ROWS:
        raise ValueError("Fixture metadata exceeds the bounded 50000-row limit")
    frame = pd.read_parquet(fixture, columns=list(PREPARED_COLUMNS), engine="pyarrow")
    if len(frame) != metadata_rows:
        raise ValueError("Fixture row count changed after metadata inspection")
    frame = prepare_table(frame).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    masks = fold_masks(frame, evaluation="development")
    groups = {name: np.flatnonzero(masks[name].to_numpy()) for name in ("inner_fit", "early_stop", "score")}
    if any(not len(ids) for ids in groups.values()):
        raise ValueError("Fixture must cover inner fitting, early stopping and development scoring")
    budget = min(max_rows, sum(len(ids) for ids in groups.values()))
    counts = {name: 1 for name in groups}
    # Round-robin allocation avoids allowing the largest time window to consume
    # all observations. Within each stage, evenly spaced positions cover time.
    remaining = budget - len(groups)
    while remaining:
        for name, ids in groups.items():
            if remaining and counts[name] < len(ids):
                counts[name] += 1
                remaining -= 1
    selected = sorted(int(ids[index]) for name, ids in groups.items()
                      for index in np.linspace(0, len(ids) - 1, counts[name], dtype=int))
    bounded = frame.iloc[selected].copy().reset_index(drop=True)
    bounded_masks = fold_masks(bounded, evaluation="development")
    receipt = {"source_rows": metadata_rows, "selected_rows": len(bounded),
               "stage_rows": {name: int(mask.sum()) for name, mask in bounded_masks.items()},
               "sampling": "Round-robin stage allowance, evenly spaced chronological positions within each disjoint stage",
               "maximum_fixture_rows": MAX_FIXTURE_ROWS, "maximum_generated_code_rows": max_rows}
    return bounded, receipt


def _write(path, payload):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def bounded_distribution_evidence(job, frame, directory):
    """One additional outer-stage feature extraction, with zero learner fits."""
    from experiments.ashrae.context_provider import SuppliedContext, ContextBoundExtractor
    from experiments.ashrae.correction import write_development_stats
    from experiments.ashrae.data import feature_views, fold_masks
    from experiments.ashrae.evaluation import _extract_stage, _target_log1p
    from experiments.ashrae.run_refinement import parse_args, _extractor

    args = parse_args(job["plan_command"][3:])
    extractor, units, source, _ = _extractor(args)
    bindings = bridge._json(args.context_bindings)
    extractor = ContextBoundExtractor(extractor, SuppliedContext.load(args.context_artifact), bindings)
    masks = fold_masks(frame, evaluation="development")
    _, base, admitted = feature_views(frame)
    fit, score = frame.loc[masks["fit"]], frame.loc[masks["score"]]
    _, additions = _extract_stage(fit, score, extractor, admitted, _target_log1p(fit), units)
    manifest = write_development_stats(directory, base=score.loc[:, base], additions=additions,
                                       extractor_path=source, mapping_path=args.mapping)
    return bridge.distribution_evidence(directory), manifest["n_samples"]


class BatchCompositionError(ValueError):
    """A query row's feature values depend on the other rows in its batch."""


def check_batch_composition(job, frame):
    """Compare complete development outputs from one fixed outer fitted state.

    Every transform receives an independent deep copy of the same fitted cache.
    Splitting the query cannot refit reference values or rebuild supplied context
    from that query. Output values, dtypes, names and original row index must all
    agree after the two contiguous chronological batches are put back together.
    """
    from copy import deepcopy
    import numpy as np
    import pandas as pd
    from pandas.testing import assert_frame_equal
    from experiments.ashrae.context_provider import SuppliedContext, ContextBoundExtractor
    from experiments.ashrae.data import feature_views, fold_masks
    from experiments.ashrae.evaluation import _checked_additions, _target_log1p
    from experiments.ashrae.run_refinement import parse_args, _extractor

    args = parse_args(job["plan_command"][3:])
    extractor, units, _, _ = _extractor(args)
    if units != "log1p":
        raise ValueError("Batch check requires the declared log1p feature-fit units")
    bindings = bridge._json(args.context_bindings)
    extractor = ContextBoundExtractor(extractor, SuppliedContext.load(args.context_artifact), bindings)
    masks = fold_masks(frame, evaluation="development")
    _, _, admitted = feature_views(frame)
    fit, score = frame.loc[masks["fit"]], frame.loc[masks["score"]]
    if len(score) < 2:
        raise ValueError("Batch composition check needs at least two development rows")
    fit_input = fit.loc[:, admitted].reset_index(drop=True)
    fit_input["meter_reading"] = _target_log1p(fit)
    state = {"label_col": "meter_reading", "exclude_building_id": True}
    options = {"label_col": "meter_reading", "exclude_building_id": True}
    _checked_additions(extractor(fit_input, cache=state, mode="fit_transform", **options), fit.index)

    def transform(positions):
        query = score.iloc[positions].loc[:, admitted].reset_index(drop=True)
        expected_input = query.copy(deep=True)
        output = extractor(query, cache=deepcopy(state), mode="transform", **options)
        assert_frame_equal(query, expected_input, check_exact=True)
        return _checked_additions(output, score.index.take(positions))

    positions = np.arange(len(score))
    full = transform(positions)
    parts = [transform(piece) for piece in np.array_split(positions, 2)]
    reconstructed = pd.concat(parts).reindex(full.index)
    try:
        assert_frame_equal(full, reconstructed, check_exact=True, check_dtype=True,
                           check_index_type=True, check_column_type=True)
    except AssertionError:
        # No row data enters a receipt or a generated-code repair prompt.
        raise BatchCompositionError("Feature outputs depend on development query-batch composition") from None
    return {"batch_composition_invariant": True, "n_dev": len(score), "batches": 2,
            "comparison": "Exact complete outputs including values, dtypes, row index and column schema",
            "cache_policy": "Independent deep copies of the same outer fitted cache and fixed supplied context"}


def run_qualification(*, job_path: Path, fixture: Path, output_dir: Path,
                      max_rows=MAX_QUALIFICATION_ROWS, export_distributions=False):
    job_path = Path(job_path).resolve(strict=True)
    fixture = Path(fixture).resolve(strict=True)
    job = bridge._json(job_path)
    # A qualification is an immutable attempt. Never overwrite a receipt or
    # silently discard a prior failed/partial run.
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {"schema_version": "ashrae.bounded_qualification.v1", "candidate_id": job["candidate_id"],
               "evaluation_id": job["evaluation_id"], "job": bridge._file(job_path),
               "qualifier": bridge._file(Path(__file__)),
               "extra_check_helper": {**bridge._file(Path(__file__)), "symbol": "check_batch_composition"},
               "fixture": {"path": str(fixture)}, "started_utc": datetime.now(timezone.utc).isoformat(),
               "interpreter": sys.executable, "new_model_fits": 0,
               "scope": "Archived bounded fixture computation check; no claim of full-cohort support or usefulness"}
    try:
        frame, selection = select_bounded_frame(fixture, max_rows=max_rows)
        receipt.update(selection=selection, fixture=bridge._file(fixture))
        computation = bridge.qualify_candidate(job, frame, max_rows=max_rows)
        receipt["extra_checks"] = {"batch_composition_invariant": False}
        receipt["extra_checks"] = check_batch_composition(job, frame)
        _write(output_dir / "computation_evidence.json", computation)
        construction = bridge.module2_evidence(computation=computation)
        if export_distributions:
            distributions, n_stats = bounded_distribution_evidence(job, frame, output_dir / "statistics")
            construction["distributions"] = distributions["distributions"]
            receipt.update(distribution_sample_count=n_stats, additional_statistics_extraction_stages=1)
        _write(output_dir / "construction_evidence.json", construction)
        receipt.update(status="qualified", computation_evidence=bridge._file(output_dir / "computation_evidence.json"),
                       construction_evidence=bridge._file(output_dir / "construction_evidence.json"))
    except Exception as error:
        # Error messages from generated code can contain row values. Keep only
        # the error class in exported receipts; the process still fails clearly.
        receipt.update(status="failed", error_type=type(error).__name__)
        receipt["elapsed_seconds"] = time.monotonic() - started
        _write(output_dir / "qualification_receipt.json", receipt)
        raise
    receipt["elapsed_seconds"] = time.monotonic() - started
    _write(output_dir / "qualification_receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", dest="job_path", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=MAX_QUALIFICATION_ROWS)
    parser.add_argument("--export-distributions", action="store_true")
    args = vars(parser.parse_args(argv))
    try:
        result = run_qualification(**args)
    except Exception as error:
        # A DataFrame assertion can print row values in its traceback. The CLI
        # exports only a failure class and the location of the durable receipt.
        print(json.dumps({"status": "failed", "error_type": type(error).__name__,
                          "receipt": str(args["output_dir"].resolve() / "qualification_receipt.json")}, indent=2))
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

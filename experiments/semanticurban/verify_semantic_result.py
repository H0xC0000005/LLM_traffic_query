"""Verify saved Urban predictions on existing frozen development queries only.

Default CLI prints a plan. Explicit verification must run in the job's pinned
native interpreter under the caller's light resource/time supervisor. No feature
extractor is imported, no fit occurs, and no new query indices are selected.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from experiments.semanticurban import development_feedback as bridge

BASE_COLUMNS = ("red", "green", "blue", "intensity", "linearity_0p4m", "planarity_0p4m",
                "verticality_minor_0p4m", "verticality_major_0p4m", "vertical_moment_1_0p4m",
                "vertical_moment_2_0p4m", "neighbor_count_0p4m")
TIE_TOLERANCE = 1e-6


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def confusion(values, *, queries=None):
    import numpy as np
    matrix = np.asarray(values)
    require(matrix.shape == (23, 23) and matrix.dtype.kind in "iu" and (matrix >= 0).all(),
            "Expected a nonnegative 23-class confusion")
    if queries is not None:
        require(int(matrix.sum()) == queries, "Confusion query count differs")
    return matrix.astype(np.int64, copy=False)


def per_class(matrix):
    import numpy as np
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - matrix.diagonal()
    return [None if n == 0 else float(value / n) for value, n in zip(matrix.diagonal(), union)]


def scene_miou(matrix):
    values = [value for value in per_class(matrix) if value is not None]
    require(bool(values), "Scene confusion has no supported classes")
    return sum(values) / len(values)


def direction(gain):
    return "higher" if gain > TIE_TOLERANCE else "lower" if gain < -TIE_TOLERANCE else "tied"


def _mapping_names(path):
    # Current snapshots use JSON; parsing does not import or execute source code.
    blocks = load(path)
    require(isinstance(blocks, list) and blocks, "Expected frozen supplementary mapping blocks")
    names, position = [], 0
    for block in blocks:
        columns = block["feature_names"]
        require(isinstance(columns, list) and columns and all(isinstance(x, str) and x for x in columns),
                "Invalid mapped column names")
        require(block["feature_indices"] == {"start": position, "end": position + len(columns)},
                "Supplementary mapping indices differ")
        names.extend(columns)
        position += len(columns)
    require(len(names) == len(set(names)), "Supplementary mapping has duplicate names")
    return names


def verify_saved_result(job_path, output_dir):
    """Predict once per frozen score scene; write fresh aggregate reports only."""
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    output = Path(output_dir).resolve()
    require(not output.exists(), "Verification output already exists; preserve it")
    started = time.monotonic()
    job_path = Path(job_path).resolve()
    job = load(job_path)
    bridge.verify_job(job)
    versions = bridge._native(job)
    evidence = bridge.ingest_result(job)
    require(job["learner_params"].get("n_estimators") == 32 and job["learner_params"].get("n_jobs") == 1,
            "Verification requires the fixed RF32 single-CPU learner")
    require(evidence["metric_name"] == "pooled_miou" and evidence["direction"] == "maximize",
            "Saved objective differs")
    saved_path = Path(job["output_dir"]) / "learner_result.json"
    saved = load(saved_path)
    saved_confusion = confusion(saved["confusion_matrix"], queries=job["n_dev"])
    feature_path = Path(job["output_dir"]) / "feature_manifest.json"
    features = load(feature_path)
    names = _mapping_names(bridge.checked(job["mapping"]))
    require(features.get("schema") == "semanticurban.feature-manifest.v1"
            and features.get("candidate_id") == job["candidate_id"]
            and features.get("evaluation_id") == job["evaluation_id"]
            and features.get("columns") == names, "Saved feature manifest identity/schema differs")
    ref, manifest = bridge._reference(job), bridge._manifest(job)
    records = [row for row in ref["records"] if row["role"] == "score"]
    require(records and len({row["scene_id"] for row in records}) == len(records)
            and sum(row["query_count"] for row in records) == job["n_dev"],
            "Frozen score cohort differs")
    pin = ref["pinned_files"]["validation"]
    root_path = bridge.checked({**pin, "path": str(bridge.reference_path(job, pin["path"]))})
    reference = load(root_path)
    require(reference["sample_manifest_sha256"] == ref["pinned_files"]["manifest"]["sha256"]
            and reference["score_class_ids"] == list(range(1, 24))
            and reference["fit_points"] == job["n_fit"] and reference["score_points"] == job["n_dev"]
            and reference["feature_columns"]["base"] == list(BASE_COLUMNS), "Archived Root16 cohort differs")
    root_rows = {row["scene_id"]: row for row in reference["by_scene"]}
    require(len(root_rows) == len(reference["by_scene"]) and set(root_rows) == {row["scene_id"] for row in records},
            "Archived Root16 scene set differs")
    model_pin = saved["model_artifact"]
    model = joblib.load(bridge.checked(model_pin))
    require(isinstance(model, RandomForestClassifier) and model.get_params(deep=False) == job["learner_params"]
            and len(model.estimators_) == 32 and model.n_features_in_ == len(BASE_COLUMNS) + len(names)
            and np.array_equal(model.classes_, np.arange(1, 24)), "Saved learner class/parameters/schema differs")
    candidate_total, root_total = np.zeros((23, 23), dtype=np.int64), np.zeros((23, 23), dtype=np.int64)
    rows = []
    for record in records:
        ids = bridge._ids(manifest, record)
        scene = record["scene_id"]
        require(scene in features["scenes"], "Saved supplementary scene is missing")
        values = bridge._saved_features(features["scenes"][scene], job, record, ids, names)
        base = bridge._reference_cache(job, record, "specialist", ids)[:, :len(BASE_COLUMNS)]
        require(record["reference_caches"]["specialist"]["columns"][:len(BASE_COLUMNS)] == list(BASE_COLUMNS),
                "Cached baseline column order differs")
        path = bridge.reference_path(job, record["label_file"])
        bridge.checked({"path": str(path), "sha256": record["label_file_sha256"]})
        labels = np.load(path, mmap_mode="r", allow_pickle=False).reshape(-1)[ids]
        y = np.asarray(labels, dtype=np.uint8)
        require(np.array_equal(y, labels) and bridge._raw(y) == record["selected_labels_sha256"]
                and ((y >= 1) & (y <= 23)).all(), "Frozen learner-side label identity differs")
        predicted = np.asarray(model.predict(np.column_stack((base, values))))
        require(predicted.shape == y.shape and predicted.dtype.kind in "iu"
                and ((predicted >= 1) & (predicted <= 23)).all(), "Saved learner returned invalid class predictions")
        candidate = np.bincount((y.astype(np.int64) - 1) * 23 + predicted.astype(np.int64) - 1,
                                minlength=23 * 23).reshape(23, 23)
        root_row = root_rows[scene]
        require(root_row["score_points"] == len(ids), "Archived scene query count differs")
        old = confusion(root_row["arms"]["base_plus_generated"]["confusion_matrix"], queries=len(ids))
        require(np.array_equal(old.sum(axis=1), candidate.sum(axis=1)), "Archived and new scene label supports differ")
        candidate_total += candidate
        root_total += old
        gain = scene_miou(candidate) - scene_miou(old)
        rows.append(dict(scene_id=scene, queries=len(ids), root_scene_miou=scene_miou(old),
                         candidate_scene_miou=scene_miou(candidate), gain=gain, direction=direction(gain),
                         root_confusion=old.tolist(), candidate_confusion=candidate.tolist()))
        del values, base, labels, y, predicted
    require(np.array_equal(candidate_total, saved_confusion), "Saved-model prediction confusion parity failed")
    value = bridge.pooled_miou(candidate_total)
    require(value == evidence["value"], "Saved-model pooled mIoU parity failed")
    root_saved = confusion(reference["pooled"]["base_plus_generated"]["confusion_matrix"], queries=job["n_dev"])
    require(np.array_equal(root_total, root_saved), "Archived per-scene and pooled Root16 confusions differ")
    root_value = bridge.pooled_miou(root_total)
    old_iou, new_iou = per_class(root_total), per_class(candidate_total)
    classes = [dict(class_id=index + 1, support=int(candidate_total[index].sum()), root_iou=old,
                    candidate_iou=new, gain=new - old, direction=direction(new - old))
               for index, (old, new) in enumerate(zip(old_iou, new_iou))]
    counts = lambda values: {key: sum(row["direction"] == key for row in values) for key in ("higher", "tied", "lower")}
    report = dict(schema="semanticurban.saved-prediction-verification.v1", status="verified",
        recorded_utc=datetime.now(timezone.utc).isoformat(), candidate_id=job["candidate_id"],
        evaluation_id=job["evaluation_id"], protocol_id=job["protocol_id"],
        query_count=job["n_dev"], scene_count=len(records), pooled_confusion_exact=True, pooled_value_exact=True,
        candidate_pooled_miou=value, root_pooled_miou=root_value, gain=value - root_value,
        relative_gain=(value - root_value) / root_value if root_value else None,
        scene_gain_counts=counts(rows), class_gain_counts=counts(classes),
        class_findings=[dict(class_id=row["class_id"], direction=row["direction"]) for row in classes],
        diagnostic_tie_tolerance=TIE_TOLERANCE,
        scene_metric="Mean class IoU over union-present classes within each scene; diagnostic only, never averaged into the pooled objective",
        work=dict(new_fits=0, feature_extractions=0, api_requests=0, new_queries=0, prediction_calls=len(records)),
        elapsed_seconds=time.monotonic() - started, versions=versions,
        pins=dict(job_sha256=bridge.file_hash(job_path), learner_result_sha256=bridge.file_hash(saved_path),
            feature_manifest_sha256=bridge.file_hash(feature_path), model_sha256=model_pin["sha256"],
            mapping_sha256=job["mapping"]["sha256"], root_validation_sha256=pin["sha256"],
            sample_manifest_sha256=ref["pinned_files"]["manifest"]["sha256"],
            bridge_sha256=bridge.file_hash(bridge.__file__), helper_sha256=bridge.file_hash(__file__)),
        limits=["Prediction parity checks saved-model/cache/scoring consistency; it does not independently retrain or re-extract features.",
                "Per-scene/class development differences are descriptive and do not prove significance, cause or held-out generalization.",
                "Private comparisons contain aggregate confusions only; no labels, prediction vectors or query vectors are exported."])
    private = dict(schema="semanticurban.private-comparison.v1", candidate_id=job["candidate_id"],
        evaluation_id=job["evaluation_id"], by_scene=rows, per_class=classes,
        root_pooled_confusion=root_total.tolist(), candidate_pooled_confusion=candidate_total.tolist())
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("verification.json", report), ("private_comparison.json", private)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    with (output / "verification.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown(report))
    return report


def markdown(report):
    scenes, classes = report["scene_gain_counts"], report["class_gain_counts"]
    lines = ["# Urban saved-model verification", "", "Saved-model pooled confusion and pooled mIoU exactly match the recorded learner result.", "",
        f"The same {report['query_count']:,} frozen validation queries across {report['scene_count']} scenes give "
        f"candidate pooled mIoU **{report['candidate_pooled_miou']:.6f}**, versus Root16 **{report['root_pooled_miou']:.6f}** "
        f"(gain {report['gain']:+.6f}).", "",
        f"Scene diagnostic: {scenes['higher']} higher, {scenes['tied']} tied, {scenes['lower']} lower. "
        f"Pooled class IoUs: {classes['higher']} higher, {classes['tied']} tied, {classes['lower']} lower. "
        f"The numerical tie band is ±{report['diagnostic_tie_tolerance']:g}.", "", report["scene_metric"] + ".", "",
        "Class directions: " + "; ".join(f"{row['class_id']}: {row['direction']}" for row in report["class_findings"]) + ".", "",
        "This check used zero fits, zero feature extractions, zero API requests and zero new queries. "
        "Only the pinned saved learner predicted on the existing frozen score caches.", ""]
    lines += ["- " + value for value in report["limits"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Explicit saved prediction verification; caller must own resource/time supervision")
    args = parser.parse_args(argv)
    if args.verify:
        report = verify_saved_result(args.job, args.output_dir)
        print(json.dumps({key: report[key] for key in ("status", "candidate_id", "query_count", "scene_count", "pooled_confusion_exact", "work")}, indent=2))
    else:
        job = load(args.job)
        print(json.dumps(dict(status="plan", candidate_id=job["candidate_id"], evaluation_id=job["evaluation_id"],
            query_count=job["n_dev"], interpreter=job["interpreter"]["path"], output_dir=str(args.output_dir.resolve()),
            completed_result_required=True, requires_external_supervisor=True,
            recommended_limits=dict(max_tree_rss_gib=3, min_available_gib=8, wall_seconds=300),
            work=dict(new_fits=0, feature_extractions=0, api_requests=0, new_queries=0)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

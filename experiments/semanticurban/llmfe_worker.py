"""One bounded learner-side candidate evaluation; called by llmfe_run only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from experiments.semanticurban.data import CLASS_IDS, load_scene
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.llmfe_adapter import array_hash, checked_page, checked_prepared, write_json
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_validation_scale import SETTINGS


def candidate_additions(function, scene, ids, *, max_new_columns, expected_width=None, cache=None):
    observations = []
    for array in (scene.xyz, scene.rgb, scene.intensity):
        view = np.asarray(array).view()
        view.flags.writeable = False
        observations.append(view)
    query = np.asarray(ids).view()
    query.flags.writeable = False
    result = function(*observations, query, cache={} if cache is None else cache)
    if not isinstance(result, np.ndarray) or np.ma.isMaskedArray(result) or result.ndim != 2 or result.shape[0] != len(ids):
        raise ValueError("Candidate must return a query-aligned two-dimensional array.")
    if result.shape[1] > max_new_columns or expected_width is not None and result.shape[1] != expected_width:
        raise ValueError("Candidate width changed or exceeds the agreed limit.")
    if result.dtype.kind not in "fiu":
        raise ValueError("Candidate must return real numeric columns.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(result, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Candidate values must remain finite in float32.")
    return result


def qualify_application(function, scene, ids, full, warm_cache, *, max_new_columns):
    """Check the frozen extractor's later query/cache application before fitting."""
    take = np.unique(np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int))
    probe_ids, expected = ids[take], full[take]
    width = full.shape[1]
    def check(query, reference, cache):
        actual = candidate_additions(function,scene,query,max_new_columns=max_new_columns,expected_width=width,cache=cache)
        if not np.allclose(actual,reference,rtol=1e-6,atol=1e-7):
            raise ValueError("Candidate is inconsistent across query order, batches or warm-cache replay.")
    check(probe_ids[::-1],expected[::-1],warm_cache)
    cold_cache = {}
    for rows in np.array_split(np.arange(len(probe_ids)),2):
        if len(rows):
            check(probe_ids[rows],expected[rows],cold_cache)
    check(probe_ids,expected,cold_cache)
    return {"probe_queries":len(probe_ids),"warm_reversed_order":True,"fresh_cache_chunking":True,"warm_repeat":True,"rtol":1e-6,"atol":1e-7}


def evaluate(request, output):
    started = perf_counter()
    prepared = checked_prepared(request["prepared"], request["prepared_sha256"])
    source = Path(request["candidate_source"])
    if file_sha256(source) != request["candidate_sha256"]:
        raise ValueError("Candidate source changed after selection.")
    namespace = {"np": np}
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)
    function = namespace["modify_features"]
    by_role = {"fit": [], "score": []}
    sources = []
    width = None
    feature_started = perf_counter()
    for index, record in enumerate(prepared["records"]):
        page = checked_page(record)
        scene = load_scene(prepared["selection"]["dataset_root"], record["scene_id"])
        for field, array in (("xyz", scene.xyz), ("rgb", scene.rgb), ("intensity", scene.intensity)):
            actual = {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": array_hash_compatible(array)}
            if actual != record["observations"][field]:
                raise ValueError("Observed scene content changed after preparation.")
        scene_cache = {}
        additions = candidate_additions(function, scene, page["query_indices"], max_new_columns=request["max_new_columns"], expected_width=width,cache=scene_cache)
        application = qualify_application(function,scene,page["query_indices"],additions,scene_cache,max_new_columns=request["max_new_columns"])
        width = additions.shape[1]
        path = output / f"features-{index:03d}.npy"
        np.save(path, additions, allow_pickle=False)
        by_role[record["role"]].append((np.column_stack([page["base"], additions]), page["labels"]))
        sources.append({"scene_id": scene.scene_id, "role": record["role"], "path": str(path), "sha256": file_sha256(path), "query_ids_sha256": array_hash(page["query_indices"]), "shape": list(additions.shape),"application_checks":application})
    feature_seconds = perf_counter()-feature_started
    x_fit = np.vstack([pair[0] for pair in by_role["fit"]])
    y_fit = np.concatenate([pair[1] for pair in by_role["fit"]])
    x_score = np.vstack([pair[0] for pair in by_role["score"]])
    y_score = np.concatenate([pair[1] for pair in by_role["score"]])
    if len(np.unique(y_fit)) < 2:
        raise ValueError("The fixed fit sample has fewer than two classes; do not retune selection to its labels.")
    fit_started = perf_counter()
    forest = RandomForestClassifier(**SETTINGS).fit(x_fit, y_fit)
    fit_seconds = perf_counter()-fit_started
    prediction_started = perf_counter()
    predictions = forest.predict(x_score)
    prediction_seconds = perf_counter()-prediction_started
    metrics = confusion_metrics(confusion_matrix(y_score, predictions, labels=CLASS_IDS))
    metrics["miou23"] = float(np.mean([item["iou"] or 0. for item in metrics["per_class"].values()]))
    prediction_path, model_path = output / "predictions.npy", output / "forest.joblib"
    np.save(prediction_path, predictions, allow_pickle=False)
    joblib.dump(forest, model_path, compress=0)
    return {"status": "passed", "score": metrics["miou23"], "metrics": metrics, "new_columns": width,
            "learner_settings": SETTINGS, "fit_points": len(y_fit), "score_points": len(y_score), "features": sources,
            "timings": {"feature_preparation_seconds":feature_seconds,"fit_seconds":fit_seconds,"prediction_seconds":prediction_seconds},
            "candidate_sha256": request["candidate_sha256"], "prepared_sha256": request["prepared_sha256"],
            "predictions": {"path": str(prediction_path), "sha256": file_sha256(prediction_path)},
            "forest": {"path": str(model_path), "sha256": file_sha256(model_path)},
            "python": sys.executable, "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
            "elapsed_seconds": perf_counter()-started}


def array_hash_compatible(array):
    # SceneFeatureCache hashes raw array bytes; preserve its exact convention.
    from hashlib import sha256
    return sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = evaluate(json.loads(args.request.read_text(encoding="utf-8")), args.output.parent)
    except Exception as error:
        result = {"status": "rejected", "error_type": type(error).__name__, "error": str(error)}
    write_json(args.output, result)


if __name__ == "__main__":
    main()

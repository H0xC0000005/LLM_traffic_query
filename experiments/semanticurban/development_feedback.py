"""Pinned Urban development evaluation; planning imports no numerical packages.

The reference plan is an archival receipt, not executable code. All paths into
its dataset/results trees are relocated explicitly and checked before use.
Only this learner-side worker opens segment arrays. Construction receives only
the separate column-distribution export, never scores, labels or RF internals.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

SCHEMA = "semanticurban.development-job.v1"
METRIC_SCOPE = "pooled 23-class development"
QUERY_CHUNK = 4096
REPO = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": file_hash(path)}


def checked(item):
    path = Path(item["path"])
    if file_hash(path) != item["sha256"]:
        raise ValueError("Pinned file changed: " + path.name)
    return path


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError("Completed artifact differs; preserve it: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(content)


def _relocate(path, old_root, new_root):
    # Paths in the Windows archival plan must remain within the named root.
    relative = Path(path).relative_to(Path(old_root))
    return Path(new_root) / relative


def _reference(job):
    return json.loads(checked(job["reference_plan"]).read_text(encoding="utf-8"))


def reference_path(job, original):
    ref = _reference(job)
    for old, new in [(ref["dataset_root"], job["dataset_root"]),
                     (ref["reference_results"], job["reference_results"])]:
        try:
            return _relocate(original, old, new)
        except ValueError:
            continue
    raise ValueError("Archived path lies outside admitted dataset/results roots")


def build_job(*, candidate_id, extractor, mapping, reference_plan, dataset_root,
              output_dir, interpreter, dependency_files=(), parent_job=None,
              parent_feature_manifest=None, export_feature_statistics=True):
    """Freeze a recipe without reading scene arrays, caches, labels or a model.

    ``parent_job`` is a job dict (or JSON path); its feature manifest is required
    for a changed parent. With neither, only exact Original16 cache identity can
    be reused. Runtime verifies the semantic mapping, including YAML→JSON.
    """
    reference = pin(reference_plan)
    ref = json.loads(Path(reference["path"]).read_text(encoding="utf-8"))
    if ref.get("fit_points") != 420000 or ref.get("score_points") != 247827:
        raise ValueError("Only the released 420k/247827 reference is admitted")
    params = ref["learner_params"]
    if any(params[k] != v for k, v in {"n_estimators": 32, "random_state": 155,
                                       "n_jobs": 1, "max_features": "sqrt"}.items()):
        raise ValueError("Reference learner differs from RF32/seed155/CPU1/sqrt")
    if len(ref["records"]) != 120 or [sum(r["query_count"] for r in ref["records"] if r["role"] == role)
                                     for role in ("fit", "score")] != [420000, 247827]:
        raise ValueError("Frozen cohort is incomplete")
    dataset = Path(dataset_root).resolve(strict=True)
    # Results are a separate explicit mirror of the archived checkout tree.
    old_checkout = Path(ref["checkout"])
    reference_results = REPO / Path(ref["reference_results"]).relative_to(old_checkout)
    if not reference_results.is_dir():
        raise FileNotFoundError(reference_results)
    if isinstance(parent_job, (str, Path)):
        parent_job = json.loads(Path(parent_job).read_text(encoding="utf-8"))
    if bool(parent_job) != bool(parent_feature_manifest):
        raise ValueError("Parent job and feature manifest must be supplied together")
    if parent_job:
        verify_job(parent_job)
    job = {"schema": SCHEMA, "candidate_id": str(candidate_id), "extractor": pin(extractor),
           "mapping": pin(mapping), "dependencies": [pin(p) for p in dependency_files],
           "reference_plan": reference, "reference_plan_id": ref["plan_id"],
           "dataset_root": str(dataset), "reference_results": str(reference_results.resolve()),
           "output_dir": str(Path(output_dir).resolve()), "interpreter": pin(interpreter),
           "adapter": pin(__file__), "versions": ref["versions"],
           "runtime_sources": [pin(REPO / "experiments" / "semanticurban" / name)
                               for name in ("generated.py", "data.py", "features.py")],
           "learner_params": params, "n_fit": 420000, "n_dev": 247827,
           "split": "official-development", "arm": "base_plus_generated",
           "query_chunk": QUERY_CHUNK, "export_feature_statistics": bool(export_feature_statistics),
           "parent_job": deepcopy(parent_job),
           "parent_feature_manifest": pin(parent_feature_manifest) if parent_feature_manifest else None}
    protocol = {k: job[k] for k in ("reference_plan", "reference_plan_id", "versions", "learner_params",
                                    "n_fit", "n_dev", "split", "arm", "query_chunk")}
    job["protocol_id"] = digest(protocol)
    job["evaluation_id"] = digest(job)
    return job


def verify_job(job):
    if job.get("schema") != SCHEMA:
        raise ValueError("Unsupported job schema")
    body = {k: v for k, v in job.items() if k != "evaluation_id"}
    if digest(body) != job["evaluation_id"]:
        raise ValueError("Job identity changed")
    for item in [job["extractor"], job["mapping"], job["reference_plan"], job["interpreter"], job["adapter"], *job["dependencies"], *job["runtime_sources"]]:
        checked(item)
    if job["parent_job"]:
        verify_job(job["parent_job"])
        checked(job["parent_feature_manifest"])


def _native(job):
    import joblib
    import numpy as np
    import scipy
    import sklearn
    versions = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "joblib": joblib.__version__}
    if (versions != job["versions"]
            or Path(sys.executable).resolve() != Path(job["interpreter"]["path"]).resolve()):
        raise ValueError("Worker package versions differ from archived learner environment")
    return versions


def _raw(array):
    import numpy as np
    return sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _load_extractor(job):
    from experiments.semanticurban.generated import load_generated
    return load_generated(Path(job["extractor"]["path"]), Path(job["mapping"]["path"]),
                          job["extractor"]["sha256"], job["mapping"]["sha256"])


def _root_identity(job):
    """Exact source plus complete parsed mapping, allowing serialization only."""
    import yaml
    ref = _reference(job)
    if job["extractor"]["sha256"] != ref["pinned_files"]["generated_source"]["sha256"]:
        return False
    old = ref["pinned_files"]["generated_mapping"]
    old_path = REPO / Path(old["path"]).relative_to(Path(ref["checkout"]))
    checked({"path": str(old_path), "sha256": old["sha256"]})
    a = yaml.safe_load(old_path.read_text(encoding="utf-8"))
    b = yaml.safe_load(checked(job["mapping"]).read_text(encoding="utf-8"))
    return a == b and list(_load_extractor(job).names) == ref["generated_columns"]


def _manifest(job):
    ref = _reference(job)
    item = ref["pinned_files"]["manifest"]
    return json.loads(checked({**item, "path": str(reference_path(job, item["path"]))}).read_text())


def _ids(manifest, record):
    import numpy as np
    row = manifest[record["role"]][record["role_index"]]
    ids = np.asarray(row["point_indices"], dtype="<i8")
    if (row["scene_id"] != record["scene_id"] or ids.ndim != 1
            or len(ids) != record["query_count"] or _raw(ids) != record["query_ids_sha256"]
            or len(ids) and (ids[0] < 0 or ids[-1] >= record["context_points"] or (np.diff(ids) <= 0).any())):
        raise ValueError("Frozen query identity/order differs")
    return ids


def _reference_cache(job, record, key, ids):
    """Read-only archived cache validation; never repairs or creates a cache."""
    import numpy as np
    info = record["reference_caches"][key]
    path = reference_path(job, info["path"])
    checked({"path": str(path), "sha256": info["file_sha256"]})
    with np.load(path, allow_pickle=False) as archive:
        metadata_text = archive["metadata"].item()
        meta = json.loads(metadata_text)
        values = archive["matrix"].copy()
        old_ids = archive["point_indices"]
        if (sha256(metadata_text.encode()).hexdigest() != info["metadata_sha256"]
                or meta["scene"] != record["scene_id"] or meta["block"] != info["block"]
                or meta["columns"] != info["columns"] or meta["implementation"] != info["implementation"]
                or meta["sample_manifest_sha256"] != info["sample_manifest_sha256"]
                or meta["observation_arrays"] != record["observations"]
                or meta["row_ids_sha256"] != _raw(ids) or not np.array_equal(old_ids, ids)
                or values.dtype != np.float32 or values.shape != (len(ids), info["full_width"])
                or not np.isfinite(values).all() or _raw(values) != info["matrix_sha256"]
                or archive["matrix_sha256"].item() != info["matrix_sha256"]):
            raise ValueError("Archived feature provenance/payload differs")
    return values


def _feature_meta(job, record, columns):
    return {"schema": "semanticurban.semantic-feature-cache.v1", "candidate_id": job["candidate_id"],
            "evaluation_id": job["evaluation_id"], "source": job["extractor"], "mapping": job["mapping"],
            "dependencies": job["dependencies"], "scene": record["scene_id"], "role": record["role"],
            "columns": list(columns), "query_ids_sha256": record["query_ids_sha256"],
            "observations": record["observations"], "versions": job["versions"]}


def _saved_features(item, job, record, ids, columns):
    import numpy as np
    path = checked(item)
    with np.load(path, allow_pickle=False) as archive:
        values = archive["matrix"].copy()
        meta = json.loads(archive["metadata"].item())
        if (meta != _feature_meta(job, record, columns) or not np.array_equal(archive["query_indices"], ids)
                or values.dtype != np.float32 or values.shape != (len(ids), len(columns))
                or not np.isfinite(values).all() or _raw(values) != item["matrix_sha256"]
                or archive["matrix_sha256"].item() != item["matrix_sha256"]):
            raise ValueError("Parent feature cache identity/alignment/payload differs")
    return values


def _parent_features(job, record, ids):
    if job["parent_job"]:
        parent = job["parent_job"]
        parent_manifest = json.loads(checked(job["parent_feature_manifest"]).read_text())
        if (parent_manifest["evaluation_id"] != parent["evaluation_id"]
                or parent["protocol_id"] != job["protocol_id"]):
            raise ValueError("Parent feature manifest has a different protocol/identity")
        names = _load_extractor(parent).names
        item = parent_manifest["scenes"][record["scene_id"]]
        return _saved_features(item, parent, record, ids, names)
    return _reference_cache(job, record, "generated", ids)


def _scene_values(job, record, ids, extractor):
    import numpy as np
    from experiments.semanticurban.data import load_scene
    if _root_identity(job):
        return _reference_cache(job, record, "generated", ids)
    parent = _parent_features(job, record, ids)
    # Confirm assembled sibling parent bytes/map identity before optimized hook.
    namespace = extractor.function.__globals__
    hook = namespace.get("extract_from_parent")
    if hook is None:
        raise ValueError("Changed candidates require the qualified trusted parent-reuse hook")
    expected_parent = job["parent_job"]
    parent_source = expected_parent["extractor"]["sha256"] if expected_parent else _reference(job)["pinned_files"]["generated_source"]["sha256"]
    source_dependencies = [p for p in job["dependencies"] if p["sha256"] == parent_source]
    if not source_dependencies:
        raise ValueError("Bundle does not pin the exact cached parent source")
    config = namespace.get("_CONFIG", {})
    parent_entry = (Path(job["extractor"]["path"]).parent / config.get("parent_entry", "")).resolve()
    if (not any(Path(p["path"]).resolve() == parent_entry for p in source_dependencies)
            or file_hash(parent_entry) != parent_source):
        raise ValueError("Optimized hook does not reference the verified cached parent source")
    parent_columns = list(_load_extractor(expected_parent).names) if expected_parent else _reference(job)["generated_columns"]
    if config.get("before") != parent_columns or config.get("after") != list(extractor.names):
        raise ValueError("Optimized hook parent/current mapping differs from cached schemas")
    if expected_parent:
        old_root = Path(expected_parent["extractor"]["path"]).parent
        child_pins = {str(Path(p["path"]).resolve()): p["sha256"] for p in job["dependencies"]}
        for dependency in expected_parent["dependencies"]:
            sibling = parent_entry.parent / Path(dependency["path"]).relative_to(old_root)
            if child_pins.get(str(sibling.resolve())) != dependency["sha256"]:
                raise ValueError("Nested cached-parent source dependencies differ")
    scene = load_scene(job["dataset_root"], record["scene_id"])
    observations = (scene.xyz, scene.rgb, scene.intensity)
    for name, array in zip(("xyz", "rgb", "intensity"), observations):
        if {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": _raw(array)} != record["observations"][name]:
            raise ValueError("Current full-scene observations changed")
        array.flags.writeable = False
    output = np.empty((len(ids), len(extractor.names)), dtype=np.float32)
    cache = {}
    for start in range(0, len(ids), job["query_chunk"]):
        stop = min(start + job["query_chunk"], len(ids))
        queries = ids[start:stop].view(); queries.flags.writeable = False
        parent_values = parent[start:stop].view(); parent_values.flags.writeable = False
        result = hook(*observations, queries, parent_values, cache=cache)
        if not isinstance(result, np.ndarray) or result.dtype != np.float32 or result.shape != output[start:stop].shape or not np.isfinite(result).all():
            raise ValueError("Trusted hook returned invalid canonical feature values")
        output[start:stop] = result
    return output


def _column_statistics(values, names):
    import numpy as np
    return {name: {"count": len(values), "finite": len(values), "missing": 0,
                   "mean": float(np.mean(values[:, i], dtype=np.float64)),
                   "std": float(np.std(values[:, i], dtype=np.float64)),
                   "min": float(values[:, i].min()), "max": float(values[:, i].max()),
                   "quantiles": {str(q): float(np.quantile(values[:, i], q)) for q in (0.05, 0.5, 0.95)}}
            for i, name in enumerate(names)}


def pooled_miou(confusion):
    import numpy as np
    c = np.asarray(confusion)
    if c.shape != (23, 23) or c.dtype.kind not in "iu" or (c < 0).any():
        raise ValueError("Expected pooled 23-class integer confusion")
    union = c.sum(axis=1) + c.sum(axis=0) - c.diagonal()
    if (union == 0).any():
        raise ValueError("All 23 classes require development support")
    return float(np.mean(c.diagonal() / union))


def run_job(job):
    """Guard externally. One sequential scene cache; exactly one new RF fit.

    Exact Original16 uses the saved matched outcome/model, with zero new fits.
    Scene output is fresh and resumable. Existing source caches are read-only.
    """
    import numpy as np
    from experiments.semanticurban.features import BASE_COLUMNS
    verify_job(job); _native(job)
    start = time.monotonic()
    out = Path(job["output_dir"])
    if (out / "learner_result.json").exists():
        return ingest_result(job)
    ref = _reference(job); manifest = _manifest(job); extractor = _load_extractor(job)
    root_reuse = _root_identity(job)
    frozen = {"schema": "semanticurban.feature-manifest.v1", "candidate_id": job["candidate_id"],
              "evaluation_id": job["evaluation_id"], "columns": list(extractor.names), "scenes": {}}
    arrays = {"fit": [], "score": []}
    for index, record in enumerate(ref["records"]):
        ids = _ids(manifest, record)
        meta = _feature_meta(job, record, extractor.names)
        path = out / "features" / (record["scene_id"] + ".npz")
        if path.exists():
            item = {**pin(path), "matrix_sha256": None}
            with np.load(path, allow_pickle=False) as archive:
                item["matrix_sha256"] = archive["matrix_sha256"].item()
            values = _saved_features(item, job, record, ids, extractor.names)
        else:
            values = _scene_values(job, record, ids, extractor)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez(stream, metadata=canonical(meta), query_indices=ids, matrix=values, matrix_sha256=_raw(values))
            item = {**pin(path), "matrix_sha256": _raw(values)}
        frozen["scenes"][record["scene_id"]] = item
        base = _reference_cache(job, record, "specialist", ids)[:, :len(BASE_COLUMNS)]
        if list(record["reference_caches"]["specialist"]["columns"][:len(BASE_COLUMNS)]) != list(BASE_COLUMNS):
            raise ValueError("Archived base feature order differs")
        arrays[record["role"]].append(np.column_stack((base, values)))
        progress = out / "progress" / f"scene-{index:03d}.json"
        if not progress.exists():
            write_new(progress, {"scene": record["scene_id"], "role": record["role"],
                       "status": "complete", "queries": len(ids), "feature_cache": item, "elapsed_seconds": time.monotonic()-start})
        print(f"scene {index+1}/120 {record['scene_id']} complete", flush=True)
    write_new(out / "feature_manifest.json", frozen)
    matrix = {role: np.concatenate(values) for role, values in arrays.items()}
    if job["export_feature_statistics"]:
        write_new(out / "feature_statistics.json", {"schema": "semanticurban.feature-distributions.v1",
                  "candidate_id": job["candidate_id"], "evaluation_id": job["evaluation_id"],
                  "population": "all frozen development queries; no outcome selection", "n_rows": job["n_dev"],
                  "columns": _column_statistics(matrix["score"][:, len(BASE_COLUMNS):], extractor.names)})
    fit_seconds = scoring_seconds = model_artifact_seconds = 0.0
    if root_reuse:
        item = ref["pinned_files"]["validation"]
        validation = json.loads(checked({**item, "path": str(reference_path(job, item["path"]))}).read_text())
        model = ref["reference_models"]["base_plus_generated"]
        model_artifact = {"path": str(reference_path(job, model["path"])), "sha256": model["sha256"]}
        checked(model_artifact)
        confusion = validation["pooled"]["base_plus_generated"]["confusion_matrix"]
        fits = 0
        preparation_seconds = time.monotonic() - start
    else:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import confusion_matrix
        targets = {"fit": [], "score": []}
        for record in ref["records"]:
            ids = _ids(manifest, record)
            path = reference_path(job, record["label_file"])
            checked({"path": str(path), "sha256": record["label_file_sha256"]})
            raw = np.load(path, mmap_mode="r", allow_pickle=False).reshape(-1)
            selected = raw[ids]
            y = np.asarray(selected, dtype=np.uint8)
            if not np.array_equal(y, selected) or _raw(y) != record["selected_labels_sha256"] or ((y < 1) | (y > 23)).any():
                raise ValueError("Learner-side frozen target identity differs")
            targets[record["role"]].append(y)
        forest = RandomForestClassifier(**job["learner_params"])
        if forest.get_params(deep=False) != job["learner_params"]:
            raise ValueError("Installed RF defaults differ")
        if (out / "learner.joblib").exists():
            raise FileExistsError("Existing learner without final result requires explicit recovery")
        preparation_seconds = time.monotonic() - start
        fit_started = time.monotonic()
        forest.fit(matrix["fit"], np.concatenate(targets["fit"]))
        fit_seconds = time.monotonic() - fit_started
        artifact_started = time.monotonic()
        joblib.dump(forest, out / "learner.joblib")
        model_artifact = pin(out / "learner.joblib")
        model_artifact_seconds = time.monotonic() - artifact_started
        scoring_started = time.monotonic()
        predicted = forest.predict(matrix["score"])
        confusion = confusion_matrix(np.concatenate(targets["score"]), predicted, labels=np.arange(1, 24)).tolist()
        fits = 1
    if int(np.asarray(confusion).sum()) != job["n_dev"]:
        raise ValueError("Pooled development row count differs")
    value = pooled_miou(confusion)
    if not root_reuse:
        scoring_seconds = time.monotonic() - scoring_started
    evidence = {"candidate_id": job["candidate_id"], "evaluation_id": job["evaluation_id"],
                "protocol_id": job["protocol_id"], "split": job["split"], "arm": job["arm"],
                "metric_name": "pooled_miou", "direction": "maximize", "value": value,
                "n_fit": job["n_fit"], "n_dev": job["n_dev"], "metric_scope": METRIC_SCOPE,
                "units": "fraction", "value_bounds": [0, 1], "status": "complete",
                "costs": {"physical_new_learner_fits": fits, "reference_outcome_reused": int(root_reuse),
                          "preparation_seconds": preparation_seconds, "fit_seconds": fit_seconds,
                          "scoring_seconds": scoring_seconds, "model_artifact_seconds": model_artifact_seconds,
                          "elapsed_seconds": time.monotonic() - start}}
    # Confusion is private learner evidence; only aggregate metric is ingested.
    write_new(out / "learner_result.json", {"evidence": evidence, "confusion_matrix": confusion,
                                             "model_artifact": model_artifact,
                                             "job_id": job["evaluation_id"]})
    return evidence


def ingest_result(job, result_dir=None):
    verify_job(job)
    result = json.loads((Path(result_dir or job["output_dir"]) / "learner_result.json").read_text())
    e = result["evidence"]
    expected = {"candidate_id": job["candidate_id"], "evaluation_id": job["evaluation_id"],
                "protocol_id": job["protocol_id"], "split": job["split"], "arm": job["arm"],
                "n_fit": job["n_fit"], "n_dev": job["n_dev"], "metric_name": "pooled_miou",
                "direction": "maximize", "metric_scope": METRIC_SCOPE, "units": "fraction",
                "value_bounds": [0, 1], "status": "complete"}
    if result["job_id"] != job["evaluation_id"] or any(e.get(k) != v for k, v in expected.items()):
        raise ValueError("Saved result identity/protocol differs")
    if (type(e["value"]) not in (int, float) or not math.isfinite(e["value"])
            or not 0 <= e["value"] <= 1
            or abs(e["value"] - pooled_miou(result["confusion_matrix"])) > 1e-15):
        raise ValueError("Saved pooled metric differs from confusion")
    if sum(map(sum, result["confusion_matrix"])) != job["n_dev"]:
        raise ValueError("Saved development row count differs")
    allowed_costs = {"physical_new_learner_fits", "reference_outcome_reused", "elapsed_seconds",
                     "preparation_seconds", "fit_seconds", "scoring_seconds", "model_artifact_seconds"}
    costs = {k: v for k, v in e["costs"].items() if k in allowed_costs}
    if (not isinstance(costs.get("physical_new_learner_fits"), int)
            or costs["physical_new_learner_fits"] not in (0, 1)
            or any(type(v) not in (int, float) or v < 0 or isinstance(v, float) and not math.isfinite(v)
                   for v in costs.values())):
        raise ValueError("Saved evaluation cost fields differ")
    artifact = result.get("model_artifact")
    if not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}:
        raise ValueError("Saved learner model pin is missing or malformed")
    if costs["physical_new_learner_fits"] == 0:
        model = _reference(job)["reference_models"]["base_plus_generated"]
        expected_model = {"path": str(reference_path(job, model["path"])), "sha256": model["sha256"]}
        if artifact != expected_model:
            raise ValueError("Reused reference model pin differs")
    elif Path(artifact["path"]).resolve() != (Path(result_dir or job["output_dir"]) / "learner.joblib").resolve():
        raise ValueError("Saved learner model path differs from the job output")
    checked(artifact)
    return {**expected, "value": e["value"], "costs": costs}


def reusable_result(job, previous_job, result_dir=None):
    """Exact job reuse only; upstream controller can record cached costs."""
    verify_job(job); verify_job(previous_job)
    if job["evaluation_id"] != previous_job["evaluation_id"]:
        return None
    return ingest_result(previous_job, result_dir)


def qualify_candidate(job, fixture_manifest, *, output_dir=None, max_queries_per_scene=64):
    from experiments.semanticurban.qualify_semantic_candidate import qualify_candidate as qualify
    return qualify(job, fixture_manifest, output_dir=output_dir, max_queries_per_scene=max_queries_per_scene)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--ingest", action="store_true")
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text())
    verify_job(job)
    if args.run:
        result = run_job(job)
    elif args.ingest:
        result = ingest_result(job)
    else:
        result = {"evaluation_id": job["evaluation_id"], "candidate_id": job["candidate_id"],
                  "n_fit": job["n_fit"], "n_dev": job["n_dev"], "new_learner_fits": "0 for exact root; 1 otherwise",
                  "command": [job["interpreter"]["path"], "-m", "experiments.semanticurban.development_feedback",
                              "--job", str(Path(args.job).resolve()), "--run"],
                  "output_dir": job["output_dir"], "requires_external_resource_supervisor": True}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

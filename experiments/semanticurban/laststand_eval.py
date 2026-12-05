"""Frozen complete Urban feature designs with shared RF32 and resumable pages.

Features receive only full scene observations and query IDs. Labels are opened
only by sampling or learner-side fit/score. Statistics contain no target values.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from hashlib import sha256
import inspect
import io
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from types import ModuleType
import uuid

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import joblib
import numpy as np
import psutil
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from experiments.semanticurban.data import CLASS_IDS, load_labels, load_scene, read_splits
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.features import BASE_COLUMNS, THOMAS_COLUMNS, extract_features
from experiments.semanticurban.generated import _feature_names
from experiments.semanticurban.laststand_data import canonical, prepare_manifest, validate_manifest, write_once
from experiments.semanticurban.run_specialist_pilot import confusion_metrics


SCHEMA = "semanticurban.laststand.evaluation.v1"
CACHE_SCHEMA = "semanticurban.laststand.feature-page.v1"
QUERY_CHUNK = 4096
SETTINGS = {"n_estimators": 32, "max_features": "sqrt", "n_jobs": 1}


class GracefulStop(RuntimeError):
    pass


def check_stop(plan):
    if plan.get("stop_file") and Path(plan["stop_file"]).exists():
        raise GracefulStop("A graceful stop was requested; completed pages and models are preserved.")


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": file_sha256(path)}


def checked(record):
    path = Path(record["path"])
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Pinned file changed: {path.name}")
    return path


def array_hash(values):
    return sha256(memoryview(np.ascontiguousarray(values))).hexdigest()


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "joblib": joblib.__version__}


def resources():
    process = psutil.Process()
    return {"rss_bytes": process.memory_info().rss, "available_memory_bytes": psutil.virtual_memory().available,
            "pid": process.pid, "threads": process.num_threads()}


def _arm_record(arm):
    arm = deepcopy(arm)
    if not isinstance(arm.get("id"), str) or not arm["id"] or not all(c.isalnum() or c in "-_" for c in arm["id"]):
        raise ValueError("Arm IDs must be nonempty names containing only letters, numbers, dash or underscore.")
    kind = arm["kind"]
    if kind in {"base", "thomas"}:
        arm["addition_columns"] = [] if kind == "base" else list(THOMAS_COLUMNS)
        arm["implementation"] = {"features_sha256": file_sha256(Path(__file__).with_name("features.py")),
                                  "mode": kind}
    elif kind in {"generated", "peer"}:
        source = pin(arm["source"])
        if arm.get("source_sha256") and arm["source_sha256"] != source["sha256"]:
            raise ValueError("Frozen provider source differs from its required hash.")
        arm["source_record"] = source
        if kind == "generated":
            mapping = pin(arm["mapping"])
            if arm.get("mapping_sha256") and arm["mapping_sha256"] != mapping["sha256"]:
                raise ValueError("Frozen feature mapping differs from its required hash.")
            arm["mapping_record"] = mapping
            arm["addition_columns"] = list(_feature_names(checked(mapping).read_bytes()))
        else:
            arm["addition_columns"] = list(arm["columns"])
        arm["function_name"] = arm.get("function_name", "extract_expert_features" if kind == "generated" else "modify_features")
        arm["implementation"] = {"source_sha256": source["sha256"], "function_name": arm["function_name"],
                                  "columns": arm["addition_columns"], "query_chunk": QUERY_CHUNK}
    else:
        raise ValueError(f"Unknown feature-provider kind: {kind}")
    names = list(BASE_COLUMNS) + arm["addition_columns"]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("Feature names must be nonempty, unique and distinct from the common base.")
    arm["columns"] = names
    arm["feature_id"] = sha256(canonical({"kind": kind, "implementation": arm["implementation"]}).encode()).hexdigest()
    return arm


def freeze_plan(dataset_root, manifest_path, arms, output_root, cache_root, *, legacy_plan=None,
                seeds=(155, 156, 157, 158), stop_file=None):
    dataset_root, output_root, cache_root = map(Path, (dataset_root, output_root, cache_root))
    manifest_record = pin(manifest_path)
    manifest = json.loads(checked(manifest_record).read_text(encoding="utf-8"))
    prior_path = Path(manifest["parent_manifest"])
    if file_sha256(prior_path) != manifest["parent_manifest_sha256"]:
        raise ValueError("Parent sample manifest changed.")
    validate_manifest(manifest, json.loads(prior_path.read_text()), read_splits(dataset_root))
    arms = [_arm_record(a) for a in arms]
    if len({a["id"] for a in arms}) != len(arms):
        raise ValueError("Each plan arm needs a unique ID.")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError("Specify distinct integer learner seeds.")
    plan = {"schema": SCHEMA, "dataset_root": str(dataset_root.resolve(strict=True)),
            "manifest": manifest_record, "output_root": str(output_root.resolve()),
            "cache_root": str(cache_root.resolve()), "arms": arms, "seeds": list(seeds),
            "settings": SETTINGS, "versions": versions(),
            "model_serialization": {"format": "joblib", "compression": 3, "lossless": True},
            "fit_points": sum(len(r["point_indices"]) for r in manifest["fit"]),
            "score_points": sum(len(r["point_indices"]) for r in manifest["score"]),
            "stats_role": "score", "full_scene_context": True, "test_used": False,
            "legacy_plan": pin(legacy_plan) if legacy_plan else None,
            "stop_file": str(Path(stop_file).resolve()) if stop_file else None,
            "source_pins": {n: file_sha256(Path(__file__).with_name(n))
                            for n in ("laststand_eval.py", "laststand_data.py", "data.py", "features.py")}}
    plan["plan_id"] = sha256(canonical(plan).encode()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    write_once(output_root / "plan.json", plan)
    return plan


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = plan["plan_id"]
    if sha256(canonical({k: v for k, v in plan.items() if k != "plan_id"}).encode()).hexdigest() != expected:
        raise ValueError("Evaluation plan was changed after freezing.")
    if plan["schema"] != SCHEMA or plan["settings"] != SETTINGS or plan["versions"] != versions():
        raise ValueError("Plan schema, RF settings or interpreter versions changed.")
    for name, expected in plan["source_pins"].items():
        if file_sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Frozen evaluation source changed: {name}")
    manifest = json.loads(checked(plan["manifest"]).read_text())
    parent = Path(manifest["parent_manifest"])
    if file_sha256(parent) != manifest["parent_manifest_sha256"]:
        raise ValueError("Parent sampling manifest changed.")
    validate_manifest(manifest, json.loads(parent.read_text()), read_splits(plan["dataset_root"]))
    for arm in plan["arms"]:
        if arm.get("source_record"):
            checked(arm["source_record"])
        if arm.get("mapping_record"):
            checked(arm["mapping_record"])
        if arm["kind"] in {"base", "thomas"} and arm["implementation"]["features_sha256"] != file_sha256(Path(__file__).with_name("features.py")):
            raise ValueError("Common base/specialist implementation changed.")
    return plan


def arm_named(plan, name):
    return next(a for a in plan["arms"] if a["id"] == name)


def scene_observations(scene):
    return {n: {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": array_hash(a)}
            for n, a in (("xyz", scene.xyz), ("rgb", scene.rgb), ("intensity", scene.intensity))}


def _base_arm():
    return _arm_record({"id": "base", "kind": "base"})


def page_metadata(plan, arm, role, record, observations):
    ids = np.asarray(record["point_indices"], dtype="<i8")
    return {"schema": CACHE_SCHEMA, "manifest_sha256": plan["manifest"]["sha256"],
            "role": role, "scene_id": record["scene_id"], "query_ids_sha256": array_hash(ids),
            "queries": len(ids), "feature_id": arm["feature_id"],
            "columns": arm["columns"] if arm["kind"] == "base" else arm["addition_columns"],
            "observations": observations, "versions": plan["versions"]}


def page_path(plan, metadata):
    digest = sha256(canonical(metadata).encode()).hexdigest()
    # Full identities remain in the checked payload; short keys avoid Windows
    # path-length failures in nested run directories and atomic-write names.
    return Path(plan["cache_root"]) / metadata["role"] / metadata["scene_id"] / f"{metadata['feature_id'][:12]}-{digest[:24]}.npz"


def read_page(path, metadata, ids):
    with np.load(path, allow_pickle=False) as stored:
        values = stored["matrix"]
        if (stored["metadata"].item() != canonical(metadata) or not np.array_equal(stored["point_indices"], ids)
                or values.shape != (len(ids), len(metadata["columns"])) or values.dtype != np.float32
                or not np.isfinite(values).all() or stored["matrix_sha256"].item() != array_hash(values)):
            raise ValueError("A cached page failed provenance, row alignment or payload verification.")
        return values.copy()


def save_page(path, metadata, ids, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if values.shape != (len(ids), len(metadata["columns"])) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Cannot save an invalid feature page.")
    pending = path.with_name(path.name + f".part-{uuid.uuid4().hex[:12]}")
    try:
        with pending.open("xb") as stream:
            np.savez(stream, matrix=values, point_indices=ids, metadata=canonical(metadata), matrix_sha256=array_hash(values))
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            old = read_page(path, metadata, ids)
            if not np.array_equal(old, values):
                raise FileExistsError("A different valid page already exists; preserve both attempts.")
        else:
            os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _load_function(arm):
    path = checked(arm["source_record"])
    module = ModuleType("laststand_frozen_" + arm["feature_id"][:16])
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    function = getattr(module, arm["function_name"])
    inspect.signature(function).bind(None, None, None, None, cache={})
    return function


def qualify_peer(dataset_root, manifest_path, arm, *, max_new_columns=32):
    """Infer a frozen peer program's width on bounded label-free query inputs.

    This performs real observation/context work but no learner fit. The caller
    records its actual cost and should invoke untrusted programs in a worker.
    """
    started = perf_counter()
    arm = deepcopy(arm)
    source = pin(arm["source"])
    if arm.get("source_sha256") and arm["source_sha256"] != source["sha256"]:
        raise ValueError("Peer source differs from the frozen proposal hash.")
    function_name = arm.get("function_name", "modify_features")
    module = ModuleType("laststand_peer_qualification")
    module.__file__ = source["path"]
    exec(compile(checked(source).read_text(encoding="utf-8"), source["path"], "exec"), module.__dict__)
    function = getattr(module, function_name)
    manifest = json.loads(Path(manifest_path).read_text())
    row = manifest["fit"][0]
    scene = load_scene(dataset_root, row["scene_id"])
    all_ids = np.asarray(row["point_indices"], dtype="<i8")
    positions = np.unique(np.linspace(0, len(all_ids) - 1, min(64, len(all_ids)), dtype=int))
    ids = all_ids[positions]
    ids.flags.writeable = False
    observations = []
    for array in (scene.xyz, scene.rgb, scene.intensity):
        view = np.asarray(array).view()
        view.flags.writeable = False
        observations.append(view)
    cache = {}
    values = function(*observations, ids, cache=cache)
    if (not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values) or values.ndim != 2
            or values.shape[0] != len(ids) or not 0 <= values.shape[1] <= max_new_columns
            or values.dtype.kind not in "fiu" or not np.isfinite(np.asarray(values, dtype=np.float32)).all()):
        raise ValueError("Peer qualification returned invalid rows, width or numerical values.")
    width = values.shape[1]
    warm = _call(function, scene, ids[::-1], cache, width, observations=observations)
    if not np.allclose(warm, values[::-1], rtol=1e-6, atol=1e-7):
        raise ValueError("Peer qualification is not query-order consistent.")
    _call(function, scene, ids[:0], cache, width, observations=observations)
    arm.update(kind="peer", source_sha256=source["sha256"], function_name=function_name,
               columns=[f"llmfe_{i:03d}" for i in range(width)])
    return arm, {"source": source, "queries": len(ids), "width": width,
                 "seconds": perf_counter() - started, "learner_fits": 0,
                 "labels_opened": False, "warm_reversed_order": True, "empty_queries": True}


def _readonly_observations(scene):
    observations = []
    for source in (scene.xyz, scene.rgb, scene.intensity):
        view = np.asarray(source).view()
        view.flags.writeable = False
        observations.append(view)
    return tuple(observations)


def _call(function, scene, ids, cache, width, *, observations=None):
    # One scene application owns one stable read-only object tuple. Replacing
    # those objects on each batch legitimately invalidates identity-aware caches.
    observations = _readonly_observations(scene) if observations is None else observations
    query = np.asarray(ids, dtype=np.intp).view()
    query.flags.writeable = False
    values = function(*observations, query, cache=cache)
    if not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values) or values.shape != (len(ids), width) or values.dtype.kind not in "fiu":
        raise ValueError("Frozen extractor returned an invalid or misaligned matrix.")
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Frozen extractor returned nonfinite float32 values.")
    return values


def compute_generated(scene, ids, arm):
    function, cache = _load_function(arm), {}
    observations = _readonly_observations(scene)
    width = len(arm["addition_columns"])
    values = np.empty((len(ids), width), dtype=np.float32)
    for first in range(0, len(ids), QUERY_CHUNK):
        last = min(first + QUERY_CHUNK, len(ids))
        values[first:last] = _call(function, scene, ids[first:last], cache, width, observations=observations)
    if len(ids):
        probes = np.unique(np.linspace(0, len(ids) - 1, min(32, len(ids)), dtype=int))
        reversed_values = _call(function, scene, ids[probes][::-1], cache, width, observations=observations)
        cold_values = _call(function, scene, ids[probes], {}, width, observations=observations)
        if not np.allclose(reversed_values, values[probes][::-1], rtol=1e-6, atol=1e-7) or not np.allclose(cold_values, values[probes], rtol=1e-6, atol=1e-7):
            raise ValueError("Frozen extractor changes with query order, batching or cache lifetime.")
        _call(function, scene, ids[:0], cache, width, observations=observations)
    return values


def _legacy_feature_equivalence(legacy, expected, current):
    """Allow only a proved LF/CRLF serialization difference in copied source."""
    if expected == current:
        return {"kind": "exact_source_bytes", "source_sha256": current}
    path = next((Path(p) for p, digest in legacy["source_versions"].items()
                 if Path(p).name == "features.py" and digest == expected), None)
    if path is None or not path.is_file() or file_sha256(path) != expected:
        raise ValueError("Cannot prove the archived feature implementation identity.")
    previous = path.read_bytes()
    active = Path(__file__).with_name("features.py").read_bytes()
    if sha256(active).hexdigest() != current or previous.replace(b"\r\n", b"\n") != active.replace(b"\r\n", b"\n"):
        raise ValueError("Archived and current feature implementations differ beyond line endings.")
    return {"kind": "newline_only_source_equivalence", "archived_source": str(path),
            "archived_sha256": expected, "active_sha256": current,
            "lf_normalized_sha256": sha256(active.replace(b"\r\n", b"\n")).hexdigest()}


def _legacy_rows(plan, arm, role, scene, ids, observations):
    if not plan.get("legacy_plan") or arm["kind"] not in {"base", "thomas"}:
        return None
    legacy = json.loads(checked(plan["legacy_plan"]).read_text(encoding="utf-8"))
    record = next((r for r in legacy["records"] if r["role"] == role and r["scene_id"] == scene.scene_id), None)
    if record is None or record["observations"] != observations:
        return None
    old = record["reference_caches"]["specialist"]
    path = Path(old["path"])
    if file_sha256(path) != old["file_sha256"]:
        raise ValueError("Legacy feature cache differs from its frozen provenance.")
    with np.load(path, allow_pickle=False) as stored:
        meta = json.loads(stored["metadata"].item())
        matrix, old_ids = stored["matrix"], stored["point_indices"].astype("<i8")
        equivalence = _legacy_feature_equivalence(legacy, meta["implementation"].get("features_sha256"), arm["implementation"]["features_sha256"])
        if (meta["observation_arrays"] != observations
                or meta["columns"] != list(BASE_COLUMNS + THOMAS_COLUMNS) or array_hash(matrix) != old["matrix_sha256"]
                or stored["matrix_sha256"].item() != old["matrix_sha256"] or len(np.unique(old_ids)) != len(old_ids)):
            raise ValueError("Legacy cache metadata, implementation or payload changed.")
        if meta["environment"]["numpy"] != np.__version__ or meta["environment"]["scipy"] != scipy.__version__:
            raise ValueError("Legacy feature cache numerical environment differs.")
        positions = np.searchsorted(ids, old_ids)
        valid = positions < len(ids)
        valid[valid] &= ids[positions[valid]] == old_ids[valid]
        positions, old_ids = positions[valid], old_ids[valid]
        selected = matrix[valid, :len(BASE_COLUMNS)] if arm["kind"] == "base" else matrix[valid, len(BASE_COLUMNS):]
        return positions, selected.copy(), {"path": str(path), "sha256": old["file_sha256"], "rows_reused": len(positions),
                                             "implementation_equivalence": equivalence}


def materialize_page(plan, arm, role, record, *, scene=None, observations=None):
    scene = load_scene(plan["dataset_root"], record["scene_id"]) if scene is None else scene
    observations = scene_observations(scene) if observations is None else observations
    ids = np.asarray(record["point_indices"], dtype="<i8")
    metadata = page_metadata(plan, arm, role, record, observations)
    path = page_path(plan, metadata)
    started = perf_counter()
    if path.exists():
        values = read_page(path, metadata, ids)
        return values, {"path": str(path), "hit": True, "metadata_sha256": sha256(canonical(metadata).encode()).hexdigest(), "seconds": perf_counter() - started}
    reused = _legacy_rows(plan, arm, role, scene, ids, observations)
    if arm["kind"] in {"base", "thomas"}:
        width = len(metadata["columns"])
        values = np.empty((len(ids), width), dtype=np.float32)
        missing = np.ones(len(ids), dtype=bool)
        if reused is not None:
            positions, old, _ = reused
            values[positions] = old
            missing[positions] = False
        if np.any(missing):
            base, thomas = extract_features(scene.xyz, scene.rgb, scene.intensity, ids[missing], include_thomas=arm["kind"] == "thomas")
            values[missing] = base if arm["kind"] == "base" else thomas
    else:
        values = compute_generated(scene, ids, arm)
    save_page(path, metadata, ids, values)
    return values, {"path": str(path), "hit": False, "metadata_sha256": sha256(canonical(metadata).encode()).hexdigest(),
                    "seconds": perf_counter() - started, "legacy_reuse": reused[2] if reused is not None else None}


def prepare_arm(plan, arm, role, *, scene_limit=None):
    manifest = json.loads(checked(plan["manifest"]).read_text())
    rows = manifest[role][:scene_limit] if scene_limit else manifest[role]
    result, base_arm = [], _base_arm()
    for index, row in enumerate(rows):
        check_stop(plan)
        scene = load_scene(plan["dataset_root"], row["scene_id"])
        observations = scene_observations(scene)
        _, base_receipt = materialize_page(plan, base_arm, role, row, scene=scene, observations=observations)
        if arm["kind"] == "base":
            receipt = base_receipt
        else:
            _, receipt = materialize_page(plan, arm, role, row, scene=scene, observations=observations)
        result.append({"scene_id": scene.scene_id, "role": role, "points": len(row["point_indices"]), "base": base_receipt, "features": receipt})
        progress = Path(plan["output_root"]) / "materialize" / arm["id"] / role / (scene.scene_id + ".json")
        # Page identities are immutable, while timings may differ on a resumed hit.
        if not progress.exists():
            write_once(progress, {"plan_id": plan["plan_id"], **result[-1]})
        print(f"Materialized {arm['id']} {role} {scene.scene_id} ({index + 1}/{len(rows)})", flush=True)
    return result


def _matrix(plan, arm, role, destination):
    """Assemble rows from frozen pages; open labels exclusively on learner side."""
    manifest = json.loads(checked(plan["manifest"]).read_text())
    records = manifest[role]
    count = sum(len(r["point_indices"]) for r in records)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=(count, len(arm["columns"])))
    y = np.empty(count, dtype=np.uint8)
    offset, provenance = 0, []
    for row in records:
        check_stop(plan)
        scene = load_scene(plan["dataset_root"], row["scene_id"])
        obs = scene_observations(scene)
        ids = np.asarray(row["point_indices"], dtype="<i8")
        base, base_receipt = materialize_page(plan, _base_arm(), role, row, scene=scene, observations=obs)
        stop = offset + len(ids)
        x[offset:stop, :len(BASE_COLUMNS)] = base
        if arm["kind"] != "base":
            additions, receipt = materialize_page(plan, arm, role, row, scene=scene, observations=obs)
            x[offset:stop, len(BASE_COLUMNS):] = additions
        else:
            receipt = base_receipt
        labels = load_labels(plan["dataset_root"], scene)[ids]
        if np.any(labels == 0):
            raise ValueError("Pinned cohort contains an ignored-label row.")
        y[offset:stop] = labels
        provenance.append({"scene_id": scene.scene_id, "start": offset, "stop": stop, "base": base_receipt, "features": receipt,
                           "query_ids_sha256": array_hash(ids), "targets_sha256": array_hash(labels)})
        offset = stop
    x.flush()
    return x, y, provenance


def fit_arm(plan, arm, seed):
    if seed not in plan["seeds"]:
        raise ValueError("Learner seed is not in the frozen plan.")
    output = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}"
    receipt = output / "fit.json"
    if receipt.exists():
        record = json.loads(receipt.read_text())
        checked(record["model"])
        if record["plan_id"] != plan["plan_id"]:
            raise ValueError("Completed fit belongs to a different plan.")
        return record
    check_stop(plan)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "forest.joblib"
    if path.exists():
        raise FileExistsError("Existing model lacks a completed receipt; preserve it before any retry.")
    started = perf_counter()
    x, y, pages = _matrix(plan, arm, "fit", output / "fit-matrix.npy")
    prepared = perf_counter()
    settings = {**SETTINGS, "random_state": seed}
    before = resources()
    forest = RandomForestClassifier(**settings).fit(x, y)
    fit_seconds = perf_counter() - prepared
    pending = output / ("forest.joblib.part-" + uuid.uuid4().hex[:12])
    saving = perf_counter()
    joblib.dump(forest, pending, compress=plan["model_serialization"]["compression"])
    if path.exists():
        raise FileExistsError("Existing model lacks a completed receipt; preserve it before any retry.")
    os.replace(pending, path)
    record = {"status": "completed", "plan_id": plan["plan_id"], "arm": arm["id"], "seed": seed,
              "settings": forest.get_params(deep=False), "columns": arm["columns"], "fit_points": len(y),
              "class_support": np.bincount(y, minlength=24)[1:].tolist(), "feature_id": arm["feature_id"],
              "model": pin(path), "tree_nodes": sum(t.tree_.node_count for t in forest.estimators_),
              "model_bytes": path.stat().st_size,
              "preparation_seconds": prepared - started, "fit_seconds": fit_seconds,
              "serialization_seconds": perf_counter() - saving,
              "model_serialization": plan["model_serialization"],
              "total_seconds": perf_counter() - started, "resources_before_fit": before, "resources_after_fit": resources(),
              "pages": pages, "versions": versions()}
    write_once(receipt, record)
    print(f"Fit complete {arm['id']} seed {seed}: {fit_seconds:.1f}s", flush=True)
    return record


def score_arm(plan, arm, seed):
    output = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}"
    fit = json.loads((output / "fit.json").read_text())
    if fit["plan_id"] != plan["plan_id"]:
        raise ValueError("Scoring model belongs to another plan.")
    completed = output / "score.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        if result["plan_id"] != plan["plan_id"]:
            raise ValueError("Completed score belongs to another plan.")
        return result
    load_started = perf_counter()
    forest = joblib.load(checked(fit["model"]))
    load_seconds = perf_counter() - load_started
    manifest = json.loads(checked(plan["manifest"]).read_text())
    counts, results = np.zeros((23, 23), dtype=np.int64), []
    for row in manifest["score"]:
        check_stop(plan)
        path = output / "scenes" / (row["scene_id"] + ".json")
        if path.exists():
            result = json.loads(path.read_text())
            if result["plan_id"] != plan["plan_id"]:
                raise ValueError("Saved scene score belongs to another plan.")
        else:
            started = perf_counter()
            scene = load_scene(plan["dataset_root"], row["scene_id"])
            ids = np.asarray(row["point_indices"], dtype="<i8")
            obs = scene_observations(scene)
            base, _ = materialize_page(plan, _base_arm(), "score", row, scene=scene, observations=obs)
            if arm["kind"] == "base":
                matrix = base
            else:
                additions, _ = materialize_page(plan, arm, "score", row, scene=scene, observations=obs)
                matrix = np.column_stack((base, additions))
            labels = load_labels(plan["dataset_root"], scene)[ids]
            prediction = forest.predict(matrix)
            metrics = json.loads(canonical(confusion_metrics(confusion_matrix(labels, prediction, labels=CLASS_IDS))))
            metrics["miou23"] = float(np.mean([c["iou"] or 0.0 for c in metrics["per_class"].values()]))
            result = {"plan_id": plan["plan_id"], "scene_id": scene.scene_id, "points": len(ids),
                      "query_ids_sha256": array_hash(ids), "targets_sha256": array_hash(labels),
                      "prediction_sha256": array_hash(prediction), "seconds": perf_counter() - started, **metrics}
            write_once(path, result)
        counts += np.asarray(result["confusion_matrix"], dtype=np.int64)
        results.append(result)
        print(f"Scored {arm['id']} seed {seed} {row['scene_id']}", flush=True)
    metrics = json.loads(canonical(confusion_metrics(counts)))
    metrics["miou23"] = float(np.mean([c["iou"] or 0.0 for c in metrics["per_class"].values()]))
    result = {"status": "completed", "plan_id": plan["plan_id"], "arm": arm["id"], "seed": seed,
              "score_points": int(counts.sum()), "columns": arm["columns"], "fit": str(output / "fit.json"),
              "model_load_seconds": load_seconds,
              "pooled": metrics, "by_scene": results, "test_used": False}
    write_once(completed, result)
    return result


def statistics(plan, arm):
    """Aggregate permitted validation feature values without opening any labels."""
    manifest = json.loads(checked(plan["manifest"]).read_text())
    parts = []
    for row in manifest["score"]:
        check_stop(plan)
        scene = load_scene(plan["dataset_root"], row["scene_id"])
        obs = scene_observations(scene)
        base, _ = materialize_page(plan, _base_arm(), "score", row, scene=scene, observations=obs)
        if arm["kind"] == "base":
            parts.append(base)
        else:
            values, _ = materialize_page(plan, arm, "score", row, scene=scene, observations=obs)
            parts.append(np.column_stack((base, values)))
    matrix = np.vstack(parts)
    columns = []
    for name, values in zip(arm["columns"], matrix.T, strict=True):
        data = values.astype(np.float64)
        quantiles = np.quantile(data, [0, .01, .05, .25, .5, .75, .95, .99, 1])
        columns.append({"name": name, "count": len(data), "minimum": float(data.min()), "maximum": float(data.max()),
                        "mean": float(data.mean()), "std": float(data.std()), "zero_fraction": float(np.mean(data == 0)),
                        "quantiles": {str(q): float(v) for q, v in zip([0, .01, .05, .25, .5, .75, .95, .99, 1], quantiles)}})
    result = {"schema": "semanticurban.laststand.statistics.v1", "scope": "fixed permitted validation observation queries",
              "rows": len(matrix), "base_columns": len(BASE_COLUMNS), "generated_columns": len(arm["addition_columns"]),
              "feature_id": arm["feature_id"], "columns": columns,
              "information_boundary": "Feature values only. No labels, targets, predictions, scores, scene IDs or file paths."}
    path = Path(plan["output_root"]) / "statistics" / (arm["id"] + ".json")
    write_once(path, result)
    export_statistics(result, path.with_suffix(""))
    return result


def export_statistics(result, directory):
    """Write the numeric idx CSVs consumed by the existing one-shot Phase 3."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    columns = result["columns"]
    width = result["base_columns"]
    fields = ("idx", "n_samples", "min", "max", "mean", "std", "zero_fraction", "nan", "inf",
              "q01", "q05", "q25", "q50", "q75", "q95", "q99")
    for kind, subset in (("baseline", columns[:width]), ("expert", columns[width:])):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for idx, column in enumerate(subset):
            row = {"idx": idx, "n_samples": column["count"], "min": column["minimum"],
                   "max": column["maximum"], "mean": column["mean"], "std": column["std"],
                   "zero_fraction": column["zero_fraction"], "nan": 0, "inf": 0}
            row.update({name: column["quantiles"][str(q)] for name, q in
                        (("q01", .01), ("q05", .05), ("q25", .25), ("q50", .5), ("q75", .75), ("q95", .95), ("q99", .99))})
            writer.writerow(row)
        path = directory / f"{kind}_stats.csv"
        payload = stream.getvalue().encode("utf-8")
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError("A different completed statistics CSV already exists.")
        else:
            with path.open("xb") as output:
                output.write(payload)
    descriptions = {
        "red": "Observed query red channel, public RGB scale 0 to 255.",
        "green": "Observed query green channel, public RGB scale 0 to 255.",
        "blue": "Observed query blue channel, public RGB scale 0 to 255.",
        "intensity": "Observed query intensity/strength in the released sensor units.",
        "linearity_0p4m": "Normalized covariance eigenvalue linearity at radius 0.4 m.",
        "planarity_0p4m": "Normalized covariance eigenvalue planarity at radius 0.4 m.",
        "verticality_minor_0p4m": "Unsigned minor-eigenvector elevation angle, radians, at radius 0.4 m.",
        "verticality_major_0p4m": "Unsigned major-eigenvector elevation angle, radians, at radius 0.4 m.",
        "vertical_moment_1_0p4m": "Mean signed neighbor z offset from the query, metres, at radius 0.4 m.",
        "vertical_moment_2_0p4m": "Mean squared neighbor z offset from the query, square metres, at radius 0.4 m.",
        "neighbor_count_0p4m": "Number of context barycentres in the 0.4 m query sphere.",
    }
    write_once(directory / "baseline_feature_description.yaml", {
        "context": "The seven geometric baseline descriptors use 0.4 m spheres over 0.08 m context-voxel barycentres from the complete observed scene.",
        "features": [{"idx": i, "name": c["name"], "meaning": descriptions[c["name"]]} for i, c in enumerate(columns[:width])]})
    write_once(directory / "expert_feature_names.yaml", {"features": [{"idx": i, "name": c["name"]} for i, c in enumerate(columns[width:])]})


def aggregate(plan):
    rows = []
    for arm in plan["arms"]:
        results = []
        for seed in plan["seeds"]:
            path = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}" / "score.json"
            if path.exists():
                score = json.loads(path.read_text())
                if score["plan_id"] != plan["plan_id"]:
                    raise ValueError("Aggregation found a score from another plan.")
                results.append({"seed": seed, "miou23": score["pooled"]["miou23"],
                                "overall_accuracy": score["pooled"]["overall_accuracy"], "path": str(path)})
        rows.append({"arm": arm["id"], "kind": arm["kind"], "columns": len(arm["columns"]),
                     "completed_seeds": len(results), "requested_seeds": len(plan["seeds"]), "results": results,
                     "mean_miou23": float(np.mean([r["miou23"] for r in results])) if results else None})
    result = {"plan_id": plan["plan_id"], "fit_points": plan["fit_points"], "score_points": plan["score_points"],
              "complete": all(r["completed_seeds"] == r["requested_seeds"] for r in rows), "arms": rows}
    destination = Path(plan["output_root"]) / "collections"
    destination.mkdir(exist_ok=True)
    path = destination / ("comparison-" + sha256(canonical(result).encode()).hexdigest()[:16] + ".json")
    write_once(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("sample", "plan", "materialize", "stats", "fit", "score", "aggregate"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--prior-manifest", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--arms-json", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--legacy-plan", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--role", choices=("fit", "score"), default="fit")
    parser.add_argument("--seed", type=int, default=155)
    parser.add_argument("--seeds", default="155,156,157,158")
    parser.add_argument("--points-per-scene", type=int, default=16000)
    args = parser.parse_args()
    if args.stage == "sample":
        result = prepare_manifest(args.dataset_root, args.prior_manifest, args.manifest,
                                  points_per_scene=args.points_per_scene, seed=args.seed)
        print(json.dumps({"manifest": str(args.manifest), "fit_points": sum(len(r["point_indices"]) for r in result["fit"])}))
        return
    if args.stage == "plan":
        arms = json.loads(args.arms_json.read_text())
        result = freeze_plan(args.dataset_root, args.manifest, arms, args.output_dir, args.cache_root,
                             legacy_plan=args.legacy_plan, seeds=tuple(int(s) for s in args.seeds.split(",")), stop_file=args.stop_file)
    else:
        plan = load_plan(args.plan)
        if args.stage == "aggregate":
            result = aggregate(plan)
        else:
            arm = arm_named(plan, args.arm)
            if args.stage == "materialize":
                result = prepare_arm(plan, arm, args.role)
            elif args.stage == "stats":
                result = statistics(plan, arm)
            elif args.stage == "fit":
                result = fit_arm(plan, arm, args.seed)
            else:
                result = score_arm(plan, arm, args.seed)
    print(json.dumps({"stage": args.stage, "status": "completed", "plan_id": result.get("plan_id") if isinstance(result, dict) else None}))


if __name__ == "__main__":
    try:
        main()
    except GracefulStop as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75)

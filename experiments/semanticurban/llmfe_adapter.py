"""Data and isolated evaluation seams for an additive scene-aware LLM-FE peer.

The native evolutionary core remains unchanged. This is an execution adapter,
not a security sandbox for arbitrary Python. Candidates receive observations
only; labels and the RF learner remain in the scoring worker.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

from experiments.semanticurban.data import load_labels, load_scene, read_splits
from experiments.semanticurban.feature_cache import SceneFeatureCache, file_sha256
from experiments.semanticurban.features import BASE_COLUMNS, extract_features


REPO = Path(__file__).resolve().parents[2]
DATA_SCHEMA = "semanticurban.llmfe.prepared.v1"
RESERVED_MEMORY_BYTES = 8*2**30


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def array_hash(value):
    value = np.ascontiguousarray(value)
    return sha256(str((value.shape, value.dtype.str)).encode()+value.tobytes()).hexdigest()


def resource_guard(worker_allowance_bytes, *, startup_available_bytes=None):
    available = psutil.virtual_memory().available
    required = worker_allowance_bytes+RESERVED_MEMORY_BYTES if startup_available_bytes is None else int(startup_available_bytes)
    if required < RESERVED_MEMORY_BYTES:
        raise ValueError("Explicit startup headroom must preserve the project desktop reserve.")
    return {"can_start":available >= required,"available_memory_bytes":available,
            "worker_allowance_bytes":worker_allowance_bytes,"reserved_memory_bytes":RESERVED_MEMORY_BYTES,
            "required_memory_bytes":required,"device":"cpu",
            "startup_policy":"worst_case_allowance_plus_reserve" if startup_available_bytes is None else "explicit_measured_headroom"}


def package_dir(root):
    root = Path(root).resolve()
    return root / "datasets/Univ" if (root / "datasets/Univ").is_dir() else root


def selected_plan(root, manifest_path, manifest_sha256, *, fit_scenes, score_scenes, points_per_scene, seed):
    """Choose by context size and seeded manifest IDs, never by target values."""
    if min(fit_scenes, score_scenes, points_per_scene) < 1:
        raise ValueError("Scene and query counts must be positive.")
    root, manifest_path = Path(root).resolve(), Path(manifest_path).resolve()
    if file_sha256(manifest_path) != manifest_sha256:
        raise ValueError("Input sampling manifest differs from its pinned hash.")
    supplied = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = read_splits(root)
    selected = []
    for role, key, split, count in (("fit", "fit", "train", fit_scenes), ("score", "score", "val", score_scenes)):
        records = supplied[key]
        names = [record["scene_id"] for record in records]
        if len(names) != len(set(names)) or set(names).difference(splits[split]):
            raise ValueError(f"The {role} inventory must contain distinct official {split} scenes.")
        inventory = []
        for record in records:
            scene = load_scene(root, record["scene_id"])
            ids = np.asarray(record["point_indices"])
            if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0 or ids.max() >= len(scene.xyz) or len(np.unique(ids)) != len(ids):
                raise ValueError("Expected unique admitted point IDs within the observed scene.")
            if len(ids) < points_per_scene:
                continue
            inventory.append((sum(array.nbytes for array in (scene.xyz, scene.rgb, scene.intensity)), scene.scene_id, record))
        if len(inventory) < count:
            raise ValueError(f"Insufficient {role} scenes with the requested query count.")
        for size, name, record in sorted(inventory, key=lambda entry: entry[:2])[:count]:
            local_seed = int.from_bytes(sha256(f"{seed}:{role}:{name}".encode()).digest()[:8], "big")
            rng = np.random.default_rng(local_seed)
            ids = np.asarray(record["point_indices"], dtype=np.int64)
            chosen = np.sort(rng.choice(ids, points_per_scene, replace=False))
            scene = load_scene(root, name)
            selected.append({"role": role, "scene_id": name, "context_points": len(scene.xyz), "observation_bytes": size, "point_indices": chosen.tolist()})
    return {
        "schema": "semanticurban.llmfe.selection.v1", "dataset_root": str(root),
        "source_manifest": str(manifest_path), "source_manifest_sha256": manifest_sha256,
        "selection_rule": "smallest observation-byte scenes within each official development role; seeded manifest-ID sample; target values unused",
        "seed": seed, "points_per_scene": points_per_scene, "scenes": selected,
        "estimated_context_working_bytes": 6*max(record["observation_bytes"] for record in selected),
        "held_out_test_used": False,
    }


def prepare_data(plan, output):
    """Materialize shared base and learner-side labels once, preserving full context."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    selection_hash = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    cache = SceneFeatureCache(output / "base-cache", selection_hash)
    implementation = {"features_sha256": file_sha256(Path(__file__).with_name("features.py")), "mode": "base-only"}
    records = []
    for index, record in enumerate(plan["scenes"]):
        scene = load_scene(plan["dataset_root"], record["scene_id"])
        ids = np.asarray(record["point_indices"], dtype=np.int64)
        labels = load_labels(plan["dataset_root"], scene)[ids]
        if np.any(labels == 0):
            raise ValueError("Admitted sampling manifest contains ignored query labels.")
        base = np.empty((len(ids), len(BASE_COLUMNS)), dtype=np.float32)
        bound = cache.bind(scene, ids)
        receipt = cache.fill(bound, ids, base, block="base", columns=BASE_COLUMNS, implementation=implementation,
                             compute=lambda out: extract_features(scene.xyz, scene.rgb, scene.intensity, ids, include_thomas=False, out=out))
        path = output / f"{index:03d}-{record['scene_id']}.npz"
        np.savez(path, base=base, query_indices=ids, labels=labels)
        records.append({**record, "prepared_path": str(path), "prepared_sha256": file_sha256(path), "observations": bound["observation_arrays"], "cache": receipt})
    document = {"schema": DATA_SCHEMA, "selection": plan, "selection_sha256": selection_hash, "records": records, "base_columns": list(BASE_COLUMNS), "base_implementation": implementation}
    path = output / "prepared.json"
    write_json(path, document)
    return path


def checked_prepared(path, expected_sha256):
    path = Path(path)
    if file_sha256(path) != expected_sha256:
        raise ValueError("Prepared-data manifest changed.")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["schema"] != DATA_SCHEMA or result["base_columns"] != list(BASE_COLUMNS):
        raise ValueError("Prepared-data schema differs from the common base.")
    if result["base_implementation"]["features_sha256"] != file_sha256(Path(__file__).with_name("features.py")):
        raise ValueError("The common base implementation changed.")
    selection = result["selection"]
    if sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest() != result["selection_sha256"]:
        raise ValueError("Prepared selection identity changed.")
    if file_sha256(selection["source_manifest"]) != selection["source_manifest_sha256"]:
        raise ValueError("The admitted sampling manifest changed.")
    admitted = json.loads(Path(selection["source_manifest"]).read_text(encoding="utf-8"))
    splits = read_splits(selection["dataset_root"])
    if len(result["records"]) != len(selection["scenes"]):
        raise ValueError("Prepared scene inventory changed.")
    for record, chosen in zip(result["records"], selection["scenes"], strict=True):
        if record["role"] not in {"fit", "score"}:
            raise ValueError("Only fit and validation-score roles are permitted.")
        role = record["role"]
        if record["scene_id"] not in splits["train" if role == "fit" else "val"]:
            raise ValueError("Prepared scene is outside its official development role.")
        origin = next((entry for entry in admitted[role] if entry["scene_id"] == record["scene_id"]), None)
        if any(record[key] != chosen[key] for key in ("role", "scene_id", "point_indices")) or origin is None or set(record["point_indices"]).difference(origin["point_indices"]):
            raise ValueError("Prepared rows are outside the pinned admitted selection.")
    return result


def checked_page(record):
    path = Path(record["prepared_path"])
    if file_sha256(path) != record["prepared_sha256"]:
        raise ValueError("Prepared rows or labels changed.")
    with np.load(path, allow_pickle=False) as cached:
        result = {name: cached[name].copy() for name in ("base", "query_indices", "labels")}
    if result["query_indices"].tolist() != record["point_indices"] or result["base"].shape != (len(result["labels"]), len(BASE_COLUMNS)) or not np.isfinite(result["base"]).all():
        raise ValueError("Prepared row alignment or base matrix is invalid.")
    return result


def stop_tree(process):
    """Stop descendants of this worker before its own process; never global names."""
    try:
        parent = psutil.Process(process.pid)
        descendants = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    killed = []
    for child in reversed(descendants):
        try:
            child.kill()
            killed.append(child.pid)
        except psutil.NoSuchProcess:
            pass
    try:
        parent.kill()
        killed.append(parent.pid)
    except psutil.NoSuchProcess:
        pass
    psutil.wait_procs(descendants+[parent], timeout=3)
    return killed


def execute_worker(request, output, *, timeout_seconds, memory_limit_bytes, worker_command=None,
                   startup_available_bytes=None):
    """Enforce the literal wall/RSS bounds outside the native in-process executor."""
    if timeout_seconds <= 0 or memory_limit_bytes <= 0:
        raise ValueError("Worker time and memory allowances must be positive.")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request_path = output / "request.json"
    response_path = output / "response.json"
    write_json(request_path, request)
    headroom = resource_guard(memory_limit_bytes, startup_available_bytes=startup_available_bytes)
    if not headroom["can_start"]:
        result = {"status":"resource_deferred","reason":"worker allowance plus project memory reserve is unavailable",
                  "resources":headroom,"request":str(request_path),"settings_changed":False}
        write_json(output/"execution.json",result)
        return result
    command = worker_command or [sys.executable, "-m", "experiments.semanticurban.llmfe_worker", "--request", str(request_path), "--output", str(response_path)]
    started = time.perf_counter()
    peak = 0
    status = "completed"
    killed = []
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    actual_priority = None
    with (output/"stdout.log").open("w", encoding="utf-8") as stdout, (output/"stderr.log").open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=REPO, stdout=stdout, stderr=stderr, creationflags=flags)
        try:
            member = psutil.Process(process.pid)
            if os.name != "nt":
                member.nice(10)
            actual_priority = member.nice()
        except psutil.NoSuchProcess:
            pass
        while process.poll() is None:
            if time.perf_counter()-started > timeout_seconds:
                status = "timeout"
                killed = stop_tree(process)
                break
            try:
                parent = psutil.Process(process.pid)
                members = [parent]+parent.children(recursive=True)
                rss = sum(member.memory_info().rss for member in members if member.is_running())
                peak = max(peak, rss)
                if rss > memory_limit_bytes:
                    status = "memory_limit"
                    killed = stop_tree(process)
                    break
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.025)
        process.wait(timeout=5)
    result = {"status": status, "command": command, "exit_code": process.returncode, "elapsed_seconds": time.perf_counter()-started, "peak_tree_rss_bytes": peak, "killed_pids": killed,
              "resources":headroom,"requested_priority":"BELOW_NORMAL_PRIORITY_CLASS" if os.name == "nt" else "nice10","actual_priority":actual_priority,"device":"cpu"}
    if status == "completed":
        if process.returncode != 0 or not response_path.is_file():
            result["status"] = "failed"
        else:
            result["response"] = json.loads(response_path.read_text(encoding="utf-8"))
            result["response_sha256"] = file_sha256(response_path)
            result["status"] = result["response"].get("status", "failed")
    write_json(output / "execution.json", result)
    return result

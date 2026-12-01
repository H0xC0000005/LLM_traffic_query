"""Replay and qualify a SemanticUrban generated extractor on development scenes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.data import load_scene, read_splits
from experiments.semanticurban.feature_cache import SceneFeatureCache, file_sha256
from experiments.semanticurban.features import BASE_COLUMNS, extract_features
from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_validation_scale import (
    PREDICTION_CHUNK, SETTINGS, load_sample, resource_snapshot, score_chunks, write_json,
)


GENERATED_ARM = "base_plus_generated"
GENERATED_CHUNK = 4096
REPLAY_SAMPLE = 32
THROUGHPUT_POINTS = 4000
THROUGHPUT_CHUNK = 1024


def verify_development_selection(splits, manifest):
    for field, split in (("fit", "train"), ("score", "val")):
        names = [record["scene_id"] for record in manifest[field]]
        if not names or len(set(names)) != len(names) or set(names).difference(splits[split]):
            raise ValueError(f"{field} must use distinct official {split} scans.")
    if manifest["timing"]["scene_id"] != "Job_012_022" or "Job_012_022" not in splits["val"]:
        raise ValueError("The dense timing sample must use the approved official validation scan.")


def compare_replay(reference, observed, description):
    maximum_delta = float(np.max(np.abs(reference.astype(np.float64) - observed)))
    if not np.allclose(reference, observed, rtol=1e-6, atol=1e-7):
        raise ValueError(f"Generated outputs changed for {description}, max absolute difference {maximum_delta:g}.")
    return maximum_delta


def replay_ids(record):
    frozen_ids = np.asarray(record["point_indices"])
    positions = np.linspace(0, len(frozen_ids) - 1, 2 * REPLAY_SAMPLE, dtype=np.intp)
    ids = frozen_ids[positions]
    if len(np.unique(ids)) != 2 * REPLAY_SAMPLE:
        raise ValueError("Replay requires 64 distinct training IDs per scan.")
    return ids


def replay(root, manifest, generated):
    results = []
    process = psutil.Process()
    for record in manifest["fit"][:2]:
        scene = load_scene(root, record["scene_id"])
        context_ids = replay_ids(record)
        ids, fresh_ids = context_ids[::2], context_ids[1::2]
        resources_before = resource_snapshot(process)
        context = generated.for_scene(scene)
        started = perf_counter()
        reference = context.transform(ids).copy()
        cold_seconds = perf_counter() - started
        resources_cold = resource_snapshot(process)
        del context
        context = generated.for_scene(scene)
        permutation = np.arange(len(ids) - 1, -1, -1)
        blocks = np.array_split(permutation, 2)
        reordered = np.empty_like(reference)
        started = perf_counter()
        for block in blocks:
            reordered[block] = context.transform(ids[block])
        reordered_seconds = perf_counter() - started
        context.transform(ids[:0])
        started = perf_counter()
        warm = context.transform(ids).copy()
        warm_seconds = perf_counter() - started
        started = perf_counter()
        fresh = context.transform(fresh_ids)
        fresh_warm_seconds = perf_counter() - started
        resources_warm = resource_snapshot(process)
        del context
        probe_values = np.vstack((reference, fresh))
        results.append({
            "scene_id": scene.scene_id, "observed_points": len(scene.xyz),
            "unique_query_points": len(context_ids), "extractor_queries": 4 * len(ids),
            "feature_width": reference.shape[1],
            "varying_columns": int(np.count_nonzero(np.any(probe_values != probe_values[:1], axis=0))),
            "max_reorder_delta": compare_replay(reference, reordered, f"reordered chunks on {scene.scene_id}"),
            "max_warm_delta": compare_replay(reference, warm, f"warm replay on {scene.scene_id}"),
            "cold_seconds": cold_seconds, "reordered_chunk_seconds": reordered_seconds,
            "warm_seconds": warm_seconds, "fresh_warm_seconds": fresh_warm_seconds,
            "resources_before": resources_before, "resources_cold": resources_cold,
            "resources_warm": resources_warm,
            "column_activation": [
                {"name": name, "minimum": float(values.min()), "maximum": float(values.max()),
                 "zeros": int(np.count_nonzero(values == 0))}
                for name, values in zip(generated.names, probe_values.T, strict=True)
            ],
        })
    return {"scenes": results, "extractor_queries": sum(row["extractor_queries"] for row in results)}


def measure_throughput(root, manifest, generated, output):
    results = []
    process = psutil.Process()
    records = manifest["fit"][:2]
    seeds = np.random.SeedSequence(SETTINGS["random_state"]).spawn(len(records))
    for record, seed in zip(records, seeds, strict=True):
        scene = load_scene(root, record["scene_id"])
        candidates = np.setdiff1d(np.arange(len(scene.xyz), dtype=np.intp), replay_ids(record), assume_unique=True)
        rng = np.random.default_rng(seed)
        ids = np.sort(rng.choice(candidates, size=THROUGHPUT_POINTS, replace=False))
        del candidates
        before = resource_snapshot(process)
        context = generated.for_scene(scene)
        chunks = []
        for start in range(0, len(ids), THROUGHPUT_CHUNK):
            query = ids[start:start + THROUGHPUT_CHUNK]
            started = perf_counter()
            values = context.transform(query)
            elapsed = perf_counter() - started
            chunks.append({"points": len(query), "seconds": elapsed, "resources": resource_snapshot(process)})
            del values
            print(f"Timed {scene.scene_id} batch {len(chunks)} in {elapsed:.2f} seconds", flush=True)
        del context
        result = {
            "scene_id": scene.scene_id, "observed_points": len(scene.xyz), "point_indices": ids.tolist(),
            "resources_before": before, "batches": chunks,
        }
        write_json(output / f"{scene.scene_id}.json", result)
        results.append(result)
    return {"scenes": results, "extractor_queries": sum(len(row["point_indices"]) for row in results)}


def fill_generated_features(scene, ids, generated, out):
    context = generated.for_scene(scene)
    for start in range(0, len(ids), GENERATED_CHUNK):
        stop = start + GENERATED_CHUNK
        out[start:stop] = context.transform(ids[start:stop])


def fill_base_features(scene, ids, out):
    extract_features(scene.xyz, scene.rgb, scene.intensity, ids, include_thomas=False, out=out)


def assemble_features(scene, ids, generated, out, feature_cache=None):
    base_width = len(BASE_COLUMNS)
    started = perf_counter()
    bound = feature_cache.bind(scene, ids) if feature_cache is not None else None
    result = {"cache_key_seconds": perf_counter() - started}

    base_out = out[:, :base_width]
    generated_out = out[:, base_width:]
    started = perf_counter()
    if feature_cache is None:
        fill_base_features(scene, ids, base_out)
    else:
        result["base_cache"] = feature_cache.fill(
            bound, ids, base_out, block="base", columns=BASE_COLUMNS,
            implementation={"features_sha256": file_sha256(Path(__file__).with_name("features.py"))},
            compute=lambda block: fill_base_features(scene, ids, block),
        )
    result["base_seconds"] = perf_counter() - started

    started = perf_counter()
    if feature_cache is None:
        fill_generated_features(scene, ids, generated, generated_out)
    else:
        result["generated_cache"] = feature_cache.fill(
            bound, ids, generated_out, block="generated", columns=generated.names,
            implementation={
                "source_sha256": generated.source_sha256, "mapping_sha256": generated.mapping_sha256,
                "adapter_sha256": file_sha256(Path(__file__).with_name("generated.py")),
                "query_chunk": GENERATED_CHUNK,
            },
            compute=lambda block: fill_generated_features(scene, ids, generated, block),
        )
    result["generated_seconds"] = perf_counter() - started
    return result


def export_statistics(root, records, generated, output, feature_cache=None):
    import pandas as pd

    from experiments.ashrae.correction import write_development_stats

    width = len(BASE_COLUMNS) + len(generated.names)
    n_rows = sum(len(record["point_indices"]) for record in records)
    matrix = np.empty((n_rows, width), dtype=np.float32)
    start = 0
    timings = {}
    for record in records:
        scene = load_scene(root, record["scene_id"])
        ids = np.asarray(record["point_indices"])
        stop = start + len(ids)
        timings[scene.scene_id] = assemble_features(scene, ids, generated, matrix[start:stop], feature_cache)
        start = stop
        write_json(output / f"{scene.scene_id}.json", {"scene_id": scene.scene_id, **timings[scene.scene_id]})
        print(f"Prepared Phase 3 feature statistics from {scene.scene_id}", flush=True)

    base_width = len(BASE_COLUMNS)
    stats = write_development_stats(
        output, base=pd.DataFrame(matrix[:, :base_width], columns=BASE_COLUMNS, copy=False),
        additions=pd.DataFrame(matrix[:, base_width:], columns=generated.names, copy=False),
        extractor_path=generated.source_path, mapping_path=generated.mapping_path,
    )
    if stats["extractor"]["sha256"] != generated.source_sha256 or stats["mapping"]["sha256"] != generated.mapping_sha256:
        raise ValueError("The source or mapping changed during statistics collection.")
    return {"statistics_rows": n_rows, "feature_stats_manifest": stats["manifest_path"], "by_scene": timings}


def measure_timing(root, record, generated):
    scene = load_scene(root, record["scene_id"])
    ids = np.asarray(record["point_indices"])
    if len(ids) != 65_536:
        raise ValueError("Timing must use the approved 65,536 point IDs.")
    matrix = np.empty((len(ids), len(BASE_COLUMNS) + len(generated.names)), dtype=np.float32)
    return {"scene_id": scene.scene_id, "points": len(ids), **assemble_features(scene, ids, generated, matrix)}


def fit_and_compare(root, manifest, generated, reference, output, feature_cache=None):
    feature_columns = BASE_COLUMNS + generated.names
    fit_rows = sum(len(record["point_indices"]) for record in manifest["fit"])
    fit_matrix = np.empty((fit_rows, len(feature_columns)), dtype=np.float32)
    labels = []
    fit_records = []
    start = 0
    for record in manifest["fit"]:
        scene, ids, targets, _ = load_sample(root, record, 4000)
        stop = start + len(ids)
        timings = assemble_features(scene, ids, generated, fit_matrix[start:stop], feature_cache)
        record = {"scene_id": scene.scene_id, "fit_points": len(ids), **timings}
        fit_records.append(record)
        write_json(output / f"fit_{scene.scene_id}.json", record)
        labels.append(targets)
        start = stop
        print(f"Prepared generated fit scene {scene.scene_id}", flush=True)
    fit_labels = np.concatenate(labels)
    fit_support = np.bincount(fit_labels, minlength=24)[1:]
    if fit_support.tolist() != reference["fit_class_support"]:
        raise ValueError("Generated fit labels differ from the paired reference.")
    forest = RandomForestClassifier(**SETTINGS).fit(fit_matrix, fit_labels)
    del fit_matrix, fit_labels, labels
    results = []
    matrices = []
    for record, previous in zip(manifest["score"], reference["by_scene"], strict=True):
        scene, ids, targets, _ = load_sample(root, record, None)
        if previous["scene_id"] != scene.scene_id or previous["score_points"] != len(ids):
            raise ValueError("Scoring order or sample count differs from the paired reference.")
        matrix = np.empty((len(ids), len(feature_columns)), dtype=np.float32)
        timings = assemble_features(scene, ids, generated, matrix, feature_cache)
        scored = score_chunks(
            matrix, targets, {GENERATED_ARM: forest},
            columns={GENERATED_ARM: feature_columns}, chunk_size=PREDICTION_CHUNK,
        )[GENERATED_ARM]
        del matrix
        confusion = scored["confusion"]
        base_confusion = np.asarray(previous["arms"]["base"]["confusion_matrix"])
        if not np.array_equal(confusion.sum(axis=1), base_confusion.sum(axis=1)):
            raise ValueError(f"Scored label support differs from the paired reference in {scene.scene_id}.")
        matrices.append(confusion)
        result = {
            "scene_id": scene.scene_id, "score_points": len(ids), **timings,
            "prediction_and_counts_seconds": scored["prediction_and_counts_seconds"],
            **confusion_metrics(confusion),
        }
        results.append(result)
        write_json(output / f"{scene.scene_id}.json", result)
        print(f"Scored generated features on {scene.scene_id}", flush=True)
    return {
        "fit_points": fit_rows, "score_points": sum(row["score_points"] for row in results),
        "settings": SETTINGS, "feature_columns": feature_columns, "by_scene": results,
        "fit_scenes": fit_records,
        "pooled": {**reference["pooled"], GENERATED_ARM: confusion_metrics(sum(matrices))},
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("replay", "throughput", "stats", "timing", "matched"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample-manifest", type=Path, required=True)
    parser.add_argument("--paired-reference", type=Path)
    parser.add_argument("--extractor", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--extractor-sha256", required=True)
    parser.add_argument("--mapping-sha256", required=True)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage not in {"replay", "throughput"} and args.paired_reference is None:
        parser.error("Development statistics, timing and matched scoring require --paired-reference.")
    return args


def main():
    args = parse_args()
    started = perf_counter()
    root = args.dataset_root.resolve(strict=True)
    manifest_bytes = args.sample_manifest.read_bytes()
    manifest_sha256 = sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    verify_development_selection(read_splits(root), manifest)
    reference_info = None
    if args.stage not in {"replay", "throughput"}:
        reference_bytes = args.paired_reference.read_bytes()
        reference = json.loads(reference_bytes)
        if reference["sample_manifest_sha256"] != manifest_sha256 or reference["settings"] != SETTINGS:
            raise ValueError("Paired base and Thomas results use a different sample or learner configuration.")
        reference_info = {"path": str(args.paired_reference.resolve()), "sha256": sha256(reference_bytes).hexdigest()}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    generated = load_generated(args.extractor, args.mapping, args.extractor_sha256, args.mapping_sha256)
    feature_cache = SceneFeatureCache(args.feature_cache, manifest_sha256) if args.feature_cache else None

    if args.stage == "replay":
        result = replay(root, manifest, generated)
    elif args.stage == "throughput":
        result = measure_throughput(root, manifest, generated, args.output_dir)
    elif args.stage == "stats":
        result = export_statistics(root, manifest["score"], generated, args.output_dir, feature_cache)
    elif args.stage == "timing":
        result = measure_timing(root, manifest["timing"], generated)
    else:
        result = fit_and_compare(root, manifest, generated, reference, args.output_dir, feature_cache)
    write_json(args.output_dir / "generated_stage.json", {
        "stage": args.stage, "dataset_root": str(root),
        "reserved_splits": ["test"], "sample_manifest_sha256": manifest_sha256,
        "paired_reference": reference_info, "extractor": generated.provenance(),
        "feature_cache": str(feature_cache.root) if feature_cache is not None else None,
        "wall_seconds": perf_counter() - started, "resources": resource_snapshot(psutil.Process()),
        **result,
    })


if __name__ == "__main__":
    main()

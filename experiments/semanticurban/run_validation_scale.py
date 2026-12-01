"""Qualify and score a fixed SemanticUrban official validation sample."""

import argparse
import hashlib
import importlib.util
import json
import mmap
from pathlib import Path
import sys
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.data import CLASS_IDS, load_labels, load_scene, read_splits
from experiments.semanticurban.features import BASE_COLUMNS, THOMAS_COLUMNS, extract_features
from experiments.semanticurban.run_specialist_pilot import confusion_metrics


ARM_COLUMNS = {"base": BASE_COLUMNS, "base_plus_thomas": BASE_COLUMNS + THOMAS_COLUMNS}
SETTINGS = {"n_estimators": 32, "random_state": 155, "n_jobs": 1}
PREDICTION_CHUNK = 16_384
FEATURE_WIDTH = len(BASE_COLUMNS) + len(THOMAS_COLUMNS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    with path.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, allow_nan=False)
        output.write("\n")


def validate_selection(manifest, pilot, splits):
    for key, split in (("fit", "train"), ("score", "val")):
        names = [sample["scene_id"] for sample in manifest[key]]
        if len(set(names)) != len(names) or set(names).difference(splits[split]):
            raise ValueError(f"Manifest {key} must contain distinct official {split} scenes.")
        if key == "score" and set(names) != set(splits["val"]):
            raise ValueError("Manifest score must cover every official validation scene.")
    if not 8 <= len(manifest["fit"]) <= 12:
        raise ValueError("Fit must contain the original eight scans and up to four added scans.")
    for old, sample in zip(pilot["scenes"], manifest["fit"][:8], strict=True):
        if old["scene_id"] != sample["scene_id"] or old["fit_point_indices"] != sample["point_indices"]:
            raise ValueError("The original fit scene identities and point IDs must be preserved.")
    parity = next(record for record in pilot["score_scenes"] if record["scene_id"] == "Job_011_028")
    if manifest["parity"]["scene_id"] != parity["scene_id"] or manifest["parity"]["point_indices"] != parity["score_point_indices"]:
        raise ValueError("Parity must use the saved 4,000 validation IDs from Job_011_028.")
    if manifest["timing"]["scene_id"] != "Job_012_022" or "Job_012_022" not in splits["val"]:
        raise ValueError("The dense timing sample must use official validation scene Job_012_022.")


def load_sample(root, record, count):
    scene = load_scene(root, record["scene_id"])
    labels = load_labels(root, scene)
    indices = np.asarray(record["point_indices"])
    eligible = int(np.count_nonzero(labels))
    expected_count = round(eligible * 0.01) if count is None else count
    if (
        indices.shape != (expected_count,)
        or not len(indices)
        or indices.dtype.kind not in "ui"
        or indices[0] < 0
        or indices[-1] >= len(labels)
        or np.any(indices[1:] <= indices[:-1])
    ):
        raise ValueError(f"Expected {expected_count} sorted, unique point IDs from {scene.scene_id}.")
    selected = labels[indices]
    if np.any(selected == 0):
        raise ValueError(f"Sample contains ignored labels in {scene.scene_id}.")
    return scene, indices, selected, eligible


def ensure_finite(matrix):
    for start in range(0, len(matrix), PREDICTION_CHUNK):
        if not np.isfinite(matrix[start:start + PREDICTION_CHUNK]).all():
            raise ValueError("Expected finite aligned feature matrices.")


def fit_forests(root, samples):
    page_size = 4000
    columns = np.empty((len(samples) * page_size, FEATURE_WIDTH), dtype=np.float32)
    target_parts = []
    for index, record in enumerate(samples):
        scene, point_ids, targets, _ = load_sample(root, record, page_size)
        start = index * page_size
        page = columns[start:start + page_size]
        extract_features(scene.xyz, scene.rgb, scene.intensity, point_ids, out=page)
        ensure_finite(page)
        target_parts.append(targets)
        print(f"Prepared fit scene {scene.scene_id} ({index + 1}/{len(samples)})", flush=True)
    labels = np.concatenate(target_parts)
    if np.unique(labels).size < 2:
        raise ValueError("The fit sample needs at least two classes.")
    forests = {
        arm: RandomForestClassifier(**SETTINGS).fit(columns[:, :len(names)], labels)
        for arm, names in ARM_COLUMNS.items()
    }
    return forests, np.bincount(labels, minlength=24)[1:]


def score_chunks(matrix, labels, forests, *, columns=ARM_COLUMNS, chunk_size=PREDICTION_CHUNK, keep_predictions=False):
    result = {}
    for arm, names in columns.items():
        started = perf_counter()
        confusion = np.zeros((23, 23), dtype=np.int64)
        blocks = []
        for start in range(0, len(labels), chunk_size):
            stop = start + chunk_size
            predictions = forests[arm].predict(matrix[start:stop, :len(names)])
            confusion += confusion_matrix(labels[start:stop], predictions, labels=CLASS_IDS)
            if keep_predictions:
                blocks.append(predictions)
        result[arm] = {
            "confusion": confusion,
            "predictions": np.concatenate(blocks) if keep_predictions else None,
            "prediction_and_counts_seconds": perf_counter() - started,
        }
    return result


def score_scene(root, record, count, forests, scratch_dir, *, previous_extract=None, chunk_size=PREDICTION_CHUNK):
    started = perf_counter()
    scene, ids, labels, eligible = load_sample(root, record, count)
    array_bytes = len(ids) * FEATURE_WIDTH * np.dtype(np.float32).itemsize
    timings = {"read_and_select_seconds": perf_counter() - started}
    with TemporaryFile(dir=scratch_dir) as scratch:
        scratch.truncate(array_bytes)
        with mmap.mmap(scratch.fileno(), array_bytes, access=mmap.ACCESS_WRITE) as mapped:
            matrix = np.ndarray((len(ids), FEATURE_WIDTH), dtype=np.float32, buffer=mapped)
            try:
                extract_features(scene.xyz, scene.rgb, scene.intensity, ids, out=matrix, timings=timings)
                ensure_finite(matrix)
                result = score_chunks(
                    matrix, labels, forests, chunk_size=chunk_size, keep_predictions=previous_extract is not None,
                )
                if previous_extract is not None:
                    base, thomas = previous_extract(scene.xyz, scene.rgb, scene.intensity, ids)
                    old = np.column_stack((base, thomas))
                    if not np.array_equal(old, matrix):
                        raise ValueError("Streamed feature matrix differs from the prior scorer.")
                    for arm, names in ARM_COLUMNS.items():
                        old_predictions = forests[arm].predict(old[:, :len(names)])
                        if not np.array_equal(old_predictions, result[arm]["predictions"]):
                            raise ValueError(f"Streamed labels differ for {arm}.")
                        old_counts = confusion_matrix(labels, old_predictions, labels=CLASS_IDS)
                        if not np.array_equal(old_counts, result[arm]["confusion"]):
                            raise ValueError(f"Streamed confusion differs for {arm}.")
            finally:
                del matrix
    return {
        "scene_id": scene.scene_id,
        "observed_points": len(scene.xyz),
        "eligible_points": eligible,
        "score_points": len(ids),
        "scratch_bytes": array_bytes,
        "timings": timings,
        "wall_seconds": perf_counter() - started,
        "arms": {
            arm: {
                **confusion_metrics(arm_result["confusion"]),
                "prediction_and_counts_seconds": arm_result["prediction_and_counts_seconds"],
            }
            for arm, arm_result in result.items()
        },
    }


def load_prior_extractor(path):
    spec = importlib.util.spec_from_file_location("semanticurban_prior_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_features


def resource_snapshot(process):
    memory = process.memory_info()
    io = process.io_counters()
    return {
        "working_set_bytes": memory.rss,
        "peak_working_set_bytes": getattr(memory, "peak_wset", None),
        "process_read_bytes": io.read_bytes,
        "process_write_bytes": io.write_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample-manifest", type=Path, required=True)
    parser.add_argument("--previous-pilot", type=Path, required=True)
    parser.add_argument("--previous-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.dataset_root.resolve(strict=True)
    manifest = read_json(args.sample_manifest)
    validate_selection(manifest, read_json(args.previous_pilot), read_splits(root))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_sha = hashlib.sha256(args.sample_manifest.read_bytes()).hexdigest()
    process = psutil.Process()
    started = perf_counter()
    forests, fit_support = fit_forests(root, manifest["fit"])
    write_json(args.output_dir / "fit.json", {
        "settings": SETTINGS, "scene_ids": [item["scene_id"] for item in manifest["fit"]],
        "fit_points": int(fit_support.sum()), "class_support": fit_support.tolist(),
        "sample_manifest_sha256": manifest_sha, "wall_seconds": perf_counter() - started,
        "resources": resource_snapshot(process),
    })
    prior = load_prior_extractor(args.previous_features)
    parity = score_scene(root, manifest["parity"], 4000, forests, args.output_dir, previous_extract=prior)
    parity.update({"identical_features": True, "identical_predictions": True, "identical_confusion": True})
    write_json(args.output_dir / "parity.json", parity)
    print("Matched all 4,000 parity points", flush=True)
    timing = score_scene(root, manifest["timing"], 65_536, forests, args.output_dir)
    timing["resources"] = resource_snapshot(process)
    write_json(args.output_dir / "timing.json", timing)
    print(f"Dense timing completed in {timing['wall_seconds']:.2f} seconds", flush=True)

    scores = []
    started = perf_counter()
    for record in manifest["score"]:
        score = score_scene(root, record, None, forests, args.output_dir)
        scores.append(score)
        write_json(args.output_dir / f"{record['scene_id']}.json", score)
        print(f"Scored {record['scene_id']} ({len(scores)}/{len(manifest['score'])})", flush=True)
    totals = {
        arm: confusion_metrics(sum(np.asarray(scene["arms"][arm]["confusion_matrix"]) for scene in scores))
        for arm in ARM_COLUMNS
    }
    write_json(args.output_dir / "validation.json", {
        "scope": "Paired 1% development sample across all official validation scenes",
        "sample_manifest_sha256": manifest_sha, "reserved_splits": ["test"], "settings": SETTINGS,
        "fit_class_support": fit_support.tolist(), "score_class_ids": CLASS_IDS,
        "score_points": sum(scene["score_points"] for scene in scores),
        "eligible_points": sum(scene["eligible_points"] for scene in scores),
        "max_scene_scratch_bytes": max(scene["scratch_bytes"] for scene in scores),
        "score_wall_seconds": perf_counter() - started, "resources": resource_snapshot(process),
        "feature_columns": ARM_COLUMNS, "pooled": totals, "by_scene": scores,
    })


if __name__ == "__main__":
    main()

"""Score the frozen 420k SemanticUrban forests on a pinned official-test sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import psutil
import sklearn
from sklearn.ensemble import RandomForestClassifier

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.data import CLASS_IDS, load_labels, read_splits
from experiments.semanticurban.feature_cache import SceneFeatureCache, file_sha256
from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.run_generated_validation import GENERATED_ARM
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_training_scale import ComparedFeatures, read_pinned_manifest, SPECIALIST_ARM
from experiments.semanticurban.run_validation_scale import (
    ARM_COLUMNS, SETTINGS, load_sample, resource_snapshot, score_chunks, write_json,
)

TEST_SCENES = 30
FIT_POINTS = 420_000


def validate_selection(sample, training, splits):
    """Check split membership before loading held-out labels or running the extractor."""
    names = [record["scene_id"] for record in sample["score"]]
    if len(names) != TEST_SCENES or names != list(splits["test"]):
        raise ValueError("The test sample must cover all 30 official test scenes in release order.")
    if sample.get("seed") != 155:
        raise ValueError("The test sample requires the frozen seed 155.")
    if set(training["fit_scenes"]) != set(splits["train"]):
        raise ValueError("The saved fit must cover the official training split.")
    if set(training["score_scenes"]) != set(splits["val"]):
        raise ValueError("The saved development score must cover the official validation split.")
    if training["settings"] != SETTINGS:
        raise ValueError("The frozen learner settings differ from the qualified recipe.")


def load_frozen_forests(fit, selection, features, fit_directory):
    """Load hash-checked saved forests without creating or fitting a learner."""
    environment = {
        **features.cache.environment,
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
    }
    if selection["environment"] != environment:
        raise ValueError("Use the exact interpreter and package versions of the saved fit.")
    if fit["points"] != FIT_POINTS or fit["settings"] != SETTINGS:
        raise ValueError("Expected the qualified 420,000-point fit and unchanged forest settings.")
    columns = {arm: list(names) for arm, names in features.columns.items()}
    extractor_provenance = json.loads(json.dumps(features.generated.provenance()))
    if selection["columns"] != columns or selection["extractor"] != extractor_provenance:
        raise ValueError("Feature columns or frozen extractor provenance differ from the saved fit.")
    for name, expected in selection["implementation_sha256"].items():
        if file_sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"The saved fit's implementation changed: {name}.")
    forests, receipts = {}, {}
    if set(fit["learner"]) != set(columns):
        raise ValueError("Expected exactly the three qualified feature arms.")
    for arm, names in columns.items():
        saved = fit["learner"][arm]
        path = Path(saved["path"]).resolve(strict=True)
        if path.parent != fit_directory or path.name != f"{arm}.joblib":
            raise ValueError("Saved model paths must stay in the pinned fit directory.")
        if path.stat().st_size != saved["bytes"] or file_sha256(path) != saved["sha256"]:
            raise ValueError(f"Saved model bytes differ: {arm}.")
        forest = joblib.load(path)
        if (
            not isinstance(forest, RandomForestClassifier)
            or forest.n_features_in_ != len(names)
            or not np.array_equal(forest.classes_, CLASS_IDS)
            or len(forest.estimators_) != SETTINGS["n_estimators"]
            or any(forest.get_params()[key] != value for key, value in SETTINGS.items())
        ):
            raise ValueError(f"Saved model settings, classes or feature width differ: {arm}.")
        forests[arm] = forest
        receipts[arm] = {
            "path": str(path), "sha256": saved["sha256"], "bytes": saved["bytes"],
            "feature_width": forest.n_features_in_, "nodes": saved["nodes"],
        }
    return forests, receipts


def score_scene(root, record, features, forests, output, rng):
    started = perf_counter()
    scene, ids, labels, eligible = load_sample(root, record, None)
    # Replay the frozen selection rule; labels determine eligibility, never class balancing.
    eligible_ids = np.flatnonzero(load_labels(root, scene))
    expected = np.sort(rng.choice(eligible_ids, round(eligible * 0.01), replace=False))
    if not np.array_equal(ids, expected):
        raise ValueError(f"Test IDs differ from the frozen uniform selection: {scene.scene_id}.")
    matrices = features.empty(len(ids))
    details = features.prepare(scene, ids, matrices, exact_archived_ids=False)
    base_width = len(features.columns["base"])
    if not np.array_equal(matrices[SPECIALIST_ARM][:, :base_width], matrices[GENERATED_ARM][:, :base_width]):
        raise ValueError("The generated and specialist arms do not share the exact common base.")
    base_hashes = {
        arm: sha256(np.ascontiguousarray(matrix[:, :base_width]).tobytes()).hexdigest()
        for arm, matrix in matrices.items()
    }
    scored = score_chunks(
        matrices[SPECIALIST_ARM], labels, forests,
        columns={arm: features.columns[arm] for arm in ARM_COLUMNS}, keep_predictions=True,
    )
    scored.update(score_chunks(
        matrices[GENERATED_ARM], labels, forests,
        columns={GENERATED_ARM: features.columns[GENERATED_ARM]}, keep_predictions=True,
    ))
    predictions = output / f"predictions_{scene.scene_id}.npz"
    with predictions.open("xb") as handle:
        np.savez(handle, point_indices=np.asarray(ids, dtype="<i8"), labels=labels,
                 **{arm: result["predictions"] for arm, result in scored.items()})
    result = {
        "scene_id": scene.scene_id, "score_points": len(ids), "eligible_points": eligible,
        "observed_points": len(scene.xyz), "wall_seconds": perf_counter() - started,
        "row_ids_sha256": sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
        "common_base_sha256": base_hashes,
        "predictions": {"path": str(predictions), "sha256": file_sha256(predictions)},
        **details,
        "arms": {
            arm: {
                **confusion_metrics(item["confusion"]),
                "prediction_and_counts_seconds": item["prediction_and_counts_seconds"],
            }
            for arm, item in scored.items()
        },
    }
    if any(np.asarray(item["confusion"]).sum() != len(ids) for item in scored.values()):
        raise ValueError("A feature arm did not score every selected point exactly once.")
    write_json(output / f"score_{scene.scene_id}.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "dataset-root", "sample-manifest", "fit-report", "fit-selection", "extractor", "mapping",
        "feature-cache", "output-dir",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in (
        "sample-manifest-sha256", "fit-report-sha256", "fit-selection-sha256",
        "extractor-sha256", "mapping-sha256",
    ):
        parser.add_argument(f"--{flag}", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    started = perf_counter()
    root = args.dataset_root.resolve(strict=True)
    sample = read_pinned_manifest(args.sample_manifest, args.sample_manifest_sha256)
    fit = read_pinned_manifest(args.fit_report, args.fit_report_sha256)
    training = read_pinned_manifest(args.fit_selection, args.fit_selection_sha256)
    if args.fit_report.resolve().parent != args.fit_selection.resolve().parent:
        raise ValueError("Fit and selection records must belong to the same saved run.")
    validate_selection(sample, training, read_splits(root))
    generated = load_generated(args.extractor, args.mapping, args.extractor_sha256, args.mapping_sha256)
    cache = SceneFeatureCache(args.feature_cache, args.sample_manifest_sha256)
    features = ComparedFeatures(generated, cache, archive=None)
    forests, model_receipts = load_frozen_forests(fit, training, features, args.fit_report.resolve().parent)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    provenance = {
        "scope": "Held-out official-test extension of the frozen four-expert/420k working recipe",
        "sample_manifest": str(args.sample_manifest.resolve()),
        "sample_manifest_sha256": args.sample_manifest_sha256,
        "fit_report": str(args.fit_report.resolve()), "fit_report_sha256": args.fit_report_sha256,
        "fit_selection": str(args.fit_selection.resolve()), "fit_selection_sha256": args.fit_selection_sha256,
        "training_sample_manifest_sha256": training["sample_manifest_sha256"],
        "settings": SETTINGS, "feature_columns": features.columns, "extractor": generated.provenance(),
        "environment": {**cache.environment, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "score_class_ids": CLASS_IDS, "fit_points": fit["points"], "fit_class_support": fit["class_support"],
        "fit_scenes": training["fit_scenes"], "score_scenes": [item["scene_id"] for item in sample["score"]],
        "saved_models": model_receipts, "new_fitting": False, "new_generation_or_correction": False,
        "implementation_sha256": {
            path.name: file_sha256(path) for path in (
                Path(__file__), Path(__file__).with_name("data.py"),
                Path(__file__).with_name("run_specialist_pilot.py"),
                *(Path(__file__).with_name(name) for name in training["implementation_sha256"]),
            )
        },
    }
    write_json(output / "selection.json", provenance)
    rng = np.random.default_rng(155)
    scores = []
    for record in sample["score"]:
        scores.append(score_scene(root, record, features, forests, output, rng))
        print(f"Scored official test scene {record['scene_id']} ({len(scores)}/{len(sample['score'])})", flush=True)
    pooled = {
        arm: confusion_metrics(sum(np.asarray(item["arms"][arm]["confusion_matrix"]) for item in scores))
        for arm in features.columns
    }
    write_json(output / "official_test.json", {
        **provenance, "score_points": sum(item["score_points"] for item in scores),
        "eligible_points": sum(item["eligible_points"] for item in scores),
        "wall_seconds": perf_counter() - started, "resources": resource_snapshot(process),
        "by_scene": scores, "pooled": pooled,
    })


if __name__ == "__main__":
    main()

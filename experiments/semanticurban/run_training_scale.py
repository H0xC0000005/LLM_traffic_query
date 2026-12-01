"""Compare three frozen feature arms with a common expanded SemanticUrban fit."""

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

from experiments.semanticurban.data import CLASS_IDS, read_splits
from experiments.semanticurban.feature_cache import SceneFeatureCache, file_sha256
from experiments.semanticurban.features import BASE_COLUMNS, extract_features
from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.run_generated_validation import (
    GENERATED_ARM, GENERATED_CHUNK, fill_generated_features,
)
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_validation_scale import (
    ARM_COLUMNS, SETTINGS, load_sample, resource_snapshot, score_chunks, write_json,
)


FIT_POINTS_PER_SCENE = 4000
FIT_SCENES = 105
VALIDATION_SCENES = 15
RETAINED_FIT_SCENES = 12
VALIDATION_POINTS = 247_827
SPECIALIST_ARM = "base_plus_thomas"


def read_pinned_manifest(path, digest):
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Sample manifest differs from its pinned digest: {path}.")
    return json.loads(content)


def validate_selection(manifest, prior, splits):
    fit = manifest["fit"]
    score = manifest["score"]
    for role, records, split, count in (
        ("fit", fit, "train", FIT_SCENES), ("score", score, "val", VALIDATION_SCENES),
    ):
        names = [entry["scene_id"] for entry in records]
        if len(names) != count or set(names) != set(splits[split]):
            raise ValueError(f"The {role} sample must cover every official {split} scene once.")
    if len(prior["fit"]) != RETAINED_FIT_SCENES or fit[:RETAINED_FIT_SCENES] != prior["fit"]:
        raise ValueError("The prior 48,000 fit IDs must be retained in their exact scene and row order.")
    retained = {r["scene_id"] for r in prior["fit"]}
    if [r["scene_id"] for r in fit[RETAINED_FIT_SCENES:]] != [s for s in splits["train"] if s not in retained]:
        raise ValueError("Added fit scenes must follow their official release order.")
    if any(len(r["point_indices"]) != FIT_POINTS_PER_SCENE for r in fit):
        raise ValueError("The fit requires exactly 4,000 points per scene.")
    if score != prior["score"] or sum(len(r["point_indices"]) for r in score) != VALIDATION_POINTS:
        raise ValueError("Validation must use the exact prior 247,827 IDs in their original order.")
    if any(manifest[key] != prior[key] for key in ("parity", "timing")):
        raise ValueError("Sample metadata for the prior parity and timing scenes changed.")
    return retained


class ComparedFeatures:
    """Prepare canonical common base, Thomas additions and frozen generated additions."""

    def __init__(self, generated, cache, archive):
        self.generated = generated
        self.cache = cache
        self.archive = archive
        self.columns = {**ARM_COLUMNS, GENERATED_ARM: BASE_COLUMNS + generated.names}
        self.specialist_implementation = {
            "features_sha256": file_sha256(Path(__file__).with_name("features.py")),
        }
        self.generated_implementation = {
            "source_sha256": generated.source_sha256,
            "mapping_sha256": generated.mapping_sha256,
            "adapter_sha256": file_sha256(Path(__file__).with_name("generated.py")),
            "query_chunk": GENERATED_CHUNK,
        }

    def empty(self, count):
        return {
            arm: np.empty((count, len(self.columns[arm])), dtype=np.float32)
            for arm in (SPECIALIST_ARM, GENERATED_ARM)
        }

    def prepare(self, scene, ids, matrices, *, exact_archived_ids):
        started = perf_counter()
        bound = self.cache.bind(scene, ids)
        timings = {"cache_key_seconds": perf_counter() - started}
        specialist = matrices[SPECIALIST_ARM]
        generated = matrices[GENERATED_ARM]

        started = perf_counter()
        specialist_cache = self.cache.fill(
            bound, ids, specialist, block="base-thomas", columns=self.columns[SPECIALIST_ARM],
            implementation=self.specialist_implementation,
            compute=lambda out: extract_features(scene.xyz, scene.rgb, scene.intensity, ids, out=out),
        )
        timings["base_and_thomas_seconds"] = perf_counter() - started
        base_width = len(BASE_COLUMNS)
        generated[:, :base_width] = specialist[:, :base_width]
        started = perf_counter()
        generated_cache = self.cache.fill(
            bound, ids, generated[:, base_width:], block="generated", columns=self.generated.names,
            implementation=self.generated_implementation,
            compute=lambda out: fill_generated_features(scene, ids, self.generated, out),
            reuse_from=self.archive if exact_archived_ids else None,
        )
        timings["generated_seconds"] = perf_counter() - started
        return {"timings": timings, "cache": {SPECIALIST_ARM: specialist_cache, GENERATED_ARM: generated_cache}}


def save_forest(output, arm, forest):
    path = output / f"{arm}.joblib"
    pending = path.with_suffix(".partial")
    started = perf_counter()
    joblib.dump(forest, pending, compress=0)
    pending.replace(path)
    return {
        "path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path),
        "save_seconds": perf_counter() - started,
    }


def fit_models(root, records, features, output, retained, *, points_per_scene=FIT_POINTS_PER_SCENE):
    started = perf_counter()
    matrices = features.empty(len(records) * points_per_scene)
    labels = np.empty(len(records) * points_per_scene, dtype=np.uint8)
    for index, record in enumerate(records):
        scene, ids, targets, _ = load_sample(root, record, points_per_scene)
        rows = slice(index * points_per_scene, (index + 1) * points_per_scene)
        labels[rows] = targets
        details = features.prepare(
            scene, ids, {arm: matrix[rows] for arm, matrix in matrices.items()},
            exact_archived_ids=scene.scene_id in retained,
        )
        write_json(output / f"fit_{scene.scene_id}.json", {"scene_id": scene.scene_id, "points": len(ids), **details})
        print(f"Prepared fit scene {scene.scene_id} ({index + 1}/{len(records)})", flush=True)

    preparation_seconds = perf_counter() - started
    support = np.bincount(labels, minlength=len(CLASS_IDS) + 1)[1:]
    if np.count_nonzero(support) < 2:
        raise ValueError("The fit sample needs at least two classes.")
    forests, learner = {}, {}
    for arm, names in features.columns.items():
        matrix = matrices[GENERATED_ARM if arm == GENERATED_ARM else SPECIALIST_ARM][:, :len(names)]
        started = perf_counter()
        forest = RandomForestClassifier(**SETTINGS).fit(matrix, labels)
        forests[arm] = forest
        learner[arm] = {
            "fit_seconds": perf_counter() - started,
            "nodes": sum(estimator.tree_.node_count for estimator in forest.estimators_),
            **save_forest(output, arm, forest),
        }
        write_json(output / f"learner_{arm}.json", learner[arm])
        print(f"Fitted {arm} in {learner[arm]['fit_seconds']:.2f} seconds", flush=True)
    return forests, {
        "points": len(labels), "class_support": support.tolist(), "settings": SETTINGS,
        "feature_preparation_seconds": preparation_seconds, "learner": learner,
    }


def score_models(root, records, features, forests, output, *, point_count=None):
    results = []
    for record in records:
        started = perf_counter()
        scene, ids, labels, eligible = load_sample(root, record, point_count)
        matrices = features.empty(len(ids))
        details = features.prepare(scene, ids, matrices, exact_archived_ids=True)
        scored = score_chunks(
            matrices[SPECIALIST_ARM], labels, forests,
            columns={arm: features.columns[arm] for arm in ARM_COLUMNS},
        )
        scored.update(score_chunks(
            matrices[GENERATED_ARM], labels, forests, columns={GENERATED_ARM: features.columns[GENERATED_ARM]},
        ))
        result = {
            "scene_id": scene.scene_id, "score_points": len(ids), "eligible_points": eligible,
            "wall_seconds": perf_counter() - started, **details,
            "arms": {
                arm: {
                    **confusion_metrics(entry["confusion"]),
                    "prediction_and_counts_seconds": entry["prediction_and_counts_seconds"],
                }
                for arm, entry in scored.items()
            },
        }
        results.append(result)
        write_json(output / f"score_{scene.scene_id}.json", result)
        print(f"Scored {scene.scene_id} ({len(results)}/{len(records)})", flush=True)
    pooled = {
        arm: confusion_metrics(sum(np.asarray(scene["arms"][arm]["confusion_matrix"]) for scene in results))
        for arm in features.columns
    }
    return results, pooled


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "dataset-root", "sample-manifest", "archived-manifest", "extractor", "mapping",
        "feature-cache", "archived-feature-cache", "output-dir",
    ):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    for flag in ("sample-manifest-sha256", "archived-manifest-sha256", "extractor-sha256", "mapping-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    started = perf_counter()
    root = args.dataset_root.resolve(strict=True)
    sample = read_pinned_manifest(args.sample_manifest, args.sample_manifest_sha256)
    prior = read_pinned_manifest(args.archived_manifest, args.archived_manifest_sha256)
    retained = validate_selection(sample, prior, read_splits(root))
    generated = load_generated(args.extractor, args.mapping, args.extractor_sha256, args.mapping_sha256)
    cache = SceneFeatureCache(args.feature_cache, args.sample_manifest_sha256)
    archive = SceneFeatureCache(args.archived_feature_cache.resolve(strict=True), args.archived_manifest_sha256)
    if cache.root == archive.root:
        raise ValueError("The expanded and archived caches must use separate folders.")
    features = ComparedFeatures(generated, cache, archive)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    write_json(output / "selection.json", {
        "sample_manifest_sha256": args.sample_manifest_sha256,
        "archived_manifest_sha256": args.archived_manifest_sha256,
        "fit_scenes": [record["scene_id"] for record in sample["fit"]],
        "score_scenes": [record["scene_id"] for record in sample["score"]],
        "retained_fit_scenes": len(retained), "reserved_splits": ["test"],
        "extractor": generated.provenance(), "settings": SETTINGS, "columns": features.columns,
        "environment": {**cache.environment, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "implementation_sha256": {
            path.name: file_sha256(path)
            for path in (
                Path(__file__), Path(__file__).with_name("features.py"), Path(__file__).with_name("generated.py"),
                Path(__file__).with_name("feature_cache.py"), Path(__file__).with_name("run_generated_validation.py"),
                Path(__file__).with_name("run_validation_scale.py"),
            )
        },
    })
    forests, fit = fit_models(root, sample["fit"], features, output, retained)
    write_json(output / "fit.json", fit)
    started_score = perf_counter()
    by_scene, pooled = score_models(root, sample["score"], features, forests, output)
    write_json(output / "validation.json", {
        "scope": "All official train scans and the fixed 1% official validation sample",
        "sample_manifest_sha256": args.sample_manifest_sha256,
        "archived_manifest_sha256": args.archived_manifest_sha256,
        "reserved_splits": ["test"], "settings": SETTINGS, "score_class_ids": CLASS_IDS,
        "extractor": generated.provenance(), "feature_columns": features.columns,
        "fit_points": fit["points"], "fit_class_support": fit["class_support"],
        "score_points": sum(result["score_points"] for result in by_scene),
        "eligible_points": sum(result["eligible_points"] for result in by_scene),
        "wall_seconds": perf_counter() - started, "score_wall_seconds": perf_counter() - started_score,
        "resources": resource_snapshot(process), "fit": fit, "by_scene": by_scene, "pooled": pooled,
    })


if __name__ == "__main__":
    main()

"""Check matched SemanticUrban random-forest arms and optionally score separate scenes."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.data import (
    CLASS_IDS, IGNORE_LABEL, load_labels, load_scene, read_splits, select_pilot_scenes, validate_held_out_sites,
)
from experiments.semanticurban.features import BASE_COLUMNS, THOMAS_COLUMNS, extract_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--scenes", required=True,
        help="Official training scene IDs, separated by commas.",
    )
    parser.add_argument("--held-out-scenes", help="Comma-separated IDs from the development scoring split.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--site-manifest", type=Path, help="Evidenced assignments for a site-held-out score.")
    scope.add_argument("--scene-held-out", action="store_true", help="Use distinct scenes from the training pool.")
    scope.add_argument("--official-validation", action="store_true", help="Score only on official validation scenes.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points-per-scene", type=int, default=2000)
    parser.add_argument("--trees", type=int, default=32)
    parser.add_argument("--seed", type=int, default=155)
    args = parser.parse_args()
    if args.points_per_scene < 1 or args.trees < 1:
        parser.error("points-per-scene and trees must be positive.")
    if bool(args.held_out_scenes) != bool(args.site_manifest or args.scene_held_out or args.official_validation):
        parser.error("held-out-scenes requires a scoring split or --site-manifest, and vice versa.")
    return args


def class_counts(labels: np.ndarray) -> dict[int, int]:
    values, counts = np.unique(labels, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def sample_features(root, names, points_per_scene, seed, indices_key):
    rng = np.random.default_rng(seed)
    base_parts, thomas_parts, labels_parts, scene_records = [], [], [], []
    for name in names:
        scene = load_scene(root, name)
        labels = load_labels(root, scene)
        eligible = np.flatnonzero(labels != IGNORE_LABEL)
        if not len(eligible):
            raise ValueError(f"No labeled points in {name!r}.")
        chosen = np.sort(rng.choice(eligible, size=min(points_per_scene, len(eligible)), replace=False))
        base, thomas = extract_features(scene.xyz, scene.rgb, scene.intensity, chosen)
        if thomas is None or not np.isfinite(base).all() or not np.isfinite(thomas).all():
            raise ValueError(f"Expected finite matched feature blocks for {name!r}.")
        selected_labels = labels[chosen]
        base_parts.append(base)
        thomas_parts.append(thomas)
        labels_parts.append(selected_labels)
        scene_records.append({
            "scene_id": name,
            "points": len(scene.xyz),
            "scene_class_counts": class_counts(labels),
            "sample_class_counts": class_counts(selected_labels),
            indices_key: chosen.tolist(),
        })
    return np.concatenate(base_parts), np.concatenate(thomas_parts), np.concatenate(labels_parts), scene_records


def held_out_metrics(targets, predictions):
    return confusion_metrics(confusion_matrix(targets, predictions, labels=CLASS_IDS))


def confusion_metrics(confusion):
    support = confusion.sum(axis=1)
    correct = confusion.diagonal()
    union = support + confusion.sum(axis=0) - correct
    return {
        "overall_accuracy": float(correct.sum() / support.sum()),
        "confusion_matrix": confusion.tolist(),
        "per_class": {
            class_id: {
                "support": int(support[index]),
                "iou": float(correct[index] / union[index]) if union[index] else None,
            }
            for index, class_id in enumerate(CLASS_IDS)
        },
    }


def score_holdout(targets, predictions, scenes):
    by_scene = {}
    start = 0
    for scene in scenes:
        stop = start + len(scene["score_point_indices"])
        by_scene[scene["scene_id"]] = held_out_metrics(targets[start:stop], predictions[start:stop])
        start = stop
    return {"pooled": held_out_metrics(targets, predictions), "by_scene": by_scene}


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve(strict=True)
    splits = read_splits(root)
    fit_limit = 8 if args.official_validation else 4 if args.scene_held_out else 2
    names = select_pilot_scenes(splits, [name.strip() for name in args.scenes.split(",")], maximum=fit_limit)
    site_check = None
    if args.held_out_scenes:
        held_out_names = tuple(name.strip() for name in args.held_out_scenes.split(","))
        if args.official_validation:
            held_out_names = select_pilot_scenes(splits, held_out_names, maximum=4, split="val")
        elif args.scene_held_out:
            held_out_names = select_pilot_scenes(splits, held_out_names)
            if overlap := set(names).intersection(held_out_names):
                raise ValueError(f"Fit and held-out scene IDs overlap: {sorted(overlap)}.")
        else:
            site_check = validate_held_out_sites(splits, names, held_out_names, args.site_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    base, thomas, targets, scene_records = sample_features(
        root, names, args.points_per_scene, args.seed, "fit_point_indices",
    )
    timings = {"prepare_fit_features_seconds": perf_counter() - started}

    if len(np.unique(targets)) < 2:
        raise ValueError("The pilot sample needs labeled points from at least two classes.")
    if args.held_out_scenes:
        started = perf_counter()
        score_base, score_thomas, score_targets, score_scenes = sample_features(
            root, held_out_names, args.points_per_scene, args.seed, "score_point_indices",
        )
        score_inputs = {"base": score_base, "base_plus_thomas": np.column_stack((score_base, score_thomas))}
        timings["prepare_score_features_seconds"] = perf_counter() - started
    settings = {"n_estimators": args.trees, "random_state": args.seed, "n_jobs": 1}
    arms = {}
    for name, features, columns in (
        ("base", base, BASE_COLUMNS),
        ("base_plus_thomas", np.column_stack((base, thomas)), BASE_COLUMNS + THOMAS_COLUMNS),
    ):
        started = perf_counter()
        forest = RandomForestClassifier(**settings)
        forest.fit(features, targets)
        arms[name] = {"fit_accuracy": forest.score(features, targets), "feature_columns": columns}
        if args.held_out_scenes:
            arms[name]["held_out"] = score_holdout(score_targets, forest.predict(score_inputs[name]), score_scenes)
        timings[f"{name}_fit_and_score_seconds"] = perf_counter() - started
    report = {
        "scope": "Training fit check on official training scenes",
        "dataset_root": str(root),
        "settings": settings,
        "points_per_scene_limit": args.points_per_scene,
        "fit_points": len(targets),
        "scenes": scene_records,
        "arms": arms,
    }
    filename = "pilot_fit.json"
    if args.held_out_scenes:
        filename = "held_out_score.json"
        report.update({
            "score_points": len(score_targets),
            "score_scenes": score_scenes,
            "score_class_ids": CLASS_IDS,
            "score_classes_missing_from_fit": np.setdiff1d(score_targets, targets).tolist(),
        })
        if args.official_validation:
            report.update({
                "scope": "Pilot on the authors' official training and validation split",
                "reserved_splits": ["test"],
                "timings": timings,
            })
        elif args.scene_held_out:
            report.update({
                "scope": "Separate-scene pilot within the official training pool",
                "reserved_splits": ["val", "test"],
            })
        else:
            report.update({
                "scope": "Site-held-out score on official development scenes",
                "site_check": site_check,
            })
    (args.output_dir / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

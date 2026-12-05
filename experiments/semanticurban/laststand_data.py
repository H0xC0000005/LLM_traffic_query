"""Nested Urban training queries with unchanged official validation rows.

Only the existing ignore-label mask determines eligibility. Nonzero class values
are recorded after selection and never drive allocation or selection.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.semanticurban.data import load_labels, load_scene, read_splits
from experiments.semanticurban.feature_cache import file_sha256


SCHEMA = "semanticurban.laststand.sample.v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_once(path, value):
    """Resume identical records, but never replace a different completed artifact."""
    path = Path(path)
    content = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Preserve the existing different record: {path}")
    else:
        with path.open("xb") as output:
            output.write(content)


def nested_ids(labels, retained, count, *, seed, scene_id):
    labels = np.asarray(labels)
    retained = np.asarray(retained, dtype="<i8")
    if (retained.ndim != 1 or len(np.unique(retained)) != len(retained)
            or len(retained) > count or (len(retained) and
            (retained.min() < 0 or retained.max() >= len(labels) or np.any(labels[retained] == 0)))):
        raise ValueError("Retained IDs must be distinct eligible rows within the scene.")
    eligible = np.flatnonzero(labels != 0)
    if len(eligible) < count:
        raise ValueError(f"Scene {scene_id} has only {len(eligible)} eligible points; need {count}.")
    remaining = np.setdiff1d(eligible, retained, assume_unique=True)
    digest = sha256(("laststand-nested-v1:" + scene_id).encode("utf-8")).digest()
    words = np.frombuffer(digest, dtype="<u4").astype(np.uint32).tolist()
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed] + words)))
    added = generator.choice(remaining, count - len(retained), replace=False)
    # Preserve the draw prefix for optional 2x qualification without redrawing.
    intermediate = np.sort(np.concatenate((retained, added[:max(0, min(count, 8000) - len(retained))])))
    return np.sort(np.concatenate((retained, added))).astype("<i8"), intermediate.astype("<i8")


def prepare_manifest(dataset_root, prior_path, output, *, points_per_scene=16000, seed=155,
                     expected_scenes=105, expected_validation_points=247827):
    root, prior_path, output = map(Path, (dataset_root, prior_path, output))
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    splits = read_splits(root)
    if len(prior["fit"]) != expected_scenes or set(r["scene_id"] for r in prior["fit"]) != set(splits["train"]):
        raise ValueError("Prior fit rows must cover exactly all official training scenes.")
    if (set(r["scene_id"] for r in prior["score"]) != set(splits["val"])
            or sum(len(r["point_indices"]) for r in prior["score"]) != expected_validation_points):
        raise ValueError("Prior validation rows differ from the agreed fixed cohort.")
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
        if (result.get("schema") != SCHEMA or result.get("parent_manifest_sha256") != file_sha256(prior_path)
                or result.get("fit_points_per_scene") != points_per_scene or result.get("seed") != seed):
            raise ValueError("Existing expanded manifest has a different identity.")
        validate_manifest(result, prior, splits, expected_scenes=expected_scenes,
                          expected_validation_points=expected_validation_points)
        return result
    records, counts = [], np.zeros(23, dtype=np.int64)
    for index, record in enumerate(prior["fit"]):
        scene = load_scene(root, record["scene_id"])
        labels = load_labels(root, scene)
        ids, intermediate = nested_ids(labels, record["point_indices"], points_per_scene,
                                       seed=seed, scene_id=scene.scene_id)
        support = np.bincount(labels[ids].astype(np.uint8), minlength=24)[1:]
        counts += support
        records.append({"scene_id": scene.scene_id, "point_indices": ids.tolist(),
                        "retained_point_indices": list(record["point_indices"]),
                        "intermediate_8000_point_indices": intermediate.tolist(),
                        "class_counts": {str(i + 1): int(n) for i, n in enumerate(support)},
                        "observed_points": len(scene.xyz), "eligible_points": int(np.count_nonzero(labels))})
        print(f"Selected nested training IDs {scene.scene_id} ({index + 1}/{expected_scenes})", flush=True)
    result = {"schema": SCHEMA, "seed": seed, "dataset_root": str(root.resolve()),
              "parent_manifest": str(prior_path.resolve()), "parent_manifest_sha256": file_sha256(prior_path),
              "fit_points_per_scene": points_per_scene,
              "fit_selection": "Retain every frozen prior training ID; add uniform-without-replacement IDs from nonzero-label eligibility only, using per-scene PCG64 SeedSequence([seed]+SHA256('laststand-nested-v1:'+scene_id) little-endian uint32 words). Sort final IDs. No nonzero class value controls selection.",
              "score_selection": "Exact unchanged prior official validation records and row order.",
              "fit_sampling_numpy_version": np.__version__, "fit_class_support": counts.tolist(),
              "fit": records, "score": deepcopy(prior["score"]),
              "parity": deepcopy(prior.get("parity")), "timing": deepcopy(prior.get("timing")),
              "official_splits": deepcopy(prior.get("official_splits", {})),
              "full_observed_scene_context": True, "test_used": False}
    validate_manifest(result, prior, splits, expected_scenes=expected_scenes,
                      expected_validation_points=expected_validation_points)
    write_once(output, result)
    return result


def validate_manifest(manifest, prior, splits, *, expected_scenes=105, expected_validation_points=247827):
    if manifest.get("schema") != SCHEMA or manifest.get("test_used") is not False:
        raise ValueError("Invalid last-stand manifest schema or held-out-test boundary.")
    fit = manifest["fit"]
    if len(fit) != expected_scenes or [r["scene_id"] for r in fit] != [r["scene_id"] for r in prior["fit"]]:
        raise ValueError("Training scene order or count changed.")
    if len(set(r["scene_id"] for r in fit)) != len(fit) or set(r["scene_id"] for r in fit) != set(splits["train"]):
        raise ValueError("Training must cover exactly the official training split.")
    if manifest["score"] != prior["score"] or sum(len(r["point_indices"]) for r in manifest["score"]) != expected_validation_points:
        raise ValueError("Validation records or order changed.")
    if set(r["scene_id"] for r in manifest["score"]) != set(splits["val"]):
        raise ValueError("Validation scenes differ from the official validation split.")
    for row, old in zip(fit, prior["fit"], strict=True):
        ids = np.asarray(row["point_indices"], dtype="<i8")
        intermediate = np.asarray(row.get("intermediate_8000_point_indices", []), dtype="<i8")
        if (len(ids) != manifest["fit_points_per_scene"] or not len(ids)
                or np.any(ids[1:] <= ids[:-1]) or ids[0] < 0
                or not np.all(np.isin(old["point_indices"], ids))
                or row["retained_point_indices"] != old["point_indices"]):
            raise ValueError("Expanded training rows must be sorted, distinct and retain every prior row.")
        if len(intermediate) and (len(intermediate) != min(8000, len(ids))
                                  or np.any(intermediate[1:] <= intermediate[:-1])
                                  or not np.all(np.isin(intermediate, ids))
                                  or not np.all(np.isin(old["point_indices"], intermediate))):
            raise ValueError("Intermediate query subset must be nested and retain the original rows.")
    return True

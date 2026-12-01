"""Read the SemanticUrban 5 cm release without mixing observations and labels."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np


IGNORE_LABEL = 0
CLASS_IDS = tuple(range(1, 24))


@dataclass(frozen=True)
class Scene:
    scene_id: str
    xyz: np.ndarray
    rgb: np.ndarray
    intensity: np.ndarray

    @property
    def point_indices(self) -> range:
        """Indices in release order, local to this scene."""
        return range(len(self.xyz))


def _univ_dir(root: str | Path) -> Path:
    root = Path(root)
    packaged = root / "datasets" / "Univ"
    return packaged if packaged.is_dir() else root


def _check_scene_id(scene_id: str) -> str:
    if not isinstance(scene_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", scene_id):
        raise ValueError(f"Expected a bare SemanticUrban scene ID, got {scene_id!r}.")
    return scene_id


def read_splits(root: str | Path) -> dict[str, tuple[str, ...]]:
    """Read one bare scene ID per nonempty line. Site groups are separate inputs."""
    directory = _univ_dir(root)
    splits = {}
    seen = set()
    for split in ("train", "val", "test"):
        path = directory / f"Univ_{split}.txt"
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        ids = tuple(_check_scene_id(line.strip()) for line in lines if line.strip())
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Expected a nonempty split with unique scene IDs in {path}.")
        if overlap := seen.intersection(ids):
            raise ValueError(f"Scenes appear in more than one official split: {sorted(overlap)}.")
        seen.update(ids)
        splits[split] = ids
    return splits


def select_pilot_scenes(
    splits: Mapping[str, Sequence[str]], ids: Sequence[str], *, maximum: int = 2, split: str = "train",
) -> tuple[str, ...]:
    """Pin a bounded set of explicit scenes from a single official split."""
    if isinstance(ids, str):
        raise ValueError("Pass the pilot scene IDs as a sequence of names.")
    selected = tuple(map(_check_scene_id, ids))
    role = {"train": "training", "val": "validation"}[split]
    if not 1 <= len(selected) <= maximum or len(selected) != len(set(selected)):
        raise ValueError(f"Select between 1 and {maximum} distinct official {role} scenes.")
    if outside := set(selected).difference(splits[split]):
        raise ValueError(f"Pilot scenes must be in the official {role} split: {sorted(outside)}.")
    return selected


def validate_held_out_sites(
    splits: Mapping[str, Sequence[str]],
    fit: Sequence[str],
    held_out: Sequence[str],
    manifest_path: Path,
) -> dict:
    """Check evidenced site assignments before loading any labeled point arrays."""
    if len(held_out) not in (1, 2) or len(held_out) != len(set(held_out)):
        raise ValueError("Select one or two distinct held-out development scenes.")
    development = set(splits["train"]).union(splits["val"])
    if outside := set(held_out).difference(development):
        raise ValueError(f"Held-out scenes must be in official development splits: {sorted(outside)}.")
    if overlap := set(fit).intersection(held_out):
        raise ValueError(f"Fit and held-out scene IDs overlap: {sorted(overlap)}.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("Site manifest must contain evidence and scene assignments.")
    evidence = manifest.get("evidence")
    assignments = manifest.get("assignments")
    if not isinstance(evidence, str) or not evidence.strip() or not isinstance(assignments, list):
        raise ValueError("Site manifest must contain evidence and a list of scene assignments.")
    sites = {}
    known_scenes = development.union(splits["test"])
    for assignment in assignments:
        if not isinstance(assignment, dict):
            raise ValueError("Each site assignment must contain a scene ID and a site ID.")
        scene_id = assignment.get("scene_id")
        site_id = assignment.get("site_id")
        if not isinstance(scene_id, str) or scene_id not in known_scenes or scene_id in sites:
            raise ValueError(f"Unknown or repeated scene in site manifest: {scene_id!r}.")
        if not isinstance(site_id, str) or not site_id.strip() or site_id != site_id.strip():
            raise ValueError(f"Expected a nonempty, canonical site ID for {scene_id!r}.")
        sites[scene_id] = site_id
    required = set(fit).union(held_out, splits["test"])
    if missing := required.difference(sites):
        raise ValueError(f"Site assignments missing for selected or official test scenes: {sorted(missing)}.")

    fit_sites = {sites[scene_id] for scene_id in fit}
    held_out_sites = {sites[scene_id] for scene_id in held_out}
    test_sites = {sites[scene_id] for scene_id in splits["test"]}
    if overlap := fit_sites.intersection(held_out_sites):
        raise ValueError(f"Fit and held-out development sites overlap: {sorted(overlap)}.")
    if overlap := test_sites.intersection(fit_sites.union(held_out_sites)):
        raise ValueError(f"Development and official test sites overlap: {sorted(overlap)}.")
    return {
        "evidence": evidence,
        "manifest": str(manifest_path.resolve()),
        "fit_scene_sites": {scene_id: sites[scene_id] for scene_id in fit},
        "held_out_scene_sites": {scene_id: sites[scene_id] for scene_id in held_out},
        "official_test_sites_checked": len(test_sites),
        "official_test_scenes_checked": len(splits["test"]),
    }


def _load_array(root: str | Path, scene_id: str, field: str) -> np.ndarray:
    path = _univ_dir(root) / "npy_05" / f"{_check_scene_id(scene_id)}_{field}.npy"
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _point_vector(values: np.ndarray, point_count: int, field: str) -> np.ndarray:
    if values.shape not in ((point_count,), (point_count, 1)):
        raise ValueError(f"{field} must contain one entry for each of the {point_count} scene points.")
    return values.reshape(-1)


def load_scene(root: str | Path, scene_id: str) -> Scene:
    """Memory-map observations. Row (scene_id, point index) is kept in release order."""
    xyz = _load_array(root, scene_id, "coord")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or xyz.dtype.kind not in "fiu":
        raise ValueError(f"Scene {scene_id!r} must have a nonempty numeric (N, 3) coordinate array.")
    rgb = _load_array(root, scene_id, "color")
    if rgb.shape != xyz.shape or rgb.dtype.kind not in "fiu":
        raise ValueError(f"Scene {scene_id!r} must have one numeric RGB triplet per point.")
    strength = _point_vector(_load_array(root, scene_id, "strength"), len(xyz), "Intensity")
    if strength.dtype.kind not in "fiu":
        raise ValueError(f"Scene {scene_id!r} intensity values must be numeric.")
    return Scene(scene_id, xyz, rgb, strength)


def load_labels(root: str | Path, scene: Scene) -> np.ndarray:
    """Read labels on the learner side, retaining raw IDs and the ignore value."""
    segment = _point_vector(_load_array(root, scene.scene_id, "segment"), len(scene.xyz), "Labels")
    if (
        segment.dtype.kind not in "fiu"
        or not np.isfinite(segment).all()
        or segment.min() < IGNORE_LABEL
        or segment.max() > CLASS_IDS[-1]
    ):
        raise ValueError(f"Scene {scene.scene_id!r} must have integer labels in 0..23.")
    if segment.dtype.kind == "f":
        # The official 5 cm archive stores some class-ID arrays as float32.
        integer_labels = segment.astype(np.uint8)
        if not np.equal(segment, integer_labels).all():
            raise ValueError(f"Scene {scene.scene_id!r} must have integer labels in 0..23.")
        return integer_labels
    return segment

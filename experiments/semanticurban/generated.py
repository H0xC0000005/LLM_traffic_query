"""Bind a reviewed workflow artifact to SemanticUrban's observation-only interface."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import ModuleType

import numpy as np

from experiments.semanticurban.data import Scene
from experiments.semanticurban.features import BASE_COLUMNS


def _feature_names(content: bytes) -> tuple[str, ...]:
    try:
        blocks = json.loads(content)
    except json.JSONDecodeError:
        import yaml

        blocks = yaml.safe_load(content)
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Expected a nonempty list of generated feature mapping blocks.")
    columns = []
    for block in blocks:
        bounds = block["feature_indices"]
        names = block["feature_names"]
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name.strip() or name.strip() != name for name in names)
            or type(bounds["start"]) is not int
            or type(bounds["end"]) is not int
            or bounds["start"] != len(columns)
            or bounds["end"] != len(columns) + len(names)
        ):
            raise ValueError("Mapping blocks must name every generated column in contiguous output order.")
        columns.extend(names)
    if len(set(columns)) != len(columns) or set(columns).intersection(BASE_COLUMNS):
        raise ValueError("Generated columns must be unique and distinct from the base columns.")
    return tuple(columns)


def _readonly(array):
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class GeneratedExtractor:
    function: Callable[..., np.ndarray]
    names: tuple[str, ...]
    source_path: Path
    mapping_path: Path
    source_sha256: str
    mapping_sha256: str

    def for_scene(self, scene: Scene):
        return SceneExtractor(self.function, self.names, scene)

    def provenance(self):
        return {
            "source_path": str(self.source_path), "source_sha256": self.source_sha256,
            "mapping_path": str(self.mapping_path), "mapping_sha256": self.mapping_sha256,
            "columns": self.names,
        }


class SceneExtractor:
    def __init__(self, function, names, scene: Scene):
        self.function = function
        self.names = names
        self.scene_id = scene.scene_id
        self.observations = tuple(_readonly(array) for array in (scene.xyz, scene.rgb, scene.intensity))
        self.cache = {}

    def transform(self, query_indices: np.ndarray) -> np.ndarray:
        ids = np.asarray(query_indices)
        if ids.ndim != 1 or ids.dtype.kind not in "ui":
            raise ValueError("Query IDs must be a one-dimensional integer array.")
        if len(ids) and (ids.min() < 0 or ids.max() >= len(self.observations[0])):
            raise IndexError(f"Query ID outside scene {self.scene_id}.")
        ids = _readonly(ids.astype(np.intp, copy=False))
        result = self.function(*self.observations, ids, cache=self.cache)
        expected = (len(ids), len(self.names))
        if (
            not isinstance(result, np.ndarray)
            or np.ma.is_masked(result)
            or result.shape != expected
            or result.dtype.kind not in "fiu"
        ):
            raise ValueError(f"The generated extractor must return a real numeric matrix of shape {expected}.")
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.asarray(result, dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Generated features must be finite float32 values in {self.scene_id}.")
        return matrix


def load_generated(
    source_path: Path, mapping_path: Path, approved_source_sha256: str, approved_mapping_sha256: str,
) -> GeneratedExtractor:
    """Load the exact source reviewed for this run. A hash check does not sandbox Python."""
    source_path = source_path.resolve(strict=True)
    mapping_path = mapping_path.resolve(strict=True)
    source = source_path.read_bytes()
    digest = sha256(source).hexdigest()
    if digest != approved_source_sha256:
        raise ValueError("Generated extractor source differs from the reviewed artifact.")
    mapping = mapping_path.read_bytes()
    mapping_digest = sha256(mapping).hexdigest()
    if mapping_digest != approved_mapping_sha256:
        raise ValueError("Generated mapping differs from the reviewed artifact.")
    names = _feature_names(mapping)
    module = ModuleType("semanticurban_generated_extractor")
    module.__file__ = str(source_path)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    function = module.extract_expert_features
    inspect.signature(function).bind(None, None, None, None, cache={})
    return GeneratedExtractor(
        function, names, source_path, mapping_path, digest, mapping_digest,
    )

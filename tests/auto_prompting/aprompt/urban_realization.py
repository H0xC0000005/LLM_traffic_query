"""Ordinary ndarray realization for immutable full-scene Urban observations.

This assembler has no semantic policy, API, labels or learner. Generated deltas
are trusted project code; static checks are accidental-access guards, not a
security sandbox. Generic mapping and immutable bundle writers are reused.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from hashlib import sha256
from pathlib import Path

from .candidate_realization import mapping_columns, materialize_candidate, safe_bundle_path
from .contracts import ContractValidationError
from .semantic_study_state import CandidateArtifact, canonical_json, content_hash, plain

ENTRYPOINT = "assembled_feature_function.py"
EXTRACTOR_SYMBOL = "extract_expert_features"


def _static_error(node, message):
    """Only source identifiers/locations and fixed rules cross repair boundary."""
    name = getattr(node, "attr", getattr(node, "id", "import"))
    return ContractValidationError({"stage": "expert_code", "errors": [
        "Urban delta static guard: attribute/name " + repr(name) + " at line "
        + str(getattr(node, "lineno", 0)) + ": " + message]})


def validate_change_code(source):
    tree = ast.parse(source, filename="delta.py")
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_feature_change"]
    if len(definitions) != 1 or definitions[0].decorator_list:
        raise ValueError("Define one undecorated apply_feature_change function")
    allowed = {"numpy", "scipy", "scipy.spatial", "math", "collections", "typing", "heapq"}
    dangerous = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "globals", "locals", "vars", "input"}
    readonly_calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setflags":
            if (not node.args and len(node.keywords) == 1 and node.keywords[0].arg == "write"
                    and isinstance(node.keywords[0].value, ast.Constant) and node.keywords[0].value.value is False):
                readonly_calls.add(id(node.func))
            else:
                raise _static_error(node.func, "setflags permits only a direct call with write=False, no positional or other keyword arguments")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if getattr(node, "level", 0) or any(name not in allowed for name in names):
                raise _static_error(node, "imports must use admitted numerical modules")
            if isinstance(node, ast.ImportFrom) and any(n.name == "*" or n.name.startswith("_") for n in node.names):
                raise _static_error(node, "private or wildcard imports are forbidden")
        if isinstance(node, ast.Name) and (node.id in dangerous or node.id.startswith("__")):
            raise _static_error(node, "external execution or introspection is forbidden")
        if isinstance(node, ast.Attribute) and node.attr == "setflags" and id(node) in readonly_calls:
            continue
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr.startswith(("read_", "save", "load", "tofile"))
                or node.attr in {"ctypes", "ctypeslib", "io", "environ", "setflags", "flags", "dump", "dumps", "fromfile", "memmap"}):
            raise _static_error(node, "external data, mutable input access, or aliased setflags is forbidden; setflags is allowed only as a direct write=False call")
    compile(tree, "delta.py", "exec")


@dataclass(frozen=True)
class RealizationSpec:
    operation: str
    change_code: str
    output_mapping: Mapping | Sequence
    declared_changed_features: tuple[str, ...]
    drop_features: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    plans: Mapping = field(default_factory=dict)
    context_bindings: tuple = ()
    parent_entry: str = ENTRYPOINT
    parent_symbol: str = EXTRACTOR_SYMBOL
    parent_options: Mapping = field(default_factory=dict)
    new_topic_metadata: Mapping = field(default_factory=dict)
    observation_provenance: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.operation not in {"add", "replace", "remove"}:
            raise ValueError("Choose add, replace or remove")
        validate_change_code(self.change_code)
        safe_bundle_path(self.parent_entry)
        if not self.parent_symbol.isidentifier() or self.context_bindings:
            raise ValueError("Urban has an explicit array interface and no caller DataFrame context bindings")
        for name in ("declared_changed_features", "drop_features", "topics"):
            values = tuple(getattr(self, name))
            if len(values) != len(set(values)) or any(not isinstance(v, str) or not v for v in values):
                raise ValueError(name + " must contain distinct nonempty strings")
            object.__setattr__(self, name, values)
        if not self.declared_changed_features or not set(self.drop_features).issubset(self.declared_changed_features):
            raise ValueError("Every intended change/drop must be declared")
        mapping_columns(self.output_mapping)
        for name in ("plans", "parent_options", "new_topic_metadata", "observation_provenance"):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(name + " must be a mapping")
        if {"cache", "points", "colors", "intensity", "query_indices"}.intersection(self.parent_options):
            raise ValueError("Parent options cannot replace the observation or cache transport")

    def to_dict(self):
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))


def realize_candidate(incumbent, spec, *, artifact_dir, provenance=None):
    if not isinstance(incumbent, CandidateArtifact) or not isinstance(spec, RealizationSpec):
        raise TypeError("Expected CandidateArtifact and Urban RealizationSpec")
    parent = {safe_bundle_path(name): source for name, source in incumbent.code.items()}
    if len({name.casefold() for name in parent}) != len(parent) or spec.parent_entry not in parent:
        raise ValueError("The complete portable parent bundle must contain its entrypoint")
    before, after = mapping_columns(incumbent.feature_mapping), mapping_columns(spec.output_mapping)
    changed, dropped = set(spec.declared_changed_features), set(spec.drop_features)
    added, removed = set(after) - set(before), set(before) - set(after)
    if not (added | removed).issubset(changed) or not changed.issubset(set(before) | set(after)):
        raise ValueError("All schema changes must be declared")
    if removed != dropped or not dropped.issubset(before):
        raise ValueError("drop_features must exactly identify the removed parent outputs")
    if spec.operation == "add" and (dropped or not added or changed.intersection(before)):
        raise ValueError("Add preserves every parent output")
    if spec.operation == "remove" and (added or not dropped or changed != dropped):
        raise ValueError("Remove only removes declared parent outputs")
    config = dict(parent_entry="parent/" + spec.parent_entry, parent_symbol=spec.parent_symbol,
        parent_options=plain(spec.parent_options), before=before, after=after, changed=sorted(changed),
        namespace="__urban_delta_" + content_hash({"parent": incumbent.candidate_id, "spec": spec.to_dict()}))
    wrapper = _WRAPPER.replace("__CONFIG_LITERAL__", repr(canonical_json(config)))
    compile(wrapper, ENTRYPOINT, "exec")
    metadata = plain(provenance or {})
    if {"artifact_dir", "entrypoint", "extractor_symbol", "realization"}.intersection(metadata):
        raise ValueError("Factory provenance keys are reserved")
    metadata.update(artifact_dir=str(Path(artifact_dir).resolve()), entrypoint=ENTRYPOINT, extractor_symbol=EXTRACTOR_SYMBOL,
        realization={"kind": "ordinary_urban_array_delta", "parent_id": incumbent.candidate_id, "spec": spec.to_dict(),
                     "new_topic_metadata": plain(spec.new_topic_metadata)})
    bindings = dict(schema_version="semanticurban.array_bindings.v1", extractor_sha256=sha256(wrapper.encode()).hexdigest(),
        observations=["points", "colors", "intensity", "query_indices"], state="immutable_scene_local_cache",
        output_dtype="float32", bindings=[])
    return CandidateArtifact(task_id=incumbent.task_id, profile_id=incumbent.profile_id, topics=spec.topics or incumbent.topics,
        plans=spec.plans or incumbent.plans, code={**{"parent/"+name: source for name,source in parent.items()},
        ENTRYPOINT: wrapper, "delta.py": spec.change_code}, feature_mapping={"blocks": plain(spec.output_mapping["blocks"]
        if isinstance(spec.output_mapping, Mapping) else spec.output_mapping)}, runtime_bindings=bindings,
        observation_provenance={"parent": plain(incumbent.observation_provenance), "delta": plain(spec.observation_provenance)},
        provenance=metadata, parent_id=incumbent.candidate_id)


_WRAPPER = '''from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

_CONFIG = json.loads(__CONFIG_LITERAL__)

@lru_cache(maxsize=None)
def _load(relative, symbol):
    path = Path(__file__).resolve().parent / relative
    name = "_urban_bundle_" + sha256(str(path).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    function = getattr(module, symbol)
    if not callable(function):
        raise ValueError("Bundle symbol is not callable")
    return function

def _readonly(value):
    result = np.asarray(value).view()
    result.flags.writeable = False
    return result

def _storage(value):
    # Keep the storage owner alive; pointer/layout equality alone must not let
    # a later allocation inherit another scene's observation-derived state.
    owner = value
    while True:
        if isinstance(owner, np.ndarray) and owner.base is not None:
            owner = owner.base
        elif isinstance(owner, memoryview):
            owner = owner.obj
        else:
            return owner

def _layout(values):
    return tuple((value.__array_interface__["data"][0], value.shape, value.strides, value.dtype.str) for value in values)

def _matrix(value, rows, columns, name):
    if not isinstance(value, np.ndarray) or np.ma.isMaskedArray(value) or value.shape != (rows, columns) or value.dtype.kind not in "fiu":
        raise ValueError(name + " output shape/type differs from its complete mapping")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(name + " must return finite float32 values")
    return result

def _inputs(points, colors, intensity, query_indices, cache):
    points, colors, intensity = (np.asarray(value) for value in (points, colors, intensity))
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape or intensity.shape not in ((len(points),), (len(points), 1)):
        raise ValueError("Full-scene observation arrays are not aligned")
    intensity = intensity.reshape(-1)
    ids = np.asarray(query_indices)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (len(ids) and (ids.min() < 0 or ids.max() >= len(points))):
        raise ValueError("Query indices must address the immutable full scene")
    ids = _readonly(ids)
    if cache is None:
        cache = {}
    if not isinstance(cache, dict):
        raise ValueError("A mutable dictionary cache is required")
    signature = _layout((points, colors, intensity))
    storage = tuple(_storage(value) for value in (points, colors, intensity))
    namespace = cache.get(_CONFIG["namespace"])
    if namespace is None:
        observations = tuple(_readonly(value) for value in (points, colors, intensity))
        namespace = {"scene": signature, "storage": storage, "observations": observations, "parent": {}, "delta": {}}
        cache[_CONFIG["namespace"]] = namespace
    if (namespace["scene"] != signature or len(namespace.get("storage", ())) != 3
            or any(current is not saved for current, saved in zip(storage, namespace["storage"]))):
        raise ValueError("A feature cache is bound to one immutable full scene")
    points, colors, intensity = namespace["observations"]
    if (_layout((points, colors, intensity)) != signature
            or any(value.flags.writeable for value in (points, colors, intensity))):
        raise ValueError("Canonical scene observations must preserve their read-only layout")
    return points, colors, intensity, ids, namespace

def _apply(points, colors, intensity, ids, namespace, parent):
    if not isinstance(parent, np.ndarray) or parent.dtype != np.float32:
        raise ValueError("Trusted parent features must have canonical float32 dtype")
    parent = _matrix(parent, len(ids), len(_CONFIG["before"]), "Parent")
    original = parent.copy()
    result = _load("delta.py", "apply_feature_change")(points, colors, intensity, ids, parent.copy(), cache=namespace["delta"])
    result = _matrix(result, len(ids), len(_CONFIG["after"]), "Delta")
    for name in _CONFIG["before"]:
        if name in _CONFIG["after"] and name not in _CONFIG["changed"]:
            old = original[:, _CONFIG["before"].index(name)]
            new = result[:, _CONFIG["after"].index(name)]
            if not np.array_equal(old, new):
                raise ValueError("Delta changed an unrelated parent output: " + name)
    return result

def extract_from_parent(points, colors, intensity, query_indices, parent_features, *, cache=None):
    # Trusted optimization only: caller must verify source/map/observation/query
    # and parent-payload identities before providing aligned canonical features.
    points, colors, intensity, ids, namespace = _inputs(points, colors, intensity, query_indices, cache)
    return _apply(points, colors, intensity, ids, namespace, parent_features)

def extract_expert_features(points, colors, intensity, query_indices, *, cache=None):
    points, colors, intensity, ids, namespace = _inputs(points, colors, intensity, query_indices, cache)
    parent = _load(_CONFIG["parent_entry"], _CONFIG["parent_symbol"])(points, colors, intensity, ids,
        cache=namespace["parent"], **_CONFIG["parent_options"])
    parent = _matrix(parent, len(ids), len(_CONFIG["before"]), "Parent")
    return _apply(points, colors, intensity, ids, namespace, parent)
'''

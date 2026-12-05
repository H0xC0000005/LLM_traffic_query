"""Deterministic, ordinary targeted realization of a complete feature candidate.

The parent bundle is copied verbatim. Generated code supplies only a delta over
the complete parent features; this module owns assembly, schema checks and cache
transport. It does not construct semantic alternatives, import module 2, call an
API or train a learner. Generated Python is trusted project code, not sandboxed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any
import uuid

from .semantic_study_state import CandidateArtifact, canonical_json, content_hash, plain


ENTRYPOINT = "assembled_feature_function.py"
EXTRACTOR_SYMBOL = "extract_expert_features"
_COMMON_COLUMNS = {
    "calendar": ("timestamp", "IsHoliday"),
    "weather": ("site_id", "timestamp", "air_temperature", "cloud_coverage", "dew_temperature",
                "precip_depth_1_hr", "sea_level_pressure", "wind_direction", "wind_speed"),
}


def safe_bundle_path(name: str) -> str:
    """Accept a literal portable relative file path, never an escape or drive."""
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name
            or name.startswith("/") or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise ValueError(f"Unsafe bundle-relative path: {name!r}")
    if PurePosixPath(name).is_absolute():
        raise ValueError(f"Absolute bundle path: {name!r}")
    devices = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if any(part.endswith((".", " ")) or part.split(".")[0].upper() in devices for part in name.split("/")):
        raise ValueError(f"Nonportable Windows bundle path: {name!r}")
    return name


def _frozen(value: Any) -> Any:
    value = plain(value)
    if isinstance(value, dict):
        return MappingProxyType({key: _frozen(child) for key, child in value.items()})
    if isinstance(value, list):
        return tuple(_frozen(child) for child in value)
    return value


def mapping_columns(mapping: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Validate a full, ordered, zero-based feature mapping and return its names."""
    blocks = mapping.get("blocks") if isinstance(mapping, Mapping) else mapping
    if not isinstance(blocks, (tuple, list)):
        raise ValueError("A full feature mapping must be a blocks list or {'blocks': list}")
    columns: list[str] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise ValueError("Each feature block must be a mapping")
        extent = block.get("feature_indices", {})
        start, end = extent.get("start"), extent.get("end")
        if type(start) is not int or type(end) is not int or start != len(columns) or end <= start:
            raise ValueError("Mapping ranges must cover the full output once, contiguously and in order")
        names = block.get("feature_names")
        dimensions = block.get("dimensions") or ()
        if names is None:
            by_index = {entry.get("index"): entry.get("name") for entry in dimensions
                        if isinstance(entry, Mapping)}
            names = [by_index.get(index) for index in range(start, end)]
        if not isinstance(names, (tuple, list)) or len(names) != end - start:
            raise ValueError("Each mapping block needs every output column's exact name")
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Feature names must be nonempty strings")
        for dimension in dimensions:
            if not isinstance(dimension, Mapping):
                raise ValueError("Mapping dimensions must be mappings")
            index = dimension.get("index")
            if (type(index) is not int or not start <= index < end
                    or dimension.get("name", names[index - start]) != names[index - start]):
                raise ValueError("Mapping dimension index/name disagrees with its block")
        columns.extend(names)
    if len(columns) != len(set(columns)):
        raise ValueError("Output feature names must be unique")
    return tuple(columns)


def _blocks(mapping: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    mapping_columns(mapping)
    return plain(mapping["blocks"] if isinstance(mapping, Mapping) else mapping)


def _new_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(binding, Mapping):
        raise ValueError("A context binding must be a mapping")
    value = plain(binding)
    kind = value.get("kind")
    if (kind not in _COMMON_COLUMNS or value.get("format") != "dataframe"
            or value.get("cache_path") != ["provided_context", kind]
            or set(value.get("columns", ())) != set(_COMMON_COLUMNS[kind])):
        raise ValueError("New context must declare the complete common provided_context/calendar or weather table")
    if set(value).difference({"name", "kind", "format", "cache_path", "columns"}):
        raise ValueError("Unexpected context-binding field")
    value["columns"] = list(_COMMON_COLUMNS[kind])
    value.setdefault("name", "common_" + kind)
    return value


@dataclass(frozen=True)
class RealizationSpec:
    operation: str
    change_code: str
    output_mapping: Mapping[str, Any] | Sequence[Mapping[str, Any]]
    declared_changed_features: tuple[str, ...]
    drop_features: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    plans: Mapping[str, Any] = field(default_factory=dict)
    context_bindings: tuple[Mapping[str, Any], ...] = ()
    parent_entry: str = ENTRYPOINT
    parent_symbol: str = EXTRACTOR_SYMBOL
    parent_options: Mapping[str, Any] = field(default_factory=dict)
    new_topic_metadata: Mapping[str, Any] = field(default_factory=dict)
    observation_provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.operation not in {"add", "replace", "remove"}:
            raise ValueError("Choose add, replace or remove")
        if not isinstance(self.change_code, str) or not self.change_code.strip():
            raise ValueError("change_code must define the actual apply_feature_change function")
        compile(self.change_code, "delta.py", "exec")
        safe_bundle_path(self.parent_entry)
        if not isinstance(self.parent_symbol, str) or not self.parent_symbol.isidentifier():
            raise ValueError("parent_symbol must be a Python identifier")
        for name in ("declared_changed_features", "drop_features", "topics"):
            value = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item for item in value) or len(value) != len(set(value)):
                raise ValueError(f"{name} needs unique nonempty strings")
            object.__setattr__(self, name, value)
        if not self.declared_changed_features:
            raise ValueError("The intended changed feature names must be explicit")
        if not set(self.drop_features).issubset(self.declared_changed_features):
            raise ValueError("Every dropped feature must be declared changed")
        object.__setattr__(self, "output_mapping", _frozen({"blocks": _blocks(self.output_mapping)}))
        for name in ("plans", "parent_options", "new_topic_metadata", "observation_provenance"):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(f"{name} must be a mapping")
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        reserved = {"cache", "mode", "fit", "label_col", "exclude_building_id"}
        if reserved.intersection(self.parent_options):
            raise ValueError("parent_options cannot override state/mode/label transport")
        bindings = tuple(_frozen(_new_binding(binding)) for binding in self.context_bindings)
        if len({tuple(binding["cache_path"]) for binding in bindings}) != len(bindings):
            raise ValueError("Declare each delta context path only once")
        object.__setattr__(self, "context_bindings", bindings)

    def to_dict(self) -> dict[str, Any]:
        return {item.name: plain(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RealizationSpec":
        return cls(**dict(value))


def _runtime_union(parent: Mapping[str, Any], new: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    result = plain(parent)
    existing = result.get("bindings", [])
    if not isinstance(existing, list):
        raise ValueError("Parent runtime_bindings.bindings must be a list")
    by_path = {}
    for binding in existing:
        if not isinstance(binding, dict) or not isinstance(binding.get("cache_path"), list):
            raise ValueError("Parent runtime bindings must retain exact literal cache paths")
        key = tuple(binding["cache_path"])
        if key in by_path:
            raise ValueError("Parent runtime bindings repeat a path")
        by_path[key] = binding
    for binding in new:
        value = plain(binding)
        key = tuple(value["cache_path"])
        if key in by_path:
            old = by_path[key]
            if any(old.get(name) != value[name] for name in ("kind", "format", "cache_path")) or set(old.get("columns", ())) != set(value["columns"]):
                raise ValueError("New delta context conflicts with the parent's binding")
        else:
            existing.append(value)
            by_path[key] = value
    result.setdefault("schema_version", "ashrae.context_bindings.v1")
    result["bindings"] = existing
    return result


def realize_candidate(incumbent: CandidateArtifact, spec: RealizationSpec, *,
                      artifact_dir: str | Path, provenance: Mapping[str, Any] | None = None) -> CandidateArtifact:
    """Build an immutable in-memory bundle; no source is executed or written."""
    if not isinstance(spec, RealizationSpec):
        raise TypeError("spec must be RealizationSpec")
    parent_code = {safe_bundle_path(name): source for name, source in incumbent.code.items()}
    if len({name.casefold() for name in parent_code}) != len(parent_code):
        raise ValueError("Parent source bundle contains case-insensitive path collisions")
    if spec.parent_entry not in parent_code:
        raise ValueError("The parent entrypoint must be included in the complete source bundle")
    parent_columns = mapping_columns(incumbent.feature_mapping)
    final_columns = mapping_columns(spec.output_mapping)
    changed, dropped = set(spec.declared_changed_features), set(spec.drop_features)
    added, removed = set(final_columns).difference(parent_columns), set(parent_columns).difference(final_columns)
    if not (added | removed).issubset(changed):
        raise ValueError("Every schema addition/removal must be declared changed")
    if not dropped.issubset(parent_columns) or dropped.intersection(final_columns):
        raise ValueError("drop_features must name parent columns absent from the final mapping")
    if not removed.issubset(dropped):
        raise ValueError("Every removed parent feature must be in drop_features")
    if not changed.issubset(set(parent_columns) | set(final_columns)):
        raise ValueError("Declared changed features must exist in the parent or final collection")
    if spec.operation == "add" and (dropped or not added or changed.intersection(parent_columns)):
        raise ValueError("An add operation retains every parent feature unchanged")
    if spec.operation == "remove" and (added or not dropped or changed != dropped):
        raise ValueError("A remove operation only removes its declared parent features")
    namespace = "__semantic_delta_" + content_hash({"parent_id": incumbent.candidate_id, "spec": spec.to_dict()})
    config = {"parent_entry": "parent/" + spec.parent_entry, "parent_symbol": spec.parent_symbol,
              "parent_options": plain(spec.parent_options), "namespace": namespace,
              "parent_columns": parent_columns, "final_columns": final_columns,
              "changed": sorted(changed), "drop": list(spec.drop_features),
              "context_bindings": plain(spec.context_bindings)}
    wrapper = _WRAPPER.replace("__CONFIG_LITERAL__", repr(canonical_json(config)))
    compile(wrapper, ENTRYPOINT, "exec")
    code = {"parent/" + name: source for name, source in parent_code.items()}
    code.update({ENTRYPOINT: wrapper, "delta.py": spec.change_code})
    metadata = plain(provenance or {})
    if {"artifact_dir", "entrypoint", "extractor_symbol", "realization"}.intersection(metadata):
        raise ValueError("Realization provenance keys are reserved for the deterministic factory")
    metadata.update({"artifact_dir": str(Path(artifact_dir).resolve()), "entrypoint": ENTRYPOINT,
                     "extractor_symbol": EXTRACTOR_SYMBOL,
                     "realization": {"kind": "ordinary_targeted_delta_not_module2",
                                     "parent_id": incumbent.candidate_id, "spec": spec.to_dict(),
                                     "delta_namespace": namespace,
                                     "factory_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                                     "source_hashes": {name: sha256(source.encode("utf-8")).hexdigest()
                                                       for name, source in code.items()}}})
    observations = {**plain(incumbent.observation_provenance), **plain(spec.observation_provenance)}
    runtime_bindings = _runtime_union(incumbent.runtime_bindings, spec.context_bindings)
    # The binding manifest describes this complete entrypoint, not the copied
    # parent's entrypoint. Keep transport declarations but refresh source identity
    # before it participates in the candidate/transformation content hashes.
    runtime_bindings["extractor_sha256"] = sha256(wrapper.encode("utf-8")).hexdigest()
    return CandidateArtifact(task_id=incumbent.task_id, profile_id=incumbent.profile_id,
                             topics=spec.topics or incumbent.topics,
                             plans=spec.plans or incumbent.plans, code=code,
                             feature_mapping=spec.output_mapping,
                             runtime_bindings=runtime_bindings,
                             observation_provenance=observations, provenance=metadata,
                             parent_id=incumbent.candidate_id)


@dataclass(frozen=True)
class BundleSnapshot:
    root: Path
    extractor: Path
    mapping: Path
    context_bindings: Path
    candidate_manifest: Path
    manifest: Path
    dependency_files: tuple[Path, ...]
    extractor_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {item.name: ([str(path) for path in getattr(self, item.name)]
                            if item.name == "dependency_files" else str(getattr(self, item.name)))
                for item in fields(self)}


def _write_file(path: Path, text: str) -> None:
    payload = text.encode("utf-8")
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace an existing bundle file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".bundle-" + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise ValueError(f"Concurrent bundle writer: {path}")
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


def materialize_candidate(candidate: CandidateArtifact, path: str | Path | None = None) -> BundleSnapshot:
    """Write/revalidate the complete snapshot without overwriting any artifact.

    A supplied path must equal the already recorded provenance directory. Copying
    a candidate elsewhere needs a new provenance identity, rather than silently
    changing the path attached to a frozen candidate.
    """
    recorded = candidate.provenance.get("artifact_dir")
    if not recorded:
        raise ValueError("Candidate provenance must declare artifact_dir before materialization")
    root = Path(recorded if path is None else path).resolve()
    if root != Path(recorded).resolve():
        raise ValueError("Snapshot destination differs from the frozen candidate provenance")
    entry = safe_bundle_path(candidate.provenance.get("entrypoint", ENTRYPOINT))
    if entry not in candidate.code:
        raise ValueError("Candidate entrypoint is missing from its complete bundle")
    names = {safe_bundle_path(name) for name in candidate.code}
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Source bundle contains case-insensitive path collisions")
    reserved = {"feature_mapping.json", "runtime_context_bindings.json", "candidate.json", "bundle_manifest.json"}
    if reserved.intersection(names):
        raise ValueError("Source bundle collides with a reserved snapshot manifest")
    content = {name: candidate.code[name] for name in names}
    content["feature_mapping.json"] = canonical_json(_blocks(candidate.feature_mapping)) + "\n"
    content["runtime_context_bindings.json"] = canonical_json(candidate.runtime_bindings) + "\n"
    content["candidate.json"] = canonical_json(candidate.to_dict()) + "\n"
    records = {name: {"path": str(root / name), "sha256": sha256(source.encode("utf-8")).hexdigest()}
               for name, source in sorted(content.items())}
    content["bundle_manifest.json"] = canonical_json({
        "schema_version": "aprompt.candidate_bundle.v1", "candidate_id": candidate.candidate_id,
        "transformation_id": candidate.transformation_id, "entrypoint": entry,
        "extractor_symbol": candidate.provenance.get("extractor_symbol", EXTRACTOR_SYMBOL),
        "files": records}) + "\n"
    # Preflight the entire write set before publishing any file, including path
    # traversal through an already existing symlink/junction.
    for name, source in content.items():
        destination = root / safe_bundle_path(name)
        try:
            destination.resolve().relative_to(root)
        except ValueError as error:
            raise ValueError(f"Bundle path resolves outside the snapshot: {name}") from error
        if destination.exists() and (destination.is_symlink() or not destination.is_file()
                                     or destination.read_bytes() != source.encode("utf-8")):
            raise ValueError(f"Existing snapshot differs from the frozen artifact: {name}")
    for name, source in sorted(content.items(), key=lambda item: item[0] == "bundle_manifest.json"):
        _write_file(root / name, source)
    return BundleSnapshot(root, root / entry, root / "feature_mapping.json",
                          root / "runtime_context_bindings.json", root / "candidate.json",
                          root / "bundle_manifest.json", tuple(root / name for name in sorted(names)),
                          records[entry]["sha256"])


_WRAPPER = '''"""Frozen deterministic assembly: parent collection plus one declared delta."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import pandas as pd

_CONFIG = json.loads(__CONFIG_LITERAL__)


@lru_cache(maxsize=None)
def _load(relative, symbol):
    path = Path(__file__).resolve().parent / relative
    name = "_semantic_bundle_" + sha256(str(path).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load frozen bundle dependency: " + relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    result = getattr(module, symbol)
    if not callable(result):
        raise TypeError("Bundle dependency is not callable: " + symbol)
    return result


def _signature(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Feature/context value must be a DataFrame")
    digest = sha256()
    digest.update(repr((list(frame.columns), [str(dtype) for dtype in frame.dtypes])).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _get(mapping, path):
    current = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise ValueError("Missing fixed caller context path: " + repr(path))
        current = current[key]
    return current


def _put(mapping, path, value):
    current = mapping
    for key in path[:-1]:
        current = current.setdefault(key, {})
        if not isinstance(current, dict):
            raise ValueError("Context path collides with delta fitted state")
    current[path[-1]] = value


def _check_frame(value, frame, columns, where):
    if not isinstance(value, pd.DataFrame) or not value.index.equals(frame.index):
        raise ValueError(where + " must return an aligned DataFrame preserving row order/index")
    if not value.columns.is_unique or list(value.columns) != columns:
        raise ValueError(where + " columns differ from the full frozen feature mapping")


def extract_expert_features(frame, *, cache=None, mode="fit_transform", label_col="meter_reading", exclude_building_id=True):
    if mode not in {"fit_transform", "transform"}:
        raise ValueError("Use fit_transform or transform")
    if not isinstance(cache, dict):
        raise ValueError("Candidate extraction needs an explicit per-stage dictionary cache")
    fit = mode == "fit_transform"
    if not fit and label_col in frame.columns:
        raise ValueError("Transform observations must not contain targets")
    namespace = _CONFIG["namespace"]
    if fit:
        if namespace in cache:
            raise ValueError("Candidate fit requires fresh stage state")
        delta_cache = {}
        context_signatures = {}
        for binding in _CONFIG["context_bindings"]:
            path = binding["cache_path"]
            context = _get(cache, path)
            if not isinstance(context, pd.DataFrame) or set(context.columns) != set(binding["columns"]):
                raise ValueError("Supplied common context schema disagrees with its declaration")
            context_signatures["/".join(path)] = _signature(context)
            _put(delta_cache, path, deepcopy(context))
        state = {"delta_cache": delta_cache, "context_signatures": context_signatures, "fitted": False}
        cache[namespace] = state
    else:
        if namespace not in cache or cache[namespace].get("fitted") is not True:
            raise ValueError("Transform requires this exact candidate's completed fit state")
        state = cache[namespace]
        delta_cache = state["delta_cache"]
    for binding in _CONFIG["context_bindings"]:
        path = binding["cache_path"]
        expected = state["context_signatures"]["/".join(path)]
        if _signature(_get(cache, path)) != expected or _signature(_get(delta_cache, path)) != expected:
            raise ValueError("Fixed caller/delta context changed after fitting")
    parent = _load(_CONFIG["parent_entry"], _CONFIG["parent_symbol"])
    parameters = inspect.signature(parent).parameters
    supplied = {"cache": cache, "mode": mode, "fit": fit,
                "label_col": label_col, "exclude_building_id": exclude_building_id}
    options = dict(_CONFIG["parent_options"])
    if set(options).difference(parameters):
        raise ValueError("Frozen parent options are not supported by its entrypoint")
    options.update({key: value for key, value in supplied.items() if key in parameters})
    parent_frame = frame if "mode" in parameters or "fit" in parameters else frame.drop(columns=[label_col], errors="ignore")
    parent_features = parent(parent_frame, **options)
    _check_frame(parent_features, frame, _CONFIG["parent_columns"], "Parent")
    before = _signature(parent_features)
    delta = _load("delta.py", "apply_feature_change")
    result = delta(frame, parent_features.copy(deep=True), cache=delta_cache, mode=mode,
                   label_col=label_col, exclude_building_id=exclude_building_id)
    if _signature(parent_features) != before:
        raise ValueError("Delta mutated the complete original parent feature frame")
    if not isinstance(result, pd.DataFrame):
        raise TypeError("Delta must return the full final feature DataFrame")
    result = result.drop(columns=_CONFIG["drop"], errors="ignore")
    _check_frame(result, frame, _CONFIG["final_columns"], "Candidate")
    changed = set(_CONFIG["changed"])
    for name in _CONFIG["parent_columns"]:
        if name not in changed and (name not in result or not parent_features[name].equals(result[name])):
            raise ValueError("Delta changed an undeclared parent feature: " + name)
    for binding in _CONFIG["context_bindings"]:
        path = binding["cache_path"]
        expected = state["context_signatures"]["/".join(path)]
        if _signature(_get(cache, path)) != expected or _signature(_get(delta_cache, path)) != expected:
            raise ValueError("Delta mutated fixed supplied context")
    if fit:
        state["fitted"] = True
    return result
'''

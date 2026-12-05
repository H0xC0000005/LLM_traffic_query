"""Small immutable records and append-only checkpoints for feature-module studies.

These records keep learner outcomes separate from feature observations.  They
validate interfaces, not the truth of arbitrary prose or generated programs.
Task adapters still own input eligibility and behavioral qualification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any
import uuid


SCHEMA_VERSION = "aprompt.semantic_study.v1"
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_OUTCOME_KEYS = frozenset({
    "target", "targets", "labels", "y", "y_true", "predictions", "y_pred",
    "residuals", "gradients", "feature_importance", "feature_importances",
    "learner_internals", "rmsle", "score", "scores", "paired_gain",
    "development_outcomes", "outcome_history", "score_selected_examples",
    "meter_reading", "target_log1p", "row_targets", "reward", "rewards",
    "accuracy", "mse", "rmse", "mae", "r2", "miou",
})


def plain(value: Any) -> Any:
    """Return an independent JSON-compatible copy of a record or frozen value."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"Not a finite JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _freeze(value: Any) -> Any:
    value = plain(value)
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _record_dict(record: Any) -> dict[str, Any]:
    return {f.name: plain(getattr(record, f.name)) for f in fields(record)}


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _outcome_free(value: Any, path: str = "summary") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_").replace(" ", "_")
            if normalized in _OUTCOME_KEYS:
                raise ValueError(f"Outcome/learner field forbidden in feature evidence: {path}.{key}")
            _outcome_free(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _outcome_free(child, f"{path}[{index}]")


@dataclass(frozen=True)
class ModuleFlags:
    construction: bool = False
    development_revision: bool = False

    def __post_init__(self) -> None:
        if type(self.construction) is not bool or type(self.development_revision) is not bool:
            raise ValueError("Module flags must be explicit booleans")

    def to_dict(self) -> dict[str, bool]:
        return _record_dict(self)


@dataclass(frozen=True)
class CandidateArtifact:
    task_id: str
    profile_id: str
    topics: tuple[str, ...]
    plans: Mapping[str, Any]
    code: Mapping[str, str]
    feature_mapping: Mapping[str, Any]
    runtime_bindings: Mapping[str, Any] = field(default_factory=dict)
    observation_provenance: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    parent_id: str | None = None
    candidate_id: str = field(init=False)
    transformation_id: str = field(init=False)

    def __post_init__(self) -> None:
        _nonempty(self.task_id, "task_id")
        _nonempty(self.profile_id, "profile_id")
        if not self.code or any(not isinstance(v, str) for v in self.code.values()):
            raise ValueError("code must contain the actual source of the complete candidate")
        object.__setattr__(self, "topics", tuple(self.topics))
        if any(not isinstance(topic, str) or not topic.strip() for topic in self.topics):
            raise ValueError("topics must be nonempty strings")
        for name in ("plans", "code", "feature_mapping", "runtime_bindings",
                     "observation_provenance", "provenance"):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(f"{name} must be a mapping")
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        identity = self._identity_payload()
        object.__setattr__(self, "candidate_id", content_hash(identity))
        # This is necessary, not sufficient, for fit reuse.  Evaluation protocol,
        # data and fitted-state identities must match independently.
        transform = {name: identity[name] for name in (
            "task_id", "profile_id", "code", "feature_mapping", "runtime_bindings",
            "observation_provenance")}
        object.__setattr__(self, "transformation_id", content_hash(transform))

    def _identity_payload(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **{
            name: plain(getattr(self, name)) for name in (
                "task_id", "profile_id", "topics", "plans", "code", "feature_mapping",
                "runtime_bindings", "observation_provenance", "provenance", "parent_id")}}

    def to_dict(self) -> dict[str, Any]:
        return {**self._identity_payload(), "candidate_id": self.candidate_id,
                "transformation_id": self.transformation_id}

    def construction_view(self) -> dict[str, Any]:
        """Only feature-side material; no private paths or outcome history."""
        return {name: plain(getattr(self, name)) for name in (
            "candidate_id", "task_id", "profile_id", "topics", "plans", "code",
            "feature_mapping", "runtime_bindings", "observation_provenance")}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateArtifact":
        data = dict(value)
        schema = data.pop("schema_version", SCHEMA_VERSION)
        if schema != SCHEMA_VERSION:
            raise ValueError("Unknown candidate schema")
        claimed = data.pop("candidate_id", None)
        transform = data.pop("transformation_id", None)
        record = cls(**data)
        if claimed is not None and claimed != record.candidate_id:
            raise ValueError("Candidate manifest content hash mismatch")
        if transform is not None and transform != record.transformation_id:
            raise ValueError("Candidate transformation hash mismatch")
        return record

    def save(self, path: str | Path) -> None:
        _write_immutable(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "CandidateArtifact":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class FeatureEvidence:
    """Admitted aggregate observations, never an arbitrary learner output object."""
    kind: str
    summary: Mapping[str, Any]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    evidence_id: str = field(init=False)

    def __post_init__(self) -> None:
        if self.kind not in {"feature_statistics", "computation_checks", "observation"}:
            raise ValueError("Unknown feature-evidence kind")
        if not isinstance(self.summary, Mapping) or not isinstance(self.provenance, Mapping):
            raise ValueError("Feature evidence summary/provenance must be explicit mappings")
        _outcome_free(self.summary)
        _outcome_free(self.provenance, "provenance")
        object.__setattr__(self, "summary", _freeze(self.summary))
        object.__setattr__(self, "provenance", _freeze(self.provenance))
        object.__setattr__(self, "evidence_id", content_hash({
            "kind": self.kind, "summary": self.summary, "provenance": self.provenance}))

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self)

    def feature_view(self) -> dict[str, Any]:
        return {"evidence_id": self.evidence_id, "kind": self.kind, "summary": plain(self.summary)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeatureEvidence":
        data = dict(value)
        claimed = data.pop("evidence_id", None)
        record = cls(**data)
        if claimed is not None and claimed != record.evidence_id:
            raise ValueError("Feature evidence content hash mismatch")
        return record


@dataclass(frozen=True)
class EvaluationEvidence:
    candidate_id: str
    evaluation_id: str
    protocol_id: str
    split: str
    arm: str
    rmsle: float | None
    n_fit: int
    n_dev: int
    status: str = "complete"
    costs: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("candidate_id", "evaluation_id", "protocol_id", "split", "arm"):
            _nonempty(getattr(self, name), name)
        if self.status not in {"complete", "failed", "interrupted"}:
            raise ValueError("Unknown evaluation status")
        if self.rmsle is not None and (not math.isfinite(self.rmsle) or self.rmsle < 0):
            raise ValueError("RMSLE must be finite and nonnegative")
        if self.status == "complete" and self.rmsle is None:
            raise ValueError("Completed evaluations need RMSLE")
        if type(self.n_fit) is not int or type(self.n_dev) is not int or min(self.n_fit, self.n_dev) < 0:
            raise ValueError("Sample counts must be nonnegative integers")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
               for v in self.costs.values()):
            raise ValueError("Costs must be finite nonnegative numbers")
        object.__setattr__(self, "costs", _freeze(self.costs))

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self)

    def controller_view(self) -> dict[str, Any]:
        # Deliberate explicit fields: adding task-private diagnostics elsewhere
        # cannot accidentally expand this interface.
        return {name: plain(getattr(self, name)) for name in (
            "candidate_id", "evaluation_id", "protocol_id", "split", "arm", "rmsle",
            "n_fit", "n_dev", "status", "costs")}

    def matches(self, other: "EvaluationEvidence") -> bool:
        return isinstance(other, EvaluationEvidence) and all(getattr(self, name) == getattr(other, name) for name in (
            "protocol_id", "split", "arm", "n_fit", "n_dev"))

    @property
    def metric_name(self) -> str:
        return "rmsle"

    @property
    def direction(self) -> str:
        return "minimize"

    @property
    def value(self) -> float | None:
        return self.rmsle

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EvaluationEvidence":
        return cls(**dict(value))


@dataclass(frozen=True)
class MetricEvidence:
    """Opt-in named objective, without relabeling another metric as RMSLE.

    Units, bounds and aggregation scope are part of comparison identity. The
    task adapter supplies their actual meaning; this record imports no task.
    Legacy energy evidence retains its original constructor and JSON schema.
    """
    candidate_id: str
    evaluation_id: str
    protocol_id: str
    split: str
    arm: str
    metric_name: str
    direction: str
    value: float | None
    n_fit: int
    n_dev: int
    metric_scope: str | None = None
    units: str | None = None
    value_bounds: tuple[float, float] | None = None
    status: str = "complete"
    costs: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("candidate_id", "evaluation_id", "protocol_id", "split", "arm", "metric_name"):
            _nonempty(getattr(self, name), name)
        for name in ("metric_scope", "units"):
            if getattr(self, name) is not None:
                _nonempty(getattr(self, name), name)
        if self.direction not in {"minimize", "maximize"}:
            raise ValueError("Metric direction must be minimize or maximize")
        if self.status not in {"complete", "failed", "interrupted"}:
            raise ValueError("Unknown evaluation status")
        if self.value is not None and (type(self.value) not in (int, float) or not math.isfinite(self.value)):
            raise ValueError("Metric value must be a finite number")
        if self.status == "complete" and self.value is None:
            raise ValueError("Completed evaluations need a named metric value")
        if self.value_bounds is not None:
            bounds = tuple(self.value_bounds)
            if (len(bounds) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                    or bounds[0] >= bounds[1]):
                raise ValueError("Metric value_bounds must be finite increasing lower/upper limits")
            if self.value is not None and not bounds[0] <= self.value <= bounds[1]:
                raise ValueError("Metric value is outside its declared bounds")
            object.__setattr__(self, "value_bounds", bounds)
        if type(self.n_fit) is not int or type(self.n_dev) is not int or min(self.n_fit, self.n_dev) < 0:
            raise ValueError("Sample counts must be nonnegative integers")
        if not isinstance(self.costs, Mapping) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                     for v in self.costs.values()):
            raise ValueError("Costs must be finite nonnegative numbers")
        object.__setattr__(self, "costs", _freeze(self.costs))

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self)

    def controller_view(self) -> dict[str, Any]:
        return {name: plain(getattr(self, name)) for name in (
            "candidate_id", "evaluation_id", "protocol_id", "split", "arm", "metric_name",
            "direction", "value", "n_fit", "n_dev", "metric_scope", "units", "value_bounds", "status", "costs")}

    def matches(self, other: "MetricEvidence") -> bool:
        return isinstance(other, MetricEvidence) and all(getattr(self, name) == getattr(other, name) for name in (
            "protocol_id", "split", "arm", "n_fit", "n_dev", "metric_name", "direction",
            "metric_scope", "units", "value_bounds"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MetricEvidence":
        return cls(**dict(value))


OutcomeEvidence = EvaluationEvidence | MetricEvidence


def evaluation_evidence_from_dict(value: Mapping[str, Any]) -> OutcomeEvidence:
    """Read saved legacy or opt-in evidence without changing either schema."""
    if "metric_name" in value:
        return MetricEvidence.from_dict(value)
    return EvaluationEvidence.from_dict(value)


@dataclass(frozen=True)
class QualificationEvidence:
    candidate_id: str
    valid: bool
    contrast_supported: bool
    checks: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    technical_failure: bool = False
    actual_difference: str = ""
    collateral_changes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "candidate_id")
        for name in ("valid", "contrast_supported", "technical_failure"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("checks", "issues", "collateral_changes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "QualificationEvidence":
        return cls(**dict(value))


@dataclass(frozen=True)
class DecisionRecord:
    opportunity: int
    incumbent_id: str
    challenger_id: str | None
    disposition: str
    proposal_id: str | None
    paired_gain: float | None = None
    explanation: str = ""
    unresolved: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    decision_id: str = field(init=False)

    def __post_init__(self) -> None:
        if self.disposition not in {"adopt", "retain", "invalid", "abandon", "stop", "reuse"}:
            raise ValueError("Unknown decision disposition")
        for name in ("unresolved", "evidence_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        payload = {f.name: plain(getattr(self, f.name)) for f in fields(self) if f.init}
        object.__setattr__(self, "decision_id", content_hash(payload))

    def to_dict(self) -> dict[str, Any]:
        return _record_dict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionRecord":
        data = dict(value)
        claimed = data.pop("decision_id", None)
        result = cls(**data)
        if claimed is not None and claimed != result.decision_id:
            raise ValueError("Decision content hash mismatch")
        return result


def _write_immutable(path: Path, payload: Mapping[str, Any]) -> None:
    text = canonical_json(payload) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if canonical_json(json.loads(path.read_text(encoding="utf-8"))) != text.rstrip("\n"):
            raise ValueError(f"Refusing to overwrite immutable record: {path}")
        return
    # Do not repeat the 64-character identity in the temporary basename; nested
    # Windows study paths otherwise exceed MAX_PATH before the final file does.
    temporary = path.with_name(f".semantic-{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            # fsync also makes the completed boundary durable before callbacks.
            import os
            os.fsync(stream.fileno())
        # Same-directory rename atomically publishes the complete file. This is
        # deliberately a one-writer store; Windows rename also refuses an
        # existing destination. Hard links are unavailable in the app sandbox.
        if path.exists():
            raise ValueError(f"Concurrent immutable record writer: {path}")
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


class StageStore:
    """One-writer append-only checkpoint chain; completed records never change.

    Callbacks must not write to this directory.  An interrupted callback is
    recorded as in-flight; it is not evidence that the underlying job finished.
    """

    def __init__(self, root: str | Path, manifest: Mapping[str, Any]):
        self.root = Path(root)
        self.manifest = _freeze({"schema_version": SCHEMA_VERSION, **plain(manifest)})
        _write_immutable(self.root / "manifest.json", self.manifest)

    def write_record(self, kind: str, identity: str, value: Mapping[str, Any]) -> Path:
        if not _NAME.fullmatch(kind) or not _NAME.fullmatch(identity):
            raise ValueError("Record kind/identity must be a safe filename")
        path = self.root / kind / f"{identity}.json"
        _write_immutable(path, value)
        return path

    def read_record(self, kind: str, identity: str) -> dict[str, Any]:
        if not _NAME.fullmatch(kind) or not _NAME.fullmatch(identity):
            raise ValueError("Record kind/identity must be a safe filename")
        return json.loads((self.root / kind / f"{identity}.json").read_text(encoding="utf-8"))

    def checkpoints(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        previous = None
        for index, path in enumerate(sorted((self.root / "checkpoints").glob("*.json")), 1):
            record = json.loads(path.read_text(encoding="utf-8"))
            claimed = record.pop("checkpoint_id")
            if (record["sequence"] != index or record["previous_id"] != previous
                    or content_hash(record) != claimed):
                raise ValueError(f"Checkpoint chain mismatch: {path}")
            record["checkpoint_id"] = claimed
            result.append(record)
            previous = claimed
        return result

    def load_state(self) -> dict[str, Any] | None:
        records = self.checkpoints()
        return records[-1]["state"] if records else None

    def checkpoint(self, state: Mapping[str, Any], stage: str,
                   event: Mapping[str, Any] | None = None) -> None:
        records = self.checkpoints()
        payload = {"sequence": len(records) + 1,
                   "previous_id": records[-1]["checkpoint_id"] if records else None,
                   "recorded_at": datetime.now(timezone.utc).isoformat(),
                   "stage": stage, "event": plain(event or {}), "state": plain(state)}
        payload["checkpoint_id"] = content_hash(payload)
        self.write_record("checkpoints", f"{len(records) + 1:06d}", payload)

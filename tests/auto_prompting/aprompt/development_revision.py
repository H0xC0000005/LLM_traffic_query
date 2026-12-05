"""API-neutral bounded module-3 controller, independent of module 2.

Only the proposer/assessor see aggregate task outcomes.  Generation, repair and
observation callbacks receive feature-side requests.  No learner or API is
imported here; adapters own those side effects and their detailed cost records.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Protocol

from .semantic_study_state import (
    CandidateArtifact, DecisionRecord, EvaluationEvidence, FeatureEvidence, MetricEvidence, OutcomeEvidence,
    ModuleFlags, QualificationEvidence, StageStore, content_hash, plain, evaluation_evidence_from_dict,
)


LIMITATION = (
    "This aggregate comparison concerns the tested complete representation under "
    "one recorded protocol. It does not identify a unique cause, establish a "
    "topic-wide effect, statistical significance, or generalization."
)


@dataclass(frozen=True)
class RevisionPolicy:
    max_opportunities: int = 2
    max_probes_per_opportunity: int = 2
    max_technical_repairs: int = 1
    tie_tolerance: float = 0.000001
    metric_name: str | None = None
    direction: str | None = None

    def __post_init__(self) -> None:
        for name, ceiling in (("max_opportunities", 2), ("max_probes_per_opportunity", 2),
                              ("max_technical_repairs", 1)):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= ceiling:
                raise ValueError(f"{name} must be between 0 and {ceiling}")
        if not math.isfinite(self.tie_tolerance) or self.tie_tolerance != 0.000001:
            if self.metric_name is None:
                raise ValueError("The frozen adoption tolerance is 0.000001 absolute RMSLE")
            raise ValueError("The frozen adoption tolerance is 0.000001 absolute named metric units")
        if (self.metric_name is None) != (self.direction is None):
            raise ValueError("Opt-in policy requires both metric_name and direction")
        if self.metric_name is not None:
            if not isinstance(self.metric_name, str) or not self.metric_name.strip():
                raise ValueError("Policy metric_name must be nonempty")
            if self.direction not in {"minimize", "maximize"}:
                raise ValueError("Policy direction must be minimize or maximize")

    def to_dict(self) -> dict[str, Any]:
        result = {name: getattr(self, name) for name in (
            "max_opportunities", "max_probes_per_opportunity", "max_technical_repairs", "tie_tolerance")}
        if self.metric_name is not None:
            result.update(metric_name=self.metric_name, direction=self.direction)
        return result


@dataclass(frozen=True)
class ProbeRequest:
    question: str
    fields: tuple[str, ...]
    max_rows: int = 256
    max_seconds: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(self.fields))
        if not self.question.strip() or not self.fields:
            raise ValueError("A probe needs a question and named admitted feature fields")
        if type(self.max_rows) is not int or not 1 <= self.max_rows <= 4096:
            raise ValueError("A probe must bound max_rows to 1..4096")
        if not math.isfinite(self.max_seconds) or not 0 < self.max_seconds <= 60:
            raise ValueError("A probe must bound max_seconds to (0,60]")
        forbidden = {"target", "targets", "label", "labels", "meter_reading", "prediction",
                     "predictions", "residual", "residuals", "gradient", "gradients"}
        if any(name.lower() in forbidden for name in self.fields):
            raise ValueError("Probes cannot request learner targets or outcomes")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class RevisionProposal:
    action: str = "propose"
    concern: str = ""
    hypothesis: str = ""
    competing_explanations: tuple[str, ...] = ()
    intervention: str = ""
    controls: tuple[str, ...] = ()
    gain_warrants: str = ""
    no_gain_warrants: str = ""
    scope: str = "collection"
    probes: tuple[ProbeRequest, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        for name in ("competing_explanations", "controls"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "probes", tuple(
            p if isinstance(p, ProbeRequest) else ProbeRequest(**p) for p in self.probes))
        if self.action not in {"propose", "retain", "stop"}:
            raise ValueError("Proposal action must be propose, retain or stop")
        if self.scope not in {"measurement", "relationship", "topic", "collection"}:
            raise ValueError("Unknown intervention scope")
        if self.action == "propose":
            for name in ("concern", "hypothesis", "intervention", "gain_warrants", "no_gain_warrants"):
                if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                    raise ValueError(f"A prospective proposal needs {name}")
            if not self.competing_explanations or not self.controls:
                raise ValueError("A prospective proposal needs competing explanations and controls")
        elif not self.reason.strip():
            raise ValueError("Retain/stop needs an explicit reason")
        if self.action != "propose" and self.probes:
            raise ValueError("Retain/stop cannot silently request more evidence")

    @property
    def proposal_id(self) -> str:
        return content_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}

    def generation_view(self) -> dict[str, Any]:
        # No development numbers or retrospective warrants are forwarded to
        # ordinary synthesis. This remains an outcome-guided overall workflow.
        return {name: plain(getattr(self, name)) for name in (
            "concern", "hypothesis", "competing_explanations", "intervention", "controls", "scope")}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RevisionProposal":
        return cls(**dict(value))


@dataclass(frozen=True)
class RevisionRequest:
    incumbent: CandidateArtifact
    outcome: OutcomeEvidence
    feature_evidence: tuple[FeatureEvidence, ...]
    history: tuple[Mapping[str, Any], ...]
    opportunity: int
    remaining_opportunities: int

    def to_dict(self) -> dict[str, Any]:
        return {"incumbent": self.incumbent.construction_view(),
                "development_feedback": self.outcome.controller_view(),
                "feature_evidence_candidate_id": self.incumbent.candidate_id,
                "feature_evidence": [e.feature_view() for e in self.feature_evidence],
                "history": plain(self.history), "opportunity": self.opportunity,
                "remaining_opportunities": self.remaining_opportunities,
                "interpretation_limit": LIMITATION}


@dataclass(frozen=True)
class GenerationRequest:
    incumbent: CandidateArtifact
    proposal: RevisionProposal
    feature_evidence: tuple[FeatureEvidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"incumbent": self.incumbent.construction_view(),
                "construction_request": self.proposal.generation_view(),
                "feature_evidence_candidate_id": self.incumbent.candidate_id,
                "feature_evidence": [e.feature_view() for e in self.feature_evidence]}


@dataclass(frozen=True)
class TechnicalRepairRequest:
    generation: GenerationRequest
    candidate: CandidateArtifact | None
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**self.generation.to_dict(),
                "candidate": self.candidate.construction_view() if self.candidate else None,
                "technical_issues": list(self.issues),
                "instruction": "Repair execution only; preserve the prospectively stated intervention."}


@dataclass(frozen=True)
class OutcomeAssessment:
    interpretation: str
    unresolved: tuple[str, ...] = ()
    next_action: str = "continue"
    unique_cause_established: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "unresolved", tuple(self.unresolved))
        if self.next_action not in {"continue", "stop"}:
            raise ValueError("Assessment may continue or stop")
        if self.unique_cause_established is not False:
            raise ValueError("An aggregate score does not establish a unique cause")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class AssessmentRequest:
    proposal: RevisionProposal
    qualification: QualificationEvidence
    incumbent: OutcomeEvidence
    challenger: OutcomeEvidence
    disposition: str
    paired_gain: float

    def to_dict(self) -> dict[str, Any]:
        return {"prospective_proposal": self.proposal.to_dict(),
                "qualification": self.qualification.to_dict(),
                "incumbent": self.incumbent.controller_view(),
                "challenger": self.challenger.controller_view(),
                "disposition": self.disposition, "paired_gain": self.paired_gain,
                "interpretation_limit": LIMITATION}


class Proposer(Protocol):
    def __call__(self, request: RevisionRequest) -> RevisionProposal: ...


class Generator(Protocol):
    def __call__(self, request: GenerationRequest) -> CandidateArtifact: ...


@dataclass(frozen=True)
class RevisionResult:
    selected: CandidateArtifact
    outcome: OutcomeEvidence | None
    decisions: tuple[DecisionRecord, ...]
    stopped_reason: str
    output_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {"selected_id": self.selected.candidate_id,
                "outcome": self.outcome.controller_view() if self.outcome else None,
                "decisions": [d.to_dict() for d in self.decisions],
                "stopped_reason": self.stopped_reason, "output_dir": self.output_dir}


class IncompleteEvaluationError(RuntimeError):
    """An in-flight fit needs external recovery; the controller never restarts it."""


class RevisionController:
    """Persist each prospective question before materialization and evaluation.

    A failed/invalid/abandoned proposal consumes an opportunity. Ordinary
    exceptions are recorded; process interruption leaves a recoverable boundary.
    Only an explicit recovery callback may recover an interrupted evaluation;
    this controller never assumes that an unfinished learner can resume.
    """

    def __init__(
        self, output_dir: str | Path, *, proposer: Proposer, generator: Generator,
        qualifier: Callable[[CandidateArtifact, RevisionProposal], QualificationEvidence],
        evaluator: Callable[[CandidateArtifact], OutcomeEvidence],
        flags: ModuleFlags = ModuleFlags(development_revision=True),
        policy: RevisionPolicy = RevisionPolicy(),
        probe: Callable[[ProbeRequest, CandidateArtifact], FeatureEvidence] | None = None,
        repair: Callable[[TechnicalRepairRequest], CandidateArtifact] | None = None,
        assessor: Callable[[AssessmentRequest], OutcomeAssessment] | None = None,
        reuse_validator: Callable[[CandidateArtifact, CandidateArtifact, OutcomeEvidence], bool] | None = None,
        evaluation_recovery: Callable[[CandidateArtifact], OutcomeEvidence | None] | None = None,
        feature_evidence_provider: Callable[[CandidateArtifact], tuple[FeatureEvidence, ...]] | None = None,
        protocol_manifest: Mapping[str, Any] | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.proposer, self.generator = proposer, generator
        self.qualifier, self.evaluator = qualifier, evaluator
        self.flags, self.policy = flags, policy
        self.probe, self.repair, self.assessor = probe, repair, assessor
        self.reuse_validator = reuse_validator
        self.evaluation_recovery = evaluation_recovery
        self.feature_evidence_provider = feature_evidence_provider
        self.protocol_manifest = dict(protocol_manifest or {})
        self.store: StageStore | None = None

    def run(self, initial: CandidateArtifact, initial_evidence: OutcomeEvidence | None = None,
            feature_evidence: tuple[FeatureEvidence, ...] = ()) -> RevisionResult:
        if not self.flags.development_revision:
            # Disabled modules perform no API, probe, generator or learner call.
            return RevisionResult(initial, initial_evidence, (), "development_revision_disabled",
                                  str(self.output_dir))
        manifest = {
            "module_flags": self.flags.to_dict(), "policy": self.policy.to_dict(),
            "initial_candidate_id": initial.candidate_id,
            "feature_evidence_ids": [e.evidence_id for e in feature_evidence],
            "feature_evidence_provider_enabled": self.feature_evidence_provider is not None,
            "protocol": self.protocol_manifest,
            "implementation_hashes": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                      for name in ("development_revision.py", "semantic_study_state.py")},
        }
        # Completed historical results are read-only evidence, not execution of
        # this implementation. All supplied scientific inputs must still match.
        # A pending old-code stage never receives this hash exemption.
        existing_path = self.output_dir / "manifest.json"
        if existing_path.is_file():
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            expected_inputs = {key: value for key, value in manifest.items() if key != "implementation_hashes"}
            prior_inputs = {key: value for key, value in existing.items()
                            if key not in {"implementation_hashes", "schema_version"}}
            if prior_inputs == plain(expected_inputs):
                previous_store = StageStore(self.output_dir, existing)
                previous_state = previous_store.load_state()
                if previous_state is not None and previous_state["done"]:
                    self.store = previous_store
                    saved_initial = self._candidate(initial.candidate_id)
                    if saved_initial.to_dict() != initial.to_dict():
                        raise ValueError("Historical replay initial candidate differs from its frozen record")
                    for item in feature_evidence:
                        if self.store.read_record("feature_evidence", item.evidence_id) != item.to_dict():
                            raise ValueError("Historical replay feature evidence differs from its frozen record")
                    frozen_initial_outcome = self._outcome(previous_state["initial_evaluation_id"])
                    self._validate_outcome(saved_initial, frozen_initial_outcome, complete=True)
                    if initial_evidence is not None:
                        self._validate_outcome(initial, initial_evidence, complete=True)
                        if frozen_initial_outcome.to_dict() != initial_evidence.to_dict():
                            raise ValueError("Supplied initial evaluation differs from the recorded immutable evidence")
                    self._validate_policy_objective(self._outcome(previous_state["incumbent_evaluation"]))
                    return self._result(previous_state)
        self.store = StageStore(self.output_dir, manifest)
        self._save_candidate(initial)
        for item in feature_evidence:
            self.store.write_record("feature_evidence", item.evidence_id, item.to_dict())
        state = self.store.load_state()
        if state is None:
            state = {"initial_id": initial.candidate_id, "incumbent_id": initial.candidate_id,
                     "incumbent_evaluation": None, "opportunities": [], "decisions": [],
                     "done": False, "stopped_reason": "", "initial_evaluation_inflight": False,
                     "initial_evaluation_id": None}
            self._save(state, "initialized")
        if initial_evidence is not None and state["initial_evaluation_id"] is not None:
            self._validate_outcome(initial, initial_evidence, complete=True)
            if self._outcome(state["initial_evaluation_id"]).to_dict() != initial_evidence.to_dict():
                raise ValueError("Supplied initial evaluation differs from the recorded immutable evidence")
        if state["done"]:
            return self._result(state)
        if state["incumbent_evaluation"] is None:
            if initial_evidence is not None:
                outcome = initial_evidence
            elif state["initial_evaluation_inflight"]:
                outcome = self._recover(initial)
            else:
                state["initial_evaluation_inflight"] = True
                self._save(state, "initial_evaluation_started")
                outcome = self.evaluator(initial)
            self._validate_outcome(initial, outcome, complete=True)
            self._save_outcome(outcome)
            state["incumbent_evaluation"] = outcome.evaluation_id
            state["initial_evaluation_id"] = outcome.evaluation_id
            state["initial_evaluation_inflight"] = False
            self._save(state, "initial_evaluation_completed")
        while not state["done"]:
            episodes = state["opportunities"]
            if episodes and episodes[-1]["phase"] != "decided":
                episode = episodes[-1]
            elif len(episodes) < self.policy.max_opportunities:
                episode = {"opportunity": len(episodes) + 1, "phase": "reserved",
                           "incumbent_id": state["incumbent_id"], "proposal": None,
                           "candidate_id": None, "qualification": None, "evaluation_id": None,
                           "probes": [], "repairs": 0, "attempts": [],
                           "feature_evidence_ids": [], "feature_evidence_candidate_id": None}
                episodes.append(episode)
                self._save(state, "opportunity_reserved")
            else:
                self._finish(state, "opportunity_allowance_exhausted")
                break
            self._episode(state, episode, feature_evidence)
        return self._result(state)

    def _episode(self, state: dict[str, Any], ep: dict[str, Any],
                 supplied: tuple[FeatureEvidence, ...]) -> None:
        assert self.store is not None
        incumbent = self._candidate(ep["incumbent_id"])
        outcome = self._outcome(state["incumbent_evaluation"])
        if ep["phase"] in {"refreshing_feature_evidence", "proposing", "probing", "generating", "repairing", "qualifying"}:
            # There is no completed callback result at this boundary. Repeating
            # generation could hide extra proposals/API costs, so consume it.
            self._decide(state, ep, "abandon", "Interrupted feature-side attempt; no replacement proposal.")
            return
        if ep["phase"] == "reserved":
            ep["phase"] = "refreshing_feature_evidence"
            self._save(state, "feature_evidence_refresh_started")
            try:
                current = self.feature_evidence_provider(incumbent) if self.feature_evidence_provider else supplied
                if not isinstance(current, tuple) or any(not isinstance(item, FeatureEvidence) for item in current):
                    raise TypeError("Feature-evidence provider must return a tuple of restricted FeatureEvidence")
                identities = []
                for item in current:
                    for key in ("candidate_id", "source_candidate_id"):
                        if key in item.provenance and item.provenance[key] != incumbent.candidate_id:
                            raise ValueError("Feature evidence identifies a different candidate than this incumbent")
                    if item.evidence_id not in identities:
                        self.store.write_record("feature_evidence", item.evidence_id, item.to_dict())
                        identities.append(item.evidence_id)
                ep["feature_evidence_ids"] = identities
                ep["feature_evidence_candidate_id"] = incumbent.candidate_id
                ep["phase"] = "evidence_ready"
                self._save(state, "proposal_feature_evidence_frozen")
            except Exception as error:
                self._attempt(ep, "feature_evidence", error)
                self._decide(state, ep, "invalid", f"Feature evidence refresh failed: {type(error).__name__}: {error}")
                return
        if ep["phase"] == "evidence_ready":
            ep["phase"] = "proposing"
            self._save(state, "proposal_started")
            request = RevisionRequest(incumbent, outcome, self._episode_evidence(ep), self._history(state),
                                      ep["opportunity"], self.policy.max_opportunities - ep["opportunity"])
            try:
                proposal = self.proposer(request)
                if not isinstance(proposal, RevisionProposal):
                    raise TypeError("Proposer must return RevisionProposal")
                if len(proposal.probes) > self.policy.max_probes_per_opportunity:
                    raise ValueError("Proposal exceeds its bounded probe allowance")
                ep["proposal"] = proposal.to_dict()
                self.store.write_record("proposals", proposal.proposal_id, proposal.to_dict())
                ep["phase"] = "proposed"
                self._save(state, "prospective_hypothesis_frozen")
            except Exception as error:
                self._attempt(ep, "proposal", error)
                self._decide(state, ep, "invalid", f"Invalid proposal: {type(error).__name__}: {error}")
                return
        proposal = RevisionProposal.from_dict(ep["proposal"])
        if proposal.action in {"stop", "retain"}:
            self._decide(state, ep, "stop" if proposal.action == "stop" else "retain", proposal.reason)
            self._finish(state, "proposer_" + proposal.action)
            return
        if ep["phase"] == "proposed":
            for index in range(len(ep["probes"]), len(proposal.probes)):
                ep["phase"] = "probing"
                self._save(state, "probe_started", {"probe_index": index})
                try:
                    if self.probe is None:
                        raise ValueError("Proposal requests a probe but no admitted probe adapter exists")
                    evidence = self.probe(proposal.probes[index], incumbent)
                    if not isinstance(evidence, FeatureEvidence):
                        raise TypeError("Probe must return restricted FeatureEvidence")
                    self.store.write_record("feature_evidence", evidence.evidence_id, evidence.to_dict())
                    ep["probes"].append(evidence.evidence_id)
                    ep["phase"] = "proposed"
                    self._save(state, "probe_completed")
                except Exception as error:
                    self._attempt(ep, "probe", error)
                    self._decide(state, ep, "invalid", f"Bounded observation failed: {error}")
                    return
            observations = self._episode_evidence(ep) + tuple(FeatureEvidence.from_dict(
                self.store.read_record("feature_evidence", identity)) for identity in ep["probes"])
            request = GenerationRequest(incumbent, proposal, observations)
            ep["phase"] = "generating"
            self._save(state, "generation_started")
            try:
                candidate = self.generator(request)
                self._validate_candidate(incumbent, candidate)
            except Exception as error:
                self._attempt(ep, "generation", error)
                candidate = self._repair_candidate(state, ep, request, None, (str(error),))
                if candidate is None:
                    self._decide(state, ep, "invalid", f"Candidate materialization failed: {error}")
                    return
            self._save_candidate(candidate)
            ep["candidate_id"] = candidate.candidate_id
            ep["phase"] = "materialized"
            self._save(state, "candidate_frozen")
        candidate = self._candidate(ep["candidate_id"])
        if ep["phase"] == "materialized":
            ep["phase"] = "qualifying"
            self._save(state, "qualification_started")
            try:
                qualification = self.qualifier(candidate, proposal)
                self._validate_qualification(candidate, qualification)
            except Exception as error:
                self._attempt(ep, "qualification", error)
                qualification = QualificationEvidence(candidate.candidate_id, False, False,
                                                       issues=(str(error),), technical_failure=True)
            self.store.write_record("qualifications", content_hash(qualification.to_dict()), qualification.to_dict())
            ep["attempts"].append({"stage": "qualification", "candidate_id": candidate.candidate_id,
                                   "qualification_id": content_hash(qualification.to_dict())})
            if not qualification.valid and qualification.technical_failure:
                observations = self._episode_evidence(ep) + tuple(FeatureEvidence.from_dict(
                    self.store.read_record("feature_evidence", identity)) for identity in ep["probes"])
                request = GenerationRequest(incumbent, proposal, observations)
                repaired = self._repair_candidate(state, ep, request, candidate, qualification.issues)
                if repaired is not None:
                    candidate = repaired
                    self._save_candidate(candidate)
                    ep["candidate_id"] = candidate.candidate_id
                    ep["phase"] = "qualifying"
                    self._save(state, "repaired_candidate_frozen")
                    try:
                        qualification = self.qualifier(candidate, proposal)
                        self._validate_qualification(candidate, qualification)
                    except Exception as error:
                        self._attempt(ep, "repair_qualification", error)
                        qualification = QualificationEvidence(candidate.candidate_id, False, False,
                                                               issues=(str(error),), technical_failure=True)
            ep["qualification"] = qualification.to_dict()
            self.store.write_record("qualifications", content_hash(qualification.to_dict()), qualification.to_dict())
            ep["phase"] = "qualified"
            self._save(state, "qualification_completed")
            if not qualification.valid or not qualification.contrast_supported:
                self._decide(state, ep, "invalid", "Candidate failed validity or the prospectively stated contrast.")
                return
        if ep["phase"] == "qualified":
            unchanged = candidate.transformation_id == incumbent.transformation_id
            reusable = candidate.candidate_id == incumbent.candidate_id
            if unchanged and not reusable and self.reuse_validator is not None:
                reusable = self.reuse_validator(incumbent, candidate, outcome)
            if unchanged and reusable:
                # No new fit. A different candidate identity additionally needs
                # task-side fitted-state/data/protocol equivalence validation.
                self._decide(state, ep, "reuse", "Complete transformation unchanged; incumbent evaluation retained.",
                             gain=0.0, evidence_ids=(outcome.evaluation_id,))
                return
            ep["phase"] = "evaluating"
            self._save(state, "evaluation_started")
            try:
                challenger_outcome = self.evaluator(candidate)
            except Exception as error:
                self._attempt(ep, "evaluation", error)
                self._decide(state, ep, "abandon", f"Evaluation failed without an automatic fit retry: {error}")
                return
            self._record_evaluation(state, ep, candidate, challenger_outcome)
        elif ep["phase"] == "evaluating":
            self._record_evaluation(state, ep, candidate, self._recover(candidate))
        if ep["phase"] == "evaluated":
            challenger_outcome = self._outcome(ep["evaluation_id"])
            if challenger_outcome.status != "complete":
                self._decide(state, ep, "abandon", "No complete development result; incumbent retained.",
                             evidence_ids=(outcome.evaluation_id, challenger_outcome.evaluation_id))
                return
            if not outcome.matches(challenger_outcome):
                mismatch = ("Development protocol/arm/split/sample counts differ; no comparison."
                            if self.policy.metric_name is None else
                            "Evaluation protocol/arm/split/sample counts or metric scope/units/bounds differ; no comparison.")
                self._decide(state, ep, "invalid", mismatch,
                             evidence_ids=(outcome.evaluation_id, challenger_outcome.evaluation_id))
                return
            gain = (outcome.value - challenger_outcome.value if outcome.direction == "minimize"
                    else challenger_outcome.value - outcome.value)
            # Compare scores directly to the shifted boundary so an exactly
            # threshold-sized change is not adopted due to subtraction roundoff.
            improved = (challenger_outcome.value < outcome.value - self.policy.tie_tolerance
                        if outcome.direction == "minimize"
                        else challenger_outcome.value > outcome.value + self.policy.tie_tolerance)
            disposition = "adopt" if improved else "retain"
            qualification = QualificationEvidence.from_dict(ep["qualification"])
            if self.policy.metric_name is None:
                interpretation = ("Lower RMSLE supports adopting this tested complete representation."
                                  if disposition == "adopt" else
                                  "The complete challenger did not clear the fixed RMSLE improvement tolerance.")
            else:
                interpretation = (("Lower " if outcome.direction == "minimize" else "Higher ") + outcome.metric_name
                                  + " supports adopting this tested complete representation."
                                  if disposition == "adopt" else
                                  "The complete challenger did not clear the fixed " + outcome.metric_name + " improvement tolerance.")
            assessment = OutcomeAssessment(interpretation, ("Untested competing explanations remain unresolved.",))
            if self.assessor is not None:
                # The numerical rule is external to the LLM and cannot be
                # overridden by a fluent explanation or changed threshold.
                ep["phase"] = "assessing"
                self._save(state, "assessment_started")
                try:
                    assessed = self.assessor(AssessmentRequest(proposal, qualification, outcome,
                                                              challenger_outcome, disposition, gain))
                    if not isinstance(assessed, OutcomeAssessment):
                        raise TypeError("Assessor must return OutcomeAssessment")
                    assessment = assessed
                except Exception as error:
                    self._attempt(ep, "assessment", error)
                ep["phase"] = "evaluated"
            ep["assessment"] = assessment.to_dict()
            self._decide(state, ep, disposition, assessment.interpretation + " " + LIMITATION,
                         gain=gain, unresolved=assessment.unresolved,
                         evidence_ids=(outcome.evaluation_id, challenger_outcome.evaluation_id))
        elif ep["phase"] == "assessing":
            # Scored evidence is complete; avoid repeating an interrupted API
            # assessment and apply the same deterministic numerical decision.
            ep["phase"] = "evaluated"
            original_assessor = self.assessor
            self.assessor = None
            try:
                self._episode(state, ep, supplied)
            finally:
                self.assessor = original_assessor

    def _repair_candidate(self, state: dict[str, Any], ep: dict[str, Any], request: GenerationRequest,
                          candidate: CandidateArtifact | None, issues: tuple[str, ...]) -> CandidateArtifact | None:
        if self.repair is None or ep["repairs"] >= self.policy.max_technical_repairs:
            return None
        ep["repairs"] += 1
        ep["phase"] = "repairing"
        self._save(state, "technical_repair_started", {"issues": list(issues)})
        try:
            result = self.repair(TechnicalRepairRequest(request, candidate, tuple(issues)))
            self._validate_candidate(request.incumbent, result)
            return result
        except Exception as error:
            self._attempt(ep, "technical_repair", error)
            return None

    @staticmethod
    def _validate_candidate(incumbent: CandidateArtifact, candidate: CandidateArtifact) -> None:
        if not isinstance(candidate, CandidateArtifact):
            raise TypeError("Generator must return CandidateArtifact")
        if (candidate.task_id, candidate.profile_id) != (incumbent.task_id, incumbent.profile_id):
            raise ValueError("Candidate changed the agreed task/profile contract")
        if candidate.parent_id not in {incumbent.candidate_id, None} and candidate.candidate_id != incumbent.candidate_id:
            raise ValueError("Candidate parent does not match this opportunity's incumbent")

    @staticmethod
    def _validate_qualification(candidate: CandidateArtifact, evidence: QualificationEvidence) -> None:
        if not isinstance(evidence, QualificationEvidence) or evidence.candidate_id != candidate.candidate_id:
            raise ValueError("Qualification must identify the actual frozen candidate")

    def _validate_policy_objective(self, evidence: OutcomeEvidence) -> None:
        if self.policy.metric_name is None:
            if not isinstance(evidence, EvaluationEvidence):
                raise ValueError("Legacy energy policy requires EvaluationEvidence with RMSLE")
        elif (not isinstance(evidence, MetricEvidence) or evidence.metric_name != self.policy.metric_name
              or evidence.direction != self.policy.direction):
            raise ValueError("Named metric evidence differs from the opted-in policy objective")

    def _validate_outcome(self, candidate: CandidateArtifact, evidence: OutcomeEvidence, *, complete: bool = False) -> None:
        if not isinstance(evidence, (EvaluationEvidence, MetricEvidence)) or evidence.candidate_id != candidate.candidate_id:
            raise ValueError("Evaluation must identify the actual frozen candidate")
        self._validate_policy_objective(evidence)
        if complete and evidence.status != "complete":
            raise ValueError("A complete incumbent result is required before outcome-guided proposals")

    def _record_evaluation(self, state: dict[str, Any], ep: dict[str, Any], candidate: CandidateArtifact,
                           evidence: OutcomeEvidence) -> None:
        try:
            self._validate_outcome(candidate, evidence)
        except Exception as error:
            self._attempt(ep, "evaluation_identity", error)
            self._decide(state, ep, "invalid", str(error))
            return
        self._save_outcome(evidence)
        ep["evaluation_id"] = evidence.evaluation_id
        ep["phase"] = "evaluated"
        self._save(state, "evaluation_completed")

    def _recover(self, candidate: CandidateArtifact) -> OutcomeEvidence:
        result = self.evaluation_recovery(candidate) if self.evaluation_recovery else None
        if result is None:
            raise IncompleteEvaluationError(
                "An evaluation was in flight. Supply evaluation_recovery backed by saved results; "
                "the controller will not silently restart learner training.")
        return result

    @staticmethod
    def _attempt(ep: dict[str, Any], stage: str, error: Exception) -> None:
        ep["attempts"].append({"stage": stage, "error_type": type(error).__name__, "error": str(error)})

    def _decide(self, state: dict[str, Any], ep: dict[str, Any], disposition: str, explanation: str,
                gain: float | None = None, unresolved: tuple[str, ...] = (), evidence_ids: tuple[str, ...] = ()) -> None:
        proposal_id = content_hash(ep["proposal"]) if ep["proposal"] else None
        decision = DecisionRecord(ep["opportunity"], ep["incumbent_id"], ep["candidate_id"],
                                  disposition, proposal_id, gain, explanation, unresolved, evidence_ids)
        assert self.store is not None
        self.store.write_record("decisions", decision.decision_id, decision.to_dict())
        state["decisions"].append(decision.to_dict())
        ep["phase"] = "decided"
        # Selection and stopping belong to the same completed decision boundary.
        # A process exit after this checkpoint cannot lose an adoption or stop.
        if disposition == "adopt":
            state["incumbent_id"] = ep["candidate_id"]
            state["incumbent_evaluation"] = ep["evaluation_id"]
        if ep.get("assessment", {}).get("next_action") == "stop":
            state["done"], state["stopped_reason"] = True, "assessor_stop"
        elif ep.get("proposal") and ep["proposal"]["action"] in {"retain", "stop"}:
            state["done"], state["stopped_reason"] = True, "proposer_" + ep["proposal"]["action"]
        self._save(state, "decision_completed")

    def _finish(self, state: dict[str, Any], reason: str) -> None:
        state["done"], state["stopped_reason"] = True, reason
        self._save(state, "study_completed")

    def _history(self, state: dict[str, Any]) -> tuple[Mapping[str, Any], ...]:
        result = []
        for ep in state["opportunities"]:
            if ep["phase"] != "decided":
                continue
            result.append({"prospective_proposal": ep["proposal"], "qualification": ep["qualification"],
                           "feature_evidence_candidate_id": ep["feature_evidence_candidate_id"],
                           "feature_evidence": [e.feature_view() for e in self._episode_evidence(ep)],
                           "decision": next(d for d in state["decisions"] if d["opportunity"] == ep["opportunity"]),
                           "assessment": ep.get("assessment"),
                           "development_feedback": self._outcome(ep["evaluation_id"]).controller_view()
                           if ep["evaluation_id"] else None})
        return tuple(result)

    def _episode_evidence(self, ep: Mapping[str, Any]) -> tuple[FeatureEvidence, ...]:
        assert self.store is not None
        return tuple(FeatureEvidence.from_dict(self.store.read_record("feature_evidence", identity))
                     for identity in ep["feature_evidence_ids"])

    def _save(self, state: Mapping[str, Any], stage: str, event: Mapping[str, Any] | None = None) -> None:
        assert self.store is not None
        self.store.checkpoint(state, stage, event)

    def _save_candidate(self, candidate: CandidateArtifact) -> None:
        assert self.store is not None
        self.store.write_record("candidates", candidate.candidate_id, candidate.to_dict())

    def _save_outcome(self, evidence: OutcomeEvidence) -> None:
        assert self.store is not None
        self.store.write_record("evaluations", evidence.evaluation_id, evidence.to_dict())

    def _candidate(self, identity: str) -> CandidateArtifact:
        assert self.store is not None
        return CandidateArtifact.from_dict(self.store.read_record("candidates", identity))

    def _outcome(self, identity: str) -> OutcomeEvidence:
        assert self.store is not None
        return evaluation_evidence_from_dict(self.store.read_record("evaluations", identity))

    def _result(self, state: dict[str, Any]) -> RevisionResult:
        return RevisionResult(self._candidate(state["incumbent_id"]),
                              self._outcome(state["incumbent_evaluation"]) if state["incumbent_evaluation"] else None,
                              tuple(DecisionRecord.from_dict(d) for d in state["decisions"]),
                              state["stopped_reason"], str(self.output_dir))

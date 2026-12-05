"""Independent, outcome-free construction from explicit semantic alternatives.

Two recorded roles form a contrast and then select from admitted observations.
The task runtime supplies ordinary realization and qualification. No revision
controller, outcome reader, learner or outcome history is imported or invoked.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .semantic_study_state import CandidateArtifact, FeatureEvidence, StageStore, canonical_json, content_hash, plain
from .contracts import ContractValidationError

ROOT = Path(__file__).resolve().parents[3]
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_CONTRAST_FIELDS = {"question", "why_consequential", "surplus_role", "alternatives", "evidence_question",
                    "probes", "existing_evidence_sufficient", "probe_justification", "question_preserved",
                    "preservation_rationale", "incoming_question_hash"}
_ALTERNATIVE_FIELDS = {"id", "meaning", "realization", "observation_requirements", "support_warrants", "limits"}
_SELECTION_FIELDS = {"action", "selected_ids", "reason", "realization_request", "support_warrants",
                     "remaining_uncertainty", "question_preserved", "preservation_rationale", "incoming_question_hash"}

CONTRAST_INSTRUCTION = """Form ONE consequential semantic construction contrast, without downstream outcomes.
Use only the supplied task/baseline meanings, complete incumbent and admitted observations.
Identify plausible surplus information beyond the baseline; avoid cosmetic renaming,
strawman alternatives, mandatory replacement, or copying an unavailable prior winner.
Describe at least TWO credible interpretations/relationships, their realizations and
different observation requirements. Explain what evidence could change the choice.
Topics, references and collection composition may change; no fixed width is required.
Numerical support cannot establish usefulness to a learner or certify physical truth.
Keep untested meanings and support limits explicit. Never request labels, predictions,
residuals, scores, rewards, feature importance, learner queries or outcome history.

When incoming_question is supplied, construct WITHIN its question, intervention and
controls. Preserve its hash and explain preservation. Do not replace it with a different
question. Alternatives concern credible realizations of that question. If it cannot
be preserved, say question_preserved: false; no changed question will be scored.

Use ZERO probes when existing evidence suffices. Otherwise request at most TWO necessary
probes, all prospectively specified now. Each has name/question/code/max_rows/max_seconds.
Code defines observe(frame, context), returning <=32 named real numeric pandas Series or
numpy arrays, each length1..max_rows<=4096. Imports may use pandas/numpy/math/calendar/
datetime/statistics/collections only. No files, network, environment, processes, clocks,
printing, eval/exec, private introspection or input mutation. The trusted service passes
only declared extractor covariates; full supplied target-free calendar/weather tables
are context['calendar'/'weather']. A context-wide aggregate must be broadcast or returned
as a small numeric array, never the entire >4096-row table. Only finite-value summaries
and counts return. max_seconds<=60 includes child startup/loading. No automatic retries.
The observation artifact is a stratified SUPPORT sample, NOT a cohort-frequency sample.
Counts/missingness/quantiles are conditional on that sample and its stage allocation.

Return YAML with EXACT fields:
question: <one meaningful construction question>
why_consequential: <why this choice matters>
surplus_role: <plausible information beyond admitted baseline meanings>
alternatives:
  - id: <unique short identifier>
    meaning: <credible interpretation/relationship>
    realization: <how it could be represented>
    observation_requirements: [<required admitted support>]
    support_warrants: <what support would establish, without claiming utility>
    limits: <remaining uncertainty, including interpretation limits>
evidence_question: <observation that could discriminate, or why existing evidence suffices>
probes: []
existing_evidence_sufficient: true | false
probe_justification: <why zero probes suffice or why each requested probe is necessary>
question_preserved: true | false
preservation_rationale: <account of scope/controls; standalone says no incoming question>
incoming_question_hash: <exact supplied hash, or empty string standalone>
"""

SELECTION_INSTRUCTION = """Select the warranted construction from the prospective alternatives and admitted
observations. You receive no task outcomes. Support is not usefulness or physical truth.
Connect the actual evidence to the predeclared distinction; do not infer population
prevalence from the stratified support sample. A failed probe is missing evidence,
not evidence that the proposed relationship is absent. Preserve uncertainty honestly.
If both alternatives remain supported, standalone may select for a declared prior
reason, retain complementary views, or retain the incumbent; do not claim a training
winner. Prefer a meaningful additional role beyond the baseline, not cosmetic change.

Actions: select (ONE alternative), both (>=2 complementary alternatives, standalone
only), retain (standalone incumbent), unresolved, reject, or passthrough (combined only).
For a combined incoming question, choose ONE realization to test, or passthrough to
REALIZE THE INCOMING REQUEST unchanged through ordinary realization. Passthrough NEVER
means returning the incumbent. Only reject/unresolved/unrealizable requests return it.
Do not silently change the incoming question or controls. Assert question_preserved
with a rationale and exact incoming hash. A false/mismatched claim blocks realization.
No inferred learner performance, new outcome query or further probe may be requested.

Return YAML with EXACT fields:
action: select | both | retain | unresolved | reject | passthrough
selected_ids: [<alternative ids; one for select, >=2 for both, otherwise empty>]
reason: <evidence-linked choice and honest support limits>
realization_request: <specific complete-collection change; empty for no-change actions>
support_warrants: <what observed support establishes, without a usefulness claim>
remaining_uncertainty: [<untested or unresolved explanations>]
question_preserved: true | false
preservation_rationale: <scope/controls account>
incoming_question_hash: <exact supplied hash, or empty string standalone>
"""


class ConstructionValidationError(ValueError):
    pass


class UnfinishedConstructionError(RuntimeError):
    pass


class ConstructionFailure(RuntimeError):
    """A completed technical failure, never a successful incumbent reuse."""

    def __init__(self, receipt):
        self._receipt_json = canonical_json(receipt)
        description = "Construction " + receipt["disposition"] + "; no qualified challenger was realized."
        details = receipt.get("safe_contract_issues", [])
        if details:
            description += " Static contract: " + "; ".join(details)
        super().__init__(description)

    @property
    def receipt(self):
        return json.loads(self._receipt_json)

    def to_dict(self):
        return self.receipt


def _safe_contract_issues(error):
    if isinstance(error, ContractValidationError) and getattr(error, "stage", None) in {"feature_plan", "expert_code"}:
        return tuple(error.safe_issues)
    return ()


def finalized_construction_receipt(runtime, name):
    """Project a completed episode to allowlisted status/identity metadata only.

    No exception text, traceback, raw observations, arbitrary plans, or private
    paths enter this receipt. Old completed records can be inspected without
    reinterpreting their pipeline as a successful unchanged transformation.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name in {".", ".."}:
        raise ConstructionValidationError("Construction episode needs a safe name")
    directory = Path(runtime.directory) / "construction" / name
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    state = StageStore(directory, manifest).load_state()
    if state is None or not state["complete"]:
        raise UnfinishedConstructionError("Construction has no completed boundary")
    disposition = state["disposition"]
    if disposition == "constructed":
        status, classification = "constructed", "constructed"
    elif disposition == "retain":
        status, classification = "retained", "legitimate_retention"
    elif disposition == "interpretation_only" and manifest.get("decision_policy"):
        status, classification = "retained", "interpretation_only"
    elif disposition in {"unresolved", "reject", "incoming_question_not_preserved", "construction_focus_not_preserved", "unsupported_realization"}:
        status, classification = "unresolved", "semantic_nonrealization"
    else:
        status, classification = "failed", "technical_failure"
    issues = []
    for attempt in state["attempts"]:
        if attempt.get("contract_stage") in {"feature_plan", "expert_code"}:
            for issue in attempt.get("safe_contract_issues", []):
                if issue not in issues:
                    issues.append(issue)
    return {"schema_version": "aprompt.construction_receipt.v1", "episode": name,
            "episode_id": content_hash(manifest), "manifest_sha256": _pin(manifest_path)["sha256"],
            "status": status, "classification": classification, "disposition": disposition,
            "incumbent_id": manifest["incumbent_id"], "candidate_id": state["candidate_id"],
            "selected_id": state["selected_id"], "incoming_question_hash": manifest["incoming_question_hash"],
            "selection_hash": content_hash(state["selection"]) if state["selection"] is not None else None,
            "probe_count": len(state["probes"]), "technical_repairs": state["repairs"],
            "api_request_count": len(state["api"]), "safe_contract_issues": issues}


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ConstructionValidationError("Missing nonempty text field: " + name)


def _strings(value, name):
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConstructionValidationError("Expected a string list: " + name)


def _safe_payload(value):
    # Same structural feedback boundary as other feature-side services.
    FeatureEvidence("observation", plain(value))


def _validate_contrast(value, incoming_hash, probe_validator=None):
    if not isinstance(value, dict) or set(value) != _CONTRAST_FIELDS:
        raise ConstructionValidationError("Contrast fields differ from the declared schema")
    _safe_payload(value)
    for name in ("question", "why_consequential", "surplus_role", "evidence_question", "probe_justification", "preservation_rationale"):
        _text(value[name], name)
    alternatives = value["alternatives"]
    if not isinstance(alternatives, list) or not 2 <= len(alternatives) <= 4:
        raise ConstructionValidationError("Supply two to four credible alternatives")
    for alternative in alternatives:
        if not isinstance(alternative, dict) or set(alternative) != _ALTERNATIVE_FIELDS:
            raise ConstructionValidationError("Alternative fields differ from the declared schema")
        for name in _ALTERNATIVE_FIELDS.difference({"observation_requirements"}):
            _text(alternative[name], name)
        if not _NAME.fullmatch(alternative["id"]):
            raise ConstructionValidationError("Invalid alternative identifier")
        _strings(alternative["observation_requirements"], "observation_requirements")
        if not alternative["observation_requirements"]:
            raise ConstructionValidationError("Alternatives need explicit observation requirements")
    if len({item["id"] for item in alternatives}) != len(alternatives) or len({item["meaning"].strip().lower() for item in alternatives}) != len(alternatives):
        raise ConstructionValidationError("Alternatives must have distinct identities and stated meanings")
    if type(value["existing_evidence_sufficient"]) is not bool or type(value["question_preserved"]) is not bool:
        raise ConstructionValidationError("Evidence sufficiency/question preservation must be booleans")
    if value["incoming_question_hash"] != incoming_hash:
        raise ConstructionValidationError("Incoming question hash changed")
    if not isinstance(value["probes"], list) or len(value["probes"]) > 2:
        raise ConstructionValidationError("At most two bounded observation probes are permitted")
    if value["existing_evidence_sufficient"] and value["probes"]:
        raise ConstructionValidationError("Do not query probes when existing evidence is sufficient")
    if probe_validator is None:
        from experiments.ashrae.semantic_probe import ProbeSpec
        probe_validator = ProbeSpec.from_dict
    probes = [probe_validator(item) for item in value["probes"]]
    if len({probe.name for probe in probes}) != len(probes):
        raise ConstructionValidationError("Probe names must be distinct")
    return value


def _validate_selection(value, contrast, incoming_hash):
    if not isinstance(value, dict) or set(value) != _SELECTION_FIELDS:
        raise ConstructionValidationError("Selection fields differ from the declared schema")
    _safe_payload(value)
    for name in ("reason", "support_warrants", "preservation_rationale"):
        _text(value[name], name)
    _strings(value["selected_ids"], "selected_ids")
    _strings(value["remaining_uncertainty"], "remaining_uncertainty")
    if value["action"] not in {"select", "both", "retain", "unresolved", "reject", "passthrough"}:
        raise ConstructionValidationError("Unknown construction action")
    choices = {alternative["id"] for alternative in contrast["alternatives"]}
    selected = value["selected_ids"]
    if len(selected) != len(set(selected)) or set(selected).difference(choices):
        raise ConstructionValidationError("Selection names an unknown or repeated alternative")
    if value["action"] == "select" and len(selected) != 1 or value["action"] == "both" and len(selected) < 2:
        raise ConstructionValidationError("Selection cardinality does not match its action")
    if value["action"] not in {"select", "both"} and selected:
        raise ConstructionValidationError("No-change/passthrough actions must not select alternative ids")
    if incoming_hash and value["action"] in {"both", "retain"}:
        raise ConstructionValidationError("Combined construction must choose one, realize passthrough, or explicitly reject/unresolve")
    if not incoming_hash and value["action"] == "passthrough":
        raise ConstructionValidationError("Standalone has no incoming request to pass through")
    if type(value["question_preserved"]) is not bool or value["incoming_question_hash"] != incoming_hash:
        raise ConstructionValidationError("Selection did not preserve the incoming question identity")
    if value["action"] in {"select", "both", "passthrough"}:
        _text(value["realization_request"], "realization_request")
    elif not isinstance(value["realization_request"], str):
        raise ConstructionValidationError("realization_request must be text, including empty for no-change")
    return value


def _pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _observation_projection(value):
    """Rename the harmless development-stage row-count label, not outcomes."""
    if isinstance(value, Mapping):
        return {(('development_observations' if key == 'score' else key)): _observation_projection(child)
                for key, child in value.items() if key != "strata"}
    if isinstance(value, list):
        return [_observation_projection(child) for child in value]
    return value


def _sources(config):
    observation = _pin(config["construction_observations"])
    manifest = _pin(config["construction_observation_manifest"])
    document = json.loads(Path(manifest["path"]).read_text(encoding="utf-8"))
    sample = document.get("sample", {})
    source_path = Path(sample.get("path", ""))
    source_path = source_path if source_path.is_absolute() else Path(manifest["path"]).parent / source_path
    if (document.get("schema_version") != "ashrae.semantic_observations.v1"
            or source_path.resolve() != Path(observation["path"])
            or sample.get("sha256") != observation["sha256"]
            or type(sample.get("rows")) is not int or not 1 <= sample["rows"] <= 4096):
        raise ConstructionValidationError("Observation artifact differs from its fixed target-free support manifest")
    forbidden = {"meter_reading", "building_id", "row_id", "pair_id", "target", "prediction", "residual", "reward"}
    columns = document.get("output_columns", [])
    if not columns or forbidden.intersection(columns):
        raise ConstructionValidationError("Observation artifact schema is not the admitted target-free view")
    context = _pin(config["context_artifact"])
    context_document = json.loads(Path(context["path"]).read_text(encoding="utf-8"))
    if context_document.get("target_values_consumed") is not False:
        raise ConstructionValidationError("Context preparation must be target free")
    context_files = []
    for row in context_document.get("tables", {}).values():
        path = (Path(context["path"]).parent / row["file"]).resolve(strict=True)
        if not path.is_relative_to(Path(context["path"]).parent):
            raise ConstructionValidationError("Context payload escapes its frozen artifact")
        pin = _pin(path)
        if pin["sha256"] != row["file_sha256"]:
            raise ConstructionValidationError("Context payload changed")
        context_files.append(pin)
    return {"observations": observation, "observation_manifest": manifest, "context": context,
            "context_files": context_files, "sample_rows": sample["rows"], "sample_columns": columns,
            "coverage": _observation_projection(document.get("coverage", {})),
            "sample_scope": "Stratified support sample; counts and distributions do not estimate population frequency",
            "context_schema": {key: {name: row[name] for name in ("kind", "columns", "rows")}
                               for key, row in context_document.get("tables", {}).items()}}


@dataclass(frozen=True)
class ConstructionQuestion:
    view: Mapping
    identity: str

    @property
    def proposal_id(self):
        return self.identity

    def generation_view(self):
        return plain(self.view)


@dataclass(frozen=True)
class ConstructionRequest:
    incumbent: CandidateArtifact
    proposal: ConstructionQuestion
    feature_evidence: tuple[FeatureEvidence, ...]

    def to_dict(self):
        return {"incumbent": self.incumbent.construction_view(), "construction_request": self.proposal.generation_view(),
                "feature_evidence_candidate_id": self.incumbent.candidate_id,
                "feature_evidence": [item.feature_view() for item in self.feature_evidence]}


@dataclass(frozen=True)
class ConstructionRepair:
    generation: ConstructionRequest
    candidate: CandidateArtifact | None
    issues: tuple[str, ...]

    def to_dict(self):
        return {**self.generation.to_dict(), "candidate": self.candidate.construction_view() if self.candidate else None,
                "technical_issues": list(self.issues),
                "instruction": "Repair technical execution/metadata only; preserve the selected construction and incoming question."}


def _transport_failure(error):
    name = type(error).__name__.lower()
    return any(term in name for term in ("timeout", "connection", "budget", "unfinished")) or "unfinished api" in str(error).lower()


def construct_candidate(runtime, incumbent, feature_evidence, *, name, proposal=None, policy=None, focus=None):
    """Construct and freeze one candidate, or explicitly retain the incumbent.

    The runtime must expose llm.ask, build, qualify, directory and the four named
    observation/context/interpreter config fields. It must store the supplied
    construction_result verbatim in candidate.provenance['construction'].
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name in {".", ".."}:
        raise ConstructionValidationError("Construction episode needs a safe name")
    if not isinstance(feature_evidence, tuple) or any(not isinstance(item, FeatureEvidence) for item in feature_evidence):
        raise ConstructionValidationError("Only restricted FeatureEvidence tuples enter construction")
    for item in feature_evidence:
        if item.provenance.get("candidate_id", incumbent.candidate_id) != incumbent.candidate_id:
            raise ConstructionValidationError("Feature observations belong to another incumbent")
    if focus is not None and policy is None:
        raise ConstructionValidationError("A construction focus requires an explicit versioned decision policy")
    if focus is not None and proposal is not None:
        raise ConstructionValidationError("Standalone construction focus is separate from a development proposal")
    if focus is not None:
        policy.validate_focus(focus)
    incoming = plain(proposal.generation_view()) if proposal is not None else None
    incoming_hash = content_hash(incoming) if incoming is not None else ""
    adapter = getattr(runtime, "construction_adapter", None)
    sources = adapter.sources(runtime.config) if adapter is not None else _sources(runtime.config)
    if adapter is None:
        from experiments.ashrae.semantic_probe import ProbeSpec
        probe_validator = ProbeSpec.from_dict
        observation_contract = {key: sources[key] for key in (
            "sample_rows", "sample_columns", "coverage", "sample_scope", "context_schema")}
        contrast_instruction = CONTRAST_INSTRUCTION
    else:
        probe_validator = adapter.validate_probe
        observation_contract = adapter.observation_contract(sources)
        _safe_payload(observation_contract)
        start = CONTRAST_INSTRUCTION.index("Code defines observe(frame, context)")
        end = CONTRAST_INSTRUCTION.index("Return YAML with EXACT fields:")
        contrast_instruction = (CONTRAST_INSTRUCTION[:start] + adapter.probe_instructions.strip()
                                + "\n\n" + CONTRAST_INSTRUCTION[end:])
    selection_instruction = SELECTION_INSTRUCTION
    if policy is not None:
        original_probe_validator = probe_validator
        probe_validator = lambda value: policy.validate_probe(value, original_probe_validator)
        contrast_instruction, selection_instruction = policy.instructions(contrast_instruction, selection_instruction)
    directory = Path(runtime.directory) / "construction" / name
    manifest = {"kind": "independent_semantic_construction", "incumbent_id": incumbent.candidate_id,
                "feature_evidence_ids": [item.evidence_id for item in feature_evidence],
                "incoming_question_hash": incoming_hash, "incoming_proposal_id": proposal.proposal_id if proposal else None,
                "sources": sources, "implementation_sha256": _pin(__file__)["sha256"],
                "task_facts_sha256": content_hash(getattr(runtime.llm, "facts", {})),
                "task_profile": _pin(runtime.config["profile"]) if runtime.config.get("profile") else None,
                "maximum_probes": 2, "maximum_total_technical_repairs": 1}
    if policy is not None:
        manifest.update(decision_policy=policy.to_dict(), construction_focus_hash=content_hash(focus) if focus else "",
                        construction_focus=plain(focus), maximum_probes=policy.maximum_probes,
                        role_instruction_hashes={"contrast":content_hash(contrast_instruction), "selection":content_hash(selection_instruction)})
    store = StageStore(directory, manifest)
    store.write_record("candidates", incumbent.candidate_id, incumbent.to_dict())
    for item in feature_evidence:
        store.write_record("evidence", item.evidence_id, item.to_dict())
    state = store.load_state() or {"complete": False, "selected_id": incumbent.candidate_id, "contrast": None,
                                  "selection": None, "api": {}, "probes": [], "repairs": 0,
                                  "candidate_id": None, "qualification": None, "build_inflight": False,
                                  "attempts": [], "disposition": "pending"}

    def save(stage):
        store.checkpoint(state, stage)

    def completed_candidate():
        receipt = finalized_construction_receipt(runtime, name)
        if receipt["classification"] == "technical_failure":
            raise ConstructionFailure(receipt)
        return CandidateArtifact.from_dict(store.read_record("candidates", state["selected_id"]))

    def finish(disposition, error=None):
        state["complete"], state["disposition"] = True, disposition
        if error is not None:
            attempt = {"stage": disposition, "error_type": type(error).__name__}
            issues = _safe_contract_issues(error)
            if issues:
                attempt.update(contract_stage=error.stage, safe_contract_issues=list(issues))
            state["attempts"].append(attempt)
        save("construction_completed")
        return completed_candidate()

    def ask(role, instruction, payload):
        request_name = "C-" + name + "-" + role
        old = state["api"].get(role)
        if old and old["status"] == "complete":
            return store.read_record("api_responses", old["response_id"])
        if old:
            llm_directory = getattr(runtime.llm, "directory", None)
            if llm_directory is None or not (Path(llm_directory) / request_name / "parsed_response.json").exists():
                raise UnfinishedConstructionError("Unfinished API attempt is preserved without resubmission")
        else:
            state["api"][role] = {"status": "inflight", "request_name": request_name,
                                  "request_hash": content_hash({"instruction": instruction, "payload": payload})}
            save("api_" + role + "_started")
        result = runtime.llm.ask(request_name, instruction, payload)
        if not isinstance(result, dict):
            raise ConstructionValidationError("Recorded role must return a mapping")
        identity = content_hash(result)
        store.write_record("api_responses", identity, result)
        state["api"][role].update(status="complete", response_id=identity)
        save("api_" + role + "_completed")
        return result

    def schema_role(role, instruction, payload, validator):
        result = ask(role, instruction, payload)
        try:
            return validator(result)
        except (ValueError, TypeError, KeyError, SyntaxError) as error:
            if state["repairs"] and state.get("schema_repair_role") != role:
                raise
            if not state["repairs"]:
                state["repairs"] = 1
                state["schema_repair_role"] = role
                state["attempts"].append({"stage": role + "_schema", "error_type": type(error).__name__})
                save("technical_repair_reserved")
            repair_payload = {"original_request": payload, "invalid_response": result, "error_type": type(error).__name__}
            if policy is not None:
                static_issues = policy.repair_issues(error)
                if static_issues:
                    repair_payload["technical_issues"] = list(static_issues)
            corrected = ask("technical-repair", instruction + "\nCorrect only the response schema/technical defect. Preserve its semantic choice and question; this is the sole technical repair.",
                            repair_payload)
            return validator(corrected)

    if state["complete"]:
        return completed_candidate()
    if not store.load_state():
        save("construction_initialized")
    base_payload = {"incumbent": incumbent.construction_view(),
                    "feature_evidence": [item.feature_view() for item in feature_evidence],
                    "incoming_question": incoming, "incoming_question_hash": incoming_hash,
                    "observation_contract": observation_contract}
    if policy is not None:
        base_payload.update(decision_policy=policy.to_dict(), construction_focus=plain(focus),
                            construction_focus_hash=content_hash(focus) if focus else "")

    def validate_contrast(value):
        base = policy.validate_contrast(value, focus, [item.evidence_id for item in feature_evidence]) if policy else value
        _validate_contrast(base, incoming_hash, probe_validator)
        return value

    def validate_selection(value, contrast, probes):
        base = policy.validate_selection(value, contrast, probes) if policy else value
        _validate_selection(base, contrast, incoming_hash)
        return value
    try:
        if state["contrast"] is None:
            state["contrast"] = schema_role("contrast", contrast_instruction, base_payload,
                validate_contrast)
            save("contrast_frozen")
        contrast = state["contrast"]
        if incoming_hash and not contrast["question_preserved"]:
            return finish("incoming_question_not_preserved")
        if focus is not None and not contrast["question_preserved"]:
            return finish("construction_focus_not_preserved")
        for index, specification in enumerate(contrast["probes"]):
            spec = probe_validator(specification)
            if index < len(state["probes"]) and state["probes"][index]["status"] != "inflight":
                continue
            probe_directory = directory / "probes" / str(index)
            receipt_path = probe_directory / "probe_receipt.json"
            if adapter is not None:
                fresh = index == len(state["probes"])
                if fresh:
                    spec_id = content_hash(spec.to_dict())
                    store.write_record("probe_specs", spec_id, spec.to_dict())
                    state["probes"].append({"name": spec.name, "spec_id": spec_id, "status": "inflight"})
                    save("probe_started")
                if not fresh and not probe_directory.exists():
                    evidence = FeatureEvidence("observation", {"probe_name":spec.name, "question":spec.question,
                        "status":"incomplete", "error_type":"UnfinishedProbeError"})
                else:
                    evidence = adapter.execute(spec, sources, probe_directory, runtime)
                if not isinstance(evidence, FeatureEvidence) or evidence.kind != "observation":
                    raise ConstructionValidationError("Task probe must return restricted observation evidence")
                store.write_record("evidence", evidence.evidence_id, evidence.to_dict())
                state["probes"][index].update(status=evidence.summary.get("status", "complete"),
                                              evidence_id=evidence.evidence_id)
                save("probe_completed")
                continue
            if index == len(state["probes"]):
                spec_id = content_hash(spec.to_dict())
                spec_path = store.write_record("probe_specs", spec_id, spec.to_dict())
                state["probes"].append({"name": spec.name, "spec_id": spec_id, "status": "inflight"})
                save("probe_started")
                if not probe_directory.exists():
                    command = [runtime.config["python_energy"], "-u", str(ROOT / "experiments/ashrae/semantic_probe.py"),
                               "--spec", str(spec_path), "--fixture", sources["observations"]["path"],
                               "--context-artifact", sources["context"]["path"], "--output-dir", str(probe_directory)]
                    try:
                        subprocess.run(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=spec.max_seconds + 20,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
                    except (subprocess.TimeoutExpired, OSError) as error:
                        state["probes"][index]["error_type"] = type(error).__name__
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if (receipt.get("probe_source_sha256") != sha256(spec.code.encode()).hexdigest()
                        or receipt.get("fixture", {}).get("sha256") != sources["observations"]["sha256"]
                        or receipt.get("context_artifact", {}).get("sha256") != sources["context"]["sha256"]):
                    raise ConstructionValidationError("Probe receipt does not match its prospective source/input identities")
                summary = {"probe_name": spec.name, "question": spec.question, "status": receipt["status"],
                           "sample_scope": sources["sample_scope"]}
                if receipt["status"] == "complete":
                    summary.update(observations=receipt["observations"], selection=_observation_projection(receipt["selection"]))
                else:
                    summary["error_type"] = receipt.get("error_type", "ProbeFailed")
            else:
                summary = {"probe_name": spec.name, "question": spec.question, "status": "incomplete",
                           "error_type": state["probes"][index].get("error_type", "UnfinishedProbeError")}
            evidence = FeatureEvidence("observation", summary, {"probe_spec_id": content_hash(spec.to_dict()),
                                       "observation_sha256": sources["observations"]["sha256"],
                                       "context_sha256": sources["context"]["sha256"]})
            store.write_record("evidence", evidence.evidence_id, evidence.to_dict())
            state["probes"][index].update(status=summary["status"], evidence_id=evidence.evidence_id)
            save("probe_completed")
        probe_evidence = tuple(FeatureEvidence.from_dict(store.read_record("evidence", row["evidence_id"])) for row in state["probes"])
        if state["selection"] is None:
            payload = {**base_payload, "prospective_contrast": contrast,
                       "probe_evidence": [item.feature_view() for item in probe_evidence]}
            state["selection"] = schema_role("selection", selection_instruction, payload,
                lambda value: validate_selection(value, contrast, probe_evidence))
            save("selection_frozen")
        selection = state["selection"]
        if incoming_hash and not selection["question_preserved"]:
            return finish("incoming_question_not_preserved")
        if focus is not None and not selection["question_preserved"]:
            return finish("construction_focus_not_preserved")
        if selection["action"] in {"retain", "unresolved", "reject"}:
            return finish(selection["action"])
        if policy is not None and selection["decision_basis"]["expected_difference"] != "executable":
            return finish("interpretation_only")
        record = {"schema_version": "aprompt.semantic_construction.v1", "episode": name,
                  "mode": "combined" if incoming_hash else "standalone", "incumbent_id": incumbent.candidate_id,
                  "incoming_proposal_id": proposal.proposal_id if proposal else None,
                  "incoming_question_hash": incoming_hash, "question_preserved": selection["question_preserved"],
                  "preservation_rationale": selection["preservation_rationale"], "contrast": contrast,
                  "selection": selection, "feature_evidence_ids": [item.evidence_id for item in feature_evidence],
                  "probe_evidence": [item.to_dict() for item in probe_evidence], "sources": sources,
                  "implementation_sha256": manifest["implementation_sha256"]}
        if policy is not None:
            record.update(decision_policy=policy.to_dict(), construction_focus_hash=manifest["construction_focus_hash"],
                          construction_focus=plain(focus))
        if incoming is not None:
            view = incoming
        else:
            view = {"concern": contrast["question"], "hypothesis": selection["support_warrants"],
                    "competing_explanations": [item["meaning"] for item in contrast["alternatives"]],
                    "intervention": selection["realization_request"],
                    "controls": ["Preserve unrelated complete-parent outputs and admitted input/state contracts.",
                                 "Realize only the selected construction; observed support does not certify task usefulness."],
                    "scope": "collection"}
            if focus is not None:
                view["controls"] = plain(focus["controls"]) + view["controls"]
        request = ConstructionRequest(incumbent, ConstructionQuestion(view, content_hash({"record": record, "question": view})),
                                      feature_evidence + probe_evidence)
        while True:
            candidate = CandidateArtifact.from_dict(store.read_record("candidates", state["candidate_id"])) if state["candidate_id"] else None
            try:
                if candidate is None:
                    repaired = state.get("build_is_repair", False)
                    suffix = request.proposal.proposal_id[:12] + "-" + incumbent.candidate_id[:8] + ("-repair" if repaired else "")
                    if state["build_inflight"] and not (Path(runtime.directory) / "cand" / suffix / "candidate.json").exists():
                        raise UnfinishedConstructionError("Unfinished realization preserved without resubmission")
                    state["build_inflight"] = True
                    save("realization_started")
                    old_candidate = (CandidateArtifact.from_dict(store.read_record("candidates", state["repair_candidate_id"]))
                                     if state.get("repair_candidate_id") else None)
                    repair = ConstructionRepair(request, old_candidate, tuple(state.get("repair_issues", ()))) if repaired else None
                    candidate = runtime.build(request, repair=repair, construction_result=record)
                    if not isinstance(candidate, CandidateArtifact):
                        raise ConstructionValidationError("Ordinary realization did not return a candidate")
                    store.write_record("candidates", candidate.candidate_id, candidate.to_dict())
                    state["candidate_id"], state["build_inflight"] = candidate.candidate_id, False
                    save("candidate_frozen")
                if (candidate.parent_id != incumbent.candidate_id
                        or (candidate.task_id, candidate.profile_id) != (incumbent.task_id, incumbent.profile_id)
                        or canonical_json(candidate.provenance.get("construction")) != canonical_json(record)
                        or candidate.transformation_id == incumbent.transformation_id):
                    raise ConstructionValidationError("Candidate changed its contract, omitted construction provenance, or did not realize the requested change")
                if state["qualification"] is None:
                    qualification = runtime.qualify(candidate, request.proposal)
                    if qualification.candidate_id != candidate.candidate_id:
                        raise ConstructionValidationError("Qualification identifies another candidate")
                    state["qualification"] = qualification.to_dict()
                    save("qualification_completed")
                qualification = state["qualification"]
                if not qualification["valid"] or not qualification["contrast_supported"]:
                    if not qualification.get("technical_failure"):
                        return finish("unsupported_realization")
                    raise ConstructionValidationError("Technical qualification failed")
                state["selected_id"] = candidate.candidate_id
                return finish("constructed")
            except ConstructionFailure:
                raise
            except Exception as error:
                attempt = {"stage": "realization", "error_type": type(error).__name__}
                issues = _safe_contract_issues(error)
                if issues:
                    attempt.update(contract_stage=error.stage, safe_contract_issues=list(issues))
                state["attempts"].append(attempt)
                if state["repairs"] or _transport_failure(error):
                    return finish("realization_failed")
                state["repairs"] = 1
                state["build_inflight"] = False
                state["build_is_repair"] = True
                state["repair_issues"] = list(issues) or [type(error).__name__ + ": technical execution or construction metadata failed"]
                state["repair_candidate_id"] = candidate.candidate_id if candidate is not None else None
                state["candidate_id"], state["qualification"] = None, None
                save("technical_repair_reserved")
    except ConstructionFailure:
        raise
    except Exception as error:
        return finish("construction_failed", error)

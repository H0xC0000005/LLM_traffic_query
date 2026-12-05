"""Fresh outcome-free Urban discovery attempts and separately sealed evaluation.

The two policies receive identical recipient/task/observation material and one
nomination opportunity.  Only the prospective reasoning instruction differs.
No formation path loads a learner result.  Evaluation requires a seal containing
every frozen formation, so earlier scores cannot guide later nominations.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter
from experiments.semanticurban.verify_semantic_result import BASE_COLUMNS
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, content_hash, plain
from tests.auto_prompting.aprompt.urban_llm import UrbanSemanticLLM, validate_plan
from tests.auto_prompting.aprompt.urban_realization import mapping_columns

SCHEMA = "semanticurban.fresh-discovery.v1"
FIELDS = {"action", "reasoning", "relation", "uncertainty"}
RELATION_FIELDS = {"name", "question", "information_role", "recipient_dependence", "requirements", "realization_request", "controls", "computation_cost"}
INPUTS = {"points", "colors", "intensity", "query_indices"}

COMMON_INSTRUCTION = """Propose at most ONE compact supplementary information relationship for this
Urban semantic-classification task, or retain/unresolved when justified. Use only
the supplied task and scenario facts, complete recipient source/mapping and
target-free observations. No learner outcome, previously successful proposal,
learner architecture, scene identity or external data is supplied. Strong task
knowledge and substantive reasoning are encouraged. Predictive benefit remains
unknown until a separate learner comparison; plausibility does not certify it.
Keep all existing algorithms/outputs unchanged. One relationship may have at most
{maximum_new_features} new scalar outputs, including any support outputs. No
particular physical topic, formula, scale or feature library is prescribed.
Use only full-scene XYZ in metres, RGB0..255, intensity and query positions for
alignment. All fitted state is observation-only and local to the current scene.
There are no files, network, labels, outcome queries or additional observation
probes. Practical reusable spatial structures must support million-point scenes
using one CPU worker. Distinguish derivable quantities from unavailable inputs.
The ordinary builder supplies the detailed executable plan after nomination.
One nomination is allowed; no semantic redraw follows a failed realization.
Return YAML ONLY with exactly these fields; arrays are [], never null:
action: propose | retain | unresolved
reasoning: [<substantive prospective reasons for this nomination or no-change>]
relation: null OR
  name: <one information relationship>
  question: <task-relevant question; leave meaningful realization choices open>
  information_role: <what information the addition should expose>
  recipient_dependence: <why it may help this complete collection and remaining uncertainty>
  requirements: [{{source_fields: [<points/colors/intensity/query_indices>], availability: provided_scene | derivable_scene, support: <observations required>, fallback: <honest finite handling>}}]
  realization_request: <relationship-level request for ordinary realization>
  controls: [<preserve complete recipient and scientific conditions>]
  computation_cost: <bounded full-scene strategy and uncertainties>
uncertainty: [<what observations and reasoning cannot establish>]
For retain/unresolved relation must be null. A change is not mandatory.
"""

POLICY_INSTRUCTIONS = {
    "ordinary": """Use informed expert judgment to nominate the most promising feasible
supplementary relationship for the supplied recipient. Organize the reasoning in
the way best suited to that question. The response remains a prospective
nomination, not a claim of demonstrated usefulness.
""",
    "coverage": """Before nominating, reason explicitly about the operational coverage of
the COMPLETE recipient. Account for all existing baseline and supplementary
groups, their reference, observations and sensitivity; topic labels are not
coverage. Describe a plausible pair of permissible task-relevant conditions
that the existing computations fail or struggle to distinguish. Explain what is
held fixed and which existing groups might nevertheless respond. Nominate a
relationship that exposes this contrast relative to the whole recipient, and
state what other recipient information it relies on. Put this reasoning in the
shared reasoning field. A hypothetical distinction is not evidence of occurrence,
nonredundancy, physical truth or predictive utility. An uncomputed relationship
is not necessarily an unavailable one.
""",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _strings(value, nonempty=False):
    return isinstance(value, list) and (not nonempty or bool(value)) and all(isinstance(x, str) and x.strip() for x in value)


def _utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Deadline must have a UTC offset")
    return result.astimezone(timezone.utc)


def deadline(config, *, api=False):
    due = _utc(config["due_utc"])
    if api:
        due = min(due, _utc(config["api_cutoff_utc"]))
    require(datetime.now(timezone.utc) < due, "Fresh-discovery deadline reached")
    return due


def verify_config(config):
    require(config.get("schema") == SCHEMA, "Wrong discovery schema")
    require(config.get("policy") in POLICY_INSTRUCTIONS, "Unknown discovery policy")
    require(isinstance(config.get("trial_id"), str) and re.fullmatch(r"[A-Za-z0-9_.-]+", config["trial_id"]), "Unsafe trial identity")
    require(type(config.get("maximum_new_features")) is int and 1 <= config["maximum_new_features"] <= 4, "Discovery width allowance differs")
    require(config.get("construction") is False and config.get("development_revision") is False, "Primary discovery arms keep C and D disabled")
    require(_utc(config["api_cutoff_utc"]) <= _utc(config["due_utc"]), "API cutoff follows worker deadline")
    output, shared = Path(config["output_dir"]).resolve(), Path(config["shared_dir"]).resolve()
    require(output.is_relative_to(bridge.REPO) and shared.is_relative_to(bridge.REPO)
            and not output.is_relative_to(shared) and not shared.is_relative_to(output), "Separate in-mirror namespaces required")
    root = CandidateArtifact.load(config["root_candidate"])
    require(len(BASE_COLUMNS) + len(mapping_columns(root.feature_mapping)) == config["recipient_width"], "Recipient width changed")
    packet = load(bridge.checked(config["initial_evidence_packet"]))
    require(packet["candidate_id"] == root.candidate_id and packet["profile_sha256"] == bridge.file_hash(config["profile"]), "Initial observations identify another recipient/profile")
    evidence = tuple(FeatureEvidence.from_dict(row) for row in packet["evidence"])
    require(evidence and all(row.provenance.get("candidate_id") == root.candidate_id for row in evidence), "Feature observations identify another recipient")
    if config.get("source_freeze"):
        for row in load(config["source_freeze"])["files"]:
            bridge.checked(row)
    return root, evidence


def validate_nomination(value):
    require(isinstance(value, dict) and set(value) == FIELDS, "Nomination fields differ")
    FeatureEvidence("observation", plain(value))
    require(value["action"] in {"propose", "retain", "unresolved"} and _strings(value["reasoning"], True)
            and _strings(value["uncertainty"], True), "Nomination requires an action, reasoning and uncertainty")
    relation = value["relation"]
    if value["action"] != "propose":
        require(relation is None, "No-change cannot carry a latent request")
        return value
    require(isinstance(relation, dict) and set(relation) == RELATION_FIELDS, "One complete relationship is required")
    require(all(isinstance(relation[k], str) and relation[k].strip() for k in RELATION_FIELDS - {"requirements", "controls"})
            and _strings(relation["controls"], True), "Relationship lacks its question, scope or controls")
    require(isinstance(relation["requirements"], list) and relation["requirements"], "Relationship needs observation requirements")
    for row in relation["requirements"]:
        require(isinstance(row, dict) and set(row) == {"source_fields", "availability", "support", "fallback"}
                and _strings(row["source_fields"], True) and set(row["source_fields"]) <= INPUTS
                and row["availability"] in {"provided_scene", "derivable_scene"}
                and all(isinstance(row[k], str) and row[k].strip() for k in ("support", "fallback")), "Unadmitted observation requirement")
    return value


@dataclass(frozen=True)
class Nomination:
    view: dict
    identity: str

    @property
    def proposal_id(self):
        return self.identity

    def generation_view(self):
        return plain(self.view)


@dataclass(frozen=True)
class Request:
    incumbent: CandidateArtifact
    proposal: Nomination
    feature_evidence: tuple[FeatureEvidence, ...]

    def to_dict(self):
        return dict(incumbent=self.incumbent.construction_view(), nomination=self.proposal.generation_view(),
                    feature_evidence_candidate_id=self.incumbent.candidate_id,
                    feature_evidence=[row.feature_view() for row in self.feature_evidence])


@dataclass(frozen=True)
class Repair:
    generation: Request
    candidate: CandidateArtifact | None
    issues: tuple[str, ...]

    def to_dict(self):
        return {**self.generation.to_dict(), "candidate": self.candidate.construction_view() if self.candidate else None,
                "technical_issues": list(self.issues), "instruction": "Repair technical realization only; preserve the exact nomination and complete parent."}


def nomination_request(root, review, evidence, *, maximum_new_features=4):
    validate_nomination(review)
    require(review["action"] == "propose", "No request for a no-change nomination")
    relation = review["relation"]
    view = dict(concern=relation["question"], question=relation["question"], hypothesis=relation["information_role"],
                intervention=relation["realization_request"], recipient_dependence=relation["recipient_dependence"],
                controls=relation["controls"] + ["Preserve every parent algorithm/output and the common scientific recipient.",
                    "Add at most " + str(maximum_new_features) + " new scalar outputs in total, including support outputs; one supplementary relationship only."],
                scope="relationship", requirements=relation["requirements"], remaining_uncertainty=review["uncertainty"],
                maximum_new_features=maximum_new_features, nomination_hash=content_hash(review))
    return Request(root, Nomination(view, content_hash(dict(root_id=root.candidate_id, nomination=review))), evidence)


def validate_additive_plan(plan, parent, maximum):
    validate_plan(plan)
    names = [name for row in plan["new_feature_blocks"] for name in row["feature_names"]]
    existing = set(mapping_columns(parent.feature_mapping))
    if (plan["operation"] != "add" or plan["drop_features"] or not 1 <= len(names) <= maximum
            or len(names) != len(set(names)) or set(names) & existing or set(plan["declared_changed_features"]) != set(names)):
        raise ContractValidationError({"stage": "feature_plan", "errors": [
            "Fresh discovery permits one added relationship with 1.." + str(maximum)
            + " new scalar outputs, no drops/replacements, unique new names and declared changes exactly those names."]})
    return plan


class DeadlineLLM(UrbanSemanticLLM):
    def __init__(self, directory, profile, config):
        super().__init__(directory, profile)
        self.config = config

    def ask(self, *args, **kwargs):
        deadline(self.config, api=True)
        return super().ask(*args, **kwargs)

    def realization_plan(self, name, request, **kwargs):
        plan = super().realization_plan(name, request, **kwargs)
        return validate_additive_plan(plan, request.incumbent, self.config["maximum_new_features"])


class AfternoonRuntime(urban.UrbanModuleRuntime):
    """Route new workers through the new authorization, preserving old guards."""
    def _supervised(self, command, folder, *, heavy, limits, job_id):
        deadline(self.config)
        folder = Path(folder)
        spec_path = folder.with_suffix(".supervisor.json")
        spec = dict(job_id=job_id, argv=[str(x) for x in command], cwd=str(urban.ROOT), output_root=str(folder),
                    due_utc=self.config["due_utc"], start_before_utc=self.config.get("start_before_utc", self.config["due_utc"]),
                    heavy=heavy, native_num_threads_zero=False, limits=limits)
        urban.save_exact(spec_path, spec)
        require(not (folder / "supervisor.started.json").exists(), "Unfinished afternoon worker preserved; no automatic restart")
        result = urban.run_small([self.config["python_supervisor"], "-m", "experiments.feature_workflow.supervise_afternoon_20261204",
                                  "--job-spec", spec_path, "--run"], timeout=float(limits["wall_seconds"]) + 30,
                                 log=folder.with_suffix(".process.json"))
        if result.returncode:
            raise RuntimeError("Guarded afternoon worker stopped or failed; partial outputs preserved")


def runtime_for(config):
    runtime = AfternoonRuntime(config)
    runtime.llm = DeadlineLLM(Path(config["output_dir"]) / "api", config["profile"], config)
    return runtime


def review_payload(config, root, evidence):
    adapter = UrbanConstructionAdapter()
    sources = adapter.sources(config)
    payload = dict(incumbent=root.construction_view(), recipient_output_names=list(BASE_COLUMNS) + list(mapping_columns(root.feature_mapping)),
                   feature_evidence=[row.feature_view() for row in evidence], observation_contract=adapter.observation_contract(sources))
    FeatureEvidence("observation", payload)
    return payload


def identity(config):
    return dict(config_sha256=content_hash(config), implementation=bridge.pin(__file__))


def _completed(config):
    folder = Path(config["output_dir"])
    record = load(folder / "formation_result.json")
    require(record["identity"] == identity(config), "Completed formation belongs to changed code/config")
    candidate = CandidateArtifact.load(bridge.checked(record["selected_candidate"]))
    require(candidate.candidate_id == record["selected_id"], "Selected artifact changed")
    bridge.checked(record["audit"])
    return record, candidate


def form(config):
    root, evidence = verify_config(config)
    folder = Path(config["output_dir"])
    if (folder / "formation_result.json").is_file():
        return _completed(config)[0]
    deadline(config, api=True)
    require(os.environ.get("APROMPT_BUDGET_FILE"), "Discovery requires a durable API ledger")
    if config.get("cohort_seal"):
        require(not Path(config["cohort_seal"]).exists(), "Formation cohort already sealed; no late nomination")
    folder.mkdir(parents=True, exist_ok=True)
    runtime = runtime_for(config)
    payload = review_payload(config, root, evidence)
    instruction = COMMON_INSTRUCTION.format(maximum_new_features=config["maximum_new_features"]) + POLICY_INSTRUCTIONS[config["policy"]]
    manifest = dict(schema=SCHEMA + ".formation", identity=identity(config), trial_id=config["trial_id"], policy=config["policy"],
                    root_id=root.candidate_id, payload_sha256=content_hash(payload), instruction_sha256=content_hash(instruction),
                    maximum_nomination_calls=1, maximum_technical_repairs=1, maximum_new_features=config["maximum_new_features"],
                    learner_outcomes_to_formation=False)
    urban.save_exact(folder / "formation_manifest.json", manifest)
    state_path = folder / "formation_state.json"
    state = load(state_path) if state_path.exists() else dict(review=None, attempts=[], repairs=0, candidate_id=None, qualification=None)

    def save():
        # Mutable durable progress is separate from all immutable scientific records.
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(plain(state), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(state_path)

    def finish(status, candidate=root):
        candidate.save(folder / "selected_candidate.json")
        audit = dict(manifest=bridge.pin(folder / "formation_manifest.json"), status=status, review=state["review"],
                     attempts=state["attempts"], repairs=state["repairs"], qualification=state["qualification"],
                     selected_id=candidate.candidate_id, new_learner_fits=0, outcome_feedback=False)
        if state.get("candidate_id"):
            receipt = Path(config["shared_dir"]) / "qual" / state["candidate_id"][:16] / "qualification_receipt.json"
            if receipt.is_file():
                audit["local_qualification_receipt"] = bridge.pin(receipt)
        urban.save_exact(folder / "formation_audit.json", audit)
        result = dict(schema=SCHEMA + ".result", identity=identity(config), trial_id=config["trial_id"], policy=config["policy"], status=status,
                      root_id=root.candidate_id, selected_id=candidate.candidate_id, selected_candidate=bridge.pin(folder / "selected_candidate.json"),
                      audit=bridge.pin(folder / "formation_audit.json"), new_learner_fits=0, evaluated=False)
        urban.save_exact(folder / "formation_result.json", result)
        return result

    if state["review"] is None:
        try:
            review = runtime.llm.ask("nomination", instruction, payload)
            validate_nomination(review)
        except Exception as error:
            state["attempts"].append(dict(stage="nomination", error_type=type(error).__name__))
            save()
            return finish("nomination_failed")
        state["review"] = review
        save()
    if state["review"]["action"] != "propose":
        return finish(state["review"]["action"])
    request = nomination_request(root, state["review"], evidence, maximum_new_features=config["maximum_new_features"])
    candidate = None
    while True:
        try:
            if state["candidate_id"]:
                candidate = runtime.candidate(state["candidate_id"])
            else:
                repair = Repair(request, candidate, tuple(state.get("issues", ()))) if state["repairs"] else None
                candidate = runtime.build(request, repair=repair)
                parent_names, names = mapping_columns(root.feature_mapping), mapping_columns(candidate.feature_mapping)
                require(candidate.parent_id == root.candidate_id and names[:len(parent_names)] == parent_names
                        and 1 <= len(names) - len(parent_names) <= config["maximum_new_features"], "Built artifact violates fixed parent/width")
                state["candidate_id"] = candidate.candidate_id
                save()
            q = runtime.qualify(candidate, request.proposal)
            state["qualification"] = q.to_dict()
            save()
            if q.valid and q.contrast_supported:
                return finish("qualified", candidate)
            if not q.technical_failure:
                return finish("unqualified")
            raise ValueError("Bounded qualification failed technically")
        except Exception as error:
            state["attempts"].append(dict(stage="realization", error_type=type(error).__name__))
            transport = any(t in type(error).__name__.lower() + str(error).lower() for t in ("timeout", "connection", "budget", "unfinished"))
            if state["repairs"] or transport:
                save()
                return finish("realization_failed")
            state.update(repairs=1, candidate_id=None, qualification=None,
                         issues=list(error.safe_issues) if isinstance(error, ContractValidationError)
                         else [type(error).__name__ + ": technical realization failed; preserve nomination"])
            save()


def verify_cohort_seal(config, seal_path):
    seal = load(seal_path)
    require(seal.get("schema") == SCHEMA + ".cohort-seal" and seal.get("all_formations_frozen") is True
            and seal.get("learner_outcomes_used") is False, "Evaluation needs an outcome-free completed formation seal")
    require(isinstance(seal.get("formations"), list) and seal["formations"], "Formation cohort is empty")
    seen, matched, payloads, roots = set(), False, set(), set()
    for row in seal["formations"]:
        path = bridge.checked(row["config"])
        other = load(path)
        result, _ = _completed(other)
        require(row["result"] == bridge.pin(Path(other["output_dir"]) / "formation_result.json"), "Sealed result pin differs")
        require(other["trial_id"] not in seen, "Duplicate trial in cohort")
        seen.add(other["trial_id"])
        roots.add(result["root_id"])
        payloads.add(load(Path(other["output_dir"]) / "formation_manifest.json")["payload_sha256"])
        matched = matched or content_hash(other) == content_hash(config)
    require(matched and len(roots) == 1 and len(payloads) == 1, "Cohort changes recipient, supplied payload or omits this trial")
    require(set(seen) == set(config["cohort_trial_ids"]), "Seal does not contain the exact planned attempt set")
    auxiliary = seal.get("auxiliary_formations", [])
    require(isinstance(auxiliary, list) and {row.get("trial_id") for row in auxiliary} == set(config.get("expected_auxiliary_trial_ids", []))
            and len(auxiliary) == len(config.get("expected_auxiliary_trial_ids", [])), "Auxiliary formation set differs")
    for row in auxiliary:
        bridge.checked(row["receipt"])
    return seal


def evaluate(config, seal_path):
    verify_config(config)
    record, candidate = _completed(config)
    verify_cohort_seal(config, seal_path)
    deadline(config)
    require(record["status"] in {"qualified", "retain", "unresolved"}, "Failed discovery attempts are recorded, not silently rescored as successful retention")
    output = Path(config["output_dir"]) / "external_evaluation.json"
    if output.exists():
        old = load(output)
        require(old["formation_result"] == bridge.pin(Path(config["output_dir"]) / "formation_result.json")
                and old["cohort_seal"] == bridge.pin(seal_path), "Completed evaluation pins changed")
        return old
    runtime = runtime_for(config)
    runtime.register(candidate)
    outcome = runtime.evaluate(candidate)
    result = dict(schema=SCHEMA + ".external-evaluation", formation_result=bridge.pin(Path(config["output_dir"]) / "formation_result.json"),
                  cohort_seal=bridge.pin(seal_path), outcome=outcome.to_dict(), feedback_to_formation=False)
    urban.save_exact(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--form", action="store_true")
    modes.add_argument("--evaluate", action="store_true")
    parser.add_argument("--cohort-seal", type=Path)
    args = parser.parse_args(argv)
    config = load(args.config)
    root, _ = verify_config(config)
    require(args.evaluate == (args.cohort_seal is not None), "Only evaluation accepts/requires a formation seal")
    if args.form:
        result = form(config)
    elif args.evaluate:
        result = evaluate(config, args.cohort_seal)
    else:
        result = dict(status="plan", trial_id=config["trial_id"], policy=config["policy"], recipient_id=root.candidate_id,
                      maximum_new_features=config["maximum_new_features"], maximum_nomination_calls=1,
                      maximum_technical_repairs=1, automatic_training=False)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Opt-in outcome-free operational decisions; legacy construction is unchanged.

Structured records check routing and consistency, not the truth of model prose.
An uncomputed feasible artifact may be selected provisionally without utility or
physical-truth proof. A probe/change is never mandatory.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .semantic_study_state import FeatureEvidence, content_hash, plain

NAME = "decision_ready_v2"
ACTIONS = {"select", "both", "retain", "unresolved", "reject", "passthrough"}
CHANGES = {"executable", "interpretation_only", "unchanged"}
FOCUS_FIELDS = {"question", "alternatives", "controls"}
ALT_FIELDS = {"id", "meaning", "realization", "observation_requirements"}
CONTRACT_FIELDS = {"focus_hash", "decision", "fixed_controls", "permitted_changes", "uncertainty_class",
    "decision_scope", "evidence_purpose", "input_status", "sufficient_to_act", "sufficiency_basis",
    "existing_evidence_refs", "action_map", "fallback_entry", "remaining_learner_question"}
INPUT_FIELDS = {"requirement", "alternative_ids", "availability", "computation", "basis"}
MAP_FIELDS = {"id", "condition", "basis_kind", "action", "selected_ids", "expected_difference", "rationale"}
BASIS_FIELDS = {"focus_hash", "kind", "map_entry", "evidence_refs", "rationale", "unforeseen_limitation",
    "expected_difference", "retention_basis", "remaining_learner_question"}
BASIS_KINDS = {"observation_grounded", "definition_or_domain_prior", "provisional_test", "unresolved"}


class DecisionPolicyError(ValueError):
    @property
    def safe_issues(self):
        # Messages below contain only trusted schema/contract descriptions.
        return (str(self),)


def require(condition, issue):
    if not condition:
        raise DecisionPolicyError(issue)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def strings(value, *, nonempty=False):
    return isinstance(value, list) and (not nonempty or bool(value)) and all(text(x) for x in value)


def safe(value):
    FeatureEvidence("observation", plain(value))


def validate_focus(focus):
    require(isinstance(focus, dict) and set(focus) == FOCUS_FIELDS, "Focus fields must be question, alternatives and controls only")
    safe(focus)
    require(text(focus["question"]) and strings(focus["controls"], nonempty=True), "Focus needs its exact operative question and controls")
    alternatives = focus["alternatives"]
    require(isinstance(alternatives, list) and 2 <= len(alternatives) <= 4, "Focus requires two to four archived alternatives")
    for row in alternatives:
        require(isinstance(row, dict) and set(row) == ALT_FIELDS, "Focus alternatives must contain only meaning, realization and requirements with their id")
        require(all(text(row[k]) for k in ("id", "meaning", "realization"))
                and strings(row["observation_requirements"], nonempty=True), "Focus alternative fields must be explicit")
    require(len({row["id"] for row in alternatives}) == len(alternatives), "Focus alternative ids must be unique")
    return focus


@dataclass(frozen=True)
class DecisionReadyPolicy:
    maximum_probes: int = 1
    maximum_probe_queries: int = 192
    maximum_probe_seconds: int = 60

    validate_focus = staticmethod(validate_focus)

    def __post_init__(self):
        require(type(self.maximum_probes) is int and 0 <= self.maximum_probes <= 2,
                "Decision-ready probe count must stay within the common two-probe ceiling")
        require(type(self.maximum_probe_queries) is int and 1 <= self.maximum_probe_queries <= 4096,
                "Decision-ready query limit must stay within the common probe bound")
        require(type(self.maximum_probe_seconds) is int and 1 <= self.maximum_probe_seconds <= 60,
                "Decision-ready probe time must stay within sixty seconds")

    def to_dict(self):
        return dict(name=NAME, maximum_probes=self.maximum_probes,
            maximum_probe_queries=self.maximum_probe_queries, maximum_probe_seconds=self.maximum_probe_seconds,
            maximum_total_technical_repairs=1, implementation_sha256=sha256(Path(__file__).read_bytes()).hexdigest())

    def instructions(self, contrast, selection):
        contrast = contrast.replace("at most TWO necessary", "at most " + str(self.maximum_probes) + " necessary")
        contrast = contrast.replace("Return YAML with EXACT fields:", "Return YAML with these base fields PLUS decision_contract below:")
        selection = selection.replace("Return YAML with EXACT fields:", "Return YAML with these base fields PLUS decision_basis below:")
        return contrast + CONTRAST_POLICY + f"\nLimits: probes<={self.maximum_probes}, max_rows<={self.maximum_probe_queries}, max_seconds<={self.maximum_probe_seconds}.\n", selection + SELECTION_POLICY

    def validate_probe(self, value, validator):
        spec = validator(value)
        require(spec.max_rows <= self.maximum_probe_queries and spec.max_seconds <= self.maximum_probe_seconds,
                "Probe exceeds the manifested decision-ready query/time allowance")
        return spec

    def repair_issues(self, error):
        return error.safe_issues if isinstance(error, DecisionPolicyError) else ()

    def validate_contrast(self, value, focus, admitted_evidence_ids):
        require(isinstance(value, dict) and "decision_contract" in value, "decision_ready_v2 contrast requires decision_contract")
        contract = value["decision_contract"]
        require(isinstance(contract, dict) and set(contract) == CONTRACT_FIELDS, "decision_contract fields differ from the declared schema")
        safe(contract)
        require(contract["focus_hash"] == (content_hash(focus) if focus else ""), "Decision focus hash changed")
        if focus:
            validate_focus(focus)
            require(value.get("question") == focus["question"] and
                [{k: row[k] for k in ("id", "meaning", "realization", "observation_requirements")} for row in value.get("alternatives", [])] == focus["alternatives"],
                "Focused question or operative alternatives changed")
            require(contract["fixed_controls"] == focus["controls"], "Focused fixed controls changed")
        require(all(text(contract[k]) for k in ("decision", "sufficiency_basis", "remaining_learner_question"))
                and strings(contract["fixed_controls"], nonempty=True)
                and strings(contract["permitted_changes"], nonempty=True)
                and strings(contract["existing_evidence_refs"]), "Decision scope and evidence/action basis must be explicit")
        require(set(contract["existing_evidence_refs"]).issubset(set(admitted_evidence_ids)),
                "Existing-evidence references must identify supplied feature evidence")
        require(contract["uncertainty_class"] in {"observation_resolvable", "learner_dependent", "mixed", "definition"}, "Unknown uncertainty class")
        require(contract["decision_scope"] in {"executable_choice", "interpretation_only", "fixed_design"}, "Unknown decision scope")
        require(contract["evidence_purpose"] == "decide", "Evidence sufficiency must concern a decision, not articulating a contrast")
        require(type(contract["sufficient_to_act"]) is bool and contract["sufficient_to_act"] == value.get("existing_evidence_sufficient"),
                "Existing-evidence sufficiency must mean sufficient to take the declared action")
        require(len(value.get("probes", [])) <= self.maximum_probes, "Too many probes for this decision-ready episode")
        choices = {row["id"] for row in value["alternatives"]}
        inputs = contract["input_status"]
        require(isinstance(inputs, list) and bool(inputs), "State availability separately from computation status")
        for row in inputs:
            require(isinstance(row, dict) and set(row) == INPUT_FIELDS, "Input status fields differ from the declared schema")
            require(text(row["requirement"]) and text(row["basis"]) and strings(row["alternative_ids"], nonempty=True)
                    and set(row["alternative_ids"]).issubset(choices), "Input status must bind a requirement to known alternatives")
            require(row["availability"] in {"available", "derivable", "unavailable"}
                    and row["computation"] in {"checked", "uncomputed", "failed"}, "Availability and computation must remain distinct")
        require(set().union(*(set(row["alternative_ids"]) for row in inputs)) == choices,
                "Input status must cover every alternative")
        maps = contract["action_map"]
        require(isinstance(maps, list) and bool(maps), "Declare a prospective evidence-to-action map")
        for row in maps:
            require(isinstance(row, dict) and set(row) == MAP_FIELDS and all(text(row[k]) for k in ("id", "condition", "rationale")),
                    "Action map fields must be explicit")
            require(row["basis_kind"] in BASIS_KINDS, "Unknown prospective decision basis")
            self._action(row, choices, contract, inputs)
        require(len({row["id"] for row in maps}) == len(maps) and contract["fallback_entry"] in {row["id"] for row in maps},
                "Fallback must name one unique prospective action entry")
        if value.get("probes"):
            actions = {(row["action"], tuple(row["selected_ids"]), row["expected_difference"]) for row in maps}
            require(len(actions) > 1, "A requested probe must be capable of changing a permitted action")
        return {k: v for k, v in value.items() if k != "decision_contract"}

    def _action(self, row, choices, contract, inputs):
        require(row["action"] in ACTIONS and strings(row["selected_ids"])
                and len(set(row["selected_ids"])) == len(row["selected_ids"])
                and set(row["selected_ids"]).issubset(choices), "Action map names an invalid action or alternative")
        require(row["expected_difference"] in CHANGES, "Unknown expected artifact difference")
        count = len(row["selected_ids"])
        require((row["action"] == "select" and count == 1) or (row["action"] == "both" and count >= 2)
                or (row["action"] not in {"select", "both"} and count == 0), "Action-map selection cardinality differs")
        if row["action"] in {"retain", "unresolved", "reject"}:
            require(row["expected_difference"] == "unchanged", "No-change actions cannot claim an executable difference")
        if contract["decision_scope"] != "executable_choice":
            require(row["expected_difference"] != "executable" or
                (contract["decision_scope"] == "fixed_design" and row["action"] == "passthrough"),
                "Interpretation-only or fixed-design scope cannot invent an executable alternative")
        if row["action"] in {"select", "both"} and row["expected_difference"] == "executable":
            require(not any(item["availability"] == "unavailable" and set(item["alternative_ids"]) & set(row["selected_ids"]) for item in inputs),
                    "A selected executable alternative requires its admitted inputs to be available or derivable")

    def validate_selection(self, value, contrast, probe_evidence):
        require(isinstance(value, dict) and "decision_basis" in value, "decision_ready_v2 selection requires decision_basis")
        basis, contract = value["decision_basis"], contrast["decision_contract"]
        require(isinstance(basis, dict) and set(basis) == BASIS_FIELDS, "decision_basis fields differ from the declared schema")
        safe(basis)
        require(basis["focus_hash"] == contract["focus_hash"] and basis["kind"] in BASIS_KINDS
                and strings(basis["evidence_refs"]) and all(text(basis[k]) for k in ("rationale", "remaining_learner_question"))
                and isinstance(basis["unforeseen_limitation"], str), "Decision basis must preserve focus and explicit uncertainty")
        require(basis["retention_basis"] in {"none", "task_scope", "evidence", "cost", "unavailable_input", "infeasible", "unresolved_learner_question"},
                "Retention requires a task/scope/evidence/cost reason; incumbent checked alone is insufficient")
        indexed = {row["id"]: row for row in contract["action_map"]}
        require(basis["map_entry"] in indexed, "Selection must name its prospective action entry")
        expected = indexed[basis["map_entry"]]
        same = (all(value[k] == expected[k] for k in ("action", "selected_ids"))
                and basis["expected_difference"] == expected["expected_difference"] and basis["kind"] == expected["basis_kind"])
        require(same or text(basis["unforeseen_limitation"]), "Selection departed from its action map without an unforeseen limitation")
        action = {"action": value["action"], "selected_ids": value["selected_ids"], "expected_difference": basis["expected_difference"]}
        self._action(action, {row["id"] for row in contrast["alternatives"]}, contract, contract["input_status"])
        if value["action"] in {"retain", "unresolved", "reject"}:
            require(basis["retention_basis"] != "none", "No-change action needs an explicit retention/nonrealization basis")
        available = set(contract["existing_evidence_refs"]) | {row.evidence_id for row in probe_evidence if row.summary.get("status") == "complete"}
        require(set(basis["evidence_refs"]).issubset(available), "Decision references must identify admitted complete evidence")
        if basis["kind"] == "observation_grounded":
            require(bool(basis["evidence_refs"]), "Observed choice must reference admitted complete evidence")
        return {k: v for k, v in value.items() if k != "decision_basis"}


CONTRAST_POLICY = """
decision_ready_v2: sufficiency means enough to DECIDE an allowed action, not merely
to articulate alternatives. A feasible derivable-but-uncomputed quantity is not an
unavailable input or evidence against that alternative. Common qualification checks
a selected new program. A definition/domain-prior provisional test is permitted
without proof of physical truth or learner usefulness. Retain/both/unresolved remain
legal; do not force a probe or changed feature. Unknown utility alone is not a veto.
If construction_focus is supplied, copy its question and its alternatives' id,
meaning, realization and observation_requirements EXACTLY, in order. Copy its controls
into fixed_controls. This is standalone focus, NOT an incoming development proposal;
both/retain remain allowed. Do not retopic, loosen controls or use hidden prior results.
Classify identical functions as interpretation_only or fixed_design; no invented
executable-design credit. A fixed learner-dependent request may simply pass through.
Request a probe only if plausible results could change a permitted action. State a
fallback for weak/mixed evidence. Support/nonzero variance cannot establish utility.
Add EXACT decision_contract fields:
  focus_hash: <supplied construction_focus_hash, or empty>
  decision: <actual operational choice>
  fixed_controls: [<what stays fixed>]
  permitted_changes: [<what can change>]
  uncertainty_class: observation_resolvable | learner_dependent | mixed | definition
  decision_scope: executable_choice | interpretation_only | fixed_design
  evidence_purpose: decide
  input_status: [{requirement: <text>, alternative_ids: [<ids>], availability: available | derivable | unavailable, computation: checked | uncomputed | failed, basis: <why>}]
  sufficient_to_act: <same boolean as existing_evidence_sufficient, relative to acting>
  sufficiency_basis: <why acting now is defensible, or what is missing>
  existing_evidence_refs: [<supplied feature evidence ids used; never invented>]
  action_map: [{id: <id>, condition: <possible useful observation or explicit prior>, basis_kind: observation_grounded | definition_or_domain_prior | provisional_test | unresolved, action: select | both | retain | unresolved | reject | passthrough, selected_ids: [<ids>], expected_difference: executable | interpretation_only | unchanged, rationale: <warrant and limits>}]
  fallback_entry: <action-map id for weak/mixed evidence>
  remaining_learner_question: <what admitted observations cannot establish>
"""

SELECTION_POLICY = """
decision_ready_v2: follow a predeclared action entry, or explicitly explain a genuine
unforeseen limitation. Distinguish an observed choice, a definition/domain prior,
a provisional test artifact and unresolved uncertainty. Uncomputed is not unsupported;
incumbent-only checks cannot alone justify retention. A defensible provisional
construction is allowed, not required. An interpretation-only action cannot earn
executable-change credit. An unchanged/unresolved result is not automatically
productive construction. No evidence here proves utility or unique physical truth.
Add EXACT decision_basis fields:
  focus_hash: <same as decision_contract.focus_hash>
  kind: observation_grounded | definition_or_domain_prior | provisional_test | unresolved
  map_entry: <prospective action-map id>
  evidence_refs: [<admitted evidence ids actually used>]
  rationale: <why this action is warranted, with support limits>
  unforeseen_limitation: <empty if the prospective action map was followed>
  expected_difference: executable | interpretation_only | unchanged
  retention_basis: none | task_scope | evidence | cost | unavailable_input | infeasible | unresolved_learner_question
  remaining_learner_question: <unknown utility/interpretation claims kept external>
"""

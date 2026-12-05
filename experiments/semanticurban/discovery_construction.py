"""Outcome-free construction for one frozen, matched discovery question.

This is an additive afternoon-study adapter, not a change to archived C runs.
The ordinary arm and this arm receive the same nominated relationship. C owns
its measurement/reference/support choice within the frozen question's controls.
No learner evaluation or outcome recovery is called by this module.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from tests.auto_prompting.aprompt.construction_decision_policy import DecisionReadyPolicy
from tests.auto_prompting.aprompt.semantic_construction import (
    ConstructionFailure, ConstructionQuestion, construct_candidate,
    finalized_construction_receipt,
)
from tests.auto_prompting.aprompt.semantic_study_state import (
    CandidateArtifact, FeatureEvidence, content_hash, plain,
)
from tests.auto_prompting.aprompt.semantic_llm import write_json


SCHEMA = "semanticurban.matched-discovery-construction.v1"

CHOICE_AUTHORITY = """
MATCHED DISCOVERY CHOICE AUTHORITY:
The incoming question nominates a relationship, not a mandated winning formula.
Keep that question, the complete recipient and all fixed controls unchanged.
Construction owns the concrete measurement, reference, support and honest
fallback within that relationship; ordinary realization owns the same choices
in the comparator. Do not introduce a different nominated relationship.
Name at least two credible executable realizations whose distinction could
matter on these supplied observations. A rewording or an identical computation
is not a consequential alternative. If the question actually fixes every
computation, label that limitation and pass through honestly.
When a probe would influence the choice, favor paired named counters/contrasts
on identical query observations: whether the differing support occurs, how
often corresponding measurements differ, and why that evidence would change
the permitted action. Do not infer learned utility from activation or variance.
The fixed support sample is conditional, not a population-frequency estimate.
No probe, changed feature, or asserted winner is mandatory. Unknown task utility
alone does not veto an otherwise defensible provisional construction.
"""


@dataclass(frozen=True)
class MatchedQuestionPolicy(DecisionReadyPolicy):
    maximum_probes: int = 2
    maximum_probe_queries: int = 192
    maximum_probe_seconds: int = 60

    def instructions(self, contrast, selection):
        first, second = super().instructions(contrast, selection)
        return first + CHOICE_AUTHORITY, second + CHOICE_AUTHORITY

    def to_dict(self):
        return {
            **super().to_dict(),
            "name": "matched_question_v1",
            "parent_policy": "decision_ready_v2",
            "adapter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        }


def _save_exact(path, value):
    path = Path(path)
    value = plain(value)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8-sig")) != value:
            raise ValueError("Immutable matched-construction record differs: " + path.name)
    else:
        write_json(path, value)


def _question(nomination):
    """Accept an existing public proposal or a projected public question only."""
    view = plain(nomination.generation_view() if hasattr(nomination, "generation_view") else nomination)
    if not isinstance(view, dict):
        raise TypeError("Matched nomination must be a public question mapping")
    if any(not isinstance(view.get(key), str) or not view[key].strip()
           for key in ("concern", "hypothesis", "intervention")):
        raise ValueError("Matched question needs concern, hypothesis and intervention")
    controls = view.get("controls")
    if not isinstance(controls, list) or not controls or any(not isinstance(x, str) or not x.strip() for x in controls):
        raise ValueError("Matched question needs explicit fixed controls")
    # Same structural outcome-key rejection as the other feature-side services.
    # This checks typed fields, not arbitrary free-text semantic information flow.
    FeatureEvidence("observation", view)
    return ConstructionQuestion(view, content_hash({"kind": SCHEMA + ".question", "view": view}))


class _ConstructionOnlyRuntime:
    """Small explicit surface: construction cannot call a learner route here."""
    def __init__(self, runtime):
        self.directory = runtime.directory
        self.config = runtime.config
        self.llm = runtime.llm
        self.construction_adapter = runtime.construction_adapter
        self._runtime = runtime

    def build(self, *args, **kwargs):
        return self._runtime.build(*args, **kwargs)

    def qualify(self, *args, **kwargs):
        return self._runtime.qualify(*args, **kwargs)

    def evaluate(self, *args, **kwargs):
        raise RuntimeError("Matched construction has no learner-evaluation capability")

    def recover(self, *args, **kwargs):
        raise RuntimeError("Matched construction has no outcome-recovery capability")


def construct_same_question(runtime, incumbent, nomination, evidence, *,
                            name="matched-construction", maximum_probe_queries=192,
                            maximum_probe_seconds=60):
    """Return ``(selected_candidate, public_receipt)`` without any learner fit.

    ``nomination`` is the exact ordinary arm's proposal (generation_view) or
    that same public mapping. The caller freezes both arms before any scoring.
    Its runtime owns API/deadline guards, additive-width controls and standard
    bounded qualification. Two C probes are available, never required.
    """
    if not isinstance(incumbent, CandidateArtifact):
        raise TypeError("Matched construction needs a frozen CandidateArtifact")
    if not isinstance(evidence, tuple) or any(not isinstance(x, FeatureEvidence) for x in evidence):
        raise TypeError("Matched construction accepts restricted feature evidence only")
    question = _question(nomination)
    policy = MatchedQuestionPolicy(maximum_probe_queries=maximum_probe_queries,
                                  maximum_probe_seconds=maximum_probe_seconds)
    folder = Path(runtime.directory) / "matched_construction" / name
    contract = {
        "schema": SCHEMA, "parent_id": incumbent.candidate_id,
        "incoming_question": question.generation_view(),
        "incoming_question_hash": content_hash(question.generation_view()),
        "feature_evidence_ids": [x.evidence_id for x in evidence],
        "policy": policy.to_dict(),
        "information_policy": "Outcome-free; same frozen question/recipient as ordinary comparator",
        "statistical_review_policy": "Common qualification-only policy; no new distribution-review claim",
        "new_learner_fits": 0,
    }
    _save_exact(folder / "contract.json", contract)
    restricted = _ConstructionOnlyRuntime(runtime)
    try:
        selected = construct_candidate(restricted, incumbent, evidence,
            name=name, proposal=question, policy=policy)
    except ConstructionFailure as error:
        _save_exact(folder / "technical_failure.json", {
            "schema": SCHEMA + ".failure", "contract_hash": content_hash(contract),
            "construction_receipt": error.receipt, "new_learner_fits": 0,
            "meaning": "Technical failure, not evidence that unchanged features are better",
        })
        raise
    receipt = finalized_construction_receipt(restricted, name)
    if receipt["incoming_question_hash"] != contract["incoming_question_hash"]:
        raise ValueError("Construction receipt changed the matched incoming question")
    result = {
        "schema": SCHEMA + ".result", "contract_hash": content_hash(contract),
        "parent_id": incumbent.candidate_id, "selected_id": selected.candidate_id,
        "changed": selected.transformation_id != incumbent.transformation_id,
        "construction_receipt": receipt, "new_learner_fits": 0,
        "utility_established": False,
    }
    selected.save(folder / "selected_candidate.json")
    _save_exact(folder / "result.json", result)
    return selected, result


def cli_inputs(config):
    """Resolve a separate C run from a pinned, already frozen ordinary arm."""
    from experiments.semanticurban import development_feedback as bridge
    from experiments.semanticurban import discovery_study as discovery
    if config.get("schema") != SCHEMA + ".config":
        raise ValueError("Wrong matched-construction CLI config schema")
    base_path = bridge.checked(config["ordinary_config"])
    base = discovery.load(base_path)
    parent, evidence = discovery.verify_config(base)
    if base["policy"] != "ordinary":
        raise ValueError("Matched C comparator must be the preselected ordinary arm")
    audit_path = bridge.checked(config["ordinary_audit"])
    if audit_path.resolve() != (Path(base["output_dir"]) / "formation_audit.json").resolve():
        raise ValueError("Matched C nomination must come from its pinned ordinary arm")
    audit = discovery.load(audit_path)
    review = discovery.validate_nomination(audit["review"])
    if review["action"] != "propose":
        raise ValueError("The preselected ordinary attempt did not nominate a relationship")
    # The ordinary arm may fail realization; that does not authorize a redraw of
    # its valid frozen nomination, and C still tests precisely that nomination.
    ordinary_result = discovery.load(Path(base["output_dir"]) / "formation_result.json")
    if ordinary_result.get("root_id") != parent.candidate_id:
        raise ValueError("Ordinary nomination identifies another recipient")
    if ordinary_result.get("audit") != bridge.pin(audit_path):
        raise ValueError("Pinned ordinary nomination is not its frozen audit")
    output = Path(config["output_dir"]).resolve()
    if (not output.is_relative_to(bridge.REPO)
            or output == Path(base["output_dir"]).resolve()
            or output.is_relative_to(Path(base["shared_dir"]).resolve())):
        raise ValueError("Matched C requires a separate in-mirror output namespace")
    runtime_config = {**base, "output_dir": str(output), "trial_id": config["trial_id"],
                      "construction": True, "development_revision": False}
    request = discovery.nomination_request(parent, review, evidence)
    return runtime_config, parent, evidence, request


def main(argv=None):
    from experiments.semanticurban import development_feedback as bridge
    from experiments.semanticurban import discovery_study as discovery
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--form", action="store_true")
    args = parser.parse_args(argv)
    config = discovery.load(args.config)
    runtime_config, parent, evidence, request = cli_inputs(config)
    if not args.form:
        result = dict(status="plan", parent_id=parent.candidate_id,
            ordinary_trial_id=discovery.load(bridge.checked(config["ordinary_config"]))["trial_id"],
            incoming_question_hash=content_hash(request.proposal.generation_view()),
            maximum_probes=2, maximum_probe_queries=192, maximum_probe_seconds=60,
            maximum_new_features=runtime_config["maximum_new_features"],
            automatic_training=False, new_learner_fits=0)
    else:
        discovery.deadline(runtime_config, api=True)
        runtime = discovery.runtime_for(runtime_config)
        _save_exact(Path(runtime_config["output_dir"]) / "matched_cli_identity.json", {
            "config": bridge.pin(args.config), "ordinary_config": config["ordinary_config"],
            "ordinary_audit": config["ordinary_audit"], "implementation": bridge.pin(__file__),
        })
        _, result = construct_same_question(runtime, parent, request.proposal, evidence)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

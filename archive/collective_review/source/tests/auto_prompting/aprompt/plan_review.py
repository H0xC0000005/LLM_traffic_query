"""One bounded, observation-free review of the concrete expert plan collection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .io_utils import dump_yaml, write_yaml
from .models import ExpertState, Message, TopicRecord
from .parsing import parse_yaml_response, validate_expert_topic, validate_feature_plan


REVIEW_MODES = {"b-fixed", "b-full"}


class PlanReviewError(ValueError):
    """A recorded review-protocol failure, not a downstream runtime score."""


def validate_plan_review(obj: Any, expert_ids: list[str]) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise PlanReviewError("Plan review must be a mapping.")
    required = ("mechanism_inventory", "decisions", "advisory_gaps",
                "topics_semantically_disjoint", "overlap_groups")
    if missing := [key for key in required if key not in obj]:
        raise PlanReviewError(f"Plan review lacks required fields: {missing}.")
    if type(obj["topics_semantically_disjoint"]) is not bool:
        raise PlanReviewError("topics_semantically_disjoint must be a YAML boolean.")
    for key in ("mechanism_inventory", "decisions", "advisory_gaps", "overlap_groups"):
        if not isinstance(obj[key], list):
            raise PlanReviewError(f"{key} must be a list.")
    decisions = obj["decisions"]
    if len(decisions) != len(expert_ids):
        raise PlanReviewError("Review must decide for every expert exactly once.")
    seen = set()
    for decision in decisions:
        if not isinstance(decision, dict):
            raise PlanReviewError("Every review decision must be a mapping.")
        expert = decision.get("expert_id")
        if expert not in expert_ids or expert in seen:
            raise PlanReviewError("Unknown or repeated expert in review decisions.")
        seen.add(expert)
        if not isinstance(decision.get("action"), str) or decision["action"] not in {"keep", "revise"}:
            raise PlanReviewError("Review actions are limited to keep/revise.")
        if not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
            raise PlanReviewError("Every decision needs a nonempty reason.")
        if decision["action"] == "revise" and (
            not isinstance(decision.get("feedback"), str) or not decision["feedback"].strip()
        ):
            raise PlanReviewError("A revise action needs concrete feedback.")
    inventory_ids = []
    for item in obj["mechanism_inventory"]:
        if not isinstance(item, dict) or item.get("expert_id") not in expert_ids:
            raise PlanReviewError("Mechanism inventory contains an unknown expert.")
        inventory_ids.append(item["expert_id"])
        for field in ("task_mechanism", "information_sources", "expected_complementarity"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise PlanReviewError(f"Mechanism inventory needs {field} text.")
    if sorted(inventory_ids) != sorted(expert_ids):
        raise PlanReviewError("Mechanism inventory must cover every expert once.")
    if any(not isinstance(gap, str) for gap in obj["advisory_gaps"]):
        raise PlanReviewError("advisory_gaps must contain text.")
    for group in obj["overlap_groups"]:
        if not isinstance(group, dict):
            raise PlanReviewError("Every overlap group must be a mapping.")
        members = group.get("expert_ids")
        if (not isinstance(members, list) or len(members) < 2
                or any(not isinstance(member, str) for member in members)
                or len(set(members)) != len(members)
                or set(members).difference(expert_ids)):
            raise PlanReviewError("An overlap group needs distinct known expert IDs.")
        if not isinstance(group.get("reason"), str) or not group["reason"].strip():
            raise PlanReviewError("An overlap group needs a concrete semantic reason.")
    if obj["topics_semantically_disjoint"] == bool(obj["overlap_groups"]):
        raise PlanReviewError("Topic-separation verdict and overlap groups disagree.")
    return obj


class PlanReviewCoordinator:
    """Review -> at most one revision/expert -> final record-only review.

    The final review also qualifies topic separation. Its unresolved coverage
    advice is retained without another loop or a fallback to another recipe.
    """

    def __init__(self, *, experts: list[ExpertState], plans: dict[str, Any], template_store: Any,
                 task_variables: dict[str, Any], llm_client: Any, run_dir: Path,
                 mode: str, information_contract: dict[str, Any],
                 baseline_feature_semantics: str, log_call: Callable[..., None]):
        if mode not in REVIEW_MODES:
            raise ValueError(f"Unknown plan-review mode {mode!r}.")
        self.experts = experts
        self.plans = deepcopy(plans)
        self.templates = template_store
        self.task = task_variables
        self.llm = llm_client
        self.run_dir = Path(run_dir)
        self.mode = mode
        self.contract = information_contract
        self.baseline = baseline_feature_semantics
        self.log_call = log_call
        self.expert_ids = [expert.expert_id for expert in experts]
        if len(set(self.expert_ids)) != len(self.expert_ids) or set(plans) != set(self.expert_ids):
            raise ValueError("Plan review requires one plan per distinct expert.")
        self.calls = 0
        self.revisions: list[str] = []
        self.last_response_text = ""

    def _context(self) -> dict[str, Any]:
        # Deliberate static allowlist: no learner/distribution/result artifacts.
        keys = ("task_name", "general_prior", "scenario_prior", "scenario_instance", "feature_plan_prior")
        return {key: self.task.get(key, "") for key in keys} | {
            "workflow_variant": self.mode,
            "information_contract_yaml": dump_yaml(self.contract),
            "baseline_feature_semantics": self.baseline,
            "expert_topic_mapping_yaml": dump_yaml([expert.current_topic.to_prompt_dict() for expert in self.experts]),
            "expert_feature_plans_yaml": dump_yaml(self.plans),
            "topic_revision_policy": (
                "Keep each existing topic identity unchanged; revise its concrete realization only."
                if self.mode == "b-fixed" else
                "A flagged expert may refine or replace its topic together with its plan. "
                "Retain atomic, peer-sized, semantically disjoint topics and the same expert IDs."
            ),
        }

    def _call(self, key: str, messages: list[Message], *, role: str, expert_id: str | None,
              validator: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        self.calls += 1
        if self.calls > 2 + len(self.experts):
            raise PlanReviewError("The bounded plan-review call budget is exhausted.")
        result = self.llm.generate(messages)
        self.last_response_text = result.text
        try:
            parsed = validator(parse_yaml_response(result.text))
        except Exception as error:
            failure = {"role": role, "expert_id": expert_id, "template_key": key,
                       "error": str(error), "response_text": result.text}
            write_yaml(self.run_dir / "plan_review_failed_call.yaml", failure)
            self.log_call(role=role, expert_id=expert_id, template_key=key, messages=messages,
                          response_text=result.text, parsed={"validation_error": str(error)})
            raise
        self.log_call(role=role, expert_id=expert_id, template_key=key, messages=messages,
                      response_text=result.text, parsed=parsed)
        return parsed

    def _review(self, stage: str) -> dict[str, Any]:
        key = "coordinator.review_feature_plans"
        messages = self.templates.render_messages(key, self._context() | {"review_stage": stage})
        review = self._call(key, messages, role=f"plan_review_{stage}", expert_id=None,
                            validator=lambda obj: validate_plan_review(obj, self.expert_ids))
        write_yaml(self.run_dir / f"plan_review_{stage}.yaml", review)
        return review

    def _revise(self, expert: ExpertState, decision: dict[str, Any], review: dict[str, Any]) -> None:
        previous = expert.current_topic.to_prompt_dict()
        context = self._context() | {
            "expert_id": expert.expert_id,
            "current_topic_yaml": dump_yaml(previous),
            "feature_plan_yaml": dump_yaml(self.plans[expert.expert_id]),
            "review_feedback_yaml": dump_yaml(decision),
            "collection_review_yaml": dump_yaml(review),
        }
        key = "expert.revise_feature_plan"
        messages = self.templates.render_messages(key, context)
        expert.history.extend(messages)

        def validate(obj: Any) -> dict[str, Any]:
            plan = validate_feature_plan(obj)
            if not isinstance(obj.get("topic"), dict):
                raise PlanReviewError("A revised plan must retain or update an explicit topic.")
            topic = validate_expert_topic(obj["topic"])
            if self.mode == "b-fixed" and any(topic[k] != previous[k] for k in topic):
                raise PlanReviewError("Fixed-topic review cannot change topic identity or summary.")
            return {"topic": topic, "feature_plan": plan["feature_plan"]}

        parsed = self._call(key, expert.history, role="expert_plan_revision", expert_id=expert.expert_id,
                            validator=validate)
        expert.history.append(Message(role="assistant", content=self.last_response_text))
        if any(parsed["topic"][key] != previous[key] for key in parsed["topic"]):
            expert.set_topic(TopicRecord(expert_id=expert.expert_id,
                                         round_id=expert.current_topic.round_id + 1,
                                         **parsed["topic"]))
        self.plans[expert.expert_id] = {
            "expert_id": expert.expert_id, "topic": expert.current_topic.to_prompt_dict(),
            "response": {"feature_plan": parsed["feature_plan"]},
            "plan_review_revision": 1,
        }
        self.revisions.append(expert.expert_id)

    def run(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if any(expert.current_topic is None for expert in self.experts):
            raise ValueError("Every expert needs its current topic before plan review.")
        write_yaml(self.run_dir / "initial_expert_feature_plans.yaml", self.plans)
        write_yaml(self.run_dir / "initial_final_topics.yaml", [asdict(e.current_topic) for e in self.experts])
        initial = self._review("initial")
        decisions = {item["expert_id"]: item for item in initial["decisions"]}
        for expert in self.experts:
            if decisions[expert.expert_id]["action"] == "revise":
                self._revise(expert, decisions[expert.expert_id], initial)
        final = self._review("final")
        receipt = {
            "workflow_variant": self.mode, "review_calls": 2,
            "expert_revision_calls": len(self.revisions), "total_calls": self.calls,
            "revised_experts": self.revisions,
            "topics_semantically_disjoint": final["topics_semantically_disjoint"],
            "advisory_gaps": final["advisory_gaps"],
            "unresolved_revision_advice": [d for d in final["decisions"] if d["action"] == "revise"],
            "qualification": "passed" if final["topics_semantically_disjoint"] else "topic_overlap_unresolved",
            "no_extra_statistical_correction": True,
            "limits": ["Reviewer judgments are recorded semantic assessments, not downstream-performance evidence.",
                       "An unresolved advisory coverage gap does not classify executable features as runtime-invalid."],
        }
        write_yaml(self.run_dir / "plan_review_result.yaml", receipt)
        write_yaml(self.run_dir / "expert_feature_plans.yaml", self.plans)
        write_yaml(self.run_dir / "final_topics.yaml", [asdict(e.current_topic) for e in self.experts])
        write_yaml(self.run_dir / "plan_review_topic_history.yaml", {
            e.expert_id: [asdict(topic) for topic in e.topic_history] for e in self.experts
        })
        if not final["topics_semantically_disjoint"]:
            raise PlanReviewError("Final plan review retains semantic topic overlap; the bounded cycle is exhausted.")
        return self.plans, receipt

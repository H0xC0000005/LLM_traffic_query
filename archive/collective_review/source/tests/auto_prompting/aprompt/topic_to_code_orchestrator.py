from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import json
from typing import Any
from uuid import uuid4

from .contracts import (
    ContractValidationError, validate_assembly_contract, validate_code_contract,
    validate_information_contract, validate_plan_contract,
    runtime_bindings_manifest,
)
from .io_utils import append_jsonl, dump_yaml, write_text, write_yaml
from .llm import LLMClient
from .models import ExpertState, LLMCallLog, Message
from .parsing import (
    parse_yaml_response,
    validate_assembler_result,
    validate_expert_feature_code,
    validate_feature_plan,
)
from .template_renderer import TemplateStore
from .plan_review import PlanReviewCoordinator


class TopicToCodeOrchestrator:
    """Procedural phase-2 orchestrator: final topics -> expert code -> assembled function.

    This class consumes the existing ExpertState objects from topic formation so that
    every expert keeps its full local prompt history for later statistical correction.
    """

    def __init__(
        self,
        experts: list[ExpertState],
        template_store: TemplateStore,
        task_variables: dict[str, Any],
        llm_client: LLMClient,
        run_dir: str | Path,
        interactive: bool = True,
        call_index: int = 0,
        enable_feature_plan_web_search: bool = False,
        enable_assembler_web_search: bool = False,
        workflow_variant: str = "reference",
        information_contract: dict[str, Any] | None = None,
        baseline_feature_semantics: str | None = None,
        preserve_assembler_plans: bool = False,
    ) -> None:
        if workflow_variant not in {"reference", "contract", "b-fixed", "b-full"}:
            raise ValueError(f"Unknown workflow variant {workflow_variant!r}.")
        self.experts = experts
        self.template_store = template_store
        self.task_variables = task_variables
        self.llm = llm_client
        self.run_dir = Path(run_dir)
        self.interactive = interactive
        self.call_index = call_index
        self.round_id = 0
        self.expert_feature_plans: dict[str, dict[str, Any]] = {}
        self.expert_code_pieces: dict[str, dict[str, Any]] = {}
        self.assembler_result: dict[str, Any] | None = None
        self.enable_feature_plan_web_search = enable_feature_plan_web_search
        self.enable_assembler_web_search = enable_assembler_web_search
        self.workflow_variant = workflow_variant
        self.information_contract = (information_contract if information_contract is not None
                                     else task_variables.get("information_contract"))
        self.baseline_feature_semantics = (
            baseline_feature_semantics if baseline_feature_semantics is not None
            else str(task_variables.get("baseline_feature_semantics", ""))
        )
        self.contract_checks_enabled = workflow_variant != "reference"
        self.preserve_assembler_plans = preserve_assembler_plans or self.contract_checks_enabled

    def run(self) -> dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.preserve_assembler_plans:
            write_yaml(self.run_dir / "assembler_plan_propagation.yaml", {
                "preserve_assembler_plans": True,
                "reason": "Keep dedicated plan content before de-duplicating nested repeated context.",
                "common_plumbing_repair": True,
                "contract_metadata_required": self.contract_checks_enabled,
            })
        if self.contract_checks_enabled:
            self._check_contract("information", validate_information_contract(self.information_contract))
            write_yaml(self.run_dir / "resolved_information_contract.yaml", self.information_contract)
            write_yaml(self.run_dir / "workflow_refinement.yaml", {
                "workflow_variant": self.workflow_variant,
                "contract_checks_enabled": True,
                "extra_llm_repair_calls": 0,
                "statistical_correction_passes": 1,
            })
        self._generate_feature_plans()
        if self.workflow_variant in {"b-fixed", "b-full"}:
            reviewer = PlanReviewCoordinator(
                experts=self.experts, plans=self.expert_feature_plans,
                template_store=self.template_store, task_variables=self.task_variables,
                llm_client=self.llm, run_dir=self.run_dir, mode=self.workflow_variant,
                information_contract=self.information_contract,
                baseline_feature_semantics=self.baseline_feature_semantics,
                log_call=self._log_call,
            )
            self.expert_feature_plans, _ = reviewer.run()
        if self.contract_checks_enabled:
            for expert_id, record in self.expert_feature_plans.items():
                self._check_contract(f"plan_{expert_id}", validate_plan_contract(record, self.information_contract))
        self._show_phase2_object("Scenario-specific feature plans", self.expert_feature_plans)
        self._pause("Review the expert feature plans above. Press ENTER to synthesize expert code pieces.")

        self._synthesize_expert_code()
        self._show_phase2_object("Expert code pieces without full code blocks", self._redact_code_fields(self.expert_code_pieces))
        self._pause("Review the expert code metadata above. Press ENTER to send all pieces to the assembler.")

        result = self._assemble_feature_function()
        self._show_phase2_object("Assembler result without final code block", self._redact_code_fields(result))
        self._pause("Review the assembler result above. Press ENTER to finish phase 2.")
        return result
    
    def _feature_plan_tools(self) -> list[dict[str, Any]] | None:
        if not self.enable_feature_plan_web_search:
            return None
        return [{"type": "web_search"}]

    # Assembler API-resolution support: enable web search only for the final
    # assembler call, where simulator/library API details must be resolved.
    def _assembler_tools(self) -> list[dict[str, Any]] | None:
        if not self.enable_assembler_web_search:
            return None
        return [{"type": "web_search"}]

    def _generate_feature_plans(self) -> None:
        for expert in self.experts:
            if expert.current_topic is None:
                raise ValueError(f"Expert {expert.expert_id} has no final topic.")
            context = self._base_context() | {
                "current_topic_yaml": dump_yaml(expert.current_topic.to_prompt_dict()),
            }
            messages = self.template_store.render_messages("expert.apply_topic_to_scenario", context)
            expert.history.extend(messages)
            result = self.llm.generate(expert.history, tools=self._feature_plan_tools())
            expert.history.append(Message(role="assistant", content=result.text))
            parsed = validate_feature_plan(parse_yaml_response(result.text))
            self.expert_feature_plans[expert.expert_id] = {
                "expert_id": expert.expert_id,
                "topic": expert.current_topic.to_prompt_dict(),
                "response": parsed,
            }
            self._log_call(
                role="expert_feature_plan",
                expert_id=expert.expert_id,
                template_key="expert.apply_topic_to_scenario",
                messages=expert.history[:-1],
                response_text=result.text,
                parsed=parsed,
            )

        write_yaml(self.run_dir / "expert_feature_plans.yaml", self.expert_feature_plans)

    def _synthesize_expert_code(self) -> None:
        for expert in self.experts:
            if expert.current_topic is None:
                raise ValueError(f"Expert {expert.expert_id} has no final topic.")
            feature_plan = self.expert_feature_plans.get(expert.expert_id)
            if feature_plan is None:
                raise ValueError(f"Expert {expert.expert_id} has no feature plan.")
            context = self._base_context() | {
                "current_topic_yaml": dump_yaml(expert.current_topic.to_prompt_dict()),
                "feature_plan_yaml": dump_yaml(feature_plan),
            }
            messages = self.template_store.render_messages("expert.synthesize_feature_code", context)
            expert.history.extend(messages)
            result = self.llm.generate(expert.history)
            expert.history.append(Message(role="assistant", content=result.text))
            parsed = validate_expert_feature_code(parse_yaml_response(result.text))
            self.expert_code_pieces[expert.expert_id] = {
                "expert_id": expert.expert_id,
                "topic": expert.current_topic.to_prompt_dict(),
                "feature_plan": feature_plan,
                "response": parsed,
            }
            self._show_phase2_object(
                f"Code synthesis output for {expert.expert_id} without code block",
                self._redact_code_fields(self.expert_code_pieces[expert.expert_id]),
            )
            self._pause(f"Review code synthesis metadata for {expert.expert_id}. Press ENTER to continue.")
            self._log_call(
                role="expert_feature_code",
                expert_id=expert.expert_id,
                template_key="expert.synthesize_feature_code",
                messages=expert.history[:-1],
                response_text=result.text,
                parsed=parsed,
            )

        write_yaml(self.run_dir / "expert_code_pieces.yaml", self.expert_code_pieces)
        if self.contract_checks_enabled:
            for expert_id, record in self.expert_code_pieces.items():
                self._check_contract(f"code_{expert_id}", validate_code_contract(
                    record, self.expert_feature_plans[expert_id], self.information_contract))

    def _assemble_feature_function(self) -> dict[str, Any]:
        expert_topic_mapping = [
            expert.current_topic.to_prompt_dict()
            for expert in self.experts
            if expert.current_topic is not None
        ]
        # Assembler input de-duplication: keep full internal artifacts on disk,
        # but provide slimmer assembler-facing views to avoid repeating topic,
        # feature-plan, and external-reference material in the rendered prompt.
        assembler_feature_plans = self._expert_feature_plans_for_assembler()
        assembler_code_pieces = self._expert_code_pieces_for_assembler()
        context = self._base_context() | {
            "expert_topic_mapping_yaml": dump_yaml(expert_topic_mapping),
            "expert_feature_plans_yaml": dump_yaml(assembler_feature_plans),
            "expert_code_pieces_yaml": dump_yaml(assembler_code_pieces),
        }
        messages = self.template_store.render_messages("assembler.assemble_feature_function", context)
        result = self.llm.generate(messages, tools=self._assembler_tools())
        parsed = validate_assembler_result(parse_yaml_response(result.text))
        self.assembler_result = parsed

        write_yaml(self.run_dir / "assembler_result.yaml", parsed)
        write_text(self.run_dir / "assembled_feature_function.py", parsed["feature_engineering_function_code"])
        write_yaml(self.run_dir / "expert_feature_mapping.yaml", parsed["expert_feature_mapping"])
        self._log_call(
            role="assembler",
            expert_id=None,
            template_key="assembler.assemble_feature_function",
            messages=messages,
            response_text=result.text,
            parsed=parsed,
        )
        if self.contract_checks_enabled:
            self._check_contract("assembly", validate_assembly_contract(
                parsed, self.expert_code_pieces, self.information_contract))
        if self.contract_checks_enabled or self.preserve_assembler_plans:
            manifest = runtime_bindings_manifest(parsed, extractor_sha256=sha256(
                (self.run_dir / "assembled_feature_function.py").read_bytes()).hexdigest())
            (self.run_dir / "runtime_bindings.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return parsed


    # Assembler input de-duplication: topic identities are provided once through
    # expert_topic_mapping_yaml, and full feature plans are provided once through
    # expert_feature_plans_yaml. These helpers only slim the assembler prompt;
    # self.expert_feature_plans and self.expert_code_pieces remain full trace data.
    def _expert_feature_plans_for_assembler(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for expert_id, record in self.expert_feature_plans.items():
            payload = record.get("response", record)
            # The legacy filter also removes a top-level feature_plan wrapper.
            # The separately opted-in common plumbing repair retains the plan.
            # It is also available to reference recipes without metadata checks.
            if self.preserve_assembler_plans:
                payload = payload.get("feature_plan", payload)
            result[expert_id] = {
                "expert_id": expert_id,
                "response": self._drop_assembler_duplicate_fields(payload),
            }
        return result

    def _expert_code_pieces_for_assembler(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for expert_id, record in self.expert_code_pieces.items():
            result[expert_id] = {
                "expert_id": expert_id,
                "response": self._drop_assembler_duplicate_fields(record.get("response", record)),
            }
        return result

    def _drop_assembler_duplicate_fields(self, obj: Any) -> Any:
        duplicate_keys = {
            # Topic identity is already supplied by expert_topic_mapping_yaml.
            "topic",
            "current_topic",
            "final_topic",
            # Full feature plans are already supplied by expert_feature_plans_yaml.
            "feature_plan",
            "scenario_feature_plan",
            # External/reference material is useful for expert planning but not
            # needed by the assembler once plan/code outputs have been produced.
            "external_reference_context",
            "external_reference_context_yaml",
            "external_references",
            "retrieved_context",
            "retrieved_references",
            "reference_context",
            "reference_material",
            "referenced_approaches",
            "references",
            "sources",
        }
        if isinstance(obj, dict):
            return {
                key: self._drop_assembler_duplicate_fields(value)
                for key, value in obj.items()
                if key not in duplicate_keys
            }
        if isinstance(obj, list):
            return [self._drop_assembler_duplicate_fields(value) for value in obj]
        return obj

    def _base_context(self) -> dict[str, Any]:
        context = dict(self.task_variables)
        # Safe default for templates that support retrieval/RAG context, while keeping it task-configurable.
        context.setdefault("external_reference_context_yaml", "[]")
        if self.contract_checks_enabled:
            context.update(
                workflow_variant=self.workflow_variant,
                information_contract_yaml=dump_yaml(self.information_contract),
                baseline_feature_semantics=self.baseline_feature_semantics,
            )
        return context

    def _check_contract(self, name: str, report: dict[str, Any]) -> None:
        write_yaml(self.run_dir / "contract_checks" / f"{name}.yaml", report)
        if not report["ok"]:
            raise ContractValidationError(report)

    def _log_call(
        self,
        role: str,
        expert_id: str | None,
        template_key: str,
        messages: list[Message],
        response_text: str,
        parsed: Any,
    ) -> None:
        self.call_index += 1
        call_id = f"call_{self.call_index:04d}_{uuid4().hex[:8]}"
        log = LLMCallLog(
            call_id=call_id,
            role=role,
            expert_id=expert_id,
            round_id=self.round_id,
            template_key=template_key,
            messages=[m.to_dict() for m in messages],
            response_text=response_text,
            parsed=parsed,
        )
        append_jsonl(self.run_dir / "calls.jsonl", log.asdict())
        write_text(self.run_dir / "rendered_prompts" / f"{call_id}.txt", self._format_messages(messages))
        write_text(self.run_dir / "raw_responses" / f"{call_id}.txt", response_text)
        write_yaml(self.run_dir / "parsed_responses" / f"{call_id}.yaml", parsed)

    def _show_phase2_object(self, title: str, obj: Any) -> None:
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)
        print(dump_yaml(obj))

    def _pause(self, prompt: str) -> None:
        if self.interactive:
            input(f"\n{prompt}\n")

    def _format_messages(self, messages: list[Message]) -> str:
        parts = []
        for m in messages:
            parts.append(f"[{m.role}]\n{m.content}")
        return "\n\n".join(parts)

    def _redact_code_fields(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            redacted = {}
            for key, value in obj.items():
                if key in {"feature_code", "feature_engineering_function_code", "code"} and isinstance(value, str):
                    line_count = len(value.splitlines())
                    redacted[key] = f"<omitted {line_count} lines>"
                else:
                    redacted[key] = self._redact_code_fields(value)
            return redacted
        if isinstance(obj, list):
            return [self._redact_code_fields(x) for x in obj]
        return obj

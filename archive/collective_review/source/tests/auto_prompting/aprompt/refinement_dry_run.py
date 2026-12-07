"""Synthetic clients for CLI control-flow checks of the opt-in refinement.

Outputs are explicitly constants and cannot establish feature quality, semantics
of a real task extractor, or any experimental result. No network is used.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

import yaml

from .io_utils import dump_yaml, load_yaml
from .llm import DryRunClient
from .models import LLMResult, Message


def _parameter():
    return {
        "name": "dry_run_zero", "meaning": "Explicit synthetic constant zero for control-flow testing",
        "unit": "count", "source_fields": [], "availability_class": "default_parameter",
        "source": "Literal 0.0", "availability": "provided_context", "state_kind": "none",
        "owner": "extractor", "fallback_if_missing": None,
    }


def _plan():
    return {"feature_plan": {
        "feature_family_name": "Synthetic constant; not an experiment",
        "responsible_topic_application": "No real semantic claim; dry-run fixture only",
        "referenced_approaches": [], "design_rationale": ["Exercise schema and routing without API cost"],
        "required_observables": [_parameter()], "computation_strategy": "Return literal zero",
        "expected_outputs": [{"name": "dry_run_zero", "meaning": "Synthetic constant", "shape": "scalar"}],
    }}


def _code():
    return {
        "implementation_status": "executable",
        "feature_code": "def dry_run_feature(*args, **kwargs):\n    return [0.0]\n",
        "feature_outputs": [{"name": "dry_run_zero", "semantic_meaning": "Synthetic constant",
                            "output_shape": "scalar", "output_scale": "zero"}],
        "required_inputs": [_parameter()], "dependencies": {"imports": [], "cache_keys": []},
        "unresolved_items": [], "scenario_reflection": {"uses_specific_scenario": False},
        "alignment_notes": "Synthetic control-flow output", "assembler_notes": "One literal zero per expert",
    }


def _assembly(ids):
    return {
        "feature_engineering_function_code":
            "def dry_run_features(*args, **kwargs):\n    return " + repr([0.0] * len(ids)) + "\n",
        "expert_feature_mapping": [{"expert_id": expert, "feature_group_name": "dry_run_group",
            "feature_names": [f"dry_run_zero_{index}"], "feature_indices": {"start": index, "end": index + 1}}
            for index, expert in enumerate(ids)],
        "information_bindings": [{"expert_id": expert} | _parameter() for expert in ids],
        "assembly_notes": {"assumptions": ["Synthetic CLI check, not a task extractor"], "unresolved_items": []},
    }


class RefinementDryRunClient(DryRunClient):
    def __init__(self, num_experts: int = 4, workflow_variant: str = "contract"):
        super().__init__()
        if num_experts < 1 or workflow_variant not in {"contract", "b-fixed", "b-full"}:
            raise ValueError("Refinement dry-run needs positive expert count and an opted-in workflow variant.")
        self.ids = [f"expert_{index:02d}" for index in range(1, num_experts + 1)]
        self.workflow_variant = workflow_variant
        self.synthetic_calls = 0

    def generate(self, messages: list[Message], *, tools=None) -> LLMResult:
        last = messages[-1].content if messages else ""
        first = messages[0].content if messages else ""
        if "Review a collection of concrete supplementary feature plans" in first:
            initial = "Review stage: initial." in first
            parsed = {
                "mechanism_inventory": [{"expert_id": expert, "task_mechanism": "Synthetic mechanism " + expert,
                    "information_sources": "Explicit constant", "expected_complementarity": "Not assessed by dry run"}
                    for expert in self.ids],
                "decisions": [{"expert_id": expert,
                    "action": "revise" if initial and index == 0 else "keep",
                    "reason": "Exercise bounded routing", "feedback": "Return one synthetic revised plan"}
                    for index, expert in enumerate(self.ids)],
                "advisory_gaps": ["Dry-run has no substantive task-coverage claim"],
                "topics_semantically_disjoint": True, "overlap_groups": [],
            }
        elif "A collective semantic review has examined the concrete feature plans." in last:
            match = re.search(r"Current accepted topic:\n(.*?)\nYour current plan:", last, re.S)
            if match is None:
                raise ValueError("Dry-run revision cannot locate the explicit current topic.")
            old = yaml.safe_load(match.group(1))
            topic = {key: old[key] for key in ("aspect", "aspect_summary")}
            if self.workflow_variant == "b-full":
                topic = {"aspect": "Synthetic revised mechanism", "aspect_summary": "Synthetic topic replacement; no real claim"}
            parsed = {"topic": topic} | _plan()
        elif "Faithful assembly contract:" in last:
            parsed = _assembly(self.ids)
        elif "Now translate that plan into an expert-level" in last:
            parsed = _code()
        elif "The semantically disjoint topic set has now been formed." in last:
            parsed = _plan()
        else:
            # Keep legacy topic-formation mock behavior without changing its class.
            return super().generate(messages, tools=tools)
        self.synthetic_calls += 1
        return LLMResult(text=dump_yaml(parsed), provider="dry_run", model="improve1_dry_run")


class RefinementPhase3DryRunClient:
    """Preserve declarations through one synthetic stats-only update and assembly."""
    def __init__(self, phase12_run_dir: str | Path):
        source = Path(phase12_run_dir)
        self.assembly = load_yaml(source / "assembler_result.yaml")
        self.codes = load_yaml(source / "expert_code_pieces.yaml")
        self.ids = sorted(self.codes)
        self.counter = 0

    def generate(self, messages: list[Message], *, tools=None) -> LLMResult:
        self.counter += 1
        joined = "\n".join(message.content for message in messages)
        if "Phase-3 evaluator task" in joined:
            parsed = {"phase3_evaluator_feedback": {"no_issues": False,
                "global_summary": {"overall_observation": "Synthetic one-pass routing fixture only"},
                "expert_feedback": [{"expert_id": expert,
                    "action": "stats_update" if index == 0 else "no_change", "severity": "none",
                    "routed_feature_rows": [], "evaluator_message_to_expert": "Keep synthetic fixture"}
                    for index, expert in enumerate(self.ids)]}}
        elif "Phase-3 expert" in joined:
            expert = self.ids[0]
            record = self.codes[expert]
            updated = deepcopy(record.get("response", record))
            updated["feature_code"] += "\n# Synthetic one-pass correction check; no scientific result.\n"
            parsed = {"expert_id": expert, "correction_decision": "stats_only_code_update",
                "reuse_previous_code": False, "updated_feature_plan": None,
                "updated_expert_feature_code": updated,
                "self_critique": {"final_diagnosis": "Dry-run routing only, not a substantive feature diagnosis"}}
        else:
            parsed = deepcopy(self.assembly)
        return LLMResult(text=dump_yaml(parsed), provider="dry_run", model="improve1_phase3_dry_run")
